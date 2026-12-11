"""Validate actual MXFP4 H16 conversion and the routed BF16 activation hook on CUDA."""

import argparse
import json
import struct
from pathlib import Path

import torch

from dsv4_hadamard_moe import quantize_down_activation
from dsv4_hadamard_mx import rotate_weight_projection


LEVELS = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
H16 = torch.tensor([[(-1) ** ((i & j).bit_count()) for j in range(16)]
                    for i in range(16)], dtype=torch.float64) / 4


def rotate(values):
    return (values.reshape(-1, 16) @ H16).reshape_as(values)


def decode(weight, scale):
    nibbles = torch.stack((weight & 15, weight >> 4), dim=-1).reshape(*scale.shape, 32)
    values = LEVELS[(nibbles & 7).long()] * torch.where(nibbles < 8, 1, -1)
    group_scale = torch.ldexp(torch.ones_like(scale, dtype=torch.float64), scale.int() - 127)
    return (values * group_scale[..., None]).flatten(-2)


def encode(values):
    blocks = values.unflatten(-1, (-1, 32))
    ideal = blocks.abs().amax(dim=-1) / 6
    mantissa, power = torch.frexp(ideal)
    # frexp(2**k) is (0.5, k+1). For every other positive value use the next power.
    exponent = torch.where(ideal == 0, -126, power - (mantissa == 0.5).int()).clamp(-126, 127)
    normalized = torch.ldexp(blocks, -exponent[..., None])
    distances = (normalized.abs().unsqueeze(-1) - LEVELS).abs()
    nearest = distances == distances.amin(dim=-1, keepdim=True)
    # With two equally close magnitudes the even code takes precedence.
    even = nearest & (torch.arange(8) % 2 == 0)
    code = torch.where(even.any(dim=-1, keepdim=True), even, nearest).int().argmax(dim=-1)
    nibble = (code | ((normalized < 0).long() << 3)).flatten(-2)
    packed = (nibble[..., ::2] | (nibble[..., 1::2] << 4)).byte()
    return packed, (exponent + 127).byte()


def fixture(checkpoint):
    index = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    prefix = "layers.0.ffn.experts.0.w2."
    pair = []
    for suffix, dtype, columns in (("weight", "I8", 256), ("scale", "F8_E8M0", 16)):
        key = prefix + suffix
        with (checkpoint / index[key]).open("rb") as f:
            header_size, = struct.unpack("<Q", f.read(8))
            descriptor = json.loads(f.read(header_size))[key]
            rows, stride = descriptor["shape"]
            if descriptor["dtype"] != dtype or rows < 96 or stride < columns:
                raise ValueError(f"Unexpected official checkpoint layout for {key}: {descriptor}")
            start = 8 + header_size + descriptor["data_offsets"][0]
            payload = bytearray()
            for row in range(96):
                f.seek(start + row * stride)
                payload.extend(f.read(columns))
        pair.append(torch.frombuffer(payload, dtype=torch.uint8).clone().reshape(1, 96, columns))
    return tuple(pair)


def verify_activation(x):
    hx = rotate(x.double()).unflatten(-1, (-1, 16))
    peak = hx.abs().amax(dim=-1).float()
    expected_scale = torch.where(peak == 0, 1, peak / 448.0)
    device_x = x.cuda()
    actual, q, scale = quantize_down_activation(device_x, return_quantized=True)
    scale = scale.cpu()
    # H20 Triton may compile /448 to a multiplication by the FP32 reciprocal.
    # Use the verified stored scale for both rounding checks.
    reciprocal_scale = torch.where(peak == 0, 1, peak * torch.tensor(1 / 448, dtype=torch.float32))
    if not torch.all((scale == expected_scale) | (scale == reciprocal_scale)).item():
        raise AssertionError("FP32 block scale differs from both valid divisions by 448")
    reference_q = (hx.float() / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    expected = (reference_q.float() * scale[..., None]).reshape_as(x).bfloat16()
    torch.testing.assert_close(q.view(torch.uint8).cpu(), reference_q.view(torch.uint8).reshape_as(x),
                               rtol=0, atol=0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(device_x.cpu(), x, rtol=0, atol=0)
    quantize_down_activation(device_x, inplace=True)
    torch.testing.assert_close(device_x.cpu(), expected, rtol=0, atol=0)
    return actual.cpu().double()


def compare(actual, reference):
    diff = actual - reference
    return {"relative_l2": (diff.norm() / reference.norm()).item(),
            "cosine": torch.nn.functional.cosine_similarity(
                actual.reshape(-1), reference.reshape(-1), dim=0).item(),
            "max_abs": diff.abs().max().item()}


def check(weight, scale):
    if (scale == 255).any():
        raise ValueError("Cannot score a fixture containing the reserved E8M0 NaN code")
    w = decode(weight, scale)
    rotated_w = rotate(w)
    x = (torch.randint(-45, 46, (19, w.shape[-1])).double() / 32).bfloat16()
    x[0, :16] = 0
    hx = rotate(x.double())
    baseline = x.double() @ w.transpose(-2, -1)
    prequant = hx @ rotated_w.transpose(-2, -1)
    torch.testing.assert_close(prequant, baseline, rtol=1e-12, atol=1e-12)

    expected_w, expected_s = encode(rotated_w)
    device_w, device_s = weight.cuda(), scale.cuda()
    rotate_weight_projection(device_w, device_s)
    torch.testing.assert_close(device_s.cpu(), expected_s, atol=0, rtol=0)
    torch.testing.assert_close(device_w.cpu(), expected_w, atol=0, rtol=0)

    restored_w = decode(device_w.cpu(), device_s.cpu())
    restored_x = verify_activation(x)
    output = restored_x @ restored_w.transpose(-2, -1)
    return {"logical_weight_shape": list(w.shape), "weight_bytes_checked": weight.numel(),
            "scale_bytes_checked": scale.numel(), "prequant_max_output_error":
            (prequant - baseline).abs().max().item(), "weight_error": compare(restored_w, rotated_w),
            "activation_error": compare(restored_x, hx),
            "output_error": compare(output, baseline)}


def check_special_scales():
    # Stress endpoints separately so that extreme rows do not dominate the quality measures.
    device_w = torch.randint(0, 256, (1, 1, 16 * 6), dtype=torch.uint8)
    s = torch.tensor([0, 1, 126, 253, 254, 255], dtype=torch.uint8).reshape(1, 1, -1)
    device_w[..., 32:48] = 0
    original = device_w.clone()
    expected_w, expected_s = encode(rotate(decode(original[..., :-16], s[..., :-1])))
    device_w, device_s = device_w.cuda(), s.cuda()
    rotate_weight_projection(device_w, device_s)
    torch.testing.assert_close(device_w.cpu()[..., :-16], expected_w, rtol=0, atol=0)
    torch.testing.assert_close(device_s.cpu()[..., :-1], expected_s, rtol=0, atol=0)
    torch.testing.assert_close(device_w.cpu()[..., -16:], original[..., -16:], rtol=0, atol=0)
    assert device_s.cpu()[..., -1].item() == 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Optional official MXFP4 checkpoint for real W2 samples")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.manual_seed(871)
    w = torch.randint(0, 256, (2, 21, 48), dtype=torch.uint8)
    s = torch.randint(119, 130, (2, 21, 3), dtype=torch.uint8)
    w[0, 0, :16] = 0
    w[0, 1, :16] = torch.arange(16, dtype=torch.uint8) | (torch.arange(15, -1, -1).byte() << 4)
    check_special_scales()
    results = {"synthetic": check(w, s), "scale_edge_cases_passed": True,
               "gpu": torch.cuda.get_device_name()}
    if args.checkpoint:
        results["real_layer_0_expert_0_w2"] = check(*fixture(args.checkpoint))
        results["checkpoint"] = str(args.checkpoint)
    content = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
