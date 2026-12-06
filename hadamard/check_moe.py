"""H20 operator checks for H16 NVFP4: actual kernel vs independent dense reference."""
import argparse
import json
from pathlib import Path

import torch

from dsv4_hadamard_moe import quantize_down_activation, rotate_weight_projection


def dense_hadamard():
    h = torch.ones((1, 1), dtype=torch.float32)
    for _ in range(4):
        top = torch.cat((h, h), dim=1)
        bottom = torch.cat((h, -h), dim=1)
        h = torch.cat((top, bottom))
    return h.cuda() * 0.25


def transform(x, h):
    return (x.float().reshape(-1, 16) @ h).reshape(x.shape)


def unpack(w, s, g):
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=w.device)
    lo, hi = w & 15, w >> 4
    code = torch.stack((lo, hi), dim=-1).reshape(*w.shape[:-1], -1)
    values = table[(code & 7).long()] * (1 - 2 * (code >> 3).to(torch.int32))
    scaled = values.view(*s.shape, 16) * s.float().unsqueeze(-1)
    return scaled.reshape_as(values) * g.reshape(-1, 1, 1)


def fixture(checkpoint, proj):
    from safetensors import safe_open

    names = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
    key = f"layers.1.ffn.experts.0.{proj}"
    parts = []
    for suffix, selection in (("weight", (slice(0, 128), slice(0, 512))),
                              ("weight_scale", (slice(0, 128), slice(0, 64))),
                              ("weight_scale_2", None)):
        name = f"{key}.{suffix}"
        with safe_open(checkpoint / names[name], framework="pt", device="cpu") as shard:
            tensor = shard.get_tensor(name) if selection is None else shard.get_slice(name)[selection]
        parts.append(tensor.reshape(1) if selection is None else tensor.unsqueeze(0))
    return tuple(t.contiguous().cuda() for t in parts)


def check(w, s, g, h):
    original = unpack(w, s, g)
    k = original.size(-1)
    gate = torch.randn(7, k, device="cuda", dtype=torch.bfloat16)
    up = torch.randn_like(gate)
    x = torch.nn.functional.silu(gate) * up
    x[0, :16] = 0
    saved_x = x.clone()
    y, q, scale = quantize_down_activation(x, return_quantized=True)
    hx = transform(x, h).reshape(*scale.shape, 16)
    amax = hx.abs().amax(dim=-1)
    torch.testing.assert_close(scale, torch.where(amax == 0, 1.0, amax / 448.0),
                               rtol=2e-7, atol=0)
    ref_q = (hx / scale[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    if not torch.equal(q.view(torch.uint8), ref_q.reshape_as(q).view(torch.uint8)):
        raise AssertionError("Rotated FP8 codes differ from independent reference")
    torch.testing.assert_close(y, (ref_q.float() * scale[..., None]).reshape_as(x).bfloat16(),
                               rtol=0, atol=0)
    if not torch.equal(x, saved_x):
        raise AssertionError("The routed activation path modified its caller's input")
    z = x.clone()
    quantize_down_activation(z, inplace=True)
    torch.testing.assert_close(z, y, atol=0, rtol=0)
    rotated = transform(original, h)
    torch.testing.assert_close(transform(x, h) @ rotated.transpose(-2, -1),
                               x.float() @ original.transpose(-2, -1), rtol=1e-4, atol=3e-3)
    rotate_weight_projection(w, s, g)
    # Rebuild the serialized weight bytes independently, using E2M1 midpoint
    # tests and the new per-expert global scale which will be passed to Marlin.
    units = rotated.reshape(*s.shape, 16) / g.reshape(-1, 1, 1, 1)
    ref_s = (units.abs().amax(-1) / 6).clamp(max=448).to(torch.float8_e4m3fn)
    torch.testing.assert_close(s.view(torch.uint8), ref_s.view(torch.uint8), atol=0, rtol=0)
    denom = torch.where(ref_s.float() == 0, 1.0, ref_s.float()).unsqueeze(-1)
    val = units / denom
    a = val.abs()
    mag = ((a > .25).int() + (a >= .75).int() + (a > 1.25).int() + (a >= 1.75).int()
           + (a > 2.50).int() + (a >= 3.50).int() + (a > 5.00).int())
    code = (mag | ((val < 0).int() << 3)).reshape(*w.shape, 2)
    ref_w = (code[..., 0] | (code[..., 1] << 4)).byte()
    torch.testing.assert_close(w, ref_w, atol=0, rtol=0)
    decoded = unpack(w, s, g)
    relative_weight_error = (decoded - rotated).norm() / rotated.norm()
    result = y.float() @ decoded.transpose(-2, -1)
    target = x.float() @ original.transpose(-2, -1)
    relative_output_error = (result - target).norm() / target.norm()
    # FP4 is lossy; a mismatched sign, packing, or unpaired basis gives O(1) error.
    if not (relative_weight_error < .20 and relative_output_error < .25):
        raise AssertionError((relative_weight_error.item(), relative_output_error.item()))
    return dict(weight_relative_rmse=relative_weight_error.item(),
                output_relative_rmse=relative_output_error.item(),
                output_cos=torch.nn.functional.cosine_similarity(
                    result.flatten(), target.flatten(), dim=0).item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.manual_seed(871)
    torch.backends.cuda.matmul.allow_tf32 = False
    h = dense_hadamard()
    w = torch.randint(0, 256, (2, 13, 24), device="cuda", dtype=torch.uint8)
    s = torch.rand((2, 13, 3), device="cuda") * 130
    s[0, 0, 0], s[1, 0, 0], s[:, 2, 1] = 448, 120, 0
    g = torch.tensor([.015625, .03125], device="cuda")
    results = {"synthetic": check(w, s.to(torch.float8_e4m3fn), g, h)}
    if args.checkpoint:
        results["routed_down_w2"] = check(*fixture(args.checkpoint, "w2"), h)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
