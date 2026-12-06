"""Exercise the paired H8 path with true FP8 quantization and grouped DeepGEMM."""
import argparse
import json
from pathlib import Path

import torch

from dsv4_hadamard_out import rotate_output_heads, rotate_wo_a


def projector(x, weight):
    return torch.einsum("tgk,grk->tgr", x, weight)


def dense_h8(x):
    h = torch.ones(1, 1, device=x.device)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return torch.einsum("ij,...jd->...id", h * (8**-.5), x.float())


def inverse_rope(x, c, s):
    y = x.float().clone()
    pair = x[..., -64:].float().unflatten(-1, (32, 2))
    a, b = pair.unbind(-1)
    c, s = c[:, None, None, :], s[:, None, None, :]
    y[..., -64:] = torch.stack((a*c + b*s, b*c - a*s), dim=-1).flatten(-2)
    return y


def fixture(checkpoint, groups):
    if checkpoint:
        from safetensors import safe_open
        keys = json.loads((checkpoint / "model.safetensors.index.json").read_bytes())["weight_map"]
        result = []
        for suffix, rows in (("weight", groups * 1024), ("scale", groups * 8)):
            key = "layers.1.attn.wo_a." + suffix
            with safe_open(checkpoint / keys[key], framework="pt", device="cpu") as f:
                result.append(f.get_slice(key)[:rows, :].contiguous().cuda())
        return result
    w = torch.randn(groups * 1024, 4096, device="cuda").to(torch.float8_e4m3fn)
    s = torch.randint(118, 125, (groups * 8, 32), device="cuda", dtype=torch.uint8)
    return w, s.view(torch.float8_e8m0fnu)


def dequant(w, s, groups):
    dense = w.float().view(-1, 128, 32, 128) * s.float()[:, None, :, None]
    return dense.reshape(groups, 1024, 4096)


@torch.inference_mode()
def check(checkpoint):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import deepgemm_post_process_fp8_weight_block
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import fused_inv_rope_fp8_quant
    from vllm.utils.deep_gemm import fp8_einsum

    torch.manual_seed(809)
    torch.backends.cuda.matmul.allow_tf32 = False
    t, groups = 17, 2
    w, s = fixture(checkpoint, groups)
    w_original = dequant(w, s, groups)
    # Match the padded FlashMLA head buffer and the non-contiguous local-head slice.
    x = torch.randn(t, 64, 512, device="cuda", dtype=torch.bfloat16)[:, :groups * 8]
    xr = rotate_output_heads(x).reshape(t, groups, 8, 512)
    grouped = x.unflatten(1, (groups, 8))
    torch.testing.assert_close(xr, dense_h8(grouped), atol=2e-6, rtol=1e-6)
    angles = torch.randn(t, 32, device="cuda")
    c, sin = angles.cos(), angles.sin()
    no_h = inverse_rope(grouped, c, sin)
    h_input = inverse_rope(xr, c, sin)
    torch.testing.assert_close(h_input, dense_h8(no_h), atol=2e-6, rtol=1e-6)
    target = projector(no_h.flatten(-2), w_original)
    wr = dense_h8(w_original.unflatten(-1, (8, 512))).flatten(-2)
    mathematically_paired = projector(h_input.flatten(-2), wr)
    rotate_wo_a(w, s)
    w_rounded = dequant(w, s, groups)
    values, scales = fused_inv_rope_fp8_quant(
        xr.flatten(1, 2), torch.arange(t, device="cuda"), torch.cat((c, sin), -1),
        n_groups=groups, heads_per_group=8, nope_dim=448, rope_dim=64,
        tma_aligned_scales=False,
    )
    quant_act = (values.float().unflatten(-1, (32, 128)) * scales.unsqueeze(-1)).flatten(-2)
    wp, sp = deepgemm_post_process_fp8_weight_block(w, s, (128, 128), True, True, groups)
    output = torch.empty(t, groups, 1024, dtype=torch.bfloat16, device="cuda")
    fp8_einsum("bhr,hdr->bhd", (values, scales), (wp, sp), output, recipe=(1, 128, 128))
    direct = projector(quant_act, w_rounded)

    def rel(x, y):
        return ((x.float() - y.float()).norm() / y.float().norm()).item()

    checks = {"paired_float_relative_l2": rel(mathematically_paired, target),
              "fp8_weight_relative_l2": rel(w_rounded, wr),
              "fp8_activation_relative_l2": rel(quant_act, h_input.flatten(-2)),
              "deepgemm_vs_dequant_relative_l2": rel(output, direct),
              "fp8_deepgemm_vs_original_relative_l2": rel(output, target)}
    limits = [2e-5, .05, .05, .02, .08]
    if not all(value < limit for value, limit in zip(checks.values(), limits)):
        raise AssertionError(checks)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    print(json.dumps(check(parser.parse_args().checkpoint), indent=2))
