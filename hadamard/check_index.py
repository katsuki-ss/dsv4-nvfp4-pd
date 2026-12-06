"""Check the real FP8 indexer Q API and compressor K cache against dense references."""

import argparse
import json
import math
from types import SimpleNamespace

import torch

from vllm.models.deepseek_v4.common.ops import fused_indexer_q
from vllm.models.deepseek_v4.common.ops.fused_compress_quant_cache import (
    compress_norm_rope_store_triton,
)
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales


def after_rope(x, table):
    tail = x[..., 64:].float().reshape(*x.shape[:-1], 32, 2)
    c, s = table.chunk(2, -1)
    even, odd = tail.unbind(-1)
    rotated = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1)
    return torch.cat((x[..., :64].float(), rotated.flatten(-2)), dim=-1).bfloat16().float()


def fp8_reference(x):
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(-1).clamp_min(1e-4) / 448.0)))
    return (x / scale.unsqueeze(-1)).to(torch.float8_e4m3fn).float(), scale


def compare(label, actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0.15, atol=0.002)
    match = (actual == expected).float().mean().item()
    if match < 0.99:
        raise AssertionError(f"{label} only {match:.1%} of FP8 values exactly match")
    return match


def main(mode):
    hadamard = mode == "hadamard"
    if hadamard != hasattr(fused_indexer_q, "_indexer_h128"):
        raise RuntimeError(f"Wrong indexer module for {mode}: {fused_indexer_q.__file__}")
    if mqa_logits_use_mx_scales():
        raise RuntimeError("This test targets H20's FP32 packed-cache scales")
    torch.manual_seed(731)
    torch.set_default_device("cuda:0")
    # Dense Sylvester construction, independent of the Triton gather algorithm.
    h = torch.ones(1, 1)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    h = h / math.sqrt(128)
    tokens, heads = 8, 64
    q = torch.randn(tokens, heads, 128).bfloat16()
    weights = torch.randn(tokens, heads).bfloat16()
    positions = torch.arange(tokens)
    # Exact quadrants exercise indexing, sign, basis order, and trailing RoPE.
    angle = (positions[:, None] + torch.arange(32)[None, :]) % 4
    cos = ((angle == 0).int() - (angle == 2).int()).float()
    sin = ((angle == 1).int() - (angle == 3).int()).float()
    table = torch.cat([cos, sin], -1)
    q8, w_actual = fused_indexer_q.fused_indexer_q_rope_quant(
        positions, q, table, weights, 0.25, 0.125
    )
    q_before = after_rope(q, table[:, None])
    q_after = (q_before.double() @ h.double()).float() if hadamard else q_before
    q_ref, q_scale = fp8_reference(q_after)
    q_match = compare("query", q8.float(), q_ref)
    torch.testing.assert_close(w_actual, weights.float() * 0.25 * 0.125 * q_scale,
                               rtol=0, atol=0)

    # Two adjacent compressed positions with overlap. Zero gate logits give
    # exactly uniform weights on the available four or eight source vectors.
    state = torch.zeros(2, 4, 512)
    state[:, :, :256] = torch.randn(2, 4, 256).bfloat16().float()
    gamma = torch.randn(128).bfloat16()
    page = torch.full((1, 4, 132), 173, dtype=torch.uint8)
    cache_slots = torch.tensor([-1, -1, -1, 0, -1, -1, -1, 1])
    compress_norm_rope_store_triton(
        state_cache=state, num_actual=tokens, token_to_req_indices=torch.zeros(tokens, dtype=torch.int32),
        positions=positions, slot_mapping=positions, block_table=torch.tensor([[0, 1]], dtype=torch.int32),
        block_size=4, state_width=256, cos_sin_cache=table, kv_cache=page,
        k_cache_metadata=SimpleNamespace(slot_mapping=cache_slots), pdl_kwargs={"launch_pdl": False},
        head_dim=128, rope_head_dim=64, compress_ratio=4, overlap=True, use_fp4_cache=False,
        rms_norm_weight=gamma, rms_norm_eps=1e-6, quant_block=128, token_stride=128, scale_dim=4,
    )
    compressed = torch.stack([state[0, :, 128:256].mean(0),
                              torch.cat([state[0, :, :128], state[1, :, 128:256]]).mean(0)])
    norm = compressed * torch.rsqrt(compressed.square().mean(-1, keepdim=True) + 1e-6) * gamma.float()
    k_before = after_rope(norm, table[[0, 4]])
    k_after = (k_before.double() @ h.double()).float() if hadamard else k_before
    k_ref, scales = fp8_reference(k_after)
    data = page.flatten()
    k_actual = data[:256].view(torch.float8_e4m3fn).float().reshape(2, 128)
    k_match = compare("key", k_actual, k_ref)
    torch.testing.assert_close(data[512:520].view(torch.float32), scales, rtol=0, atol=0)
    if not bool((data[256:512] == 173).all() and (data[520:] == 173).all()):
        raise AssertionError("The compressor changed an unassigned cache row or scale")
    before = q_before.double() @ k_before.double().T
    after = q_after.double() @ k_after.double().T
    torch.testing.assert_close(after, before, rtol=2e-5, atol=1e-5)
    print(json.dumps({"mode": mode, "query_fp8_exact_fraction": q_match,
                      "key_fp8_exact_fraction": k_match, "max_prequant_dot_error": (after-before).abs().max().item(),
                      "assigned_key_rows": 2, "unused_cache_preserved": True, "query_module": fused_indexer_q.__file__}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expect", choices=["baseline", "hadamard"], required=True)
    main(parser.parse_args().expect)
