"""CPU numerical check of synthetic causal-prefix indexer scores on H20's FP8 layout."""

import json
import math

import torch


HEADS = 64
DIM = 128
KEYS = 1024
QUERIES = 8
TOPK = 512
SEED = 20261205


def hadamard(x):
    # Reproduce the normalized H128 and accumulation order of the Triton path.
    for stage in range(7):
        pairs = x.reshape(*x.shape[:-1], -1, 2, 1 << stage)
        low, high = pairs.unbind(-2)
        x = torch.stack([low + high, low - high], dim=-2).reshape(x.shape)
    return x * (1 / math.sqrt(DIM))


def quantize(x):
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    scale = (x.abs().amax(-1).clamp_min(1e-4) / fp8_max).log2().ceil().exp2()
    fp8 = (x / scale.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return fp8.float(), scale


def scores(q, k, weights):
    dots = (q @ k.T).relu()
    return (dots * weights.unsqueeze(-1)).sum(1)


def quantized_scores(q, k, weights):
    # H20 stores per-key FP32 scales in the cache and folds each query's scale
    # into its head weight. Positive key scales commute with ReLU.
    q8, qs = quantize(q)
    k8, ks = quantize(k)
    return scores(q8, k8, weights * qs) * ks


def topk_mask(x):
    indices = x.topk(TOPK, dim=-1).indices
    return torch.zeros_like(x, dtype=torch.bool).scatter_(1, indices, True)


def compare(x, reference):
    delta = x.double() - reference
    overlap = (topk_mask(x) & topk_mask(reference)).sum(-1)
    return {
        "relative_score_l2_error": (delta.norm() / reference.norm()).item(),
        "max_absolute_score_error": delta.abs().max().item(),
        "top512_matches_per_query": overlap.tolist(),
        "mean_top512_overlap_fraction": (overlap.double().mean() / TOPK).item(),
    }


def trial(q, k, weights):
    # Inputs represent BF16 activations after the existing RoPE materialization.
    q, k = q.bfloat16().float(), k.bfloat16().float()
    qh, kh = hadamard(q), hadamard(k)
    reference = scores(q.double(), k.double(), weights.double())
    rotated_wide = scores(qh.double(), kh.double(), weights.double())
    invariant = compare(rotated_wide, reference)
    if invariant["relative_score_l2_error"] > 3e-6:
        raise AssertionError("The rotated Q/K scores did not preserve the reference logits")
    return {
        "rotation_before_fp8": invariant,
        "fp8_without_rotation": compare(quantized_scores(q, k, weights), reference),
        "fp8_with_rotation": compare(quantized_scores(qh, kh, weights), reference),
    }


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    q = torch.randn(QUERIES, HEADS, DIM, generator=generator, device="cpu")
    k = torch.randn(KEYS, DIM, generator=generator, device="cpu")
    w = torch.randn(QUERIES, HEADS, generator=generator, device="cpu").bfloat16().float()
    w *= 1 / math.sqrt(HEADS * DIM)
    # The second fixture stresses localized channels; neither is a distribution
    # fitted to the model. Each query may attend to all 1024 earlier keys.
    amplitude = torch.ones(DIM, device="cpu")
    amplitude[[0, 19, 64, 107]] = 8
    print(json.dumps({
        "scope": "synthetic post-RoPE BF16 inputs; CPU FP8 reference, not model quality or timing",
        "seed": SEED, "queries": QUERIES, "heads": HEADS, "head_dim": DIM,
        "eligible_compressed_keys": KEYS, "topk": TOPK,
        "isotropic": trial(q, k, w),
        "four_channels_8x": trial(q * amplitude, k * amplitude, w),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
