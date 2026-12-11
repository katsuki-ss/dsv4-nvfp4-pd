"""Rotate raw MXFP4 routed-expert down weights before the Marlin layout conversion."""

import torch
import triton
import triton.language as tl

from dsv4_hadamard_moe import _e2m1_decode, _e2m1_encode, _h16


@triton.jit
def _rotate_mx_weights(W, S, count: tl.constexpr, TILE: tl.constexpr):
    lane = tl.arange(0, TILE)
    start = tl.program_id(0).to(tl.int64) * TILE
    offset = start + lane
    packed = tl.load(W + offset // 2, mask=offset < count, other=0).to(tl.int32)
    codes = (packed >> ((lane & 1) * 4)) & 15
    rotated = tl.reshape(_h16(_e2m1_decode(codes), lane), (TILE // 32, 32))

    # H16 stays inside each group32, so the original power-of-two scale
    # factors out of the entire butterfly, even at the extremes of E8M0.
    group = start // 32 + tl.arange(0, TILE // 32)
    old_byte = tl.load(S + group, mask=group < count // 32, other=0).to(tl.int32)
    peak = tl.max(tl.abs(rotated), axis=1)
    # Compute ceil(log2(peak / 6)) by comparing against an exact power of two.
    # Use DeepSeek's upper-rounding scale and its 2**-126 minimum.
    safe_peak = tl.where(peak > 0, peak, 1.0)
    floor_exp = ((safe_peak.to(tl.int32, bitcast=True) >> 23) & 255) - 127
    candidate = floor_exp - 2
    candidate_scale = ((candidate + 127) << 23).to(tl.float32, bitcast=True)
    shift = candidate + (safe_peak > 6.0 * candidate_scale).to(tl.int32)
    new_byte = tl.where(peak > 0, tl.maximum(1, tl.minimum(254, old_byte + shift)), 1)
    relative_exp = tl.where(peak > 0, old_byte - new_byte, 0)
    multiplier = ((127 + relative_exp) << 23).to(tl.float32, bitcast=True)
    new_codes = tl.reshape(_e2m1_encode(rotated * multiplier[:, None]), (TILE // 2, 2))
    low, high = tl.split(new_codes)

    # E8M0 byte 255 is the NaN encoding. Preserve such groups byte for byte.
    valid = old_byte != 255
    valid_bytes = tl.reshape(tl.broadcast_to(valid[:, None], (TILE // 32, 16)), (TILE // 2,))
    byte_offset = start // 2 + tl.arange(0, TILE // 2)
    tl.store(W + byte_offset, low | (high << 4), mask=(byte_offset < count // 2) & valid_bytes)
    tl.store(S + group, new_byte, mask=(group < count // 32) & valid)


@torch.no_grad()
def rotate_weight_projection(weight, block_scale):
    """Apply normalized H16 to input columns and re-encode each MXFP4 group in place."""
    weight_types = (torch.uint8, torch.int8, getattr(torch, "float4_e2m1fn_x2", None))
    scale_types = (torch.uint8, getattr(torch, "float8_e8m0fnu", None))
    if weight.ndim != 3 or weight.dtype not in weight_types or not weight.is_cuda:
        raise ValueError("Expected packed MXFP4 CUDA expert weights [E, N, K/2]")
    experts, rows, packed_k = weight.shape
    if (
        packed_k % 16
        or block_scale.shape != (experts, rows, packed_k // 16)
        or block_scale.dtype not in scale_types
        or block_scale.device != weight.device
        or not weight.is_contiguous()
        or not block_scale.is_contiguous()
    ):
        raise ValueError("Expected contiguous MXFP4 weights and group32 E8M0 scales on the same device")
    count = 2 * weight.numel()
    if count:
        _rotate_mx_weights[(triton.cdiv(count, 256),)](
            weight.view(torch.uint8), block_scale.view(torch.uint8), count, TILE=256,
        )


def rotate_loaded_down_weight(layer):
    if layer.params_dtype != torch.bfloat16:
        raise ValueError("The H16 Marlin activation path expects BF16 routed experts")
    rotate_weight_projection(layer.w2_weight, layer.w2_weight_scale)
