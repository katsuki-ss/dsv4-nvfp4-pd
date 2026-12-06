"""Hadamard rotation and groupwise FP8 activation Q/DQ at routed MoE down projection."""
import torch
import triton
import triton.language as tl


@triton.jit
def _h16(x, lane):
    for stage in tl.static_range(4):
        step = 1 << stage
        other = tl.gather(x, lane ^ step, axis=0)
        x = tl.where((lane & step) == 0, x + other, other - x)
    return x * 0.25


@triton.jit
def _down_act_kernel(X, Y, Q, S, count, RETURN_Q: tl.constexpr, TILE: tl.constexpr):
    lane = tl.arange(0, TILE)
    offset = tl.program_id(0).to(tl.int64) * TILE + lane
    x = tl.load(X + offset, mask=offset < count, other=0).to(tl.float32)
    rotated = tl.reshape(_h16(x, lane), (TILE // 16, 16))
    amax = tl.max(tl.abs(rotated), axis=1)
    scale = tl.where(amax == 0, 1.0, amax / 448.0)
    scaled = tl.maximum(-448.0, tl.minimum(448.0, rotated / scale[:, None]))
    quantized = scaled.to(tl.float8e4nv)
    result = quantized.to(tl.float32) * scale[:, None]
    tl.store(Y + offset, tl.reshape(result, (TILE,)), mask=offset < count)
    if RETURN_Q:
        ix = tl.program_id(0).to(tl.int64) * (TILE // 16) + tl.arange(0, TILE // 16)
        tl.store(S + ix, scale, mask=ix < count // 16)
        tl.store(Q + offset, tl.reshape(quantized, (TILE,)), mask=offset < count)


def quantize_down_activation(x, *, inplace=False, return_quantized=False):
    """H16, then group16 E4M3FN Q/DQ to BF16 for the existing H20 Marlin kernel."""
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.shape[-1] % 16:
        raise ValueError("MoE H16 expects contiguous BF16 CUDA rows with K divisible by 16")
    y = x if inplace else torch.empty_like(x)
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn) if return_quantized else y
    s = torch.empty((*x.shape[:-1], x.shape[-1] // 16), dtype=torch.float32, device=x.device) if return_quantized else y
    if x.numel():
        _down_act_kernel[(triton.cdiv(x.numel(), 256),)](
            x, y, q, s, x.numel(), RETURN_Q=return_quantized, TILE=256,
        )
    return (y, q, s) if return_quantized else y


@triton.jit
def _e2m1_decode(code):
    mag = code & 7
    value = tl.where(mag < 4, mag * 0.5, tl.where(mag < 7, mag - 2.0, 6.0))
    return tl.where((code & 8) != 0, -value, value)


@triton.jit
def _e2m1_encode(x):
    # E2M1 nearest-even rounding, including ties between unequal-width bins.
    a = tl.abs(x)
    mag = ((a > 0.25).to(tl.int32) + (a >= 0.75).to(tl.int32)
           + (a > 1.25).to(tl.int32) + (a >= 1.75).to(tl.int32)
           + (a > 2.5).to(tl.int32) + (a >= 3.5).to(tl.int32)
           + (a > 5.0).to(tl.int32))
    return mag | ((x < 0).to(tl.int32) << 3)


@triton.jit
def _convert_weights(W, S, GLOBAL_MULTIPLIER, values_per_expert: tl.constexpr,
                     count: tl.constexpr, TILE: tl.constexpr):
    lane = tl.arange(0, TILE)
    start = tl.program_id(0).to(tl.int64) * TILE
    ix = start + lane
    packed = tl.load(W + ix // 2, mask=ix < count, other=0).to(tl.int32)
    code = (packed >> ((lane & 1) * 4)) & 15
    rotated = _h16(_e2m1_decode(code), lane)
    group_ix = start // 16 + tl.arange(0, TILE // 16)
    scale_byte = tl.load(S + group_ix, mask=group_ix < count // 16, other=0)
    old_scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    multiplier = tl.load(GLOBAL_MULTIPLIER + (group_ix * 16) // values_per_expert,
                         mask=group_ix < count // 16, other=1.0)
    # Old and new global scales cancel except for this power-of-two ratio.
    values = tl.reshape(rotated, (TILE // 16, 16)) * (old_scale / multiplier)[:, None]
    ideal = tl.max(tl.abs(values), axis=1) / 6.0
    scale = tl.minimum(ideal, 448.0).to(tl.float8e4nv)
    scale32 = scale.to(tl.float32)
    normalized = values / tl.where(scale32 > 0, scale32, 1.0)[:, None]
    codes = tl.reshape(_e2m1_encode(normalized), (TILE // 2, 2))
    lo, hi = tl.split(codes)
    byte_ix = start // 2 + tl.arange(0, TILE // 2)
    tl.store(W + byte_ix, lo | (hi << 4), mask=byte_ix < count // 2)
    tl.store(S + group_ix, scale.to(tl.uint8, bitcast=True), mask=group_ix < count // 16)


@torch.no_grad()
def rotate_weight_projection(weight, block_scale, global_scale):
    """Rotate input columns and requantize in bounded scratch space before Marlin repacks."""
    if weight.ndim != 3 or weight.dtype != torch.uint8 or not weight.is_cuda:
        raise ValueError("Expected unpacked-layout NVFP4 expert byte matrices [E, N, K/2] on CUDA")
    experts, rows, packed_k = weight.shape
    if (packed_k % 8 or block_scale.shape != (experts, rows, packed_k // 8)
            or block_scale.dtype != torch.float8_e4m3fn or global_scale.shape[0] != experts
            or global_scale.dtype != torch.float32 or global_scale.ndim not in (1, 2)
            or not all(t.is_contiguous() and t.device == weight.device
                       for t in (weight, block_scale, global_scale))):
        raise ValueError("Unexpected scale layout for the H16 NVFP4 weight converter")
    # For nonnegative E4M3 scales the byte encoding is ordered. Absolute row-sum
    # of normalized H16 is four. Choose room for the rotated peak while keeping
    # one global multiplier per rank-local expert down-projection.
    peak_bytes = block_scale.view(torch.uint8).amax(dim=(1, 2)).contiguous()
    peak = peak_bytes.view(torch.float8_e4m3fn).float()
    factor = torch.where(peak > 224.0, 4.0, torch.where(peak > 112.0, 2.0, 1.0))
    count = weight.numel() * 2
    _convert_weights[(triton.cdiv(count, 256),)](
        weight, block_scale.view(torch.uint8), factor, rows * packed_k * 2, count, TILE=256,
    )
    global_scale.mul_(factor[:, None] if global_scale.ndim == 2 else factor)


def rotate_loaded_down_weight(layer):
    if layer.params_dtype != torch.bfloat16 or layer.quant_config.group_size != 16:
        raise ValueError("Hadamard expert mode requires ModelOpt NVFP4 group16 and BF16 activations")
    rotate_weight_projection(layer.w2_weight, layer.w2_weight_scale, layer.w2_weight_scale_2)
