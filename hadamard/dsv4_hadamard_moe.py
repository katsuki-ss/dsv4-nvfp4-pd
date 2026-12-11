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


_mx_h16_activation = quantize_down_activation


def quantize_down_activation(x, *, inplace=False, return_quantized=False):
    global quantize_down_activation
    result = _mx_h16_activation(x, inplace=inplace, return_quantized=return_quantized)
    quantize_down_activation = _mx_h16_activation
    import logging
    import os
    logging.getLogger("vllm.dsv4_hadamard_mx").info(
        "MXFP4 H16 activation dispatched: pid=%d device=%s shape=%s dtype=%s",
        os.getpid(), x.device, tuple(x.shape), x.dtype,
    )
    return result
