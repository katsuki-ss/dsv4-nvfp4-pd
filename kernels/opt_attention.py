"""H20 DSV4 TP2: 32 consumed heads, paged E4M3/UE8M0 + BF16-RoPE KV, eager decode."""
import torch
import triton
import triton.language as tl


@triton.jit
def _kv_tile(cache, indices, lengths, b, it, dims,
             PAGE: tl.constexpr, PAGE_STRIDE: tl.constexpr, ROW: tl.constexpr):
    length = tl.load(lengths + b)
    slot = tl.load(indices + b * ROW + it, mask=it < length, other=-1)
    valid = (slot >= 0) & (it < length)
    safe = tl.maximum(slot, 0)
    page = (safe // PAGE).to(tl.int64) * PAGE_STRIDE
    pos = safe % PAGE
    base = page + pos * 576
    raw = tl.load(cache + base[:, None] + dims[None, :],
                  valid[:, None] & (dims[None, :] < 448), other=0)
    fp8 = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    exp = tl.load(cache + (page + PAGE * 576 + pos * 8)[:, None] + dims[None, :] // 64,
                  valid[:, None] & (dims[None, :] < 448), other=127)
    scale = (exp.to(tl.uint32) << 23).to(tl.float32, bitcast=True)
    rope = tl.load((cache + base[:, None] + 448).to(tl.pointer_type(tl.bfloat16)) +
                   (dims[None, :] - 448), valid[:, None] & (dims[None, :] >= 448), other=0)
    kv = tl.where(dims[None, :] < 448, fp8 * scale, rope.to(tl.float32)).to(tl.bfloat16)
    return kv, valid


@triton.jit
def _partial(q, k, ids, lens, ek, eids, elens, partial, stats,
             SQ: tl.constexpr, ROW: tl.constexpr, PAGE: tl.constexpr, PS: tl.constexpr,
             EXTRA: tl.constexpr, EROW: tl.constexpr, EPAGE: tl.constexpr, EPS: tl.constexpr,
             SPLITS: tl.constexpr, SCALE: tl.constexpr, N: tl.constexpr):
    b, hgroup, part = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    h = hgroup * 16 + tl.arange(0, 16)
    d = tl.arange(0, 512)
    qv = tl.load(q + b * SQ + h[:, None] * 512 + d[None, :])
    tok = tl.arange(0, N)
    if EXTRA:
        if part < 128 // N:
            kv, valid = _kv_tile(k, ids, lens, b, part * N + tok, d, PAGE, PS, ROW)
        else:
            kv, valid = _kv_tile(ek, eids, elens, b, (part - 128 // N) * N + tok, d,
                                 EPAGE, EPS, EROW)
    else:
        kv, valid = _kv_tile(k, ids, lens, b, part * N + tok, d, PAGE, PS, ROW)
    logits = tl.dot(qv, tl.trans(kv)) * (SCALE * 1.4426950408889634)
    logits = tl.where(valid[None, :], logits, -float('inf'))
    mx = tl.max(logits, 1)
    safe_mx = tl.where(mx == -float('inf'), 0.0, mx)
    w = tl.exp2(logits - safe_mx[:, None])
    den = tl.sum(w, 1)
    numer = tl.dot(w.to(tl.bfloat16), kv)
    row = (b * SPLITS + part) * 32 + h
    tl.store(partial + row[:, None] * 512 + d[None, :], numer)
    tl.store(stats + row * 2, mx)
    tl.store(stats + row * 2 + 1, den)


@triton.jit
def _merge(partial, stats, sink, out, SPLITS: tl.constexpr,
           POW2: tl.constexpr, SO: tl.constexpr):
    b, h, segment = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    re = tl.arange(0, POW2)
    d = segment * 128 + tl.arange(0, 128)
    row = (b * SPLITS + re) * 32 + h
    maxima = tl.load(stats + row * 2, re < SPLITS, other=-float('inf'))
    den = tl.load(stats + row * 2 + 1, re < SPLITS, other=0.)
    sk = tl.load(sink + h) * 1.4426950408889634
    mx = tl.maximum(tl.max(maxima, 0), sk)
    # For all-masked inputs the attention contribution is exactly zero.
    safe_mx = tl.where(mx == -float('inf'), 0., mx)
    fac = tl.exp2(maxima - safe_mx)
    m = tl.load(partial + row[:, None] * 512 + d[None, :], re[:, None] < SPLITS, other=0.)
    total = tl.sum(den * fac, 0) + tl.where(sk == float('inf'), 0., tl.exp2(sk - safe_mx))
    val = tl.sum(m * fac[:, None], 0) / tl.where(total > 0., total, 1.)
    tl.store(out + b * SO + h * 512 + d, tl.where(sk == float('inf'), 0., val))


def supported_cache(x):
    return (x is not None and x.dtype == torch.uint8 and x.ndim == 3 and x.shape[-1] == 584
            and x.stride(1) == 584 and x.stride(2) == 1 and x.stride(0) >= x.shape[1] * 584)


def supported_indices(x, n, max_read):
    return (x is not None and x.dtype == torch.int32 and x.shape[0] >= n
            and x.ndim == 3 and x.shape[1] == 1 and x.shape[2] >= max_read and x.stride(-1) == 1)


def supported_lengths(x, n):
    return x is not None and x.dtype == torch.int32 and x.ndim == 1 and x.numel() >= n and x.stride(0) == 1
