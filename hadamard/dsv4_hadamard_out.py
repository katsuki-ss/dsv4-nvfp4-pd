"""Matched group-local H8 transforms for DeepSeek's FP8 attention output projection."""

import torch
import triton
import triton.language as tl


@triton.jit
def _head_h8(X, Y, stride_t, stride_h, heads: tl.constexpr, dim: tl.constexpr,
             tile: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    lane = tl.arange(0, 8 * tile)
    head = group * 8 + lane // tile
    channel = tl.program_id(2) * tile + lane % tile
    values = tl.load(X + token * stride_t + head * stride_h + channel).to(tl.float32)
    for stage in tl.static_range(3):
        stride = tile << stage
        partner = tl.gather(values, lane ^ stride, axis=0)
        values = tl.where((lane & stride) == 0, values + partner, partner - values)
    tl.store(Y + (token * heads + head) * dim + channel, values * 0.3535533905932738)


def rotate_output_heads(x):
    """Map [token, group*8, channel] to the same logical layout in FP32."""
    if (not x.is_cuda or x.ndim != 3 or x.dtype != torch.bfloat16 or x.stride(-1) != 1
            or x.size(-1) != 512 or x.size(1) % 8):
        raise ValueError("Attention H8 requires BF16 SM90 FlashMLA output with full local 8-head groups")
    tokens, heads, dim = x.shape
    y = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    if tokens:
        _head_h8[(tokens, heads // 8, dim // 64)](x, y, x.stride(0), x.stride(1), heads, dim, 64)
    return y


@torch.no_grad()
def rotate_wo_a(weight, scales):
    """Compensate [output rows, 8 heads * 512] in its serialized FP8 block layout."""
    if (weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or weight.size(1) != 4096
            or weight.size(0) % 128 or scales.shape != (weight.size(0) // 128, 32)
            or scales.dtype not in (torch.float8_e8m0fnu, torch.uint8, torch.float32)
            or not weight.is_contiguous() or not scales.is_contiguous() or weight.device != scales.device):
        raise ValueError("Attention H8 requires raw FP8 wo_a weights and corresponding 128x128 block scales")
    # At most 128 output rows are dequantized together. All eight heads belong
    # to one wo_a input group, while the output rows are already TP-sharded.
    for r in range(0, weight.size(0), 128):
        s = scales[r // 128]
        if s.dtype == torch.uint8:
            s = s.view(torch.float8_e8m0fnu)
        x = weight[r:r + 128].float().view(128, 8, 4, 128) * s.float().view(1, 8, 4, 1)
        for step in (1, 2, 4):
            # Work only along the head axis, independently for each row and channel.
            pairs = x.reshape(128, 8 // (2 * step), 2, step, 4, 128)
            lo, hi = pairs.unbind(dim=2)
            x = torch.stack((lo + hi, lo - hi), dim=2).reshape(128, 8, 4, 128)
        x.mul_(0.3535533905932738)
        amax = x.abs().amax(dim=(0, 3)).clamp_min_(1e-10)
        new_scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
        encoded = (x / new_scale.view(1, 8, 4, 1)).clamp_(-448.0, 448.0)
        weight[r:r + 128].copy_(encoded.reshape(128, 4096))
        scale_row = new_scale.flatten()
        if scales.dtype == torch.uint8:
            scale_row = scale_row.to(torch.float8_e8m0fnu).view(torch.uint8)
        scales[r // 128].copy_(scale_row)

