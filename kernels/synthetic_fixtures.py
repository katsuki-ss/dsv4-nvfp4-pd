"""Generate deterministic CPU-only sparse attention fixtures with no model or corpus data."""
from pathlib import Path

import torch

from opt_reference import reference

DEFAULT_BATCHES = (1, 4)


def add_cache(case, key, slots_per_page, pages, rng):
    # Each token uses 448 E4M3 bytes, 64 BF16 RoPE values and 8 E8M0 scale bytes.
    # Keep a padded page stride to exercise the real packed-page addressing scheme.
    page_stride = ((slots_per_page * 584 + 511) // 512 + 1) * 512
    raw = torch.zeros((pages, page_stride), dtype=torch.uint8)
    payload = raw[:, :slots_per_page * 576].view(pages, slots_per_page, 576)
    fp8 = torch.randn((pages, slots_per_page, 448), generator=rng).to(torch.float8_e4m3fn)
    rope = (torch.randn((pages, slots_per_page, 64), generator=rng) * 0.25).to(torch.bfloat16)
    payload[:, :, :448].copy_(fp8.view(torch.uint8))
    payload[:, :, 448:].copy_(rope.view(torch.uint8))
    scales = torch.randint(124, 127, (pages, slots_per_page * 8), dtype=torch.uint8, generator=rng)
    raw[:, slots_per_page * 576:slots_per_page * 584] = scales

    case[key + "_raw"] = raw
    case[key + "_shape"] = (pages, slots_per_page, 1, 584)
    case[key + "_stride"] = (page_stride, 584, 584, 1)
    case[key + "_pages"] = torch.arange(pages, dtype=torch.long)


def masked_slots(width, lengths):
    if not ((lengths >= 0) & (lengths <= width)).all():
        raise ValueError("Invalid synthetic sparse attention lengths")
    slots = torch.arange(width, dtype=torch.int32).expand(len(lengths), -1).clone()
    return torch.where(slots < lengths[:, None], slots, -1)


def make_case(batch, ratio):
    if type(batch) is not int or not 1 <= batch <= 32:
        raise ValueError("Expected a batch size between 1 and 32")
    rng = torch.Generator().manual_seed(1219 + batch * 128 + ratio)
    case = dict(batch=batch, ratio=ratio, local_heads=32, padded_heads=64, softmax_scale=512 ** -0.5,
                tag="synthetic", layer={1: 0, 4: 2, 128: 3}[ratio], mapper=None)
    case["contexts"] = [1024 + i * 7 for i in range(batch)]
    case["q"] = (torch.randn((batch, 1, 64, 512), generator=rng) * 0.5).to(torch.bfloat16)
    case["attn_sink"] = torch.randn((64,), generator=rng)
    add_cache(case, "k_cache", 64, 3 * batch, rng)
    case["topk_length"] = torch.arange(128, 128 - batch, -1, dtype=torch.int32)
    swa = masked_slots(128, case["topk_length"])
    ids = torch.where(swa >= 0, swa + torch.arange(batch, dtype=torch.int32)[:, None] * 192 + 2, -1)
    case["indices"] = case["indices_original"] = ids[:, None]

    if ratio == 1:
        for suffix in ["_raw", "_shape", "_stride", "_pages"]:
            case["extra_k_cache" + suffix] = None
        case["extra_indices_in_kvcache"] = case["extra_indices_in_kvcache_original"] = None
        case["extra_topk_length"] = None
    elif ratio == 128:
        add_cache(case, "extra_k_cache", 2, 8 * batch, rng)
        # Each row owns 16 compressed slots. Cycle through 12..1 so larger
        # batches never acquire negative lengths or spill into the next row.
        lengths = 12 - torch.arange(batch, dtype=torch.int32) % 12
        slots = masked_slots(128, lengths)
        ids = torch.where(slots >= 0, slots + torch.arange(batch, dtype=torch.int32)[:, None] * 16, -1)
        case["extra_indices_in_kvcache"] = case["extra_indices_in_kvcache_original"] = ids[:, None]
        case["extra_topk_length"] = lengths
    else:
        add_cache(case, "extra_k_cache", 64, 5 * batch, rng)
        lengths = torch.arange(193, 193 - batch, -1, dtype=torch.int32)
        local = masked_slots(512, lengths)
        request_ids = torch.arange(batch, dtype=torch.int32)
        page_table = torch.randperm(5 * batch, generator=rng, dtype=torch.int32).reshape(batch, 5)
        # FlashMLA's mapper accepts a 16-entry table for contexts up to 4096 tokens.
        table = page_table.repeat(1, 4)[:, :16].contiguous()
        global_ids = table[request_ids[:, None], local.clamp_min(0) // 64] * 64 + local % 64
        global_ids.masked_fill_(local < 0, -1)
        case["mapper"] = dict(local=local, token_to_req_indices=request_ids, block_table=table,
                              block_size=64, is_valid=torch.ones(batch, dtype=torch.bool),
                              global_indices=global_ids, topk_lens=lengths)
        case["extra_indices_in_kvcache"] = case["extra_indices_in_kvcache_original"] = global_ids[:, None]
        case["extra_topk_length"] = lengths

    # Save an independent FP64 CPU oracle rounded to the output ABI for standalone GPU verification.
    case["out"] = torch.zeros_like(case["q"])
    case["out"][:, :, :32] = reference(case).to(torch.bfloat16)
    return case


def write_cases(directory: Path, batches=DEFAULT_BATCHES):
    paths = []
    for batch in batches:
        for ratio in (1, 4, 128):
            path = directory / f"synthetic-b{batch}-c{ratio}.pt"
            torch.save(make_case(batch, ratio), path)
            paths.append(path)
    return paths
