"""Build the two opt-in H20 FP8 indexer modules in a private vLLM overlay."""

import hashlib
from pathlib import Path


OPS = Path("vllm/models/deepseek_v4/common/ops")
Q_FILE = OPS / "fused_indexer_q.py"
K_FILE = OPS / "fused_compress_quant_cache.py"
UPSTREAM_HASH = {
    Q_FILE: "5d27632f3b1fc67a407393221ba06f72a8cbc2a138bc8ee5076423000d56e7eb",
    K_FILE: "853cee0aa1c27fc02cd17834c64eb28ee8b4f2f2762af317a816c42ba0b8168b",
}

# Both the query and compressor key use the *same* normalized Sylvester basis.
# tl.gather exchanges the partner lane at each of the seven butterfly stages.
H128 = '''
@triton.jit
def _indexer_h128(x):
    tl.static_assert(x.shape[0] == 128)
    dim = tl.arange(0, 128)
    for stage in tl.static_range(7):
        stride = 1 << stage
        partner = tl.gather(x, dim ^ stride, axis=0)
        x = tl.where((dim & stride) == 0, x + partner, partner - x)
    return x * 0.08838834764831845  # 1/sqrt(128)
'''

Q_BODY = '''        tl.static_assert(INDEX_Q_HEAD_DIM == 128 and INDEX_Q_ROT_DIM == 64)
        pos = tl.load(pos_ptr + tok_idx)
        dim = tl.arange(0, INDEX_Q_HEAD_DIM)
        base = index_q_ptr + tok_idx * index_q_stride0 + head_idx * index_q_stride1
        src = tl.load(base + dim).to(tl.float32)
        mate = tl.load(base + (dim ^ 1)).to(tl.float32)
        rope = dim >= INDEX_Q_NOPE_DIM
        pair = tl.maximum((dim - INDEX_Q_NOPE_DIM) // 2, 0)
        cache = index_q_cos_sin_ptr + pos * index_q_cos_sin_stride
        cosine = tl.load(cache + pair, mask=rope, other=1).to(tl.float32)
        sine = tl.load(cache + pair + INDEX_Q_HALF_ROT_DIM, mask=rope, other=0).to(tl.float32)
        signed_mate = tl.where((dim & 1) == 0, -mate, mate)
        # Match the compressor's bf16 materialization after GPT-J RoPE and
        # before changing basis. Compute every FWHT butterfly in float32.
        after_rope = tl.where(rope, src * cosine + signed_mate * sine, src)
        rotated = _indexer_h128(after_rope.to(tl.bfloat16).to(tl.float32))
        amax = tl.max(tl.abs(rotated), axis=0)
        index_q_scale = tl.div_rn(tl.maximum(amax, 1e-4), FP8_MAX)
        index_q_scale = tl.exp2(tl.ceil(tl.log2(index_q_scale)))
        dst = index_q_fp8_ptr + tok_idx * index_q_fp8_stride0 + head_idx * index_q_fp8_stride1
        tl.store(dst + dim, tl.div_rn(rotated, index_q_scale).to(tl.float8e4nv))

'''


def _query(src):
    src = src.replace("@triton.jit\ndef _get_cos_sin(", H128 + "\n\n@triton.jit\ndef _get_cos_sin(", 1)
    start = src.index("        pos = tl.load(pos_ptr + tok_idx)")
    end = src.index("        # FP8 weight-fold contract:", start)
    src = src[:start] + Q_BODY + src[end:]
    start = src.index("    assert positions.ndim == 1", src.index("def fused_indexer_q_rope_quant("))
    src = src[:start] + '''    if (use_fp4 or not current_platform.is_cuda() or index_q.dtype != torch.bfloat16
            or index_q.shape[-1] != 128 or index_q_cos_sin_cache.shape[-1] != 64
            or index_q.stride(-1) != 1 or index_q_cos_sin_cache.stride(-1) != 1
            or index_weights.stride(-1) != 1):
        raise ValueError("Hadamard indexer requires CUDA BF16 Q, FP8 index cache, head=128, RoPE=64, contiguous last dims")
''' + src[start:]
    # Dispatch FP8 queries directly to our fused Triton implementation. Keep
    # the source's existing allocation and folded query-scale convention.
    start = src.index("    if has_cutedsl():", src.index("    index_q_fp8 = torch.empty_like(index_q, dtype=fp8_dtype)"))
    triton = src.index("        _FUSED_INDEXER_Q_ROPE_QUANT_TRITON_KERNEL(\n", start)
    end = src.index("    return index_q_fp8, index_weights_out", triton)
    src = src[:start] + "\n".join(line[4:] for line in src[triton:end].splitlines()) + "\n" + src[end:]
    return src


def _key(src):
    src = src.replace("from .fused_indexer_q import _fp32x2_to_fp4x2",
                      "from .fused_indexer_q import _fp32x2_to_fp4x2, _indexer_h128", 1)
    src = src.replace("    if head_dim == 512:", '''    if head_dim == 128 and (use_fp4_cache or not current_platform.is_cuda()
                            or rope_head_dim != 64 or quant_block != 128):
        raise ValueError("Hadamard key compressor requires CUDA FP8 index cache, head=128, RoPE=64")
    if head_dim == 512:''', 1)
    start = src.index("def _fused_kv_compress_norm_rope_insert_indexer_attn(")
    end = src.index("def _fused_kv_compress_norm_rope_insert_indexer_mxfp4_attn(", start)
    body = src[start:end].replace("result_bf16 = result.to(tl.bfloat16).to(tl.float32)",
                                  "result_bf16 = _indexer_h128(result.to(tl.bfloat16).to(tl.float32))", 1)
    return src[:start] + body + src[end:]


def build_overlay(vllm_root, overlay_root):
    vllm_root = Path(vllm_root).resolve()
    overlay_root = Path(overlay_root).resolve()
    if vllm_root == overlay_root:
        raise ValueError("The indexer experiment requires a private overlay")
    for name, transform in ((Q_FILE, _query), (K_FILE, _key)):
        original = (vllm_root / name).read_bytes()
        if hashlib.sha256(original).hexdigest() != UPSTREAM_HASH[name]:
            raise ValueError(f"The installed vLLM indexer differs from the reviewed version: {name}")
        dest = overlay_root / name
        if not dest.parent.resolve().is_relative_to(overlay_root) or dest.is_symlink():
            raise ValueError(f"Refusing to write through an overlay symlink: {dest}")
        code = transform(original.decode("utf-8"))
        compile(code, str(dest), "exec")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            f.write(code)
