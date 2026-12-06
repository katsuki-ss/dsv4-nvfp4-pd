"""Install the optional group-local attention H8 into a revision-checked vLLM overlay."""

import hashlib
from pathlib import Path
import shutil


FLASH = Path("vllm/models/deepseek_v4/nvidia/flashmla.py")
OP = Path("vllm/models/deepseek_v4/nvidia/ops/o_proj.py")
FP8 = Path("vllm/model_executor/layers/quantization/fp8.py")
HASHES = {
    FLASH: "28f636943e330702ce1d02ad1a6a242237bbce2503ee55f167274afa7d1ca0fe",
    OP: "f2893ee6458eef50a371aae835b03fe1296f60f604236ab56235235637836e91",
    FP8: "8bf381da9ac6a9db81c488d0347019cb05235a247b3c8cac94695d4a366ee691",
}


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError("Unexpected number of vLLM attention output patch sites")
    return src.replace(old, new)


def build_overlay(vllm_root, overlay_root):
    upstream, dest = Path(vllm_root).resolve(), Path(overlay_root).resolve()
    if dest.is_relative_to(upstream):
        raise ValueError("Attention H8 needs a private vLLM overlay")
    for name, expected in HASHES.items():
        raw = (upstream / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Unreviewed vLLM revision for attention H8: {name}")
        source = raw.decode()
        if name == FLASH:
            old = "        self._einsum_recipe, self._tma_aligned_scales = compute_fp8_einsum_recipe()"
            source = replace(source, old, old + '''
        if (self._einsum_recipe != (1, 128, 128) or self._tma_aligned_scales
                or self.n_local_heads != self.n_local_groups * 8 or self.head_dim != 512
                or self.o_lora_rank != 1024 or self.wo_a.weight.dtype != torch.float8_e4m3fn
                or torch.cuda.get_device_capability()[0] != 9):
            raise ValueError("Attention H8 requires the SM90 DeepSeek FlashMLA FP8 wo_a configuration")
        self.wo_a._dsv4_out_h8 = True''')
        elif name == FP8:
            start = source.index("    def process_weights_after_loading(", source.index("class Fp8LinearMethod("))
            offset = source.index("        if is_weights_pre_processed():", start)
            source = source[:offset] + '''        if getattr(layer, "_dsv4_out_h8", False):
            from dsv4_hadamard_out import rotate_wo_a
            from vllm.logger import init_logger

            if (is_weights_pre_processed() or self.use_marlin or not self.block_quant
                    or tuple(self.weight_block_size) != (128, 128) or self.act_q_static
                    or not layer.is_bmm or layer.weight.size(0) != layer.bmm_batch_size * 1024):
                raise ValueError("Attention H8 needs raw block-scaled wo_a before the grouped DeepGEMM layout")
            rotate_wo_a(layer.weight, layer.weight_scale_inv)
            layer._dsv4_out_h8_ready = True
            init_logger(__name__).info_once("Hadamard attention H8: compensated wo_a; rotating each group of 8 heads before FP8")
''' + source[offset:]
        else:
            old = "    use_fp8 = wo_a.weight.dtype == torch.float8_e4m3fn"
            source = replace(source, old, old + '''
    if getattr(wo_a, "_dsv4_out_h8", False):
        from dsv4_hadamard_out import rotate_output_heads

        if (not getattr(wo_a, "_dsv4_out_h8_ready", False) or isinstance(o, QuantizedActivation)
                or not use_fp8 or heads_per_group != 8 or einsum_recipe != (1, 128, 128)):
            raise ValueError("Attention H8 needs paired wo_a weights and pre-quantization FlashMLA outputs")
        # Every head at a given token has the same inverse RoPE. H8 on head
        # indices commutes with RoPE on channels; FP8 rounding follows both.
        o = rotate_output_heads(o)''')
        target = dest / name
        if target.is_symlink() or not target.parent.resolve().is_relative_to(dest):
            raise ValueError(f"Unexpected target in attention overlay: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        compile(source, str(target), "exec")
        with target.open("x", encoding="utf-8", newline="\n") as f:
            f.write(source)
    helper = Path(__file__).with_name("dsv4_hadamard_out.py")
    target = dest / helper.name
    if target.exists() or target.is_symlink():
        raise ValueError(f"Unexpected existing helper in attention overlay: {target}")
    shutil.copyfile(helper, target)
    return [str(name) for name in HASHES] + [helper.name]
