"""Build only the two vLLM modules needed by the opt-in routed-expert experiment."""
import hashlib
from pathlib import Path
import shutil


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"MoE overlay does not match this vLLM revision at {old[:80]!r}")
    return text.replace(old, new, 1)


def build_overlay(vllm_root, overlay_root):
    vllm_root, overlay_root = Path(vllm_root).resolve(), Path(overlay_root).resolve()
    if overlay_root == vllm_root or vllm_root in overlay_root.parents:
        raise ValueError("Build the experiment outside of the shared vLLM checkout")
    modelopt = Path("vllm/model_executor/layers/quantization/modelopt.py")
    marlin = Path("vllm/model_executor/layers/fused_moe/experts/marlin_moe.py")
    for relative, digest in (
        (modelopt, "e76a666bdb653f86effc1094e9427e89a9acba99f0673f1c9e2f0a8784366b4f"),
        (marlin, "f10527dde8ac9887b7c8f1e73900bced6fcca408c51ce289587c2d21fe8b3a56"),
    ):
        if hashlib.sha256((vllm_root / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"The installed vLLM expert path differs from the reviewed version: {relative}")
    text = (vllm_root / modelopt).read_text(encoding="utf-8")
    start = text.index("class ModelOptNvFp4FusedMoE(")
    finish = text.index("    def _restore_padded_moe_dims", start)
    part = text[start:finish]
    marker = '        if is_weights_pre_processed():'
    part = replace_once(part, marker, '''        from dsv4_hadamard_moe import rotate_loaded_down_weight

        if (self.nvfp4_backend != NvFp4MoeBackend.MARLIN
                or self.experts_cls.__name__ != "MarlinExperts"
                or not self.moe.is_act_and_mul or is_weights_pre_processed()):
            raise ValueError("Expert H16 requires raw NVFP4 gated weights and standard Marlin experts")
        rotate_loaded_down_weight(layer)
''' + marker)
    marker = "        self.moe_kernel.fused_experts.process_weights_after_loading(layer)"
    part = replace_once(part, marker, marker + '''
        self.moe_kernel.fused_experts._dsv4_h16 = True
        logger.info_once("Hadamard H16: rotated/requantized NVFP4 W2; routed gate*up -> H16 -> FP8 Q/DQ -> Marlin down")
''')
    outputs = {modelopt: text[:start] + part + text[finish:]}

    text = (vllm_root / marlin).read_text(encoding="utf-8")
    start = text.index("class MarlinExperts(")
    finish = text.index("class BatchedMarlinExperts(", start)
    part = text[start:finish]
    marker = "        if ctx is None:"
    part = replace_once(part, marker, '''        activation_func = self.activation
        if getattr(self, "_dsv4_h16", False):
            from dsv4_hadamard_moe import quantize_down_activation

            if ctx is not None or self.input_dtype is not None:
                raise ValueError("Expert H16 supports W4A16 without LoRA")
            def activation_func(act_enum, act_output, act_input, **kwargs):
                self.activation(act_enum, act_output, act_input, **kwargs)
                quantize_down_activation(act_output, inplace=True)

''' + marker)
    part = replace_once(part, "                activation_func=self.activation,",
                        "                activation_func=activation_func,")
    outputs[marlin] = text[:start] + part + text[finish:]
    for relative, source in outputs.items():
        dest = overlay_root / relative
        if dest.is_symlink() or overlay_root not in dest.resolve().parents:
            raise ValueError(f"Refusing an overlay write through a symlink to upstream: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        compile(source, str(dest), "exec")
        with dest.open("x", encoding="utf-8", newline="\n") as file:
            file.write(source)
    helper = Path(__file__).with_name("dsv4_hadamard_moe.py")
    helper_dest = overlay_root / helper.name
    with helper.open("rb") as src, helper_dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    return [str(path) for path in outputs] + [helper.name]
