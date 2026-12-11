"""Patch the MXFP4 loader and Marlin activation callback for paired H16 on routed experts."""
import hashlib
from pathlib import Path
import shutil


MX_METHOD = Path("vllm/model_executor/layers/quantization/mxfp4.py")
MX_METHOD_SHA256 = "f89a90f84b72c9c7595b96dc06b0d35a0a89084396031ad3d1fd2bb7d6bee369"
MARLIN = Path("vllm/model_executor/layers/fused_moe/experts/marlin_moe.py")
MARLIN_SHA256 = "f10527dde8ac9887b7c8f1e73900bced6fcca408c51ce289587c2d21fe8b3a56"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"MoE overlay does not match this vLLM revision at {old[:80]!r}")
    return text.replace(old, new, 1)


def build_mx_method(vllm_root: Path) -> str:
    upstream = (vllm_root / MX_METHOD).read_bytes()
    if hashlib.sha256(upstream).hexdigest() != MX_METHOD_SHA256:
        raise ValueError(f"Unreviewed vLLM revision of {MX_METHOD}")
    source = upstream.decode("utf-8")
    cls = source.index("class Mxfp4MoEMethod(")
    start = source.index("    def process_weights_after_loading(", cls)
    end = source.index("    def get_fused_moe_quant_config(", start)
    method = '''    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        from dsv4_hadamard_mx import rotate_weight_projection
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import MarlinExperts

        if (is_weights_pre_processed() or self.mxfp4_backend != Mxfp4MoeBackend.MARLIN
                or self.experts_cls is not MarlinExperts or not self.moe.is_act_and_mul
                or layer.params_dtype != torch.bfloat16):
            raise ValueError("MXFP4 MoE H16 requires raw gated weights and BF16 MarlinExperts")

        # Rotate raw, TP-local input columns before converting MXFP4 to Marlin layout.
        rotate_weight_projection(layer.w2_weight, layer.w2_weight_scale)
        self._setup_kernel(
            layer, layer.w13_weight, layer.w2_weight, layer.w13_weight_scale,
            layer.w2_weight_scale, getattr(layer, "w13_bias", None),
            getattr(layer, "w2_bias", None),
        )
        experts = self.moe_kernel.fused_experts
        if type(experts) is not MarlinExperts or experts.input_dtype is not None:
            raise ValueError("MXFP4 MoE H16 requires the standard W4A16 Marlin activation callback")
        experts._dsv4_h16 = True
        logger.info(
            "Hadamard H16: rotated/requantized MXFP4 W2; "
            "routed gate*up -> H16 -> FP8 Q/DQ -> Marlin down; layer=%s", layer.layer_name,
        )

'''
    patched = source[:start] + method + source[end:]
    compile(patched, str(MX_METHOD), "exec")
    return patched


def build_marlin_experts(vllm_root: Path) -> str:
    raw = (vllm_root / MARLIN).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MARLIN_SHA256:
        raise ValueError(f"Unreviewed vLLM revision of {MARLIN}")
    text = raw.decode("utf-8")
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
    return text[:start] + part + text[finish:]


def build_overlay(vllm_root, overlay_root):
    vllm_root, overlay_root = Path(vllm_root).resolve(), Path(overlay_root).resolve()
    if overlay_root.is_relative_to(vllm_root):
        raise ValueError("Build the experiment outside of the shared vLLM checkout")
    outputs = {MX_METHOD: build_mx_method(vllm_root), MARLIN: build_marlin_experts(vllm_root)}
    for relative, source in outputs.items():
        dest = overlay_root / relative
        if dest.is_symlink() or overlay_root not in dest.resolve().parents:
            raise ValueError(f"Refusing an overlay write through a symlink to upstream: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        compile(source, str(dest), "exec")
        with dest.open("x", encoding="utf-8", newline="\n") as file:
            file.write(source)
    helpers = ("dsv4_hadamard_moe.py", "dsv4_hadamard_mx.py")
    for name in helpers:
        with Path(__file__).with_name(name).open("rb") as src, (overlay_root / name).open("xb") as dst:
            shutil.copyfileobj(src, dst)
    return [str(path) for path in outputs] + list(helpers)
