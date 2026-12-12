"""Static per-layer expert placement in the MXFP4 Prefill EP worker.

vLLM 4ba787ec, DeepSeek-V4-Flash, EP2, DP1, Marlin. Override ONLY the
global-to-local map before the first checkpoint weight is loaded. The normal
loader and the normal Marlin kernel read that same map. No gate permutation,
router hook, expert copies, EPLB, or hooks on the measured forward path.
"""

from contextlib import ExitStack
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch


LAYERS, EXPERTS, LOCAL = 43, 256, 128


def read_layout(path, digest):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Coactivation layout SHA-256 mismatch")
    rows = json.loads(data)["physical_to_logical_map"]
    if not isinstance(rows, list) or len(rows) != LAYERS:
        raise ValueError("Expected 43 independent MoE layers")
    for i, row in enumerate(rows):
        if (not isinstance(row, list) or len(row) != EXPERTS
                or any(type(x) is not int for x in row)
                or sorted(row) != list(range(EXPERTS))):
            raise ValueError(f"Layer {i} must be a permutation of 0..255")
    return rows


def global_to_local(row, rank):
    if rank not in (0, 1):
        raise ValueError("Expected EP rank 0 or 1")
    mapping = [-1] * EXPERTS
    for slot, eid in enumerate(row[rank * LOCAL : (rank + 1) * LOCAL]):
        mapping[eid] = slot
    return mapping


def audit_param(loader, stem, index, placement, loaded):
    """Trace successful checkpoint shard loads only until Marlin repacking."""
    import torch

    @wraps(loader)
    def audited(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
        if not return_success or not (0 <= expert_id < EXPERTS):
            raise ValueError("Unexpected DeepSeek-V4 checkpoint loader signature")
        if shard_id not in ("w1", "w2", "w3") or (shard_id == "w2") != stem.startswith("w2"):
            raise ValueError(f"Unexpected tensor/shard {stem}/{shard_id}")
        slot = placement[expert_id]
        success = loader(param, loaded_weight, weight_name, shard_id, expert_id,
                         return_success=True)
        if success != (slot >= 0):
            raise RuntimeError(f"Wrong expert ownership at {index}/{stem}/{expert_id}")
        if success:
            key = (index, expert_id, shard_id, stem.endswith("_scale"))
            if key in loaded:
                raise RuntimeError(f"Duplicate checkpoint tensor {key}")
            # All expert matrices are unsharded at EP=2. Check packed bytes
            # for every local tensor, before Marlin changes weight layout.
            target = param.data[slot]
            if shard_id != "w2":
                target = target.chunk(2, dim=0)[int(shard_id == "w3")]
            source = loaded_weight.detach().view(torch.uint8)
            if source.shape != target.shape or target.dtype != torch.uint8:
                raise ValueError(f"Invalid packed checkpoint tensor {key}")
            if not torch.equal(source[0, :64].cpu(), target[0, :64].cpu()):
                raise RuntimeError(f"Incorrect weight or scale in slot {slot} for {key}")
            loaded.add(key)
        return success

    return audited


def check_maps(layers, maps):
    if len(layers) != LAYERS:
        raise RuntimeError("Missing expert maps")
    for i, layer in enumerate(layers):
        if layer.expert_map_manager.expert_map.tolist() != maps[i] or layer.expert_map.tolist() != maps[i]:
            raise RuntimeError(f"Loader and execution maps differ from placement at layer {i}")


def load_mapped(model, maps, rank, original):
    import torch

    if len(model.model.layers) != LAYERS:
        raise ValueError("Unexpected DeepSeek layer count")
    layers = [layer.ffn.experts.routed_experts for layer in model.model.layers]
    loaded = set()
    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            manager = layer.expert_map_manager
            if (manager.ep_size != 2 or manager.ep_rank != rank
                    or manager.global_num_experts != EXPERTS or manager.local_num_experts != LOCAL
                    or manager.num_fused_shared_experts or layer.top_k != 6
                    or layer.quant_method.mxfp4_backend.name != "MARLIN"):
                raise ValueError(f"Unsupported EP MoE at layer {i}")
            tensor = manager.expert_map
            if tensor.shape != (EXPERTS,) or tensor.dtype != torch.int32:
                raise RuntimeError(f"Invalid EP expert map at layer {i}")
            # Both registered buffer and load-time manager are initialized by
            # the same module. Write in place to preserve any existing aliases.
            tensor.copy_(tensor.new_tensor(maps[i]))
            if layer.expert_map.data_ptr() != tensor.data_ptr():
                layer.expert_map.copy_(tensor)
            for stem in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
                param = getattr(layer, stem)
                if param.shape[0] != LOCAL:
                    raise RuntimeError(f"Unexpected number of expert slots for {stem}")
                checked = audit_param(param.weight_loader, stem, i, maps[i], loaded)
                stack.enter_context(patch.object(param, "weight_loader", checked))
        check_maps(layers, maps)
        original()
        expected = LAYERS * LOCAL * 6
        if len(loaded) != expected:
            raise RuntimeError(f"Only {len(loaded)} of {expected} expert tensors loaded")
    return layers, len(loaded)


class CoactWorker:
    @staticmethod
    def init_worker_extension(worker):
        from vllm.distributed.parallel_state import get_ep_group
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        path = Path(os.environ["DSV4_COACT_LAYOUT"])
        digest = os.environ["DSV4_COACT_SHA256"]
        if not path.is_absolute():
            raise ValueError("Layout path must be absolute")
        rows = read_layout(path, digest)
        group = get_ep_group()
        cfg = worker.vllm_config.parallel_config
        if (group.world_size != 2 or not cfg.enable_expert_parallel or cfg.enable_eplb
                or cfg.enable_elastic_ep or cfg.enable_ep_weight_filter
                or cfg.eplb_config.num_redundant_experts or cfg.tensor_parallel_size != 2
                or cfg.data_parallel_size != 1 or cfg.pipeline_parallel_size != 1
                or worker.vllm_config.speculative_config is not None):
            raise ValueError("Static placement requires ordinary unfiltered EP2, no EPLB or speculative model")
        rank = group.rank_in_group
        maps = [global_to_local(row, rank) for row in rows]
        runner = worker.model_runner
        load = runner.load_model
        original = DefaultModelLoader.load_weights

        @wraps(load)
        def load_once(*args, **kwargs):
            result = []

            def mapped_load(loader, model, model_config):
                with gpu_sync_allowed():
                    result.append(load_mapped(
                        model, maps, rank,
                        lambda: original(loader, model, model_config),
                    ))

            # This process owns one vLLM worker and loads one model.
            with patch.object(DefaultModelLoader, "load_weights", mapped_load):
                ret = load(*args, **kwargs)
            if len(result) != 1:
                raise RuntimeError("Expected one complete load of the static expert assignment")
            layers, tensors = result[0]
            with gpu_sync_allowed():
                check_maps(layers, maps)
            print(f"COACT_READY ep_rank={rank}/2 layers=43 local=128 tensors={tensors} "
                  f"sha256={digest} runtime_rearrangement=disabled", flush=True)
            return ret

        runner.load_model = load_once
