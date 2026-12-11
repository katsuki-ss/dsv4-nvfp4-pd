"""Restore a DeepSeek-V4-Flash expert layout before a vLLM worker serves."""

from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import time


def read_layout(path, expected_sha=None):
    raw = Path(path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"Frozen EPLB layout SHA-256 mismatch: {sha} != {expected_sha}")
    rows = json.loads(raw)["physical_to_logical_map"]
    if not isinstance(rows, list) or len(rows) != 43:
        raise ValueError("Expected a DeepSeek-V4-Flash layout with 43 MoE layers")
    width = len(rows[0]) if isinstance(rows[0], list) else 0
    if width not in (256, 258):
        raise ValueError("Expected 256 or 258 physical expert slots per layer")
    expected = set(range(256))
    for i, row in enumerate(rows):
        if (not isinstance(row, list) or len(row) != width
                or any(type(expert) is not int for expert in row) or set(row) != expected):
            raise ValueError(f"Frozen EPLB layer {i} must cover logical experts 0 through 255")
    return rows, sha


def _restore(runner, rows, sha):
    # These EPLB APIs are pinned to vLLM 4ba787ec. Keep Marlin's packed
    # weights and CUDA Graph mapping storage in place during restoration.
    import torch
    import torch.distributed as dist
    from vllm.distributed.eplb.eplb_state import _commit_eplb_maps
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace
    from vllm.distributed.parallel_state import get_ep_group
    from vllm.utils.gpu_sync_debug import gpu_sync_allowed

    start = time.monotonic()
    group = get_ep_group()
    if group.world_size != 2:
        raise RuntimeError("Frozen EPLB requires one two-rank Decode EP group")
    state = runner.eplb_state
    if state is None or state.is_async or len(state.model_states) != 1:
        raise RuntimeError("Frozen EPLB requires one registered model and a synchronous startup mover")
    model_state = next(iter(state.model_states.values()))
    active = model_state.physical_to_logical_map
    width = len(rows[0])
    if tuple(active.shape) != (len(rows), width):
        raise ValueError(f"Frozen EPLB layout shape {(len(rows), width)} does not fit {tuple(active.shape)}")
    if model_state.model.num_local_physical_experts != width // group.world_size:
        raise RuntimeError("Frozen EPLB layout does not match the local weight slots")
    if state.should_record_tensor is None:
        raise RuntimeError("Expected the pinned vLLM EPLB routing counters")

    hashes = [None] * group.world_size
    dist.all_gather_object(hashes, sha, group=group.cpu_group)
    if any(value != sha for value in hashes):
        raise RuntimeError(f"Frozen EPLB ranks received different layout snapshots: {hashes}")
    target = torch.tensor(rows, dtype=active.dtype)
    with gpu_sync_allowed():
        moved = int((active.cpu() != target).count_nonzero())
    if moved:
        rearrange_expert_weights_inplace(
            active, target, model_state.model.expert_weights, model_state.expert_buffer,
            group.device_group, model_state.communicator,
        )
        _commit_eplb_maps(model_state, new_physical_to_logical_map=target)
    # Keep using the pinned EPLB physical replica router. It observes this
    # shared flag in its captured graph and skips expert-load atomics.
    state.should_record_tensor.fill_(False)
    with gpu_sync_allowed():
        torch.cuda.synchronize(active.device)
        if not torch.equal(model_state.physical_to_logical_map.cpu(), target):
            raise RuntimeError("Frozen EPLB layout did not survive in-place restoration")

    original_step = state.step
    original_rearrange = state.rearrange

    def profile_only(is_profile=False, rank_mapping=None, use_last_expert_load=False):
        if not is_profile or rank_mapping is not None or use_last_expert_load:
            raise RuntimeError("Frozen EPLB disallows runtime expert relocation")
        return original_rearrange(is_profile=True)

    def fixed_step(is_dummy=False, is_profile=False, log_stats=False):
        # vLLM's initialization can still size communication workspace.
        if is_profile:
            return original_step(is_dummy, is_profile, log_stats=False)

    def fixed_prepare_forward(model_config, num_unpadded_tokens, ubatch_slices=None):
        # No route statistics are being recorded for this fixed placement.
        return None

    state.rearrange = profile_only
    state.step = fixed_step
    state.prepare_forward = fixed_prepare_forward
    print(
        f"Frozen EPLB ready ep_rank={group.rank_in_group}/{group.world_size} "
        f"layers={len(rows)} physical={width} restored_slots={moved} "
        f"sha256={sha} startup_seconds={time.monotonic() - start:.3f} "
        "runtime_rearrangement=disabled",
        flush=True,
    )


class FrozenLayoutWorker:
    @staticmethod
    def init_worker_extension(worker):
        path = os.environ.get("DSV4_FROZEN_EPLB_LAYOUT")
        if not path:
            return
        if not Path(path).is_absolute():
            raise ValueError("DSV4_FROZEN_EPLB_LAYOUT must be an absolute path")
        rows, sha = read_layout(path, os.environ.get("DSV4_FROZEN_EPLB_LAYOUT_SHA256"))
        runner = worker.model_runner
        parallel = runner.parallel_config
        if (not parallel.enable_expert_parallel or not parallel.enable_eplb
                or parallel.enable_elastic_ep or parallel.eplb_config.use_async
                or parallel.tensor_parallel_size != 2 or parallel.data_parallel_size != 1):
            raise ValueError("Frozen EPLB requires synchronous EP+EPLB for TP=2, DP=1")
        if parallel.eplb_config.num_redundant_experts != len(rows[0]) - 256:
            raise ValueError("Frozen EPLB snapshot and configured redundant expert slots differ")
        if worker.vllm_config.speculative_config is not None:
            raise ValueError("Frozen EPLB is scoped to Decode without a speculative drafter")
        original_load = runner.load_model

        @wraps(original_load)
        def load_then_freeze(*args, **kwargs):
            result = original_load(*args, **kwargs)
            _restore(runner, rows, sha)
            return result

        runner.load_model = load_then_freeze
