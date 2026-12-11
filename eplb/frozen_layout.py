"""Configure a fixed expert layout for each Decode replica."""
import json
import os
from pathlib import Path

from .frozen_worker import read_layout

MODULE_ROOT = Path(__file__).resolve().parents[1]
WORKER_EXTENSION = "eplb.frozen_worker.FrozenLayoutWorker"
COMMUNICATOR = "pynccl"


def configure_decode(plan, directory, *, window_size=256, step_interval=1024):
    """Append vLLM options and return portable per-service layout receipts."""
    directory = Path(directory).expanduser().resolve()
    layouts = {}
    for service in plan:
        if not service.name.startswith("decode"):
            continue
        path = directory / f"{service.name}.json"
        table, digest = read_layout(path)
        extra = len(table[0]) - 256
        config = {"window_size": window_size, "step_interval": step_interval, "num_redundant_experts": extra,
                  "use_async": False, "communicator": COMMUNICATOR}
        service.argv.extend(("--enable-expert-parallel", "--enable-eplb", "--eplb-config", json.dumps(config),
                             "--worker-extension-cls", WORKER_EXTENSION))
        layouts[service.name] = {"path": str(path), "sha256": digest, "num_redundant_experts": extra}
    return layouts


def set_frozen_environment(env, layout):
    env["PYTHONPATH"] = os.pathsep.join((str(MODULE_ROOT), env["PYTHONPATH"]))
    env["DSV4_FROZEN_EPLB_LAYOUT"] = layout["path"]
    env["DSV4_FROZEN_EPLB_LAYOUT_SHA256"] = layout["sha256"]
