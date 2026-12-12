"""Run the project-local DeepSeek-V4-Flash MXFP4 P/D fleet in the foreground."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parent
VLLM = Path(os.environ.get("DSV4_VLLM_ROOT", ROOT.parent / "vllm")).expanduser().resolve()
WEIGHTS = Path(os.environ.get("DSV4_MXFP4_WEIGHTS", ROOT.parent / "models/DeepSeek-V4-Flash")).expanduser().absolute()
MODEL = "deepseek-v4-flash-mxfp4"
PREFILL_BUDGETS = (512, 768, 1024, 2048)
DECODE_MAX_NUM_SEQS = (4, 8, 16, 32)
DECODE_CAPTURE_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32)
SITE = Path(os.environ.get("DSV4_EXTRA_SITE", ROOT / "deps/site")).expanduser().resolve()
_venv_python = VLLM / ".venv/bin/python"
PYTHON = Path(os.environ.get("DSV4_PYTHON", _venv_python if _venv_python.is_file() else sys.executable)).expanduser().absolute()
HTTP = build_opener(ProxyHandler({}))


@dataclass
class Service:
    name: str
    argv: list
    gpus: str
    port: int
    ready_path: str
    side_port: int | None = None

    def __post_init__(self):
        self.argv = [str(part) for part in self.argv]


def build_plan(base, gpus, lmcache, *, hybrid_kv=False):
    replicas = len(gpus) // 2
    per_role = replicas // 2
    cache_port, cache_http = base + 10, base + 16
    plan = []
    if lmcache:
        plan.append(Service("lmcache", [(SITE / "bin/lmcache" if (SITE / "bin/lmcache").is_file() else PYTHON.parent / "lmcache"), "server", "--transport", "zmq",
            "--host", "127.0.0.1", "--port", cache_port, "--http-host", "127.0.0.1",
            "--http-port", cache_http, "--chunk-size", 256, "--l1-init-size-gb", 1,
            "--l1-size-gb", 4, "--eviction-policy", "LRU", "--supported-transfer-mode",
            "engine_driven", "--separate-object-groups"], "", cache_http, "/healthcheck"))
    workers = []
    for i in range(replicas):
        prefill = i < per_role
        role = "prefill" if prefill else "decode"
        nixl = {"kv_connector": "NixlConnector", "kv_role": "kv_producer" if prefill else "kv_consumer",
                "kv_buffer_device": "cuda", "kv_load_failure_policy": "fail"}
        transfer = nixl
        if prefill and lmcache:
            external = {"kv_connector": "LMCacheMPConnector", "kv_role": "kv_both",
                "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
                "kv_connector_extra_config": {"lmcache.mp.server_urls": [f"tcp://127.0.0.1:{cache_port}"],
                                              "lmcache.mp.mp_transfer_mode": "engine_driven"}}
            transfer = {**nixl, "kv_connector": "MultiConnector",
                        "kv_connector_extra_config": {"connectors": [nixl, external]}}
        port = base + 1 + i
        argv = [PYTHON.parent / "vllm", "serve", WEIGHTS, "--served-model-name", MODEL,
                "--host", "127.0.0.1", "--port", port, "--tensor-parallel-size", 2,
                "--distributed-executor-backend", "mp", "--dtype", "bfloat16", "--tokenizer-mode", "deepseek_v4",
                "--attention-backend", "FLASHMLA_SPARSE_DSV4", "--moe-backend", "marlin",
                "--kv-cache-dtype", "fp8", "--block-size", 256, "--kv-cache-memory-bytes", 8589934592,
                "--max-model-len", 4096, "--max-num-seqs", 4, "--enable-chunked-prefill",
                "--max-num-batched-tokens", 512, "--gpu-memory-utilization", 0.82,
                "--disable-flashinfer-autotune", "--enable-per-request-metrics",
                "--enable-prefix-caching", "--prefix-cache-retention-interval", 256,
                "--enable-prompt-tokens-details", "--default-chat-template-kwargs", '{"thinking":false}',
                "--compilation-config", json.dumps(dict(mode=0, cudagraph_mode="FULL_DECODE_ONLY",
                    cudagraph_capture_sizes=[1, 2, 3, 4], max_cudagraph_capture_size=4)),
                "--kv-transfer-config", json.dumps(transfer)]
        if lmcache or hybrid_kv:
            argv.append("--no-disable-hybrid-kv-cache-manager")
        workers.append(Service(f"{role}{i % per_role + 1}", argv,
                               ",".join(gpus[2*i:2*i+2]), port, "/v1/models", base + 66 + i))
    plan.extend(workers)
    plan.append(Service("gateway", [PYTHON, ROOT / "pd_gateway.py", "--mode", "pd", "--port", base,
        "--prefill-ports", *[x.port for x in workers[:per_role]],
        "--decode-ports", *[x.port for x in workers[per_role:]], "--model", MODEL,
        "--prefill-prefix-aware", "--short-protection", "--routing-policy", "least_inflight"],
        "", base, "/health"))
    return plan


def configure_prefill(plan, budget, eta):
    """Set the Prefill batch budget and optionally use it to estimate completion times."""
    if type(budget) is not int or budget not in PREFILL_BUDGETS:
        raise ValueError(f"--prefill-budget must be one of {PREFILL_BUDGETS}")
    gateway = plan[-1].argv
    prefills = [s for s in plan if s.name.startswith("prefill")]
    if eta and (len(prefills) != 2 or "--prefill-prefix-aware" not in gateway
                or gateway[gateway.index("--routing-policy") + 1] != "least_inflight"):
        raise ValueError("--eta-prefill requires two prefix-aware Prefill replicas and least_inflight routing")
    for service in prefills:
        service.argv[service.argv.index("--max-num-batched-tokens") + 1] = str(budget)
    if "--eta-prefill-budget" in gateway:
        i = gateway.index("--eta-prefill-budget")
        del gateway[i:i + 2]
    if eta:
        gateway.extend(["--eta-prefill-budget", str(budget)])


def configure_decode_seqs(plan, max_num_seqs):
    """Keep the CUDA Graph capture sizes aligned with each Decode replica's sequence limit."""
    if type(max_num_seqs) is not int or max_num_seqs not in DECODE_MAX_NUM_SEQS:
        raise ValueError(f"--decode-max-num-seqs must be one of {DECODE_MAX_NUM_SEQS}")
    sizes = [n for n in DECODE_CAPTURE_SIZES if n <= max_num_seqs]
    for service in plan:
        if not service.name.startswith("decode"):
            continue
        argv = service.argv
        argv[argv.index("--max-num-seqs") + 1] = str(max_num_seqs)
        i = argv.index("--compilation-config") + 1
        graph = json.loads(argv[i])
        graph.update(cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max_num_seqs)
        argv[i] = json.dumps(graph)


def configure_selective_lmcache(plan):
    """Change only the Prefill LMCache connector and the gateway's hints."""
    gateway = plan[-1]
    prefills = [s for s in plan if s.name.startswith("prefill")]
    if (plan[0].name != "lmcache" or len(prefills) < 2
            or "--prefill-prefix-aware" not in gateway.argv):
        raise ValueError("--selective-lmcache requires --lmcache and two prefix-aware Prefill replicas")
    for service in prefills:
        i = service.argv.index("--kv-transfer-config") + 1
        transfer = json.loads(service.argv[i])
        (external,) = (c for c in transfer["kv_connector_extra_config"]["connectors"]
                       if c["kv_connector"] == "LMCacheMPConnector")
        external.update(kv_connector="SelectiveLMCacheMPConnector",
                        kv_connector_module_path="selective_lmcache")
        service.argv[i] = json.dumps(transfer)
    gateway.argv.append("--selective-lmcache")


def check_weights():
    config = json.loads((WEIGHTS / "config.json").read_text())
    quant = config.get("quantization_config", {})
    if (config.get("model_type") != "deepseek_v4" or config.get("expert_dtype") != "fp4"
            or quant.get("quant_method") != "fp8" or quant.get("scale_fmt") != "ue8m0"):
        raise ValueError(f"Expected the official DeepSeek-V4-Flash MXFP4 checkpoint in {WEIGHTS}")
    index = json.loads((WEIGHTS / "model.safetensors.index.json").read_text())
    names = set(index["weight_map"].values())
    if names != {f"model-{i:05d}-of-00046.safetensors" for i in range(1, 47)}:
        raise ValueError("Expected all 46 DeepSeek-V4-Flash MXFP4 shards in the weight index")
    for name in sorted(names):
        path = WEIGHTS / name
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            header_size, = struct.unpack("<Q", stream.read(8))
            if not 2 <= header_size <= min(size - 8, 100_000_000):
                raise ValueError(f"Incomplete safetensors header: {name}")
            header = json.loads(stream.read(header_size))
            end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
            if size != 8 + header_size + end:
                raise ValueError(f"Incomplete safetensors shard: {name}")


def check_resources(gpus, ports):
    def query(field):
        return subprocess.check_output(["nvidia-smi", field, "--format=csv,noheader,nounits"], text=True)

    available = {}
    for line in query("--query-gpu=index,uuid,memory.used").splitlines():
        index, uuid, usage = map(str.strip, line.split(","))
        available[index] = (uuid, int(usage))
    used = set(query("--query-compute-apps=gpu_uuid").splitlines())
    for gpu in gpus:
        if gpu not in available:
            raise ValueError(f"Unknown GPU {gpu}")
        uuid, memory = available[gpu]
        if uuid in used or memory > 8:
            raise RuntimeError(f"GPU {gpu} is occupied ({memory} MiB)")
    for port in ports:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))


def child_environment(service, tmp_root, hadamard_overlay=None):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=service.gpus, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{SITE}:{VLLM}", HF_HUB_OFFLINE="1", LMCACHE_TRACK_USAGE="false")
    if service.name.startswith("prefill") and any("SelectiveLMCacheMPConnector" in s for s in service.argv):
        env["PYTHONPATH"] = os.pathsep.join((env["PYTHONPATH"], str(ROOT)))
    if hadamard_overlay is not None and service.gpus:
        env["PYTHONPATH"] = os.pathsep.join((str(hadamard_overlay), env["PYTHONPATH"]))
    cuda = Path(env.get("CUDA_HOME") or "/usr/local/cuda")
    env["CUDA_HOME"] = str(cuda)
    env["PATH"] = os.pathsep.join((str(PYTHON.parent), str(cuda / "bin"), env["PATH"]))
    cache = ROOT / "cache"
    (cache / "xdg/torch/kernels").mkdir(parents=True, exist_ok=True)
    for key, folder in (("XDG_CACHE_HOME", "xdg"), ("TRITON_CACHE_DIR", "triton"),
                        ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRTLLM_DG_CACHE_DIR", "trtllm"),
                        ("DG_JIT_CACHE_DIR", "deep_gemm"), ("CUDA_CACHE_PATH", "cuda"),
                        ("FLASHINFER_WORKSPACE_BASE", "flashinfer"), ("FLASHINFER_AUTOTUNE_CACHE_DIR", "fi-autotune"),
                        ("VLLM_CACHE_ROOT", "vllm"), ("VLLM_CONFIG_ROOT", "config"), ("HF_HOME", "hf")):
        env[key] = str(cache / folder)
    scratch = tmp_root / service.name
    scratch.mkdir()
    env["TMPDIR"] = str(scratch)
    if service.side_port:
        env.update(VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1", VLLM_NIXL_SIDE_CHANNEL_PORT=str(service.side_port),
                   UCX_NET_DEVICES="all", UCX_RCACHE_MAX_UNRELEASED="1024")
    return env


def monitor(children):
    for name, process in children:
        # Keep each leader's PID reserved until its process group has been cleaned up.
        result = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if result is not None:
            raise RuntimeError(f"{name} exited with status {result.si_status}; see its log")


def ready(service):
    try:
        with HTTP.open(f"http://127.0.0.1:{service.port}{service.ready_path}", timeout=2) as response:
            if service.ready_path == "/v1/models":
                return any(row.get("id") == MODEL for row in json.load(response)["data"])
            return response.status == 200
    except (ValueError, KeyError, OSError, URLError):
        return False


def stop_children(children):
    groups = {child.pid for _, child in children}
    for group in groups:
        try:
            os.killpg(group, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 35
    while groups and time.monotonic() < deadline:
        live = set()
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                status, _, pgrp, *_ = stat.read_text().rsplit(")", 1)[1].split()
                if status != "Z" and int(pgrp) in groups:
                    live.add(int(pgrp))
            except (OSError, ValueError):
                continue
        groups = live
        if groups:
            time.sleep(0.5)
    for group in groups:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for _, child in children:
        child.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use 4 GPUs, one Prefill and one Decode instance")
    parser.add_argument("--gpus", help="Ordered physical GPU IDs separated by commas; default: 0 through 7 (0–3 for smoke)")
    parser.add_argument("--port", type=int, default=18780, help="Loopback gateway port; internal ports are relative to it")
    parser.add_argument("--lmcache", action="store_true", help="Share a 4 GB CPU LMCache across Prefill instances")
    parser.add_argument("--selective-lmcache", action="store_true",
                        help="Skip LMCache reads when the predicted prefix is covered locally; keep stores")
    parser.add_argument("--hadamard-indexer", action="store_true",
                        help="Rotate sparse-index Q and K before FP8 quantization (H20)")
    parser.add_argument("--hadamard-moe", action="store_true",
                        help="Rotate and quantize routed expert down-projection inputs (Marlin)")
    parser.add_argument("--hadamard-attn-out", action="store_true",
                        help="Rotate heads within each attention output-projection group before FP8")
    parser.add_argument("--dry-run", action="store_true", help="Print the exact plan without hardware or process access")
    parser.add_argument("--triton-decode", action="store_true",
                        help="Use the optional project sparse attention kernels on supported Decode shapes")
    parser.add_argument("--decode-eplb-layout-dir", type=Path,
                        help="Load fixed expert layouts from decode1.json and decode2.json before serving")
    parser.add_argument("--routing-policy", choices=("least_inflight", "round_robin"), default="least_inflight")
    parser.add_argument("--prefill-prefix-aware", action=argparse.BooleanOptionalAction, default=None,
                        help="Default on for least_inflight and off for round_robin")
    parser.add_argument("--prefill-budget", type=int, choices=PREFILL_BUDGETS, default=512,
                        help="Tokens per scheduling step on each Prefill replica (default: 512). Decode stays at 512.")
    parser.add_argument("--decode-max-num-seqs", type=int, choices=DECODE_MAX_NUM_SEQS, default=4,
                        help="Concurrent sequences per Decode replica (default: 4). Adjusts CUDA Graph sizes too.")
    parser.add_argument("--eta-prefill", action="store_true",
                        help="Choose the Prefill replica with the earliest estimated completion time")
    parser.add_argument("--short-protection", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    n = 4 if args.smoke else 8
    gpus = [x.strip() for x in args.gpus.split(",")] if args.gpus else list(map(str, range(n)))
    if len(gpus) != n or len(set(gpus)) != n or any(not x.isascii() or not x.isdigit() or str(int(x)) != x for x in gpus):
        parser.error(f"Expected {n} distinct nonnegative GPU indices")
    if not 1 <= args.port <= 65466:
        parser.error("Invalid gateway port or derived internal port")
    plan = build_plan(args.port, gpus, args.lmcache, hybrid_kv=bool(args.decode_eplb_layout_dir))
    frozen = {}
    if args.decode_eplb_layout_dir:
        from eplb.frozen_layout import configure_decode, set_frozen_environment

        frozen = configure_decode(plan, args.decode_eplb_layout_dir)
    selected = [name for name, enabled in (("indexer", args.hadamard_indexer), ("moe", args.hadamard_moe),
                                           ("attn-out", args.hadamard_attn_out))
                if enabled]
    gateway = plan[-1]
    gateway.argv[gateway.argv.index("--routing-policy") + 1] = args.routing_policy
    if args.prefill_prefix_aware and args.routing_policy == "round_robin":
        parser.error("--prefill-prefix-aware requires --routing-policy least_inflight")
    if args.prefill_prefix_aware is False or args.routing_policy == "round_robin":
        gateway.argv.remove("--prefill-prefix-aware")
    if not args.short_protection:
        gateway.argv[gateway.argv.index("--short-protection")] = "--no-short-protection"
    try:
        configure_prefill(plan, args.prefill_budget, args.eta_prefill)
        configure_decode_seqs(plan, args.decode_max_num_seqs)
        if args.selective_lmcache:
            configure_selective_lmcache(plan)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        if args.triton_decode:
            for service in plan:
                if service.name.startswith("decode"):
                    service.argv.extend(["--worker-cls", "sequence_worker.SequenceWorker"])
        print(json.dumps([{**vars(s), **({"hadamard": selected} if selected and s.gpus else {}),
                           **({"frozen_experts": frozen[s.name]} if s.name in frozen else {})}
                          for s in plan], indent=2, default=str))
        return
    check_weights()
    ports = [s.port for s in plan] + [s.side_port for s in plan if s.side_port]
    if args.lmcache:
        ports.append(args.port + 10)
    check_resources(gpus, ports)
    (ROOT / "runs").mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=time.strftime("%Y%m%d-%H%M%S-"), dir=ROOT/"runs"))
    if frozen:
        (run / "frozen-experts.json").write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    if args.triton_decode:
        from kernels import kernel_stage
        for service in plan:
            if service.name.startswith("decode"):
                kernel_stage.configure(service, run)
    children = []

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    print(f"Logs: {run}", flush=True)
    # Keep rank-to-rank AF_UNIX socket names within Linux's 108-byte limit.
    scratch = tempfile.TemporaryDirectory(prefix="dsv4-", dir="/tmp")
    try:
        overlay = None
        if selected:
            from hadamard.overlay import prepare

            overlay = Path(scratch.name) / "hadamard"
            prepare(VLLM, overlay, indexer=args.hadamard_indexer, moe=args.hadamard_moe,
                    attn_out=args.hadamard_attn_out)
            (run / "hadamard.json").write_text(json.dumps({"enabled": selected}, indent=2))
            print(f"Experimental Hadamard transforms on all model workers: {', '.join(selected)}", flush=True)
        for service in plan:
            with (run / f"{service.name}.log").open("w") as log:
                env = child_environment(service, Path(scratch.name), overlay)
                if service.name in frozen:
                    set_frozen_environment(env, frozen[service.name])
                if args.triton_decode and service.name.startswith("decode"):
                    kernel_stage.environment(service, run, env)
                child = subprocess.Popen(service.argv, cwd=ROOT, env=env,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            children.append((service.name, child))
            # The first TP pair can spend over 20 minutes fetching a cold NFS checkpoint.
            deadline = time.monotonic() + 3600
            while not ready(service):
                monitor(children)
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{service.name} startup timed out")
                time.sleep(2)
            print(f"{service.name} ready on port {service.port}", flush=True)
        print(f"Serving {MODEL} at http://127.0.0.1:{args.port}/v1", flush=True)
        while True:
            monitor(children)
            time.sleep(2)
    except KeyboardInterrupt:
        print("Stopping this project's processes.", flush=True)
    finally:
        # A second Ctrl+C during teardown must not strand GPUs or orphan workers.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        stop_children(children)
        scratch.cleanup()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(str(exc))
