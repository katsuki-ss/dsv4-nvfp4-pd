"""Audit paired mixed-traffic replays and calculate neighboring and end-to-end changes."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path


def read(path):
    blob = path.read_bytes()
    return json.loads(gzip.decompress(blob) if blob[:2] == b"\x1f\x8b" else blob)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audited_fleet(folder):
    fleet = read(folder/"fleet.json")
    stage = fleet["stage"]
    flags = fleet["flags"]
    selective = stage == "ep-fixed-triton-selective"
    shared = stage in ("shared", "triton", "ep-fixed-triton-lmcache") or selective
    fixed = stage in ("ep-fixed-triton", "ep-fixed-triton-lmcache") or selective
    ep = stage == "ep-triton" or fixed
    triton = stage in ("triton", "prefix-triton") or ep
    policies = {"rr":"rr","li":"li","prefix":"prefix","protected":"combined",
                "shared":"combined","triton":"combined","prefix-triton":"prefix"}
    if ep:
        policies[stage] = "prefix"
        require(flags["expert_parallel"] and flags["fixed_eplb"] == flags["eplb"] == fixed
                and flags["num_redundant_experts"] == (2 if fixed else 0)
                and flags.get("selective_lookup", False) == selective,
                f"{folder}: invalid EP or lookup policy")
    require(stage in policies and flags["gateway_policy"] == policies[stage] and
            flags["triton_decode"] == triton and flags["shared_cpu"] == shared
            and flags["native_prefix"] and not flags["hadamard"], f"{folder}: invalid declared fleet")
    names = {s["name"]:s for s in fleet["services"]}
    workers = {f"{role}{i}" for role in ("prefill","decode") for i in (1,2)}
    require(set(names) == workers | {"gateway"} | ({"lmcache"} if shared else set()),
            f"{folder}: topology mismatch")
    require(("--selective-lmcache" in names["gateway"]["argv"]) == selective,
            f"{folder}: gateway lookup policy differs")
    for name in workers:
        argv = names[name]["argv"]
        def option(key):
            return argv[argv.index(key)+1]
        graph = json.loads(option("--compilation-config"))
        kv = json.loads(option("--kv-transfer-config"))
        has_shared = shared and name.startswith("prefill")
        decoder = name.startswith("decode")
        require(("--enable-expert-parallel" in argv) == (decoder and ep)
                and ("--enable-eplb" in argv) == (decoder and fixed)
                and ("SelectiveLMCacheMPConnector" in json.dumps(kv)) == (has_shared and selective),
                f"{folder}/{name}: unexpected expert or lookup configuration")
        if decoder and fixed:
            require(option("--worker-extension-cls") == "eplb.frozen_worker.FrozenLayoutWorker"
                    and json.loads(option("--eplb-config"))["num_redundant_experts"] == 2,
                    f"{folder}/{name}: wrong layout extension or replica count")
        required = ("--enable-prefix-caching","--no-disable-hybrid-kv-cache-manager")
        require(all(flag in argv for flag in required) and option("--tensor-parallel-size") == "2" and
                option("--kv-cache-dtype") == "fp8" and option("--block-size") == "256" and
                graph["cudagraph_mode"] == "FULL_DECODE_ONLY" and graph["cudagraph_capture_sizes"] == [1,2,3,4],
                f"{folder}/{name}: TP, graph, or native cache mismatch")
        require(kv["kv_connector"] == ("MultiConnector" if has_shared else "NixlConnector") and
                ("LMCacheMPConnector" in json.dumps(kv)) == has_shared and
                ("--worker-cls" in argv) == (name.startswith("decode") and triton),
                f"{folder}/{name}: worker/connector mismatch")
    return fleet


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    x = (len(ordered) - 1) * fraction
    j = int(x)
    return ordered[j] + (ordered[min(j+1, len(ordered)-1)] - ordered[j]) * (x-j)


def success(r):
    return r["http"] == 200 and not r["error"]


def latency(rows):
    events = [r["token_events"] for r in rows]
    gaps = [b[0]-a[0] for seq in events for a,b in zip(seq, seq[1:])]
    tpots = [(seq[-1][0]-seq[0][0])/(r["output_tokens"]-1)
             for r,seq in zip(rows, events) if r["output_tokens"] > 1]
    fields = {
        "ttft": [r["ttft_ms"] for r in rows], "first_id": [s[0][0] for s in events],
        "e2e": [r["e2e_ms"] for r in rows], "request_tpot": tpots, "sse_gap": gaps,
    }
    return {"samples": len(rows), "sse_gaps": len(gaps),
            "multi_token_events": sum(n > 1 for seq in events for _, n in seq),
            **{f"{name}_p{p}_ms": quantile(values, p/100) for name, values in fields.items()
               for p in (50, 95, 99)}}


def cache_metrics(rows):
    reported = []
    for row in rows:
        value = row["route"].get("x-prefill-cached-tokens")
        if value is None:
            continue
        count = int(value)
        require(0 <= count <= row["prompt_tokens"], f"Unexpected reported cache count {count}")
        reported.append((count, row["prompt_tokens"]))
    numerator = sum(c for c,_ in reported)
    denominator = sum(n for _,n in reported)
    return {"successful":len(rows), "reported":len(reported), "hits":sum(c > 0 for c,_ in reported),
            "cached_tokens":numerator, "reporting_prompt_tokens":denominator,
            "reuse_pct":100*numerator/denominator if denominator else None,
            "ttft_p95_ms":quantile([r["ttft_ms"] for r in rows], .95)}


def prefix_length(a,b):
    for i,(x,y) in enumerate(zip(a,b)):
        if x != y:
            return i
    return min(len(a),len(b))


def session_buckets(block, refs):
    good = [r for r in block["requests"] if success(r)]
    grouped = defaultdict(list)
    sessions = defaultdict(list)
    for row in good:
        if row["session"] is not None:
            sessions[row["session"]].append(row)
    for session, rows in sessions.items():
        rows.sort(key=lambda r:r["turn"])
        prior = []
        first_seen = False
        for i,row in enumerate(rows):
            grouped["all_turns"].append(row)
            if row["turn"] > 0:
                grouped["continuations"].append(row)
            qualified = len(prior) == row["turn"] and row["turn"] > 0
            port = row["route"]["x-prefill-replica"]
            switched = qualified and port != prior[-1]
            require(bool(row["session_switched_prefill"]) == switched, "Session switch flag differs")
            if qualified and rows[i-1]["done"] <= row["sent"]:
                grouped["sequential_continuations"].append(row)
            if switched:
                grouped["switched"].append(row)
                if not first_seen:
                    first_seen = True
                    grouped["first_switch"].append(row)
                    if rows[i-1]["done"] <= row["sent"]:
                        grouped["first_switch_after_completion"].append(row)
                    cached = row["route"].get("x-prefill-cached-tokens")
                    # Bound possible native local reuse using competing requests
                    # sent by this row's first visible event. This includes
                    # potentially overlapping work, making the bound conservative.
                    cutoff = row["sent"] + row["ttft_ms"]/1000
                    candidates = (other for other in block["requests"] if
                                  other["index"] != row["index"] and other.get("sent") is not None and
                                  other["sent"] <= cutoff and
                                  other["route"].get("x-prefill-replica") == port)
                    bound = max((prefix_length(refs[row["index"]]["ids"], refs[other["index"]]["ids"])
                                 for other in candidates), default=0)
                    if cached is not None and int(cached) > bound:
                        grouped["first_switch_above_local_bound"].append(row)
            prior.append(port)
    return grouped


def audit(path, bank, digest, refs, rep, salts, request_ids, fleet):
    b = read(path)
    label = str(path)
    require(b["manifest_sha256"] == digest and b["repeat"] == rep, f"{label}: manifest/repeat mismatch")
    require(b["rate"] == bank["rate"] and b["valid_generator"] and b["transfer_ok"] and
            b["drain"]["active"] == 0, f"{label}: rate/arrival/drain/NIXL check failed")
    cfg = b["gateway_config"]
    policy = fleet["flags"]["gateway_policy"]
    require(cfg.get("selective_lmcache", False) == fleet["flags"].get("selective_lookup", False),
            f"{label}: live LMCache lookup policy differs from intended stage")
    require((cfg["routing_policy"],cfg["prefill_prefix_aware"],cfg["protect_short_prefill"]) ==
            ("round_robin" if policy=="rr" else "least_inflight",policy in ("prefix","combined"),policy=="combined"),
            f"{label}: live gateway policy differs from intended stage")
    for service in fleet["services"]:
        if service["name"].startswith("decode"):
            counters = b["kv_counters"][str(service["port"])]
            require(counters["vllm:nixl_bytes_transferred_sum"]>0 and
                    all(value==0 for k,value in counters.items() if "failed" in k),
                    f"{label}: NIXL counters invalid on {service['name']}")
    salt = b["salt"]
    require(salt and salt not in salts, f"{label}: reused cache salt")
    salts.add(salt)
    rows = b["requests"]
    require(len(rows) == b["count"] == len(refs) and set(r["index"] for r in rows) == set(refs),
            f"{label}: wrong request set")
    offsets = []
    observed_lag = []
    for r in rows:
        spec = refs[r["index"]]
        tag = f"{label}: request {r['index']}"
        require(all(r[k] == spec[k] for k in ("kind","prompt_hash","source_id","source_row","session","turn"))
                and len(spec["ids"]) == r["prompt_tokens"] and r["planned_output"] == spec["output"]
                and math.isclose(spec["offset_s"], r["offset_s"], abs_tol=1e-8), f"{tag}: changed workload")
        rid = r["request_id"]
        require(rid and rid not in request_ids, f"{tag}: repeated request ID")
        request_ids.add(rid)
        if r.get("actual_offset_s") is not None:
            observed_lag.append((r["actual_offset_s"] - r["offset_s"]) * 1000)
        if r.get("sent") is not None and r.get("done") is not None:
            offsets.append(r["actual_offset_s"] + r["done"] - r["sent"])
        if not success(r):
            continue
        events, route = r["token_events"], r["route"]
        require(r["finish"] == "length" and r["output_tokens"] == spec["output"] and
                r["usage"]["prompt_tokens"] == len(spec["ids"]) and r["usage"]["completion_tokens"] == spec["output"],
                f"{tag}: token accounting mismatch")
        require(events and all(isinstance(n,int) and n > 0 and math.isfinite(t) and t >= 0 for t,n in events)
                and sum(n for _,n in events) == r["output_tokens"] and
                all(a[0] <= c[0] for a,c in zip(events,events[1:])) and
                0 <= r["ttft_ms"] <= r["e2e_ms"] + .05 and events[-1][0] <= r["e2e_ms"] + .1,
                f"{tag}: invalid stream times")
        require(route.get("x-request-id") == rid and int(route.get("x-kv-blocks",0)) > 0
                and route.get("x-routing-policy") == b["gateway_config"]["routing_policy"],
                f"{tag}: routing/transfer missing")
    require(len(observed_lag)==len(rows), f"{label}: missing arrival times")
    require(min(observed_lag)>=-5 and max(observed_lag)<=250 and
            math.isclose(max(observed_lag),b["lag_max_ms"],abs_tol=.001), f"{label}: invalid arrival lag")
    if len(offsets) == len(rows):
        require(math.isclose(b["end_to_drain_s"], max(len(rows)/b["rate"], max(offsets)), abs_tol=.01),
                f"{label}: denominator differs from last completion")
    return b


def metrics(blocks, bank, refs, matched):
    all_rows = [r for b in blocks for r in b["requests"]]
    good = [r for r in all_rows if success(r)]
    paired = [r for b in blocks for r in b["requests"] if (b["repeat"], r["index"]) in matched]
    duration = sum(b["end_to_drain_s"] for b in blocks)
    classes = {}
    for kind, limit in bank["slo_ms"].items():
        arrivals = [r for r in all_rows if r["kind"] == kind]
        measured = [r for r in arrivals if success(r)]
        field = "ttft_ms" if kind == "short" else "e2e_ms"
        classes[kind] = {"arrivals":len(arrivals), "successful":len(measured),
                         "met":sum(r[field] <= limit for r in measured), "slo_field":field, "slo_ms":limit,
                         **latency([r for r in paired if r["kind"] == kind])}
    require(sum(x["arrivals"] for x in classes.values()) == len(all_rows), "Missing SLO class")
    n_met = sum(c["met"] for c in classes.values())
    groups = defaultdict(list)
    external = Counter()
    transfer = Counter()
    for b in blocks:
        for k,rows in session_buckets(b, refs).items():
            groups[k].extend(rows)
        pp = {r["route"]["x-prefill-replica"] for r in b["requests"] if success(r)}
        for port in sorted(pp):
            before = b["extra_metrics_before"].get(port,{})
            after = b["extra_metrics_after"].get(port,{})
            for key in after:
                if key.endswith(("_total","_count")):
                    external[key] += after[key]-before.get(key,0)
        for port, data in b["kv_counters"].items():
            transfer[port] += data.get("vllm:nixl_bytes_transferred_sum",0)
    sessions = {name:cache_metrics(groups[name]) for name in
                ("all_turns","continuations","sequential_continuations","switched","first_switch",
                 "first_switch_after_completion","first_switch_above_local_bound")}
    return {"arrivals":len(all_rows), "success":len(good), "failed":len(all_rows)-len(good),
            "slo_met":n_met, "duration_s":duration, "slo_fraction":n_met/len(all_rows),
            "goodput_rps":n_met/duration, "completed_rps":len(good)/duration,
            "output_tps":sum(r["output_tokens"] for r in good)/duration,
            "prompt_tokens":sum(r["prompt_tokens"] for r in all_rows),
            "planned_output_tokens":sum(r["planned_output"] for r in all_rows),
            "output_tokens":sum(r["output_tokens"] for r in good),
            "lag_max_ms":max((r["actual_offset_s"]-r["offset_s"])*1000 for r in all_rows),
            **latency(paired), "by_class":classes, "session":sessions, "cache_all":cache_metrics(good),
            "external_prefill_counters":dict(external),"nixl_bytes_by_port":dict(transfer)}


def changes(a,b):
    values = {k:(a[k],b[k]) for k in ("slo_met","goodput_rps","output_tps","e2e_p95_ms","request_tpot_p95_ms")}
    for cls,field in (("short","ttft_p95_ms"),("long_input","e2e_p95_ms"),("long_output","e2e_p95_ms")):
        if cls in a["by_class"]:
            values[f"{cls}_{field}"]=(a["by_class"][cls][field],b["by_class"][cls][field])
    return {k:{"before":x,"after":y,"delta_pct":100*(y/x-1) if x and y is not None else None}
            for k,(x,y) in values.items()}


def paired_first_switch(left, right, refs):
    """Compare identical turn/repeat identities that switch in both treatments."""
    def switches(blocks):
        first = {}
        verified = set()
        for b in blocks:
            groups = session_buckets(b, refs)
            for row in groups["first_switch"]:
                first[(b["repeat"], row["index"])] = row
            for row in groups["first_switch_above_local_bound"]:
                verified.add((b["repeat"], row["index"]))
        return first, verified
    before, before_evidence = switches(left)
    after, after_evidence = switches(right)
    keys = sorted(before.keys() & after.keys())
    return {"same_measured_replays":len(keys), "distinct_turns":len({i for _,i in keys}),
            "before":cache_metrics([before[k] for k in keys]), "after":cache_metrics([after[k] for k in keys]),
            "before_above_local_bound":len(set(keys)&before_evidence),
            "after_above_local_bound":len(set(keys)&after_evidence),
            "repeat_and_manifest_index":keys}


def main(args):
    bank = read(args.manifest)
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    refs = {r["index"]: r for r in bank["rows"]}
    require(len(refs)==len(bank["rows"]), "Duplicate trace indexes")
    require(all(hashlib.sha256(json.dumps(r["ids"],separators=(",",":")).encode()).hexdigest()==r["prompt_hash"]
                for r in refs.values()), "Frozen prompt ID digest differs")
    salts, request_ids, stages, files, models = set(), set(), {}, {}, set()
    weights, thread_settings, sources = set(), set(), set()
    for stagearg in args.stages:
        name,sep,value = stagearg.partition("=")
        require(sep and name not in stages, "Use unique STAGE=DIRECTORY entries")
        folder = Path(value)
        fleet = audited_fleet(folder)
        weights.add(fleet["model"])
        thread_settings.add(tuple(sorted(fleet["thread_env"].items())))
        files[f"{name}/fleet.json"] = hashlib.sha256((folder/"fleet.json").read_bytes()).hexdigest()
        blocks = []
        for rep in range(3):
            base = f"repeat-{rep}.json.gz"
            paths = [p for p in [folder/base, folder/f"r{rep}"/base] if p.exists()]
            require(len(paths)==1, f"{name}: expected one complete {base}")
            path = paths[0]
            b = audit(path,bank,digest,refs,rep,salts,request_ids,fleet)
            models.add(b["model"])
            sources.add(tuple(sorted(b["code_sha256"].items())))
            files[f"{name}/r{rep}/{base}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            if rep:
                blocks.append(b)
        stages[name] = blocks
    require(len(models)==len(weights)==len(thread_settings)==len(sources)==1,
            "Model, client/gateway source or CPU thread settings differ")
    matched = set.intersection(*[{(b["repeat"],r["index"]) for b in blocks
                                 for r in b["requests"] if success(r)} for blocks in stages.values()])
    totals = {name:{"pooled":metrics(blocks,bank,refs,matched),
                    **{f"repeat{b['repeat']}":metrics([b],bank,refs,matched) for b in blocks}}
              for name,blocks in stages.items()}
    keys = list(stages)
    pairs = list(zip(keys,keys[1:]))
    if len(keys)>2:
        pairs.append((keys[0], keys[-1]))
    out = {"model":models.pop(), "manifest_sha256":digest,"distinct_requests":len(refs),"rate":bank["rate"],
           "slo_ms":bank["slo_ms"],"matched_measured_requests":len(matched),"stage_order":keys,"stages":totals,
           "changes":{f"{a}_to_{b}":changes(totals[a]["pooled"],totals[b]["pooled"]) for a,b in pairs},
           "paired_first_switch":{f"{a}_to_{b}":paired_first_switch(stages[a],stages[b],refs) for a,b in pairs},
           "source_sha256":files}
    if args.output:
        with args.output.open("x") as f:
            json.dump(out,f,indent=2,allow_nan=False,ensure_ascii=False)
    print("stage  successes  met  goodput/s  shortTTFT95ms  E2E95ms  TPOT95ms  sessionReuse%  firstSwitchHits/N")
    for name,data in totals.items():
        t=data["pooled"]
        ses=t["session"]
        print(name, t["success"], t["slo_met"], round(t["goodput_rps"],3), round(t["by_class"]["short"]["ttft_p95_ms"],1),
              round(t["e2e_p95_ms"],1),round(t["request_tpot_p95_ms"],3),ses["all_turns"]["reuse_pct"],
              f"{ses['first_switch']['hits']}/{ses['first_switch']['successful']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest",required=True,type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("stages",nargs="+",help="In cumulative order, each given as STAGE=DIRECTORY")
    main(ap.parse_args())
