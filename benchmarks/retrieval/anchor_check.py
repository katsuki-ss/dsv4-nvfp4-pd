"""Replay the original 54 retrieval questions in their original order, without NLL requests."""
from large_retrieval import ANCHOR_SHA, DATA
import argparse
from pathlib import Path
import time
from uuid import uuid4
from quality_study import MODEL, chat, check_service, load, save, sha, require

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--manifest", type=Path, default=DATA / "anchors.json")
p.add_argument("--base-url", required=True)
p.add_argument("--arm", required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
digest = sha(a.manifest.read_bytes())
require(digest == ANCHOR_SHA, "Anchor manifest changed")
anchor = [c for c in load(a.manifest)["cases"] if c["kind"] == "retrieval"]
require(len(anchor) == len({c["id"] for c in anchor}) == 54, "Wrong anchor set")
check_service(a.base_url, MODEL)
meta = dict(protocol="expanded-original-54", arm=a.arm, model=MODEL, manifest_sha256=digest)
a.output.mkdir(parents=True, exist_ok=False)
save(a.output/"metadata.json", meta)
correct = 0
for i, case in enumerate(anchor, 1):
    for attempt in range(2):
        rid, salt = "anchor-" + uuid4().hex, uuid4().hex
        try:
            r = chat(a.base_url, MODEL, case, rid, salt)
            break
        except Exception as exc:
            save(a.output/"errors"/(rid+".json"),dict(case=case["id"],error=repr(exc)))
            if attempt:
                raise
            time.sleep(1)
    save(a.output/(case["id"]+".json"),dict(**meta, case=case["id"], kind=case["kind"],
         input_sha256=case["input_sha256"], request_id=rid, cache_salt=salt, **r))
    correct += r["correct"]
    if i % 18 == 0:
        print("Original questions", i, "/", len(anchor), flush=True)
save(a.output/"complete.json",dict(**meta, retrieval=54, retrieval_correct=correct))
