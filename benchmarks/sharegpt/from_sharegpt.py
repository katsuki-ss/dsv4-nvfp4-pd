"""Reconstruct the frozen workload from a user-supplied, checksum-verified public corpus."""

import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from seq_trace import TRACE_SHA, compact

HERE = Path(__file__).resolve().parent
TOKENIZER_SHA = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"


def verify_file(path, checksum):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != checksum:
            raise ValueError(f"Unexpected SHA-256 for {path}")


def token_ids(tokenizer, conversation, row):
    messages = conversation["conversations"]
    if row["trace_source"] == "single":
        return tokenizer.encode(messages[0]["value"], add_special_tokens=False).ids
    turn = row["source_turn"]
    text = "<｜begin▁of▁sentence｜>"
    for index in range(turn + 1):
        user = messages[index * 2]
        text += "<｜User｜>" + user["value"] + "<｜Assistant｜></think>"
        if index < turn:
            text += messages[index * 2 + 1]["value"] + "<｜end▁of▁sentence｜>"
    return tokenizer.encode(text, add_special_tokens=False).ids


def main(args):
    recipe = json.loads((HERE / "selection.json").read_text())
    manifest = recipe["manifest"]
    verify_file(args.corpus, manifest["source_sha256"])
    verify_file(args.tokenizer, TOKENIZER_SHA)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    with args.corpus.open(encoding="utf-8") as stream:
        conversations = json.load(stream)
    for layout, *values in recipe["requests"]:
        keys = recipe["layouts"][layout]
        row = dict(zip((k for k in keys if k not in ("ids", "source_id")), values, strict=True))
        conversation = conversations[row["source_row"]]
        row["source_id"] = conversation["id"]
        row["ids"] = token_ids(tokenizer, conversation, row)
        if sha256(compact(row["ids"])).hexdigest() != row["prompt_hash"]:
            raise ValueError(f"Prompt token mismatch at request {row['index']}")
        manifest["rows"].append({k: row[k] for k in keys})
    archive = bytearray(gzip.compress(compact(manifest), compresslevel=6, mtime=0))
    archive[9] = 3  # Preserve the historical gzip Unix OS header byte across Python versions.
    if sha256(archive).hexdigest() != TRACE_SHA:
        raise ValueError("Rebuilt trace differs from the recorded archive")
    if args.output.is_file():
        verify_file(args.output, TRACE_SHA)
    else:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("xb") as stream:
            stream.write(archive)
    print(f"{len(manifest['rows'])} verified prompts, SHA-256 {TRACE_SHA}  {args.output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--tokenizer", required=True, type=Path, help="tokenizer.json matching the frozen ShareGPT tokenizer checksum")
    p.add_argument("--output", required=True, type=Path)
    main(p.parse_args())
