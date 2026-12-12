"""Build an EP=2 expert placement from prefill calibration routes only.

Run with two paths: python build_layout.py calib/routes.npz layout.json
No holdout, benchmark prompt or benchmark timing is read by this script.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

from coact_worker import EXPERTS, LAYERS, LOCAL, read_layout


TOP_K = 6
SEED = 20261212
STARTS = 4
MIX = {"token_coactivation": 0.4, "request_routes": 0.2, "request_blocks": 0.4}


def block_size(tokens):
    """vLLM 4ba787ec Marlin W4A16, EP2, 256 global experts, no replicas."""
    m = (int(tokens) + 1) // 2
    return next((b for b in (8, 16, 32, 48, 64) if m * TOP_K / LOCAL / b < 0.9), 64)


def route_gram(ids):
    """Equivalent to A.T @ A for implicit per-token expert incidence A."""
    idx = np.asarray(ids, dtype=np.int32)
    # Histograms over pairs avoid allocating a full token-by-expert mask.
    gram = np.zeros((EXPERTS, EXPERTS), dtype=np.float64)
    for j in range(TOP_K):
        flat = idx[:, j:j+1] * EXPERTS + idx
        gram += np.bincount(flat.ravel(), minlength=EXPERTS**2).reshape(gram.shape)
    return gram


def normalized_gram(rows):
    """Each prompt contributes equally after normalizing its centered norm."""
    centered = np.asarray(rows, dtype=np.float64)
    centered = centered - centered.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(centered ** 2, axis=1, keepdims=True))
    centered /= np.where(norm == 0, 1.0, norm)
    return centered.T @ centered / len(rows)


def objective(ids, counts, block_sizes):
    # A balanced +/-1 assignment x gives rank differences A @ x. Minimize
    # their mean squared size for coactivations, routed pairs and padded
    # compute blocks. Centering does not change differences because sum(x)=0.
    gram = route_gram(ids)
    gram /= gram.trace()
    blocks = (counts + block_sizes - 1) // block_sizes
    return (MIX["token_coactivation"] * gram
            + MIX["request_routes"] * normalized_gram(counts)
            + MIX["request_blocks"] * normalized_gram(blocks))


def score(q, x):
    return float(x @ q @ x)


def descend(q, x):
    """Steepest improving cross-rank pair swap, preserving exact capacity."""
    x = x.copy()
    diag = np.diag(q)
    qx = q @ x
    for _ in range(EXPERTS * 2):
        left = np.flatnonzero(x > 0)
        right = np.flatnonzero(x < 0)
        # Swap left[i] and right[j]: delta/4 for a symmetric quadratic.
        diff = ((diag[left] - qx[left])[:, None]
                + (diag[right] + qx[right])[None, :]
                - 2 * q[np.ix_(left, right)])
        i, j = np.unravel_index(diff.argmin(), diff.shape)
        if diff[i, j] >= -1e-13:
            break
        a, b = left[i], right[j]
        x[a], x[b] = -1.0, 1.0
        qx += 2 * (q[b] - q[a])
    return x


def solve(q, layer):
    """Compare linear initialization and deterministic restarts on calibration only."""
    rng = np.random.default_rng(SEED + layer)
    linear = np.repeat([1.0, -1.0], LOCAL)
    best = linear
    initial = current = score(q, linear)
    for run in range(STARTS):
        candidate = descend(q, linear if run == 0 else rng.permutation(linear))
        candidate_score = score(q, candidate)
        if candidate_score < current - 1e-12:
            best, current = candidate, candidate_score
    # Symmetric labels: use the equivalent partition with lower migration.
    if best[:LOCAL].sum() < 0:
        best = -best
    row = np.r_[np.flatnonzero(best > 0), np.flatnonzero(best < 0)].tolist()
    return row, dict(layer=layer, linear=initial, coact=current,
                     moved_experts=int(np.count_nonzero(best != linear)))


def build(ids, counts, lengths):
    if (ids.ndim != 3 or ids.shape[1:] != (LAYERS, TOP_K) or len(ids) < 1
            or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0
            or ids.max() >= EXPERTS):
        raise ValueError("Expected logical expert ids [tokens,43,6] in [0,255]")
    if (lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer)
            or np.any(lengths < 1) or np.any(lengths > 2048)
            or lengths.sum() != len(ids)):
        raise ValueError("Invalid request boundaries or token count")
    if (counts.shape != (len(lengths), LAYERS, EXPERTS)
            or not np.issubdtype(counts.dtype, np.integer)):
        raise ValueError("Expected integer counts [prompts,43,256]")
    sizes = np.array([block_size(n) for n in lengths])[:, None]
    offsets = np.r_[0, np.cumsum(lengths)]
    layout, diagnostics = [], []
    for layer in range(LAYERS):
        layer_ids = np.ascontiguousarray(ids[:, layer])
        hist = np.array([np.bincount(layer_ids[a:b].ravel(), minlength=EXPERTS)
                         for a, b in zip(offsets[:-1], offsets[1:])])
        if not np.array_equal(hist, counts[:, layer]):
            raise ValueError(f"Prompt route counts disagree with raw IDs at layer {layer}")
        row, info = solve(objective(layer_ids, hist, sizes), layer)
        layout.append(row)
        diagnostics.append(info)
    return dict(physical_to_logical_map=layout, calibration_scores=diagnostics,
                seed=SEED, starts=STARTS, weights=MIX, prompt_count=len(lengths),
                token_count=len(ids), method="balanced_quadratic_pair_swaps_v1")


def main(source, output):
    if output.exists():
        raise FileExistsError(f"Refusing to replace frozen placement {output}")
    if "holdout" in source.name.lower():
        raise ValueError("Holdout must not be used as calibration")
    with np.load(source, allow_pickle=False) as data:
        details = build(data["ids"], data["counts"], data["lengths"])
    details["calibration_sha256"] = sha256(source.read_bytes()).hexdigest()
    scores = details["calibration_scores"]
    moved = sum(m["moved_experts"] for m in scores)
    if moved == 0:
        raise RuntimeError("No placement changes found")
    payload = (json.dumps(details, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with output.open("xb") as f:
        f.write(payload)
    digest = sha256(payload).hexdigest()
    read_layout(output, digest)
    print(json.dumps(dict(sha256=digest, moved_experts=moved,
                          avg_linear=np.mean([m["linear"] for m in scores]),
                          avg_coact=np.mean([m["coact"] for m in scores]))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
