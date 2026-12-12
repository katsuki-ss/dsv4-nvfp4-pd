"""CPU-only tests for the static EP2 layout. Run: python -m unittest -v test_layout"""

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_layout as bl
from build_layout import np
import coact_worker as worker


class LayoutTests(unittest.TestCase):
    def test_frozen_placement(self):
        path = Path(__file__).with_name("layout.json")
        digest = "fe39b59ab10af813dfaffe337b7893928ec8d0295756aa13d69562dc6547673e"
        rows = worker.read_layout(path, digest)
        meta = json.loads(path.read_bytes())
        self.assertEqual((meta["prompt_count"], meta["token_count"]), (128, 73771))
        self.assertEqual(meta["weights"], bl.MIX)
        moved = 0
        for i, (row, score) in enumerate(zip(rows, meta["calibration_scores"], strict=True)):
            self.assertEqual(score["layer"], i)
            self.assertLessEqual(score["coact"], score["linear"])
            # Changing the local slot index does not count as a rank change.
            changed = sum(slot // 128 != eid // 128 for slot, eid in enumerate(row))
            self.assertEqual(score["moved_experts"], changed)
            moved += changed
        self.assertEqual(moved, 4900)

    def test_build_and_freeze(self):
        # A synthetic single request with deliberately skewed expert IDs.
        ids = np.broadcast_to(np.arange(6, dtype=np.uint8), (16, 43, 6))
        counts = np.zeros((1, 43, 256), dtype=np.int32)
        counts[:, :, :6] = len(ids)
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "routes.npz"
            dest = Path(temp) / "layout.json"
            np.savez(source, ids=ids, counts=counts, lengths=np.array([len(ids)]))
            log = StringIO()
            with redirect_stdout(log):
                bl.main(source, dest)
            layout = worker.read_layout(dest, json.loads(log.getvalue())["sha256"])
            for row in layout:
                self.assertEqual(len(set(row[:128]) & set(range(6))), 3)
            with self.assertRaises(FileExistsError):
                bl.main(source, dest)
            with self.assertRaisesRegex(ValueError, "Holdout"):
                bl.main(Path(temp) / "holdout.npz", Path(temp) / "other.json")

    def test_blocks(self):
        self.assertEqual([bl.block_size(n) for n in (1, 306, 307, 615, 1230, 1845, 2048)],
                         [8, 8, 16, 32, 48, 64, 64])

    def test_coactivation(self):
        ids = np.arange(252, dtype=np.uint8).reshape(-1, 6)
        direct = np.eye(256)[ids].sum(axis=1)
        np.testing.assert_array_equal(bl.route_gram(ids), direct.T @ direct)
        q = bl.objective(ids, direct, np.full((len(ids), 1), 8))
        layout, diag = bl.solve(q, 0)
        self.assertLess(diag["coact"], diag["linear"])
        self.assertEqual(layout, bl.solve(q, 0)[0])
        signs = np.where(np.asarray(worker.global_to_local(layout, 0)) >= 0, 1.0, -1.0)
        self.assertAlmostEqual(bl.score(q, signs), diag["coact"], places=10)
        self.assertAlmostEqual(float(np.sum((direct @ signs)**2)), 0.0)

    def test_mapping(self):
        row = np.random.default_rng(403).permutation(256).tolist()
        ranks = [worker.global_to_local(row, rank) for rank in (0, 1)]
        for slot, eid in enumerate(row):
            self.assertEqual(ranks[slot // 128][eid], slot % 128)
            self.assertEqual(ranks[1 - slot // 128][eid], -1)

    def test_reject_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            rows = [list(range(256)) for _ in range(43)]
            payload = json.dumps(dict(physical_to_logical_map=rows)).encode()
            path.write_bytes(payload)
            self.assertEqual(worker.read_layout(path, sha256(payload).hexdigest()), rows)
            with self.assertRaises(ValueError):
                worker.read_layout(path, "0" * 64)
            rows[42][9] = 10
            bad = json.dumps(dict(physical_to_logical_map=rows)).encode()
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                worker.read_layout(path, sha256(bad).hexdigest())

    def test_wrong_counts(self):
        with self.assertRaisesRegex(ValueError, "Prompt route counts"):
            bl.build(np.zeros((2, 43, 6), dtype=np.uint8),
                     np.zeros((1, 43, 256), dtype=np.int32), np.array([2]))

    def test_weight_coverage(self):
        # Stand-in tensor only for the uint8 shape and digest checks.
        class Tensor(np.ndarray):
            def detach(self):
                return self
            def cpu(self):
                return self
            def chunk(self, n, dim):
                return np.split(self, n, axis=dim)

        class Torch:
            uint8 = np.uint8
            equal = staticmethod(np.array_equal)
        seen = set()
        local = worker.global_to_local(list(range(255, -1, -1)), 0)
        def loader(p, w, name, shard_id, eid, return_success):
            if local[eid] < 0:
                return False
            start = 2 if shard_id == "w3" else 0
            p.data[local[eid], start:start+2] = w
            return True
        with patch.dict(sys.modules, {"torch": Torch}):
            for scale in ("", "_scale"):
                for shard in ("w1", "w2", "w3"):
                    stem = ("w2_weight" if shard == "w2" else "w13_weight") + scale
                    p = SimpleNamespace(data=np.zeros((128, 2 if shard == "w2" else 4,
                                                       64), dtype=np.uint8).view(Tensor))
                    traced = worker.audit_param(loader, stem, 1, local, seen)
                    for eid in range(256):
                        w = np.full((2,64), eid, dtype=np.uint8).view(Tensor)
                        status = traced(p, w, stem, shard, eid, True)
                        self.assertEqual(status, eid >= 128)
                    with self.assertRaisesRegex(RuntimeError, "Duplicate"):
                        traced(p, w, stem, shard, eid, True)
        self.assertEqual(len(seen), 128 * 6)


if __name__ == "__main__":
    unittest.main()
