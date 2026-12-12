"""CPU-only checks of per-rank Decode CUDA Graph receipts."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kernels.check_hits import summarize
from launch import DECODE_CAPTURE_SIZES


class CaptureTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "report.json"

    def replica(self, name, limit, edit=None):
        directory = self.root / name
        directory.mkdir()
        for rank in (0, 1):
            rows = []
            for batch in reversed(DECODE_CAPTURE_SIZES):
                if batch > limit:
                    continue
                for layer in range(43):
                    ratio = (1, 4, 128)[layer % 3]
                    rows.append(dict(rank=rank, layer=f"model.layers.{layer}", batch=batch,
                                     ratio=ratio, backend="fused-c4" if ratio == 4 else "split-swa-c128"))
            if edit and rank == 1:
                edit(rows)
            path = directory / f"capture-layers-r{rank}-{10 + rank}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return directory

    def test_capture_sizes(self):
        for limit, n in ((4, 4), (8, 8), (16, 10), (32, 12)):
            with self.subTest(limit=limit):
                dirs = [self.replica(f"d{i}-{limit}", limit) for i in (1, 2)]
                summarize(dirs, self.output)
                report = json.loads(self.output.read_text())
                self.assertEqual(report["capture_sizes"], list(DECODE_CAPTURE_SIZES[:n]))
                self.assertEqual(report["captured_layer_batch_rank_combinations"], 172 * n)
                self.assertEqual(report["native_fallbacks"], 0)
                self.assertTrue(report["all_captured_shapes_used_candidate"])

    def test_one_replica_and_explicit_plan(self):
        dirs = [self.replica("d1", 4)]
        summarize(dirs, self.output, [1, 2, 3, 4])
        self.assertEqual(json.loads(self.output.read_text())["captured_layer_batch_rank_combinations"], 344)
        with self.assertRaisesRegex(ValueError, "captured batches"):
            summarize(dirs, self.output, DECODE_CAPTURE_SIZES)

    def test_mismatched_replicas(self):
        with self.assertRaisesRegex(ValueError, "captured batches"):
            summarize([self.replica("d1", 16), self.replica("d2", 8)], self.output)

    def test_missing_batch_or_incorrect_layers(self):
        edits = [
            lambda rows: rows.__delitem__(slice(0, 43)),
            lambda rows: rows.pop(0),
            lambda rows: rows[0].update(layer="different"),
            lambda rows: rows[0].update(layer=rows[1]["layer"]),
            lambda rows: rows[0].update(batch=33),
            lambda rows: rows[0].update(backend="other"),
        ]
        for i, edit in enumerate(edits):
            with self.subTest(i=i), self.assertRaises(ValueError):
                summarize([self.replica(f"d{i}", 32, edit)], self.output)

    def test_native_fallback_at_batch_32(self):
        d = self.replica("d1", 32, lambda rows: rows[0].update(backend="native"))
        with self.assertRaisesRegex(ValueError, "native fallbacks"):
            summarize([d], self.output)
        report = json.loads(self.output.read_text())
        self.assertEqual(report["native_fallbacks"], 1)
        self.assertFalse(report["all_captured_shapes_used_candidate"])


if __name__ == "__main__":
    unittest.main()
