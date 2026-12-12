"""Check the eight ShareGPT launch plans without a GPU, service, or weights."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks/sharegpt"))
from stage import MX_STAGES, build_stage
from seq_summary import audited_fleet


class StageTests(unittest.TestCase):
    def test_plans(self):
        self.assertEqual(len(set(MX_STAGES)), 8)
        for number, name in enumerate(MX_STAGES, start=1):
            with self.subTest(stage=name), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                plan, workers, gateway, kernel, flags = build_stage(name, 25320, list("01234567"), folder)
                self.assertEqual(len(workers), 4)
                self.assertEqual(flags["gateway_policy"], "rr" if number == 1 else "li" if number == 2 else "prefix")
                self.assertEqual("--prefill-prefix-aware" in gateway.argv, number >= 3)
                self.assertIn("--no-short-protection", gateway.argv)
                self.assertEqual(bool(kernel), number >= 4)
                self.assertEqual(flags.get("expert_parallel", False), number >= 5)
                self.assertEqual(flags["shared_cpu"], number >= 7)
                self.assertEqual(flags.get("selective_lookup", False), number == 8)
                proofs = flags.get("layouts", {})
                self.assertEqual(set(proofs), {"decode1", "decode2"} if number >= 6 else set())
                for receipt in proofs.values():
                    self.assertEqual(receipt["num_redundant_experts"], 2)
                record = dict(stage=name, flags=flags, services=[vars(s) for s in plan])
                (folder / "fleet.json").write_text(json.dumps(record), encoding="utf8")
                audited_fleet(folder)

    def test_selective_requires_shared_prefix_index(self):
        for extra in ([], ["--lmcache", "--smoke"], ["--lmcache", "--no-prefill-prefix-aware"],
                      ["--lmcache", "--routing-policy", "round_robin"]):
            with self.subTest(extra=extra):
                command = [sys.executable, str(ROOT / "launch.py"), "--dry-run", "--selective-lmcache", *extra]
                run = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(run.returncode, 2)
                self.assertIn("--selective-lmcache requires", run.stderr)


if __name__ == "__main__":
    unittest.main()
