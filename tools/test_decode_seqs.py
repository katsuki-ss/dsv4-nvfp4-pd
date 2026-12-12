"""CPU-only tests of the Decode concurrency and CUDA Graph launch options."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import launch


def dry_run(*options):
    return subprocess.run([sys.executable, str(ROOT / "launch.py"), "--dry-run", *options],
                          cwd=ROOT, capture_output=True, text=True, timeout=30)


class DecodeSeqTests(unittest.TestCase):
    def plan(self, *options):
        result = dry_run(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def check_limit(self, baseline, plan, limit):
        sizes = [n for n in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32) if n <= limit]
        decodes = [s for s in plan if s["name"].startswith("decode")]
        self.assertTrue(decodes)
        for service in decodes:
            argv = service["argv"]
            i = argv.index("--max-num-seqs") + 1
            j = argv.index("--compilation-config") + 1
            self.assertEqual(argv[i], str(limit))
            self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], "512")
            config = json.loads(argv[j])
            self.assertEqual(config["cudagraph_capture_sizes"], sizes)
            self.assertEqual(config["max_cudagraph_capture_size"], limit)
            self.assertEqual(config["cudagraph_mode"], "FULL_DECODE_ONLY")
            argv[i] = "4"
            config.update(cudagraph_capture_sizes=[1, 2, 3, 4], max_cudagraph_capture_size=4)
            argv[j] = json.dumps(config)
        self.assertEqual(plan, baseline)

    def test_limits_only_change_decode(self):
        options = ("--prefill-budget", "2048", "--no-short-protection", "--triton-decode")
        baseline = self.plan(*options)
        for limit in (4, 8, 16, 32):
            with self.subTest(limit=limit):
                plan = self.plan(*options, "--decode-max-num-seqs", str(limit))
                self.check_limit(baseline, plan, limit)

    def test_smoke_and_gateway_options(self):
        for options in (("--smoke",), ("--eta-prefill", "--lmcache", "--selective-lmcache")):
            with self.subTest(options=options):
                baseline = self.plan(*options)
                self.check_limit(baseline, self.plan(*options, "--decode-max-num-seqs", "16"), 16)

    def test_reconfigure_restores_original_plan(self):
        plan = launch.build_plan(18780, list("01234567"), False)
        for limit in (32, 8, 4):
            launch.configure_decode_seqs(plan, limit)
        self.assertEqual(plan, launch.build_plan(18780, list("01234567"), False))
        for invalid in (0, 12, 4.0, "16"):
            with self.assertRaises(ValueError):
                launch.configure_decode_seqs(plan, invalid)

    def test_invalid_cli(self):
        for invalid in ("0", "12", "33", "eight"):
            with self.subTest(value=invalid):
                result = dry_run("--decode-max-num-seqs", invalid)
                self.assertEqual(result.returncode, 2)
                self.assertIn("--decode-max-num-seqs", result.stderr)


if __name__ == "__main__":
    unittest.main()
