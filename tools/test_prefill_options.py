"""CPU-only tests of Prefill budgets and completion-time routing in launch.py."""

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


class PrefillOptionTests(unittest.TestCase):
    def plan(self, *options):
        result = dry_run(*options)
        self.assertEqual(result.returncode, 0, result.stderr)
        return {service["name"]: service["argv"] for service in json.loads(result.stdout)}

    def test_budget_only_changes_prefill(self):
        baseline = self.plan()
        self.assertNotIn("--eta-prefill-budget", baseline["gateway"])
        for budget in ("512", "768", "1024", "2048"):
            with self.subTest(budget=budget):
                plan = self.plan("--prefill-budget", budget)
                for name in ("prefill1", "prefill2", "decode1", "decode2"):
                    argv = plan[name]
                    self.assertEqual(argv.count("--max-num-batched-tokens"), 1)
                    i = argv.index("--max-num-batched-tokens") + 1
                    self.assertEqual(argv[i], budget if name.startswith("prefill") else "512")
                    argv[i] = "512"
                self.assertEqual(plan, baseline)

    def test_eta_preserves_other_options(self):
        for extra, budget in (([], "512"), (["--no-short-protection", "--prefill-budget", "768"], "768"),
                              (["--lmcache", "--selective-lmcache", "--prefill-budget", "1024"], "1024"),
                              (["--triton-decode", "--prefill-budget", "2048"], "2048")):
            with self.subTest(extra=extra):
                plan = self.plan("--eta-prefill", *extra)
                gateway = plan["gateway"]
                self.assertEqual(gateway.count("--eta-prefill-budget"), 1)
                i = gateway.index("--eta-prefill-budget")
                self.assertEqual(gateway[i + 1], budget)
                del gateway[i:i + 2]
                self.assertEqual(plan, self.plan(*extra))

    def test_reconfigure_plan(self):
        plan = launch.build_plan(18780, list("01234567"), False)
        launch.configure_prefill(plan, 768, True)
        launch.configure_prefill(plan, 1024, True)
        self.assertEqual(plan[-1].argv.count("--eta-prefill-budget"), 1)
        self.assertEqual(plan[-1].argv[-1], "1024")
        launch.configure_prefill(plan, 512, False)
        self.assertEqual(plan, launch.build_plan(18780, list("01234567"), False))
        with self.assertRaises(ValueError):
            launch.configure_prefill(plan, 999, False)

    def test_invalid_arguments(self):
        for options in (["--prefill-budget", "999"], ["--eta-prefill", "--smoke"],
                        ["--eta-prefill", "--no-prefill-prefix-aware"],
                        ["--eta-prefill", "--routing-policy", "round_robin"]):
            with self.subTest(options=options):
                result = dry_run(*options)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(options[0], result.stderr.split("error:")[-1])


if __name__ == "__main__":
    unittest.main()
