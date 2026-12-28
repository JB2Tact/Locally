"""Phase 5 Milestone 5.5 failing-first tests: opt-in --live-headroom & --dynamic-ctx CLI integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from locally.__main__ import build_parser
from locally.phase4_eval import run_phase4_evaluation

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE_120 = REPO_ROOT / "fixtures" / "phase4" / "cases_120.jsonl"


class TestPhase5CliAndIntegration(unittest.TestCase):
    def test_1_cli_parser_defaults_preserve_phase4_and_accept_phase5_opt_in_flags(self) -> None:
        parser = build_parser()

        args_default = parser.parse_args(["phase4-eval", "--mode", "fake"])
        self.assertFalse(args_default.live_headroom)
        self.assertFalse(args_default.dynamic_ctx)
        self.assertIsNone(args_default.idle_shrink_seconds)

        args_p5 = parser.parse_args([
            "phase4-eval",
            "--mode",
            "fake",
            "--live-headroom",
            "--dynamic-ctx",
            "--idle-shrink-seconds",
            "2.5",
            "--arms",
            "C",
            "--limit",
            "3",
        ])
        self.assertTrue(args_p5.live_headroom)
        self.assertTrue(args_p5.dynamic_ctx)
        self.assertAlmostEqual(args_p5.idle_shrink_seconds, 2.5)

    def test_2_phase4_eval_runs_with_live_headroom_and_dynamic_ctx_opt_in(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_phase4_evaluation(
                project_root=REPO_ROOT,
                suite_path=SUITE_120,
                results_dir=Path(tmp),
                mode="fake",
                arms=("C",),
                limit=3,
                live_headroom=True,
                dynamic_ctx=True,
                idle_shrink_seconds=2.0,
            )
            p5 = summary.get("phase5_runtime")
            self.assertIsNotNone(p5)
            self.assertTrue(p5["live_headroom_enabled"])
            self.assertTrue(p5["dynamic_ctx_enabled"])
            self.assertEqual(p5["load_count"], 1)
            self.assertGreaterEqual(p5["headroom_probe_count"], 1)
            self.assertEqual(p5["headroom_pause_count"], 0)
            self.assertEqual(summary["arms"]["C"]["attempted"], 3)
            self.assertEqual(summary["arms"]["C"]["runtime_errors"], 0)
            self.assertEqual(summary["arms"]["C"]["wrong_published_reports"], 0)


if __name__ == "__main__":
    unittest.main()
