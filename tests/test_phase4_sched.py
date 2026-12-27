"""Phase 4 Section 3 scheduling, logical-role, soak, and alternating P0/P1 benchmark tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from locally.inference.base import ChatMessage
from locally.inference.fake import FakeBackend

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sched_fake_responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    """Deterministic FakeBackend responder echoing bounded JSON grounded in the prompt."""
    usr = messages[-1].content
    # Echo role marker if present so workspace isolation tests can verify zero cross-role leakage.
    marker = "default"
    for tok in usr.split():
        if tok.startswith("ROLE_TOKEN_"):
            marker = tok.strip(".,;:")
            break
    if "Product" in usr or "product" in usr:
        return json.dumps({"group": "Product", "quote": "Product", "marker": marker}), "stop"
    return json.dumps({"group": "Region", "quote": "Region", "marker": marker}), "stop"


class TestPhase4SchedulingAndMemoryBenchmarks(unittest.TestCase):
    def test_all_five_phase4_section3_experiments_end_to_end_fake(self) -> None:
        from locally.phase4_sched import (
            StopConditions,
            jains_fairness_index,
            run_phase4_scheduling_suite,
        )

        # Fairness sanity check: identical shares -> 1.0, skewed -> < 1.0.
        self.assertAlmostEqual(jains_fairness_index([5, 5, 5, 5]), 1.0, places=6)
        self.assertLess(jains_fairness_index([10, 0, 0, 0]), 0.3)

        with tempfile.TemporaryDirectory() as tmp:
            res_parent = Path(tmp) / "p4_sched"
            res_parent.mkdir()
            sentinel = res_parent / "phase4_sched_summary.json"
            sentinel.write_text('{"keep": true}\n', encoding="utf-8")

            summary = run_phase4_scheduling_suite(
                project_root=REPO_ROOT,
                results_dir=res_parent,
                mode="fake",
                experiments=("idle", "queue", "roles", "soak", "scale"),
                idle_rounds=3,
                idle_warm_requests=2,
                queue_depths=(1, 2, 5, 10),
                queue_total_tasks=10,
                role_counts=(1, 2, 5, 10),
                roles_total_tasks=10,
                soak_tasks=100,
                scale_role_counts=(50, 100),
                stop_conditions=StopConditions(max_swap_growth_bytes=512 * 1024 * 1024),
                backend_factory=lambda: FakeBackend(
                    responder=_sched_fake_responder, delay_seconds=0.0005
                ),
            )

            # Sentinel untouched; unique per-run output created.
            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"keep": true}\n')
            run_dir = Path(summary["run_dir"])
            self.assertTrue((run_dir / "phase4_sched_summary.json").is_file())
            self.assertFalse(summary["stopped_early"])

            # 1. Alternating P0 / P1 idle rounds (>= 3 rounds => >= 6 alternating sessions).
            idle = summary["experiments"]["idle"]
            self.assertEqual(idle["rounds"], 3)
            self.assertEqual(len(idle["sessions"]), 6)
            self.assertEqual([s["profile"] for s in idle["sessions"]], ["P0", "P1", "P0", "P1", "P0", "P1"])
            self.assertIn("P0", idle["by_profile"])
            self.assertIn("P1", idle["by_profile"])

            # 2. Queue scaling across 1, 2, 5, 10 + explicit burst overflow backpressure check.
            queue = summary["experiments"]["queue"]
            self.assertEqual([r["depth"] for r in queue["depths"]], [1, 2, 5, 10])
            for r in queue["depths"]:
                self.assertEqual(r["load_count"], 1)
                self.assertEqual(r["max_simultaneous_active"], 1)
                self.assertEqual(r["failures"], 0)
                self.assertEqual(r["completed"], 10)
            self.assertGreater(queue["burst_overflow"]["overflow_rejections"], 0)
            self.assertEqual(queue["burst_overflow"]["max_simultaneous_active"], 1)

            # 3. Logical roles 1, 2, 5, 10: single loaded model, zero isolation violations, bounded bytes/role.
            roles = summary["experiments"]["roles"]
            self.assertEqual([r["role_count"] for r in roles["runs"]], [1, 2, 5, 10])
            for r in roles["runs"]:
                self.assertEqual(r["load_count"], 1)
                self.assertEqual(r["max_simultaneous_active"], 1)
                self.assertEqual(r["isolation_violations"], 0)
                self.assertGreaterEqual(r["bytes_per_role_record"], 0)
                if r["role_count"] > 1:
                    self.assertGreaterEqual(r["reset_count"], r["role_count"] - 1)

            # 4. 100-task soak: bounded retained history, open FD tracking, zero failures, clean close.
            soak = summary["experiments"]["soak"]
            self.assertEqual(soak["target_tasks"], 100)
            self.assertEqual(soak["completed"], 100)
            self.assertEqual(soak["failures"], 0)
            self.assertLessEqual(soak["retained_task_count"], soak["max_retained_history"])
            self.assertEqual(soak["load_count"], 1)
            self.assertEqual(soak["max_simultaneous_active"], 1)
            self.assertEqual(soak["close_count"], 1)
            self.assertIsNotNone(soak["open_fds_start"])
            self.assertIsNotNone(soak["open_fds_end"])

            # 5. Simulated 50 and 100 logical role scale: high fairness, bounded retention, 0 unresolved futures.
            scale = summary["experiments"]["scale"]
            self.assertEqual([r["role_count"] for r in scale["runs"]], [50, 100])
            for r in scale["runs"]:
                self.assertEqual(r["max_simultaneous_active"], 1)
                self.assertEqual(r["unresolved_futures"], 0)
                self.assertLessEqual(r["retained_task_count"], r["max_retained_history"])
                self.assertGreaterEqual(r["jains_fairness"], 0.95)
                self.assertEqual(r["isolation_violations"], 0)

    def test_soak_stop_condition_halts_early_on_queue_wait_breach(self) -> None:
        from locally.phase4_sched import StopConditions, run_phase4_scheduling_suite

        with tempfile.TemporaryDirectory() as tmp:
            summary = run_phase4_scheduling_suite(
                project_root=REPO_ROOT,
                results_dir=Path(tmp),
                mode="fake",
                experiments=("soak",),
                soak_tasks=40,
                stop_conditions=StopConditions(max_queue_wait_ms=0.001),
                backend_factory=lambda: FakeBackend(
                    responder=_sched_fake_responder, delay_seconds=0.01
                ),
            )
            self.assertTrue(summary["stopped_early"])
            self.assertIn("queue wait", str(summary["stop_reason"]).lower())
            self.assertLess(summary["experiments"]["soak"]["completed"], 40)


if __name__ == "__main__":
    unittest.main()
