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

    def test_soak_measures_fd_baseline_after_ensure_loaded(self) -> None:
        """One-time backend init handles (e.g. Windows CUDA/cuBLAS load) must not trip max_fd_growth,
        while true per-task handle leaks during the soak must still halt early."""
        from unittest import mock

        from locally.phase4_sched import StopConditions, run_phase4_scheduling_suite

        fake_fds = {"count": 274}

        class _InitHandleBackend(FakeBackend):
            def load(self, config):  # type: ignore[override]
                res = super().load(config)
                fake_fds["count"] += 115  # Simulate one-time CUDA/cuBLAS static handles
                return res

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("locally.phase4_sched.count_open_fds", side_effect=lambda: fake_fds["count"]),
        ):
            summary = run_phase4_scheduling_suite(
                project_root=REPO_ROOT,
                results_dir=Path(tmp) / "init_only",
                mode="fake",
                experiments=("soak",),
                soak_tasks=10,
                stop_conditions=StopConditions(max_fd_growth=64),
                backend_factory=lambda: _InitHandleBackend(
                    responder=_sched_fake_responder, delay_seconds=0.0005
                ),
            )
            self.assertFalse(summary["stopped_early"], summary.get("stop_reason"))
            soak = summary["experiments"]["soak"]
            self.assertEqual(soak["completed"], 10)
            self.assertEqual(soak["open_fds_start"], 389)
            self.assertEqual(soak["fd_growth"], 0)

        # True per-task handle leak after load must still trigger stop_conditions.max_fd_growth.
        leak_fds = {"count": 300}

        class _LeakingBackend(FakeBackend):
            def generate(self, messages, **kwargs):  # type: ignore[override]
                leak_fds["count"] += 15
                return super().generate(messages, **kwargs)

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch("locally.phase4_sched.count_open_fds", side_effect=lambda: leak_fds["count"]),
        ):
            leak_summary = run_phase4_scheduling_suite(
                project_root=REPO_ROOT,
                results_dir=Path(tmp) / "real_leak",
                mode="fake",
                experiments=("soak",),
                soak_tasks=20,
                stop_conditions=StopConditions(max_fd_growth=64),
                backend_factory=lambda: _LeakingBackend(
                    responder=_sched_fake_responder, delay_seconds=0.0005
                ),
            )
            self.assertTrue(leak_summary["stopped_early"])
            self.assertIn("fd growth", str(leak_summary["stop_reason"]).lower())
            self.assertLess(leak_summary["experiments"]["soak"]["completed"], 20)

    def test_unknown_swap_measurement_remains_none_not_zero(self) -> None:
        """Bug #6 regression: unavailable swap telemetry must stay None, never coerced to 0."""
        from unittest import mock

        from locally.metrics import ResourceSampler
        from locally.phase4_sched import run_phase4_scheduling_suite

        orig_summarize = ResourceSampler.summarize

        def _summarize_no_swap(self_sampler):
            res = orig_summarize(self_sampler)
            res["swap_growth_bytes"] = None
            return res

        with (
            tempfile.TemporaryDirectory() as tmp,
            mock.patch.object(ResourceSampler, "summarize", autospec=True, side_effect=_summarize_no_swap),
        ):
            summary = run_phase4_scheduling_suite(
                project_root=REPO_ROOT,
                results_dir=Path(tmp),
                mode="fake",
                experiments=("idle", "queue", "roles", "soak"),
                idle_rounds=1,
                idle_warm_requests=1,
                queue_depths=(1,),
                queue_total_tasks=2,
                role_counts=(1,),
                roles_total_tasks=2,
                soak_tasks=4,
                backend_factory=lambda: FakeBackend(
                    responder=_sched_fake_responder, delay_seconds=0.0005
                ),
            )
            self.assertFalse(summary["stopped_early"])
            for sess in summary["experiments"]["idle"]["sessions"]:
                self.assertIsNone(sess["swap_growth_bytes"])
            self.assertIsNone(summary["experiments"]["queue"]["swap_growth_bytes"])
            self.assertIsNone(summary["experiments"]["roles"]["swap_growth_bytes"])
            self.assertIsNone(summary["experiments"]["soak"]["swap_growth_bytes"])


if __name__ == "__main__":
    unittest.main()
