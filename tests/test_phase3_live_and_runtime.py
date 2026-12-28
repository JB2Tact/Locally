"""Phase 3 Slice 3F regressions: unified live execution (D02/R8), quote attribution (R9), runtime honesty (R10), and stage timings (D12)."""

from __future__ import annotations

import dataclasses
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Sequence
from unittest import mock

from locally.config import build_fake_config
from locally.controller import WorkflowOutcome, run_reasoning_workflow
from locally.errors import AcceleratorError
from locally.inference.base import ChatMessage
from locally.inference.embedded import EmbeddedLlamaBackend
from locally.inference.fake import FakeBackend
from locally.roles import BoundedObservation, PlannerClarify, PlannerPlan
from locally.scheduler import InferenceScheduler
from locally.store import LocallyStore

REPO_ROOT = Path(__file__).resolve().parent.parent
PRACTICE_CSV = REPO_ROOT / "fixtures" / "phase2" / "practice_sales.csv"


class TestPhase3LiveAndRuntime(unittest.TestCase):
    def test_r9_quote_attribution_per_observation_negation_and_runtime_error_distinction(self) -> None:
        from locally.phase2_live import _run_live_quote_planner

        # 1. Quote present only in obs-002 must NOT attach obs-001 blindly.
        # 2. Negated phrase ("Do not deduct refunds") must NOT ground metric="net".
        def _responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
            sys_prompt = messages[0].content.lower()
            user_prompt = messages[1].content.lower()
            if "negated-case" in user_prompt:
                if "grouping dimension" in sys_prompt:
                    return json.dumps({"quote": "by Region", "group": "Region"}), "stop"
                # Model tries to quote "deduct refunds" out of "Do not deduct refunds"!
                return json.dumps({"quote": "deduct refunds", "metric": "net"}), "stop"
            if "grouping dimension" in sys_prompt:
                return json.dumps({"quote": "group by Product", "group": "Product"}), "stop"
            return json.dumps({"quote": "subtract refunds", "metric": "net"}), "stop"

        sched = InferenceScheduler(backend=FakeBackend(responder=_responder), config=build_fake_config(REPO_ROOT))
        try:
            obs = [
                BoundedObservation(
                    obs_id="obs-001",
                    start_ms=0,
                    end_ms=2000,
                    text="Welcome to the weekly meeting.",
                ),
                BoundedObservation(
                    obs_id="obs-002",
                    start_ms=2500,
                    end_ms=6000,
                    text="Please group by Product and subtract refunds for net sales.",
                ),
            ]
            res = _run_live_quote_planner(
                scheduler=sched,
                workspace_id="ws-r9",
                run_tag="r9-attr",
                goal="Prepare the weekly sales report.",
                observations=obs,
            )
            self.assertEqual(res.status, "ok")
            self.assertIsInstance(res.decision, PlannerPlan)
            assert isinstance(res.decision, PlannerPlan)
            # Only obs-002 matched the grounded quotes — obs-001 must NOT be attached.
            self.assertEqual(res.decision.evidence_ids, ("obs-002",))

            # Negated quote inside "Do not deduct refunds" must NOT ground metric="net".
            obs_neg = [
                BoundedObservation(
                    obs_id="obs-neg",
                    start_ms=0,
                    end_ms=3000,
                    text="Group sales by Region. Do not deduct refunds.",
                )
            ]
            res_neg = _run_live_quote_planner(
                scheduler=sched,
                workspace_id="ws-r9",
                run_tag="r9-neg",
                goal="negated-case: Prepare the weekly report.",
                observations=obs_neg,
            )
            self.assertEqual(res_neg.status, "ok")
            self.assertIsInstance(res_neg.decision, PlannerClarify)
            assert isinstance(res_neg.decision, PlannerClarify)
            self.assertEqual(res_neg.decision.field, "metric")
        finally:
            sched.close()

        # 3. Runtime error in planner must be flagged as status="failed", NOT user clarification.
        def _failing_responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
            raise RuntimeError("simulated native failure")

        sched_fail = InferenceScheduler(
            backend=FakeBackend(responder=_failing_responder), config=build_fake_config(REPO_ROOT)
        )
        try:
            res_err = _run_live_quote_planner(
                scheduler=sched_fail,
                workspace_id="ws-r9",
                run_tag="r9-err",
                goal="Prepare the weekly regional sales report.",
                observations=[],
            )
            self.assertEqual(res_err.status, "failed")
            self.assertIsNone(res_err.decision)
        finally:
            sched_fail.close()

    def test_r8_unified_live_experiment_routes_through_controller_and_scores_errors_separately(self) -> None:
        from locally.phase2_live import run_phase2_live_experiment, score_live_case_outcome

        # Score check: runtime error on a non_publish case MUST score correct=False!
        runtime_err_outcome = WorkflowOutcome(
            run_id="run-err",
            status="rejected",
            reason="Planner runtime error: simulated failure",
            model_calls=0,
            runtime_error=True,
        )
        scored_err = score_live_case_outcome(
            case={"id": "L07", "category": "ambiguous_missing_metric", "expected_status": "non_publish", "expected_rule": None},
            outcome=runtime_err_outcome,
        )
        self.assertTrue(scored_err["runtime_error"])
        self.assertFalse(scored_err["correct"])

        # End-to-end unified live runner with FakeBackend:
        # Must call controller.run_reasoning_workflow, never clobber results_dir root files,
        # record stage_timings_ms (D12), and report platform-truthful execution_mode.
        def _smart_live_fake(messages: Sequence[ChatMessage]) -> tuple[str, str]:
            sys_p = messages[0].content.lower()
            usr_p = messages[1].content
            low = usr_p.lower()
            if "independent reviewer" in sys_p:
                return json.dumps(
                    {"kind": "review", "verdict": "accept", "field": None, "reason": "Verified."}
                ), "stop"
            if "grouping dimension" in sys_p:
                has_reg = any(w in low for w in ("region", "regional"))
                has_prod = "product" in low
                if has_reg and has_prod:
                    return json.dumps({"quote": None, "group": None}), "stop"
                if has_reg:
                    q = "Region" if "Region" in usr_p else ("region" if "region" in usr_p else "regional")
                    return json.dumps({"quote": q, "group": "Region"}), "stop"
                if has_prod:
                    q = "Product" if "Product" in usr_p else "product"
                    return json.dumps({"quote": q, "group": "Product"}), "stop"
                return json.dumps({"quote": None, "group": None}), "stop"
            # Metric prompt
            has_gross = any(p in low for p in ("before deducting", "prior to refunds", "before refunds"))
            has_net = any(p in low for p in ("subtract refunds", "deduct refunds", "after refunds", "less refunds"))
            if has_gross and has_net:
                return json.dumps({"quote": None, "metric": None}), "stop"
            if has_gross:
                for cand in ("before deducting any refunds", "prior to refunds", "before refunds"):
                    if cand in low:
                        return json.dumps({"quote": cand, "metric": "gross"}), "stop"
            if has_net:
                for cand in ("subtract refunds", "deduct refunds", "after refunds", "less refunds"):
                    if cand in low:
                        return json.dumps({"quote": cand, "metric": "net"}), "stop"
            return json.dumps({"quote": None, "metric": None}), "stop"

        with tempfile.TemporaryDirectory() as tmp:
            res_root = Path(tmp) / "results_live"
            res_root.mkdir()
            # Plant sentinel files at root to verify non-clobbering per-run subdirectory!
            sentinel_runs = res_root / "live_runs.jsonl"
            sentinel_summary = res_root / "live_summary.json"
            sentinel_runs.write_text("DO_NOT_OVERWRITE\n", encoding="utf-8")
            sentinel_summary.write_text('{"sentinel": true}\n', encoding="utf-8")

            with mock.patch(
                "locally.phase2_live.run_reasoning_workflow", wraps=run_reasoning_workflow
            ) as ctrl_spy:
                summary = run_phase2_live_experiment(
                    project_root=REPO_ROOT,
                    results_dir=res_root,
                    config_path=None,
                    backend_factory=lambda: FakeBackend(responder=_smart_live_fake),
                    run_scaling=False,
                    run_condition_d=False,
                )
                # Condition A (1) + 12 cases * 2 conditions (B, C) = 25 controller calls!
                self.assertEqual(ctrl_spy.call_count, 25)

            # Root tracked files must remain completely untouched!
            self.assertEqual(sentinel_runs.read_text(encoding="utf-8"), "DO_NOT_OVERWRITE\n")
            self.assertEqual(sentinel_summary.read_text(encoding="utf-8"), '{"sentinel": true}\n')

            # Output lives inside a unique per-run subdirectory.
            run_dir = Path(summary["run_dir"])
            self.assertTrue(run_dir.is_dir())
            self.assertNotEqual(run_dir.resolve(), res_root.resolve())
            self.assertTrue((run_dir / "live_runs.jsonl").is_file())
            self.assertTrue((run_dir / "live_summary.json").is_file())

            # Execution mode must NOT lie as live_windows_cuda when running FakeBackend on macOS/etc.
            self.assertNotEqual(summary["execution_mode"], "live_windows_cuda")
            self.assertEqual(summary["condition_A"]["correct"], 1)
            self.assertEqual(summary["condition_B"]["correct"], 12)
            self.assertEqual(summary["condition_C"]["correct"], 12)
            self.assertEqual(summary["condition_B"]["wrong_published_reports"], 0)
            self.assertEqual(summary["condition_C"]["wrong_published_reports"], 0)

            rows = [
                json.loads(ln)
                for ln in (run_dir / "live_runs.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(all("stage_timings_ms" in r for r in rows))
            self.assertTrue(all("runtime_error" in r for r in rows))
            self.assertTrue(all(r["verified_published"] for r in rows if r["actual_status"] == "completed"))

    def test_r10_embedded_runtime_metadata_honesty(self) -> None:
        # Mock llama_cpp so we can test EmbeddedLlamaBackend.load() without native wheels.
        base_cfg = build_fake_config(REPO_ROOT, n_ctx=2048)
        cfg_metal = dataclasses.replace(
            base_cfg,
            model=dataclasses.replace(base_cfg.model, accelerator="metal", n_gpu_layers=-1, backend="embedded"),
        )

        # Case 1: Capability bit True, NO backend token in sys_info, NO model_params ->
        # must NOT falsely claim gpu_offload_confirmed=True or echo requested_n_gpu_layers as observed!
        fake_mod = types.ModuleType("llama_cpp")
        fake_mod.__version__ = "0.3.99-mock"
        fake_mod.llama_supports_gpu_offload = lambda: True  # type: ignore[attr-defined]
        fake_mod.llama_print_system_info = lambda: b"CPU : NEON = 1"  # type: ignore[attr-defined]

        class _UnobservedLlama:
            def __init__(self, **kwargs):
                self._n_ctx = kwargs["n_ctx"]
                self.n_batch = kwargs["n_batch"]
                self.n_ubatch = kwargs["n_ubatch"]
                self.n_threads = kwargs.get("n_threads")

            def n_ctx(self):
                return self._n_ctx

            def set_cache(self, cache):
                pass

            def close(self):
                pass

        fake_mod.Llama = _UnobservedLlama  # type: ignore[attr-defined]

        fake_asset = mock.MagicMock()
        fake_asset.model_path = REPO_ROOT / "models" / "fake.gguf"
        fake_asset.actual_sha256 = "0" * 64
        fake_asset.entry.model_id = "Qwen3-4B-Instruct-2507"
        fake_asset.entry.quantization = "Q4_K_M"
        fake_asset.entry.chat_template = "qwen3-chatml"
        fake_asset.entry.architecture = None

        with mock.patch.dict(sys.modules, {"llama_cpp": fake_mod}), mock.patch(
            "locally.inference.embedded.verify_model_asset", return_value=fake_asset
        ):
            backend = EmbeddedLlamaBackend()
            info = backend.load(cfg_metal)
            try:
                self.assertFalse(info.gpu_offload_confirmed)
                self.assertIsNone(info.effective_n_gpu_layers)
                self.assertEqual(info.gpu_offload_evidence, "capability_only_unconfirmed")
            finally:
                backend.close()

        # Case 2: Observed model_params.n_gpu_layers == 0 when GPU accelerator requested ->
        # must raise AcceleratorError instead of silently running on CPU!
        class _ZeroLayerLlama(_UnobservedLlama):
            model_params = types.SimpleNamespace(n_gpu_layers=0)

        fake_mod.Llama = _ZeroLayerLlama  # type: ignore[attr-defined]
        fake_mod.llama_print_system_info = lambda: b"METAL : available"  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"llama_cpp": fake_mod}), mock.patch(
            "locally.inference.embedded.verify_model_asset", return_value=fake_asset
        ):
            backend2 = EmbeddedLlamaBackend()
            with self.assertRaises(AcceleratorError):
                backend2.load(cfg_metal)

        # Case 3: Observed model_params.n_gpu_layers == 99 AND METAL in sys_info ->
        # confirmed=True with observed effective_n_gpu_layers=99!
        class _VerifiedMetalLlama(_UnobservedLlama):
            model_params = types.SimpleNamespace(n_gpu_layers=99)

        fake_mod.Llama = _VerifiedMetalLlama  # type: ignore[attr-defined]
        with mock.patch.dict(sys.modules, {"llama_cpp": fake_mod}), mock.patch(
            "locally.inference.embedded.verify_model_asset", return_value=fake_asset
        ):
            backend3 = EmbeddedLlamaBackend()
            info3 = backend3.load(cfg_metal)
            try:
                self.assertTrue(info3.gpu_offload_confirmed)
                self.assertEqual(info3.effective_n_gpu_layers, 99)
                self.assertEqual(info3.gpu_offload_evidence, "runtime_model_params_verified")
            finally:
                backend3.close()

    def test_d08_grow_only_dynamic_ctx_sizing_and_d12_stage_bottleneck_summary(self) -> None:
        from locally.errors import ContextOverflowError
        from locally.metrics import summarize_stage_bottlenecks
        from locally.scheduler import ScheduledTaskSpec

        # Start at small 512 context with dynamic_ctx_sizing=True up to max_ctx=2048.
        cfg_small = build_fake_config(REPO_ROOT, n_ctx=512, n_batch=256, n_ubatch=128)
        backend = FakeBackend()
        sched = InferenceScheduler(
            backend=backend,
            config=cfg_small,
            dynamic_ctx_sizing=True,
            prefer_context_resize=False,
            min_ctx=256,
            max_ctx=2048,
        )
        try:
            # 1. Small prompt (~20 tokens + 96 output = 116 <= 512): no reload beyond initial load.
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="d08-small",
                    workspace_id="ws-d08",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short prompt"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")
            self.assertEqual(sched.stats.load_count, 1)
            self.assertEqual(sched.stats.context_grow_count, 0)
            self.assertEqual(sched.stats.active_n_ctx, 512)

            # 2. Larger prompt (~600 tokens + 96 output = ~700 -> 256-aligned 768): grows ONCE cleanly!
            med_text = "word " * 600
            r2 = sched.submit(
                ScheduledTaskSpec(
                    task_id="d08-grow",
                    workspace_id="ws-d08",
                    role="planner",
                    messages=(ChatMessage(role="user", content=med_text),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r2.status, "completed")
            self.assertEqual(sched.stats.load_count, 2)
            self.assertEqual(sched.stats.context_grow_count, 1)
            self.assertEqual(sched.stats.active_n_ctx % 256, 0)
            self.assertGreaterEqual(sched.stats.active_n_ctx, 768)
            grown_ctx = sched.stats.active_n_ctx

            # 3. Subsequent small prompt reuses grown_ctx (grow-only, zero thrashing!).
            r3 = sched.submit(
                ScheduledTaskSpec(
                    task_id="d08-reuse",
                    workspace_id="ws-d08",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short again"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r3.status, "completed")
            self.assertEqual(sched.stats.load_count, 2)
            self.assertEqual(sched.stats.context_grow_count, 1)
            self.assertEqual(sched.stats.active_n_ctx, grown_ctx)

            # 4. Prompt exceeding max_ctx=2048 fails cleanly with ContextOverflowError and NO extra load.
            huge_text = "word " * 2500
            r4 = sched.submit(
                ScheduledTaskSpec(
                    task_id="d08-overflow",
                    workspace_id="ws-d08",
                    role="planner",
                    messages=(ChatMessage(role="user", content=huge_text),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r4.status, "failed")
            self.assertIsInstance(r4.error, ContextOverflowError)
            self.assertEqual(sched.stats.load_count, 2)
        finally:
            sched.close()

        # D12 bottleneck aggregation check.
        bneck = summarize_stage_bottlenecks(
            [
                {"snapshot_ms": 2.0, "planner_ms": 120.0, "calculation_ms": 5.0, "checker_ms": 4.0, "total_ms": 135.0},
                {"snapshot_ms": 3.0, "planner_ms": 140.0, "calculation_ms": 6.0, "checker_ms": 5.0, "total_ms": 160.0},
            ]
        )
        self.assertEqual(bneck["dominant_stage"], "planner_ms")
        self.assertEqual(bneck["samples"], 2)
        self.assertGreater(bneck["stages"]["planner_ms"]["pct_of_total"], 80.0)


if __name__ == "__main__":
    unittest.main()
