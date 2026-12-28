"""Phase 5 Milestone 5.3 failing-first tests: StageMemoryCoordinator + shrink-before-stage + untrusted OCR D14 flow."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from locally.config import build_fake_config
from locally.controller import (
    UserConfirmation,
    promote_reviewed_rule,
    replay_verified_skill,
    run_reasoning_workflow,
)
from locally.errors import ResourceLimitError
from locally.experiments.video_frames import VideoLimits, extract_video_frame_observations
from locally.headroom import StageMemoryCoordinator
from locally.inference.base import ChatMessage
from locally.inference.fake import FakeBackend
from locally.phase2_live import _run_live_quote_planner
from locally.scheduler import HeadroomSnapshot, InferenceScheduler, ScheduledTaskSpec
from locally.store import LocallyStore
from locally.tools.sales import SalesRule, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
PRACTICE_CSV = REPO_ROOT / "fixtures" / "phase2" / "practice_sales.csv"
REPLAY_CSV = REPO_ROOT / "fixtures" / "phase2" / "replay_sales.csv"


def _ocr_quote_responder(messages):
    sys_p = messages[0].content.lower()
    user_text = messages[-1].content
    low = user_text.lower()
    if "grouping dimension" in sys_p:
        if "region" in low:
            return '{"quote": "Region", "group": "Region"}', "stop"
        return '{"quote": null, "group": null}', "stop"
    if "deduct refunds" in low or "net sales" in low:
        return '{"quote": "DEDUCT REFUNDS", "metric": "net"}', "stop"
    if "before refunds" in low or "gross sales" in low:
        return '{"quote": "BEFORE REFUNDS", "metric": "gross"}', "stop"
    return '{"quote": null, "metric": null}', "stop"


class TestPhase5StageReservationsAndOCR(unittest.TestCase):
    def test_1_stage_coordinator_tracks_and_releases_reservations_even_on_error(self) -> None:
        coord = StageMemoryCoordinator(
            headroom_provider=lambda force_refresh=False: HeadroomSnapshot(
                host_available_bytes=4_000_000_000,
                gpu_free_bytes=8_000_000_000,
                sustained_paging=False,
            ),
            safety_margin_bytes=256_000_000,
        )
        self.assertEqual(coord.reserved_bytes, 0)
        with coord.reserve_stage("video_ocr", required_host_bytes=64_000_000) as grant:
            self.assertEqual(grant.stage_name, "video_ocr")
            self.assertEqual(grant.reserved_host_bytes, 64_000_000)
            self.assertFalse(grant.triggered_context_shrink)
            self.assertEqual(coord.reserved_bytes, 64_000_000)
        self.assertEqual(coord.reserved_bytes, 0)

        # Reservation MUST release cleanly even if the stage raises an exception.
        with self.assertRaises(RuntimeError):
            with coord.reserve_stage("video_ocr", required_host_bytes=32_000_000):
                self.assertEqual(coord.reserved_bytes, 32_000_000)
                raise RuntimeError("boom inside stage")
        self.assertEqual(coord.reserved_bytes, 0)

    def test_2_tight_headroom_triggers_weight_preserving_context_shrink_before_stage(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        backend = FakeBackend()
        sched = InferenceScheduler(
            backend=backend,
            config=cfg,
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=4096,
            context_tiers=(1024, 2048, 4096),
        )
        try:
            # First grow scheduler context to 4096.
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="grow-before-ocr",
                    workspace_id="ws-stage",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")
            self.assertEqual(sched.stats.active_n_ctx, 4096)
            self.assertEqual(sched.stats.load_count, 1)

            # Simulate host headroom that is tight while ctx==4096, then opens up after shrink to 1024.
            def _dynamic_headroom(force_refresh: bool = False) -> HeadroomSnapshot:
                if sched.stats.active_n_ctx > 1024:
                    return HeadroomSnapshot(host_available_bytes=280_000_000, gpu_free_bytes=None)
                return HeadroomSnapshot(host_available_bytes=900_000_000, gpu_free_bytes=None)

            coord = StageMemoryCoordinator(
                headroom_provider=_dynamic_headroom,
                scheduler=sched,
                safety_margin_bytes=256_000_000,
            )
            with coord.reserve_stage("video_ocr", required_host_bytes=64_000_000) as grant:
                self.assertTrue(grant.triggered_context_shrink)
                self.assertEqual(sched.stats.active_n_ctx, 1024)
                self.assertEqual(sched.stats.load_count, 1)  # ZERO weight reload!
                self.assertEqual(sched.stats.context_shrink_count, 1)
                self.assertEqual(coord.reserved_bytes, 64_000_000)
            self.assertEqual(coord.reserved_bytes, 0)
        finally:
            sched.close()

    def test_3_fail_closed_when_headroom_insufficient_or_sustained_paging(self) -> None:
        coord_low = StageMemoryCoordinator(
            headroom_provider=lambda force_refresh=False: HeadroomSnapshot(
                host_available_bytes=100_000_000,
                gpu_free_bytes=None,
                sustained_paging=False,
            ),
            safety_margin_bytes=256_000_000,
        )
        with self.assertRaises(ResourceLimitError):
            with coord_low.reserve_stage("video_ocr", required_host_bytes=64_000_000):
                pass
        self.assertEqual(coord_low.reserved_bytes, 0)

        coord_paging = StageMemoryCoordinator(
            headroom_provider=lambda force_refresh=False: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=None,
                sustained_paging=True,
            ),
            safety_margin_bytes=256_000_000,
        )
        with self.assertRaises(ResourceLimitError):
            with coord_paging.reserve_stage("video_ocr", required_host_bytes=64_000_000):
                pass
        self.assertEqual(coord_paging.reserved_bytes, 0)

    def test_4_end_to_end_bounded_video_ocr_with_reservation_and_d14_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "out"
            out_root.mkdir()
            fake_mp4 = root / "synthetic_board.mp4"
            fake_mp4.write_bytes(b"synthetic-mp4-header-bytes")

            # Portable synthetic frame decoder + OCR runner (zero external binary requirement).
            frame_a = bytes([250] * (64 * 36 * 3))
            frame_b = bytes([20] * (64 * 36 * 3))

            def _fake_decode(path: Path, limits: VideoLimits):
                return 2.0, [(0.0, frame_a), (1.0, frame_a), (2.0, frame_b)]

            ocr_texts = iter(["TITLE SLIDE", "METRIC RULE: DEDUCT REFUNDS"])

            def _fake_ocr(rgb: bytes, width: int, height: int, timeout: float) -> str:
                return next(ocr_texts)

            coord = StageMemoryCoordinator(
                headroom_provider=lambda force_refresh=False: HeadroomSnapshot(
                    host_available_bytes=4_000_000_000,
                    gpu_free_bytes=8_000_000_000,
                ),
                safety_margin_bytes=256_000_000,
            )

            extracted = extract_video_frame_observations(
                video_path=fake_mp4,
                workspace_root=root,
                workspace_id="ws-p5-ocr",
                limits=VideoLimits(target_width=64, target_height=36, max_frames=5),
                reservation_coordinator=coord,
                frame_decoder=_fake_decode,
                ocr_runner=_fake_ocr,
            )
            self.assertEqual(coord.reserved_bytes, 0)  # cleanly released after extraction
            self.assertEqual(extracted.frames_decoded, 3)
            self.assertEqual(extracted.frames_retained, 2)  # duplicate frame_a deduplicated!
            self.assertTrue(all(not o.annotation_trusted for o in extracted.observations))

            store = LocallyStore(root / "p5_ocr.sqlite3")
            sched = InferenceScheduler(
                backend=FakeBackend(responder=_ocr_quote_responder),
                config=build_fake_config(REPO_ROOT),
            )
            try:
                csv_digest = sha256_file(PRACTICE_CSV)

                def _planner_fn(scheduler, workspace_id, run_id, goal, observations):
                    return _run_live_quote_planner(
                        scheduler=scheduler,
                        workspace_id=workspace_id,
                        run_tag=run_id,
                        goal=goal,
                        observations=observations,
                    )

                # 1. Without UserConfirmation: D14 MUST pause with needs_confirmation & publish NO report!
                res_pause = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-p5-ocr",
                    request_key="p5-ocr-pause",
                    goal="Summarize sales by Region using the rule on the whiteboard slide.",
                    observations=extracted.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                )
                self.assertEqual(res_pause.status, "needs_confirmation")
                self.assertEqual(res_pause.confirmation_required_fields, ("metric",))
                self.assertIsNone(res_pause.published_path)

                # 2. With explicit UserConfirmation matching the proposed rule -> verified delivery!
                res_ok = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-p5-ocr",
                    request_key="p5-ocr-confirm",
                    goal="Summarize sales by Region using the rule on the whiteboard slide.",
                    observations=extracted.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                    user_confirmation=UserConfirmation(
                        approved=True,
                        actor="akil-kanwar",
                        rule=SalesRule(group="Region", metric="net"),
                        workspace_id="ws-p5-ocr",
                        input_digest=csv_digest,
                        untrusted_fields=("metric",),
                        evidence_ids=tuple(res_pause.planner_decision.evidence_ids),
                    ),
                )
                self.assertEqual(res_ok.status, "completed")
                self.assertIsNotNone(res_ok.published_path)
                self.assertTrue(res_ok.published_path.exists())
                self.assertEqual(res_ok.rule.metric, "net")
                self.assertEqual(res_ok.receipt["total_formatted"], "23.00")

                # After explicit confirmation, promote the approved procedure and replay
                # it on a different CSV with zero model calls (Arm D).
                for obs in extracted.observations:
                    store.record_observation(
                        workspace_id="ws-p5-ocr",
                        source_digest=csv_digest,
                        obs_id=obs.obs_id,
                        start_ms=obs.start_ms,
                        end_ms=obs.end_ms,
                        channel="visual_ocr",
                        evidence_ref=obs.obs_id,
                        text_excerpt=obs.text,
                    )
                verified, _active, practice = promote_reviewed_rule(
                    store=store,
                    workspace_id="ws-p5-ocr",
                    skill_id="weekly_sales_summary",
                    rule=SalesRule(group="Region", metric="net"),
                    source_digest=csv_digest,
                    evidence_ids=list(res_pause.planner_decision.evidence_ids),
                    origin_label="user_confirmed_rule",
                    practice_input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    approval_actor="akil-kanwar",
                    expected_change_counter=0,
                    request_key="p5-ocr-practice",
                )
                self.assertEqual(practice.status, "completed")
                replay = replay_verified_skill(
                    store=store,
                    workspace_id="ws-p5-ocr",
                    skill_id="weekly_sales_summary",
                    revision=verified.revision,
                    input_path=REPLAY_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    request_key="p5-ocr-replay",
                    goal="Prepare the weekly regional sales report.",
                )
                self.assertEqual(replay.status, "completed")
                self.assertEqual(replay.model_calls, 0)
                self.assertEqual(replay.receipt["total_formatted"], "14.50")
            finally:
                sched.close()


if __name__ == "__main__":
    unittest.main()
