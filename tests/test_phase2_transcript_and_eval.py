"""Phase 2 transcript parsing (Days 6-7), offline guard (T12), and stress/eval suite tests (T13)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from locally.controller import promote_reviewed_rule, replay_verified_skill
from locally.errors import AssetError
from locally.inference.base import ChatMessage
from locally.inference.fake import FakeBackend
from locally.offline_guard import block_python_network
from locally.phase2_eval import _fake_config, run_large_table_stress_check, run_phase2_simulated_suite
from locally.scheduler import InferenceScheduler, ScheduledTaskSpec
from locally.store import LocallyStore
from locally.tools.sales import SalesRule
from locally.transcript import (
    TranscriptError,
    TranscriptLimits,
    ingest_transcript_to_store,
    parse_local_transcript,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VTT_FIXTURE = REPO_ROOT / "fixtures" / "phase2" / "weekly_sales_tutorial.vtt"
SRT_FIXTURE = REPO_ROOT / "fixtures" / "phase2" / "weekly_sales_tutorial.srt"
JSON_FIXTURE = REPO_ROOT / "fixtures" / "phase2" / "transcript_obs004.json"
PRACTICE_CSV = REPO_ROOT / "fixtures" / "phase2" / "practice_sales.csv"
REPLAY_CSV = REPO_ROOT / "fixtures" / "phase2" / "replay_sales.csv"


class TestPhase2TranscriptAndEval(unittest.TestCase):
    def test_parse_vtt_srt_and_json_with_explicit_missing_modalities(self) -> None:
        p_vtt = parse_local_transcript(transcript_path=VTT_FIXTURE, workspace_root=REPO_ROOT / "fixtures")
        self.assertEqual(p_vtt.format_kind, "vtt")
        self.assertEqual(p_vtt.modality, "transcript_only")
        self.assertEqual(p_vtt.missing_modalities, ("video", "audio"))
        self.assertEqual(len(p_vtt.observations), 3)
        obs4 = next(o for o in p_vtt.observations if o.obs_id == "obs-004")
        self.assertEqual((obs4.start_ms, obs4.end_ms), (4000, 9000))
        self.assertIn("subtract refunds", obs4.text.lower())
        self.assertEqual(p_vtt.evidence_refs["obs-004"], "weekly_sales_tutorial#00:04-00:09")

        p_srt = parse_local_transcript(transcript_path=SRT_FIXTURE, workspace_root=REPO_ROOT / "fixtures")
        self.assertEqual(p_srt.format_kind, "srt")
        self.assertEqual(len(p_srt.observations), 3)
        self.assertEqual((p_srt.observations[1].start_ms, p_srt.observations[1].end_ms), (4000, 9000))

        p_json = parse_local_transcript(transcript_path=JSON_FIXTURE, workspace_root=REPO_ROOT / "fixtures")
        self.assertEqual(p_json.format_kind, "json")
        self.assertEqual(p_json.observations[0].obs_id, "obs-004")
        self.assertEqual(p_json.observations[0].annotated_group, "Region")
        self.assertEqual(p_json.observations[0].annotated_metric, "net")
        self.assertFalse(p_json.observations[0].annotation_trusted)

        with tempfile.TemporaryDirectory() as tmp:
            store = LocallyStore(Path(tmp) / "obs.sqlite3")
            inserted = ingest_transcript_to_store(store=store, workspace_id="ws-t", parsed=p_vtt)
            self.assertEqual(inserted, 3)
            stored = store.list_observations(workspace_id="ws-t", source_digest=p_vtt.source_digest)
            self.assertEqual(len(stored), 3)

    def test_transcript_validation_bounds_and_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing WEBVTT header
            bad_vtt = root / "bad.vtt"
            bad_vtt.write_text("00:00:01.000 --> 00:00:02.000\nHello\n", encoding="utf-8")
            with self.assertRaises(TranscriptError):
                parse_local_transcript(transcript_path=bad_vtt, workspace_root=root)

            # Reversed timestamps (end < start)
            rev_srt = root / "rev.srt"
            rev_srt.write_text("1\n00:00:09,000 --> 00:00:04,000\nBad time\n", encoding="utf-8")
            with self.assertRaises(TranscriptError):
                parse_local_transcript(transcript_path=rev_srt, workspace_root=root)

            # Exceeds segment count cap
            with self.assertRaises(TranscriptError):
                parse_local_transcript(
                    transcript_path=VTT_FIXTURE,
                    workspace_root=REPO_ROOT / "fixtures",
                    limits=TranscriptLimits(max_segments=2),
                )

            # UNC path rejected
            with self.assertRaises(AssetError):
                parse_local_transcript(
                    transcript_path=Path(r"\\server\share\notes.vtt"),
                    workspace_root=root,
                )

    def test_t12_zero_python_network_across_success_missing_cancel_and_replay(self) -> None:
        with block_python_network():
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out_root = root / "out"
                out_root.mkdir()
                store = LocallyStore(root / "net.sqlite3")

                # 1. Success promotion + 2. Replay
                store.record_observation(
                    workspace_id="ws-net",
                    source_digest="d1",
                    obs_id="obs-004",
                    start_ms=4000,
                    end_ms=9000,
                    channel="transcript",
                    evidence_ref="net#00:04-00:09",
                    text_excerpt="Group by Region, sum Gross, then subtract refunds.",
                )
                verified, _, _ = promote_reviewed_rule(
                    store=store,
                    workspace_id="ws-net",
                    skill_id="sales",
                    rule=SalesRule(group="Region", metric="net"),
                    source_digest="d1",
                    evidence_ids=["obs-004"],
                    origin_label="fixture",
                    practice_input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    approval_actor="tester",
                    expected_change_counter=0,
                    request_key="net-prac",
                )
                rep = replay_verified_skill(
                    store=store,
                    workspace_id="ws-net",
                    skill_id="sales",
                    revision=verified.revision,
                    input_path=REPLAY_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    request_key="net-replay",
                )
                self.assertEqual(rep.status, "completed")

                # 3. Missing asset
                miss = replay_verified_skill(
                    store=store,
                    workspace_id="ws-net",
                    skill_id="sales",
                    revision=verified.revision,
                    input_path=root / "does_not_exist.csv",
                    workspace_root=root,
                    output_root=out_root,
                    request_key="net-missing",
                )
                self.assertEqual(miss.status, "invalid_input")

                # 4. Cancellation through scheduler shutdown
                backend = FakeBackend(delay_seconds=0.05)
                sched = InferenceScheduler(backend=backend, config=_fake_config(REPO_ROOT))
                try:
                    f1 = sched.submit(
                        ScheduledTaskSpec(
                            task_id="c1", workspace_id="ws-net", role="planner",
                            messages=(ChatMessage(role="user", content="hi"),),
                        )
                    )
                    f2 = sched.submit(
                        ScheduledTaskSpec(
                            task_id="c2", workspace_id="ws-net", role="planner",
                            messages=(ChatMessage(role="user", content="hi"),),
                        )
                    )
                    sched.cancel("c2")
                    self.assertEqual(f2.result(timeout=2.0).status, "cancelled")
                    f1.result(timeout=2.0)
                finally:
                    sched.close()

    def test_t13_large_table_stress_and_group_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trace_file = Path(tmp) / "stress.jsonl"
            res = run_large_table_stress_check(
                num_rows=2_500,
                num_groups=500,
                trace_path=trace_file,
            )
            self.assertTrue(res["checker_passed"])
            self.assertTrue(res["exact_total_match"])
            self.assertTrue(res["cap_5001_rejected_cleanly"])
            self.assertTrue(trace_file.is_file())

    def test_phase2_simulated_suite_writes_ledger_and_restart_receipt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "phase2_out"
            summary = run_phase2_simulated_suite(project_root=REPO_ROOT, results_dir=out_dir)
            self.assertEqual(summary["restart_receipt"]["total_formatted"], "14.50")
            self.assertEqual(summary["restart_receipt"]["model_calls"], 0)
            self.assertTrue(summary["stress_t13"]["checker_passed"])
            self.assertTrue(summary["stress_t13"]["cap_5001_rejected_cleanly"])
            self.assertTrue((out_dir / "runs.jsonl").is_file())
            self.assertTrue((out_dir / "restart_receipt.json").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertEqual(summary["abcd_scheduler_stats"]["load_count"], 1)
            self.assertEqual(summary["abcd_scheduler_stats"]["max_simultaneous_active"], 1)


if __name__ == "__main__":
    unittest.main()
