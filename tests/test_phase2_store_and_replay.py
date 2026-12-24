"""Phase 2 SQLite store, safe publication, restart replay, concurrency, and recovery tests (T06–T08)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from locally.controller import promote_reviewed_rule, replay_verified_skill
from locally.store import LocallyStore, StoreConflictError
from locally.tools.sales import SalesRule, sha256_file

REPO_ROOT = Path(__file__).resolve().parent.parent
PRACTICE_CSV = REPO_ROOT / "fixtures" / "phase2" / "practice_sales.csv"
REPLAY_CSV = REPO_ROOT / "fixtures" / "phase2" / "replay_sales.csv"
TRANSCRIPT_JSON = REPO_ROOT / "fixtures" / "phase2" / "transcript_obs004.json"


class TestPhase2StoreAndRestartReplay(unittest.TestCase):
    def test_t06_real_fresh_process_restart_replay_and_safe_failures(self) -> None:
        """Promote a reviewed fixture rule, then replay in a brand-new OS process with zero model/transcript."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "state" / "locally.sqlite3"
            out_root = root / "output"
            out_root.mkdir()
            store = LocallyStore(db_path)

            src_digest = sha256_file(TRANSCRIPT_JSON)
            obs_data = json.loads(TRANSCRIPT_JSON.read_text(encoding="utf-8"))["observations"][0]
            store.record_observation(
                workspace_id="ws-demo",
                source_digest=src_digest,
                obs_id=obs_data["obs_id"],
                start_ms=obs_data["start_ms"],
                end_ms=obs_data["end_ms"],
                channel=obs_data["channel"],
                evidence_ref=obs_data["evidence_ref"],
                text_excerpt=obs_data["text"],
            )

            verified, active, practice_out = promote_reviewed_rule(
                store=store,
                workspace_id="ws-demo",
                skill_id="weekly_sales_report",
                rule=SalesRule(group="Region", metric="net"),
                source_digest=src_digest,
                evidence_ids=["obs-004"],
                origin_label="human_reviewed_fixture",
                practice_input_path=PRACTICE_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                approval_actor="akil-review-fixture",
                expected_change_counter=0,
                request_key="practice-rev-1",
            )
            self.assertEqual(verified.state, "verified")
            self.assertEqual(verified.revision, 1)
            self.assertEqual(active.active_revision, 1)
            self.assertEqual(practice_out.status, "completed")
            self.assertEqual(practice_out.receipt["total_formatted"], "23.00")

            # Verified revision must be immutable at the SQLite trigger layer!
            conn = sqlite3.connect(str(db_path))
            try:
                with self.assertRaises(sqlite3.IntegrityError):
                    conn.execute(
                        "UPDATE skill_revisions SET metric = 'gross' WHERE skill_id = 'weekly_sales_report'"
                    )
            finally:
                conn.close()

            # Launch a brand-new OS process with NO model, NO config, NO transcript.
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "locally",
                    "replay",
                    "--db",
                    str(db_path),
                    "--workspace",
                    "ws-demo",
                    "--workspace-root",
                    str(REPO_ROOT / "fixtures"),
                    "--output-root",
                    str(out_root),
                    "--skill",
                    "weekly_sales_report",
                    "--revision",
                    "1",
                    "--input",
                    str(REPLAY_CSV),
                    "--request-key",
                    "fresh-restart-replay-1",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr={proc.stderr}\nstdout={proc.stdout}")
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["model_calls"], 0)
            receipt = payload["receipt"]
            self.assertEqual(receipt["total_formatted"], "14.50")
            self.assertEqual(receipt["row_count"], 3)
            self.assertEqual(receipt["group_count"], 2)
            self.assertEqual(receipt["model_calls"], 0)
            published_csv = Path(payload["published_path"]).read_text(encoding="utf-8")
            self.assertEqual(
                published_csv,
                "Region,Amount,RowCount\nNorth,10.00,2\nSouth,4.50,1\n",
            )

            # Safe Failure 1: Missing Refunds column -> invalid_input, no receipt, valid skill untouched.
            missing_ref_csv = root / "missing_refunds.csv"
            missing_ref_csv.write_text("Region,Product,Gross\nNorth,Book,10.00\n", encoding="utf-8")
            bad1 = replay_verified_skill(
                store=store,
                workspace_id="ws-demo",
                skill_id="weekly_sales_report",
                revision=1,
                input_path=missing_ref_csv,
                workspace_root=root,
                output_root=out_root,
                request_key="fail-missing-refunds",
            )
            self.assertEqual(bad1.status, "invalid_input")
            self.assertIsNone(store.get_completed_receipt(bad1.run_id))

            # Safe Failure 2: Deliberately altered staged output -> quarantined & rejected, no receipt.
            def tamper(staged: Path) -> None:
                staged.write_text("Region,Amount,RowCount\nNorth,10.01,2\nSouth,4.50,1\n", encoding="utf-8")

            bad2 = replay_verified_skill(
                store=store,
                workspace_id="ws-demo",
                skill_id="weekly_sales_report",
                revision=1,
                input_path=REPLAY_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="fail-tampered-staged",
                tamper_staged_hook=tamper,
            )
            self.assertEqual(bad2.status, "rejected")
            self.assertIsNone(store.get_completed_receipt(bad2.run_id))
            self.assertTrue((out_root / "quarantine" / bad2.run_id / "summary.csv").is_file())

            # Safe Failure 3: Incompatible schema version -> rejected.
            bad3 = replay_verified_skill(
                store=store,
                workspace_id="ws-demo",
                skill_id="weekly_sales_report",
                revision=1,
                input_path=REPLAY_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="fail-schema-mismatch",
                expected_schema_version="phase2.v99",
            )
            self.assertEqual(bad3.status, "rejected")

            # Safe Failure 4: Explicit conflicting goal blocks reuse.
            bad4 = replay_verified_skill(
                store=store,
                workspace_id="ws-demo",
                skill_id="weekly_sales_report",
                revision=1,
                input_path=REPLAY_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="fail-goal-conflict",
                goal="Show gross sales before refunds by region.",
            )
            self.assertEqual(bad4.status, "rejected")

            # Safe Failure 5: Retired revision rejected.
            retired = store.retire_skill_revision(
                workspace_id="ws-demo", skill_id="weekly_sales_report", revision=1
            )
            self.assertEqual(retired.state, "retired")
            bad5 = replay_verified_skill(
                store=store,
                workspace_id="ws-demo",
                skill_id="weekly_sales_report",
                revision=1,
                input_path=REPLAY_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="fail-retired",
            )
            self.assertEqual(bad5.status, "rejected")
            self.assertIsNone(store.get_completed_receipt(bad5.run_id))

    def test_t07_idempotency_and_20_rounds_concurrent_skill_races(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "idem.sqlite3"
            out_root = root / "out"
            out_root.mkdir()
            store = LocallyStore(db_path)

            verified, _, _ = promote_reviewed_rule(
                store=store,
                workspace_id="ws-race",
                skill_id="sales",
                rule=SalesRule(group="Region", metric="net"),
                source_digest="src-1",
                evidence_ids=["obs-1"],
                origin_label="fixture",
                practice_input_path=PRACTICE_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                approval_actor="reviewer",
                expected_change_counter=0,
                request_key="init-practice",
            )
            # Identical retry returns prior result without republishing.
            r1 = replay_verified_skill(
                store=store,
                workspace_id="ws-race",
                skill_id="sales",
                revision=verified.revision,
                input_path=REPLAY_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="idem-key-1",
            )
            r2 = replay_verified_skill(
                store=store,
                workspace_id="ws-race",
                skill_id="sales",
                revision=verified.revision,
                input_path=REPLAY_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="idem-key-1",
            )
            self.assertEqual(r1.status, "completed")
            self.assertEqual(r2.status, "completed")
            self.assertEqual(r1.run_id, r2.run_id)
            self.assertEqual(r2.reason, "idempotent_existing_result")

            # Same request_key with different input -> conflict!
            r3 = replay_verified_skill(
                store=store,
                workspace_id="ws-race",
                skill_id="sales",
                revision=verified.revision,
                input_path=PRACTICE_CSV,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                request_key="idem-key-1",
            )
            self.assertEqual(r3.status, "conflict")

            # 20 disposable rounds: race 2 first-creates AND 8 stale updates.
            for rnd in range(20):
                rdb = root / f"race_{rnd}.sqlite3"
                rstore = LocallyStore(rdb)
                # Pre-create two practiced drafts for the first-create race.
                d1 = rstore.create_draft_skill(
                    workspace_id="ws", skill_id="sk", group_field="Region", metric="net",
                    schema_version="phase2.v1", tool_version="sales.v1",
                    source_digest="s", evidence_ids=["obs-1"], origin_label="test",
                )
                d2 = rstore.create_draft_skill(
                    workspace_id="ws", skill_id="sk", group_field="Product", metric="gross",
                    schema_version="phase2.v1", tool_version="sales.v1",
                    source_digest="s", evidence_ids=["obs-2"], origin_label="test",
                )
                rstore.mark_skill_practiced(
                    workspace_id="ws", skill_id="sk", revision=d1.revision,
                    practice_digest="pd1", practice_receipt_id="pr1",
                )
                rstore.mark_skill_practiced(
                    workspace_id="ws", skill_id="sk", revision=d2.revision,
                    practice_digest="pd2", practice_receipt_id="pr2",
                )

                barrier2 = threading.Barrier(2)

                def try_first(rev: int) -> str:
                    barrier2.wait()
                    try:
                        rstore.promote_skill_revision(
                            workspace_id="ws", skill_id="sk", revision=rev,
                            approval_actor="tester", expected_change_counter=0,
                        )
                        return "ok"
                    except StoreConflictError:
                        return "conflict"

                with ThreadPoolExecutor(max_workers=2) as pool:
                    first_results = list(pool.map(try_first, [d1.revision, d2.revision]))
                self.assertEqual(first_results.count("ok"), 1)
                self.assertEqual(first_results.count("conflict"), 1)

                # Now race 8 concurrent writers all claiming expected_change_counter=1.
                revs = []
                for idx in range(8):
                    dr = rstore.create_draft_skill(
                        workspace_id="ws", skill_id="sk", group_field="Region", metric="gross",
                        schema_version="phase2.v1", tool_version="sales.v1",
                        source_digest="s", evidence_ids=[f"obs-u{idx}"], origin_label="test",
                    )
                    rstore.mark_skill_practiced(
                        workspace_id="ws", skill_id="sk", revision=dr.revision,
                        practice_digest=f"pd-{idx}", practice_receipt_id=f"pr-{idx}",
                    )
                    revs.append(dr.revision)

                barrier8 = threading.Barrier(8)

                def try_update(rev: int) -> str:
                    barrier8.wait()
                    try:
                        rstore.promote_skill_revision(
                            workspace_id="ws", skill_id="sk", revision=rev,
                            approval_actor="tester", expected_change_counter=1,
                        )
                        return "ok"
                    except StoreConflictError:
                        return "conflict"

                with ThreadPoolExecutor(max_workers=8) as pool:
                    upd_results = list(pool.map(try_update, revs))
                self.assertEqual(upd_results.count("ok"), 1)
                self.assertEqual(upd_results.count("conflict"), 7)
                active = rstore.get_active_skill(workspace_id="ws", skill_id="sk")
                self.assertIsNotNone(active)
                self.assertEqual(active.change_counter, 2)
                # Losers stayed 'practiced' (not lost and not falsely verified).
                unpromoted = [
                    rstore.get_skill_revision(workspace_id="ws", skill_id="sk", revision=r)
                    for r in revs
                ]
                self.assertEqual(sum(1 for u in unpromoted if u.state == "verified"), 1)
                self.assertEqual(sum(1 for u in unpromoted if u.state == "practiced"), 7)

    def test_t08_crash_recovery_before_and_after_rename_and_quarantine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "recover.sqlite3"
            out_root = root / "out"
            out_root.mkdir()
            store = LocallyStore(db_path)

            # Case 1: Crash AFTER prepared commit, BEFORE rename.
            run1, _ = store.create_or_get_run(
                workspace_id="ws", request_key="crash-before-rename",
                request_fingerprint="fp1", input_digest="in1",
            )
            st1 = out_root / "staging" / run1.run_id / "summary.csv"
            st1.parent.mkdir(parents=True)
            st1.write_text("Region,Amount,RowCount\nNorth,10.00,2\n", encoding="utf-8")
            dig1 = sha256_file(st1)
            store.prepare_publication(
                run_id=run1.run_id,
                staged_path=st1,
                staged_digest=dig1,
                published_path=out_root / "published" / run1.run_id / "summary.csv",
                receipt_path=out_root / "published" / run1.run_id / "receipt.json",
                total_cents=1000,
                row_count=2,
                group_count=1,
                model_calls=0,
            )
            # Reader must NOT see prepared run before reconciliation!
            self.assertIsNone(store.get_completed_receipt(run1.run_id))

            # Case 2: Crash AFTER rename, BEFORE DB commit.
            run2, _ = store.create_or_get_run(
                workspace_id="ws", request_key="crash-after-rename",
                request_fingerprint="fp2", input_digest="in2",
            )
            st2 = out_root / "staging" / run2.run_id / "summary.csv"
            st2.parent.mkdir(parents=True)
            st2.write_text("Region,Amount,RowCount\nSouth,4.50,1\n", encoding="utf-8")
            dig2 = sha256_file(st2)
            store.prepare_publication(
                run_id=run2.run_id,
                staged_path=st2,
                staged_digest=dig2,
                published_path=out_root / "published" / run2.run_id / "summary.csv",
                receipt_path=out_root / "published" / run2.run_id / "receipt.json",
                total_cents=450,
                row_count=1,
                group_count=1,
                model_calls=0,
            )
            store.finalize_publication(run_id=run2.run_id, stop_after_rename_for_test=True)
            self.assertIsNone(store.get_completed_receipt(run2.run_id))

            # Case 3: Corrupted staged file before reconciliation -> quarantined!
            run3, _ = store.create_or_get_run(
                workspace_id="ws", request_key="crash-corrupt-staged",
                request_fingerprint="fp3", input_digest="in3",
            )
            st3 = out_root / "staging" / run3.run_id / "summary.csv"
            st3.parent.mkdir(parents=True)
            st3.write_text("Region,Amount,RowCount\nEast,8.00,1\n", encoding="utf-8")
            dig3 = sha256_file(st3)
            store.prepare_publication(
                run_id=run3.run_id,
                staged_path=st3,
                staged_digest=dig3,
                published_path=out_root / "published" / run3.run_id / "summary.csv",
                receipt_path=out_root / "published" / run3.run_id / "receipt.json",
                total_cents=800,
                row_count=1,
                group_count=1,
                model_calls=0,
            )
            # Corrupt staged bytes after prepare!
            st3.write_text("Region,Amount,RowCount\nEast,999.00,1\n", encoding="utf-8")

            # Restart reconciliation!
            report = store.reconcile_on_startup(quarantine_root=out_root / "quarantine")
            self.assertEqual(report.completed_from_staged, (run1.run_id,))
            self.assertEqual(report.completed_from_published, (run2.run_id,))
            self.assertEqual(report.quarantined, (run3.run_id,))

            self.assertIsNotNone(store.get_completed_receipt(run1.run_id))
            self.assertIsNotNone(store.get_completed_receipt(run2.run_id))
            self.assertIsNone(store.get_completed_receipt(run3.run_id))
            self.assertTrue((out_root / "quarantine" / run3.run_id / "summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
