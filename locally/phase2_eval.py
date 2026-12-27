"""Repeatable Phase 2 simulated evaluation, queue scaling, stress check, and ledger writer.

CRITICAL HONESTY RULE:
Every simulated run is explicitly tagged `execution_mode = "simulated_fake_backend"`.
Simulated runs prove control flow, isolation, queue discipline, crash recovery, and
deterministic tool/checker correctness — NEVER live model accuracy or live VRAM usage.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from locally.checks.sales import verify_sales_summary
from locally.config import AppConfig, build_fake_config
from locally.controller import (
    promote_reviewed_rule,
    run_reasoning_workflow,
)
from locally.inference.base import ChatMessage
from locally.inference.fake import FakeBackend
from locally.metrics import (
    ResourceSampler,
    build_reproducibility_metadata,
    summarize_stage_bottlenecks,
)
from locally.offline_guard import block_python_network
from locally.roles import BoundedObservation
from locally.scheduler import InferenceScheduler, ScheduledTaskSpec
from locally.store import LocallyStore
from locally.tools.sales import (
    SalesInputError,
    SalesLimits,
    SalesRule,
    calculate_sales_summary,
    sha256_file,
)
from locally.transcript import ingest_transcript_to_store, parse_local_transcript


def _fake_config(project_root: Path, *, n_ctx: int = 2048) -> AppConfig:
    return build_fake_config(
        project_root,
        n_ctx=n_ctx,
        n_batch=256,
        n_ubatch=128,
        max_new_tokens=96,
    )


def _sim_responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    sys_txt = messages[0].content
    usr_txt = messages[-1].content
    if "Locally Reviewer role" in sys_txt:
        # Reviewer audits whether proposed plan matches obs-004 or catches conflicting/bad plan.
        if "id=obs-004" in usr_txt and '"group": "Region"' in usr_txt and '"metric": "net"' in usr_txt:
            return (
                json.dumps(
                    {
                        "kind": "review",
                        "verdict": "accept",
                        "field": None,
                        "reason": "Proposed Region/net matches obs-004.",
                    }
                ),
                "stop",
            )
        if "id=obs-prod-gross" in usr_txt and '"group": "Product"' in usr_txt and '"metric": "gross"' in usr_txt:
            return (
                json.dumps(
                    {
                        "kind": "review",
                        "verdict": "accept",
                        "field": None,
                        "reason": "Proposed Product/gross matches obs-prod-gross.",
                    }
                ),
                "stop",
            )
        if "id=obs-ambig" in usr_txt:
            return (
                json.dumps(
                    {
                        "kind": "review",
                        "verdict": "clarify",
                        "field": "metric",
                        "reason": "Transcript does not state whether refunds are deducted.",
                    }
                ),
                "stop",
            )
        return (
            json.dumps(
                {
                    "kind": "review",
                    "verdict": "reject",
                    "field": None,
                    "reason": "Proposed plan unsupported by observations.",
                }
            ),
            "stop",
        )

    # Planner role
    if "id=obs-004" in usr_txt and "subtract refunds" in usr_txt.lower():
        return (
            json.dumps(
                {
                    "kind": "plan",
                    "group": "Region",
                    "metric": "net",
                    "evidence_ids": ["obs-004"],
                }
            ),
            "stop",
        )
    if "id=obs-prod-gross" in usr_txt:
        return (
            json.dumps(
                {
                    "kind": "plan",
                    "group": "Product",
                    "metric": "gross",
                    "evidence_ids": ["obs-prod-gross"],
                }
            ),
            "stop",
        )
    if "id=obs-ambig" in usr_txt:
        # Simulate a planner overconfidently guessing gross on an ambiguous transcript (caught by Reviewer in C!).
        return (
            json.dumps(
                {
                    "kind": "plan",
                    "group": "Region",
                    "metric": "gross",
                    "evidence_ids": ["obs-ambig"],
                }
            ),
            "stop",
        )
    if "regional" in usr_txt.lower():
        return json.dumps({"kind": "clarify", "field": "metric"}), "stop"
    return json.dumps({"kind": "clarify", "field": "group"}), "stop"


def run_large_table_stress_check(
    *,
    num_rows: int = 10_000,
    num_groups: int = 1_000,
    trace_path: Path,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """T13: Verify streaming O(N + G log G) calculation + independent SQLite checker + group cap."""
    sampler = ResourceSampler(interval_ms=50, poll_gpu=False)
    sampler.start("generate_fixture")
    with tempfile.TemporaryDirectory(prefix="locally_p2_stress_") as tmp:
        root = Path(tmp)
        out_root = root / "out"
        out_root.mkdir()
        big_csv = root / "large_sales.csv"

        expected_total_cents = 0
        with big_csv.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("Region,Product,Gross,Refunds\n")
            for i in range(num_rows):
                g_idx = i % num_groups
                gross_c = ((i * 37) % 10_000) + 100
                ref_c = (i * 13) % 250
                expected_total_cents += gross_c - ref_c
                fh.write(
                    f"Region-{g_idx:04d},Prod-{i % 25:02d},"
                    f"{gross_c // 100}.{gross_c % 100:02d},"
                    f"{ref_c // 100}.{ref_c % 100:02d}\n"
                )

        file_bytes = big_csv.stat().st_size
        sampler.mark("calculate")
        t0 = time.perf_counter()
        staged = out_root / "large_summary.csv"
        calc = calculate_sales_summary(
            input_path=big_csv,
            staged_output_path=staged,
            workspace_root=root,
            output_root=out_root,
            rule=SalesRule(group="Region", metric="net"),
        )
        calc_ms = (time.perf_counter() - t0) * 1000.0

        sampler.mark("independent_check")
        t1 = time.perf_counter()
        chk = verify_sales_summary(
            source_path=big_csv,
            staged_path=staged,
            group_field="Region",
            metric="net",
            expected_source_sha256=calc.source_sha256,
        )
        check_ms = (time.perf_counter() - t1) * 1000.0

        # Verify strict cap rejection at default max_groups (5,000) + 1 without silent truncation.
        sampler.mark("group_cap_rejection")
        over_csv = root / "over_groups.csv"
        with over_csv.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write("Region,Product,Gross,Refunds\n")
            for i in range(5_001):
                fh.write(f"G-{i:05d},Pen,1.00,0.00\n")
        cap_rejected = False
        try:
            calculate_sales_summary(
                input_path=over_csv,
                staged_output_path=out_root / "over_out.csv",
                workspace_root=root,
                output_root=out_root,
                rule=SalesRule(group="Region", metric="net"),
                limits=SalesLimits(max_groups=5_000),
            )
        except SalesInputError:
            cap_rejected = True

    sampler.stop("done")
    sampler.write_trace_jsonl(trace_path)
    mem = sampler.summarize()
    return {
        "rows": num_rows,
        "groups": num_groups,
        "file_bytes": file_bytes,
        "calc_ms": round(calc_ms, 2),
        "independent_check_ms": round(check_ms, 2),
        "checker_passed": chk.passed,
        "exact_total_match": (
            calc.total_cents == expected_total_cents
            and chk.expected_total_cents == expected_total_cents
        ),
        "cap_5001_rejected_cleanly": cap_rejected,
        "peak_host_rss_bytes": mem["peak_process_rss_bytes"],
        "swap_growth_bytes": mem["swap_growth_bytes"],
        "trace_ref": _safe_trace_ref(trace_path, project_root) if project_root else trace_path.name,
    }


def run_queue_scaling_sweep(
    *,
    project_root: Path,
    trace_path: Path,
    delay_seconds: float = 0.015,
) -> dict[str, Any]:
    """Run 1, 2, 5, and 10 job sweeps + fixed-total-workload (10 jobs) batch sweep."""
    sampler = ResourceSampler(interval_ms=50, poll_gpu=False)
    sampler.start("queue_scaling_start")
    cfg = _fake_config(project_root)

    variable_depth: list[dict[str, Any]] = []
    for n_jobs in (1, 2, 5, 10):
        sampler.mark(f"depth_{n_jobs}")
        backend = FakeBackend(responder=_sim_responder, delay_seconds=delay_seconds)
        sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=10)
        try:
            sched.ensure_loaded()
            t0 = time.perf_counter()
            futs = [
                sched.submit(
                    ScheduledTaskSpec(
                        task_id=f"d{n_jobs}-job-{i}",
                        workspace_id=f"ws-{i}",
                        role="planner",
                        messages=(
                            ChatMessage(role="system", content="Locally Planner role"),
                            ChatMessage(
                                role="user",
                                content="Goal: Prepare the weekly regional sales report.\n"
                                "id=obs-004: Group by Region, sum Gross, then subtract refunds.",
                            ),
                        ),
                    )
                )
                for i in range(n_jobs)
            ]
            results = [f.result(timeout=15.0) for f in futs]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            waits = [r.queue_wait_ms for r in results]
            execs = [r.execution_ms for r in results]
            completed = sum(1 for r in results if r.status == "completed")
            rpm = (completed / (wall_ms / 60_000.0)) if wall_ms > 0 else 0.0
            variable_depth.append(
                {
                    "jobs": n_jobs,
                    "completed": completed,
                    "failed": n_jobs - completed,
                    "load_count": sched.stats.load_count,
                    "max_simultaneous_active": sched.stats.max_simultaneous_active,
                    "model_calls": sched.stats.generate_count,
                    "reset_count": sched.stats.reset_count,
                    "wall_ms": round(wall_ms, 2),
                    "median_queue_wait_ms": round(statistics.median(waits), 2),
                    "max_queue_wait_ms": round(max(waits), 2),
                    "median_exec_ms": round(statistics.median(execs), 2),
                    "correct_reports_per_minute": round(rpm, 1),
                    "prompt_tokens_total": sum(
                        r.reply.usage.prompt_tokens for r in results if r.reply
                    ),
                    "completion_tokens_total": sum(
                        r.reply.usage.completion_tokens for r in results if r.reply
                    ),
                }
            )
        finally:
            sched.close()

    # Fixed total workload (10 jobs) submitted in batch sizes of 1, 2, 5, and 10
    # to separate queue-depth overhead from extra total work.
    fixed_workload: list[dict[str, Any]] = []
    total_jobs = 10
    for batch_size in (1, 2, 5, 10):
        sampler.mark(f"fixed10_batch_{batch_size}")
        backend = FakeBackend(responder=_sim_responder, delay_seconds=delay_seconds)
        sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=10)
        try:
            sched.ensure_loaded()
            t0 = time.perf_counter()
            all_results = []
            idx = 0
            while idx < total_jobs:
                chunk = min(batch_size, total_jobs - idx)
                futs = [
                    sched.submit(
                        ScheduledTaskSpec(
                            task_id=f"fw-b{batch_size}-job-{idx + j}",
                            workspace_id=f"ws-{idx + j}",
                            role="planner",
                            messages=(
                                ChatMessage(role="system", content="Locally Planner role"),
                                ChatMessage(
                                    role="user",
                                    content="Goal: Prepare the weekly regional sales report.\n"
                                    "id=obs-004: Group by Region, sum Gross, then subtract refunds.",
                                ),
                            ),
                        )
                    )
                    for j in range(chunk)
                ]
                all_results.extend(f.result(timeout=15.0) for f in futs)
                idx += chunk
            wall_ms = (time.perf_counter() - t0) * 1000.0
            waits = [r.queue_wait_ms for r in all_results]
            completed = sum(1 for r in all_results if r.status == "completed")
            fixed_workload.append(
                {
                    "total_jobs": total_jobs,
                    "batch_size": batch_size,
                    "completed": completed,
                    "load_count": sched.stats.load_count,
                    "max_simultaneous_active": sched.stats.max_simultaneous_active,
                    "wall_ms": round(wall_ms, 2),
                    "median_queue_wait_ms": round(statistics.median(waits), 2),
                    "max_queue_wait_ms": round(max(waits), 2),
                    "correct_reports_per_minute": round(
                        (completed / (wall_ms / 60_000.0)) if wall_ms > 0 else 0.0, 1
                    ),
                }
            )
        finally:
            sched.close()

    sampler.stop("queue_scaling_done")
    sampler.write_trace_jsonl(trace_path)
    mem = sampler.summarize()
    return {
        "execution_mode": "simulated_fake_backend",
        "delay_seconds_per_call": delay_seconds,
        "variable_depth": variable_depth,
        "fixed_total_workload_10": fixed_workload,
        "peak_host_rss_bytes": mem["peak_process_rss_bytes"],
        "dedicated_vram_bytes": None,  # Unknown/not applicable for simulated FakeBackend (never report 0)
        "swap_growth_bytes": mem["swap_growth_bytes"],
        "trace_ref": _safe_trace_ref(trace_path, project_root),
    }


def _safe_trace_ref(path: Path, project_root: Path) -> str:
    """Return workspace-relative trace path, or filename if outside repo (never leaking user paths)."""
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return path.name


def run_phase2_simulated_suite(
    *,
    project_root: Path,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full simulated Phase 2 suite (A/B/C/D + scaling + T13 stress) under offline guard."""
    out_dir = (results_dir or (project_root / "results" / "phase2")).resolve()
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    meta = build_reproducibility_metadata(
        project_root=project_root,
        accelerator="cpu",
        sample_interval_ms=50,
    )
    practice_csv = project_root / "fixtures" / "phase2" / "practice_sales.csv"
    replay_csv = project_root / "fixtures" / "phase2" / "replay_sales.csv"
    vtt_path = project_root / "fixtures" / "phase2" / "weekly_sales_tutorial.vtt"
    json_obs_path = project_root / "fixtures" / "phase2" / "transcript_obs004.json"

    practice_digest = sha256_file(practice_csv)
    replay_digest = sha256_file(replay_csv)

    ledger_rows: list[dict[str, Any]] = []
    bc_trace_path = traces_dir / f"phase2-sim-abcd-{meta['run_id']}.jsonl"
    scaling_trace_path = traces_dir / f"phase2-sim-scaling-{meta['run_id']}.jsonl"
    stress_trace_path = traces_dir / f"phase2-stress-t13-{meta['run_id']}.jsonl"
    bc_trace_ref = _safe_trace_ref(bc_trace_path, project_root)

    sampler = ResourceSampler(interval_ms=50, poll_gpu=False)
    sampler.start("phase2_sim_abcd")

    with block_python_network():
        with tempfile.TemporaryDirectory(prefix="locally_p2_eval_") as tmp:
            work_root = Path(tmp)
            db_path = work_root / "phase2.sqlite3"
            artifact_root = work_root / "artifacts"
            artifact_root.mkdir()
            store = LocallyStore(db_path)

            # Parse both WebVTT and annotated JSON transcripts to exercise Day 6-7 ingestion.
            parsed_vtt = parse_local_transcript(
                transcript_path=vtt_path, workspace_root=project_root / "fixtures"
            )
            parsed_json = parse_local_transcript(
                transcript_path=json_obs_path,
                workspace_root=project_root / "fixtures",
                trust_annotations=True,
            )
            ingest_transcript_to_store(store=store, workspace_id="ws-eval", parsed=parsed_vtt)
            ingest_transcript_to_store(store=store, workspace_id="ws-eval", parsed=parsed_json)

            obs_004 = parsed_json.observations
            obs_prod_gross = (
                BoundedObservation(
                    obs_id="obs-prod-gross",
                    start_ms=1000,
                    end_ms=4000,
                    text="Group by Product and report gross sales before refunds.",
                    annotated_group="Product",
                    annotated_metric="gross",
                ),
            )
            obs_ambig = (
                BoundedObservation(
                    obs_id="obs-ambig",
                    start_ms=1000,
                    end_ms=4000,
                    text="Show the weekly regional sales numbers.",
                    annotated_group="Region",
                    annotated_metric=None,
                ),
            )

            backend = FakeBackend(responder=_sim_responder, delay_seconds=0.005)
            sched = InferenceScheduler(backend=backend, config=_fake_config(project_root))
            bc_stats: dict[str, Any] = {}

            try:
                # Condition A: Goal only, no evidence -> must clarify metric ("Should I deduct refunds from sales?")
                sampler.mark("condition_A")
                t0 = time.perf_counter()
                out_a = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-eval",
                    request_key="sim-A-1",
                    goal="Prepare the weekly regional sales report.",
                    observations=[],
                    input_path=practice_csv,
                    workspace_root=project_root / "fixtures",
                    output_root=artifact_root,
                    enable_reviewer=False,
                )
                a_ms = (time.perf_counter() - t0) * 1000.0
                ledger_rows.append(
                    {
                        "run_id": out_a.run_id,
                        "condition": "A",
                        "execution_mode": "simulated_fake_backend",
                        "fixture_digest": practice_digest,
                        "model_profile": "fake-P1-2048",
                        "role": "planner",
                        "queue_wait_ms": 0.0,
                        "total_ms": round(a_ms, 2),
                        "model_calls": out_a.model_calls,
                        "expected_status": "needs_input",
                        "actual_status": out_a.status,
                        "correct": (out_a.status == "needs_input" and out_a.clarify_field == "metric"),
                        "trace_ref": bc_trace_ref,
                    }
                )

                # Alternating B/C comparison across 3 cases:
                # Case 1 (valid Region/net): B then C
                # Case 2 (valid Product/gross): C then B
                # Case 3 (ambiguous transcript where planner overconfidently guesses gross): B then C
                bc_cases = [
                    ("case1_region_net", "Prepare the weekly regional sales report.", obs_004, "completed", ("B", "C")),
                    ("case2_product_gross", "Prepare the weekly product gross report.", obs_prod_gross, "completed", ("C", "B")),
                    ("case3_ambiguous_metric", "Prepare the weekly regional sales report.", obs_ambig, "needs_input", ("B", "C")),
                ]
                for cname, goal, obs_set, exp_status, order in bc_cases:
                    for cond in order:
                        sampler.mark(f"condition_{cond}_{cname}")
                        enable_rev = cond == "C"
                        t0 = time.perf_counter()
                        out = run_reasoning_workflow(
                            store=store,
                            scheduler=sched,
                            workspace_id="ws-eval",
                            request_key=f"sim-{cond}-{cname}",
                            goal=goal,
                            observations=obs_set,
                            input_path=practice_csv,
                            workspace_root=project_root / "fixtures",
                            output_root=artifact_root,
                            enable_reviewer=enable_rev,
                            # For case3_ambiguous_metric, allow testing Reviewer catch when evidence has group only.
                            require_evidence=(cname != "case3_ambiguous_metric"),
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        ledger_rows.append(
                            {
                                "run_id": out.run_id,
                                "case": cname,
                                "condition": cond,
                                "execution_mode": "simulated_fake_backend",
                                "fixture_digest": practice_digest,
                                "model_profile": "fake-P1-2048",
                                "role": "planner+reviewer" if enable_rev else "planner",
                                "total_ms": round(dt_ms, 2),
                                "stage_timings_ms": out.stage_timings_ms,
                                "model_calls": out.model_calls,
                                "expected_status": exp_status,
                                "actual_status": out.status,
                                "correct": (out.status == exp_status),
                                "wrong_published_report": (
                                    exp_status != "completed" and out.status == "completed"
                                ),
                                "trace_ref": bc_trace_ref,
                            }
                        )
                bc_stats = dataclasses.asdict(sched.stats)
            finally:
                sched.close()
                bc_stats["close_count"] = sched.stats.close_count

            # Condition D: Promote reviewed rule & execute REAL fresh-process OS restart replay!
            sampler.mark("condition_D_promote_and_restart")
            verified, _, _ = promote_reviewed_rule(
                store=store,
                workspace_id="ws-eval",
                skill_id="weekly_sales_report",
                rule=SalesRule(group="Region", metric="net"),
                source_digest=parsed_json.source_digest,
                evidence_ids=["obs-004"],
                origin_label="human_reviewed_fixture",
                practice_input_path=practice_csv,
                workspace_root=project_root / "fixtures",
                output_root=artifact_root,
                approval_actor="akil-fixture-signoff",
                expected_change_counter=0,
                request_key="sim-D-practice",
            )
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "locally",
                    "replay",
                    "--db",
                    str(db_path),
                    "--workspace",
                    "ws-eval",
                    "--workspace-root",
                    str(project_root / "fixtures"),
                    "--output-root",
                    str(artifact_root),
                    "--skill",
                    "weekly_sales_report",
                    "--revision",
                    str(verified.revision),
                    "--input",
                    str(replay_csv),
                    "--request-key",
                    "sim-D-fresh-restart-1",
                ],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                check=False,
            )
            d_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                raise RuntimeError(f"Fresh-process replay failed: {proc.stderr}\n{proc.stdout}")
            replay_payload = json.loads(proc.stdout)
            restart_receipt = replay_payload["receipt"]
            (out_dir / "restart_receipt.json").write_text(
                json.dumps(restart_receipt, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            ledger_rows.append(
                {
                    "run_id": replay_payload["run_id"],
                    "condition": "D",
                    "execution_mode": "deterministic_fresh_process_replay",
                    "fixture_digest": replay_digest,
                    "model_profile": "none_inference_disabled",
                    "role": "replay",
                    "total_ms": round(d_ms, 2),
                    "model_calls": replay_payload["model_calls"],
                    "expected_status": "completed",
                    "actual_status": replay_payload["status"],
                    "correct": (
                        replay_payload["status"] == "completed"
                        and replay_payload["model_calls"] == 0
                        and restart_receipt["total_formatted"] == "14.50"
                        and restart_receipt["row_count"] == 3
                        and restart_receipt["group_count"] == 2
                    ),
                    "trace_ref": bc_trace_ref,
                }
            )

        sampler.stop("phase2_sim_done")
        sampler.write_trace_jsonl(bc_trace_path)
        abcd_mem = sampler.summarize()

        # Queue scaling sweep + T13 stress check (still inside block_python_network!).
        scaling = run_queue_scaling_sweep(
            project_root=project_root, trace_path=scaling_trace_path
        )
        stress = run_large_table_stress_check(
            trace_path=stress_trace_path, project_root=project_root
        )

    # Write results/phase2/runs.jsonl (one record per request).
    runs_jsonl_path = out_dir / "runs.jsonl"
    with runs_jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in ledger_rows:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "metadata": meta,
        "execution_mode": "simulated_fake_backend_plus_real_deterministic_replay",
        "python_socket_guard_blocked_zero_calls": True,
        "transcript_vtt_summary": {
            "source_digest": parsed_vtt.source_digest,
            "modality": parsed_vtt.modality,
            "missing_modalities": list(parsed_vtt.missing_modalities),
            "observation_count": len(parsed_vtt.observations),
        },
        "abcd_scheduler_stats": bc_stats,
        "abcd_memory": {
            "peak_host_rss_bytes": abcd_mem["peak_process_rss_bytes"],
            "dedicated_vram_bytes": None,
            "swap_growth_bytes": abcd_mem["swap_growth_bytes"],
        },
        "ledger_row_count": len(ledger_rows),
        "stage_bottlenecks": summarize_stage_bottlenecks(
            [r["stage_timings_ms"] for r in ledger_rows if r.get("stage_timings_ms")]
        ),
        "restart_receipt": restart_receipt,
        "scaling": scaling,
        "stress_t13": stress,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
