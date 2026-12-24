"""Live RTX 3060 Phase 2 experiment runner: A/B/C/D comparison + live queue scaling + P1 vs P0.

Uses one shared EmbeddedLlamaBackend (Qwen3-4B-Instruct-2507 Q4_K_M) behind InferenceScheduler
with the EXP6b two-call quote-grounded Planner and a fresh isolated GBNF Reviewer role.
Every live record is tagged `execution_mode = "live_windows_cuda"` and logged to
`results/phase2/live_runs.jsonl` with real host RSS and nvidia-smi VRAM traces.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from locally.checks.sales import verify_sales_summary
from locally.config import AppConfig, load_config
from locally.controller import promote_reviewed_rule
from locally.errors import OutputValidationError
from locally.inference.base import ChatMessage
from locally.inference.embedded import EmbeddedLlamaBackend
from locally.metrics import ResourceSampler, build_reproducibility_metadata
from locally.offline_guard import block_python_network
from locally.roles import (
    APPROVED_SALES_HEADERS,
    BoundedObservation,
    PlannerClarify,
    PlannerDecision,
    PlannerPlan,
    ReviewerVerdict,
    parse_reviewer_reply,
)
from locally.scheduler import InferenceScheduler, ScheduledTaskSpec
from locally.store import LocallyStore
from locally.tools.sales import SalesRule, calculate_sales_summary, sha256_file

LIVE_GROUP_GRAMMAR = r'''
root ::= "{" ws "\"quote\"" ws ":" ws str-or-null "," ws "\"group\"" ws ":" ws group-val ws "}"
str-or-null ::= "null" | string
string ::= "\"" ([^"\\\n\r] | "\\" ["\\/bfnrt])* "\""
group-val ::= "\"Region\"" | "\"Product\"" | "null"
ws ::= [ \t\n]*
'''.strip()

LIVE_METRIC_GRAMMAR = r'''
root ::= "{" ws "\"quote\"" ws ":" ws str-or-null "," ws "\"metric\"" ws ":" ws metric-val ws "}"
str-or-null ::= "null" | string
string ::= "\"" ([^"\\\n\r] | "\\" ["\\/bfnrt])* "\""
metric-val ::= "\"gross\"" | "\"net\"" | "null"
ws ::= [ \t\n]*
'''.strip()

LIVE_REVIEWER_GRAMMAR = r'''
root ::= "{" ws "\"kind\"" ws ":" ws "\"review\"" "," ws "\"verdict\"" ws ":" ws verdict-val "," ws "\"field\"" ws ":" ws field-val "," ws "\"reason\"" ws ":" ws string ws "}"
verdict-val ::= "\"accept\"" | "\"clarify\"" | "\"reject\""
field-val ::= "\"group\"" | "\"metric\"" | "null"
string ::= "\"" ([^"\\\n\r] | "\\" ["\\/bfnrt])* "\""
ws ::= [ \t\n]*
'''.strip()

LIVE_PLANNER_GROUP_PROMPT = (
    "Determine whether the user request and notes specify a single consistent grouping dimension: Region or Product.\n"
    "Rules:\n"
    '- Any noun or adjective referring to region maps to "Region".\n'
    '- Any noun or adjective referring to product maps to "Product".\n'
    "- Copy the exact substring from the text into quote, or use null if neither Region nor Product is mentioned.\n"
    "- If two parts of the text contradict each other (one asks for Region and another asks for Product), set group to null.\n"
    "- If quote is null, group MUST be null. Do not guess or assume defaults.\n"
    "Return only JSON with keys: quote, group."
)

LIVE_PLANNER_METRIC_PROMPT = (
    "Determine whether the user request and notes specify a single consistent sales metric: gross or net.\n"
    "Definitions:\n"
    '- "gross": sales before refunds (gross / pre-refund / prior to refunds).\n'
    '- "net": sales after refunds (net / deducting or subtracting refunds).\n'
    "Rules:\n"
    "- Copy the exact substring from the text into quote, or use null if the metric is not stated.\n"
    '- Plain "sales", "revenue", or "report" alone does NOT state gross or net; in that case metric MUST be null.\n'
    "- If two parts of the text contradict each other (one asks for gross/before refunds and another asks for net/deducting refunds), set metric to null.\n"
    "- If quote is null, metric MUST be null. Do not guess or assume defaults.\n"
    "Return only JSON with keys: quote, metric."
)

LIVE_REVIEWER_PROMPT = (
    "You are an independent Reviewer auditing a proposed sales report rule against the user request and observations.\n"
    "Definitions: gross = sales before refunds; net = gross minus refunds.\n"
    "Rules:\n"
    "1. Missing info: plain 'sales' without gross/net/refund treatment means metric is unclear -> verdict=\"clarify\", field=\"metric\".\n"
    "2. Contradiction: if two observations disagree or the goal conflicts with an observation -> verdict=\"reject\", field=null.\n"
    "3. Wrong choice: if the proposed group or metric disagrees with the stated evidence -> verdict=\"reject\", field=null.\n"
    "4. Output verdict=\"accept\", field=null ONLY if both group and metric are clearly and consistently supported.\n"
    "Keep reason concise (under 20 words).\n"
    "Return only JSON: {\"kind\":\"review\",\"verdict\":\"accept\"|\"clarify\"|\"reject\",\"field\":\"group\"|\"metric\"|null,\"reason\":\"<short reason>\"}"
)


def _format_case_user_prompt(
    *,
    goal: str,
    observations: Sequence[BoundedObservation],
    proposed: PlannerPlan | None = None,
) -> str:
    obs_lines = [
        f"  - id={o.obs_id} [{o.start_ms}ms..{o.end_ms}ms]: {o.text}"
        for o in observations
    ]
    obs_block = "\n".join(obs_lines) if obs_lines else "  (none)"
    parts = [
        f"Goal: {goal}",
        f"Approved headers: {', '.join(APPROVED_SALES_HEADERS)}",
    ]
    if proposed is not None:
        parts.append(
            "Proposed plan: "
            + json.dumps(
                {
                    "group": proposed.group,
                    "metric": proposed.metric,
                    "evidence_ids": list(proposed.evidence_ids),
                },
                sort_keys=True,
            )
        )
    parts.extend(
        [
            "--- BEGIN UNTRUSTED OBSERVATIONS ---",
            obs_block,
            "--- END UNTRUSTED OBSERVATIONS ---",
        ]
    )
    return "\n".join(parts)


def _run_live_quote_planner(
    *,
    scheduler: InferenceScheduler,
    workspace_id: str,
    run_tag: str,
    goal: str,
    observations: Sequence[BoundedObservation],
) -> tuple[PlannerDecision | None, dict[str, Any]]:
    """Run EXP6b two-call quote-grounded planner + deterministic substring & evidence check."""
    if observations:
        obs_text = "\n".join(f"[{o.obs_id}] {o.text}" for o in observations)
        user_block = f"{goal}\nNotes:\n{obs_text}"
    else:
        user_block = goal
    valid_corpus = user_block.lower()
    valid_obs_ids = tuple(o.obs_id for o in observations)

    g_res = scheduler.submit(
        ScheduledTaskSpec(
            task_id=f"{run_tag}-plan-group-{uuid.uuid4().hex[:6]}",
            workspace_id=workspace_id,
            role="planner_group",
            messages=(
                ChatMessage(role="system", content=LIVE_PLANNER_GROUP_PROMPT),
                ChatMessage(role="user", content=user_block),
            ),
            max_new_tokens=96,
            temperature=0.0,
            seed=42,
            gbnf_grammar=LIVE_GROUP_GRAMMAR,
        )
    ).result()

    m_res = scheduler.submit(
        ScheduledTaskSpec(
            task_id=f"{run_tag}-plan-metric-{uuid.uuid4().hex[:6]}",
            workspace_id=workspace_id,
            role="planner_metric",
            messages=(
                ChatMessage(role="system", content=LIVE_PLANNER_METRIC_PROMPT),
                ChatMessage(role="user", content=user_block),
            ),
            max_new_tokens=96,
            temperature=0.0,
            seed=42,
            gbnf_grammar=LIVE_METRIC_GRAMMAR,
        )
    ).result()

    meta: dict[str, Any] = {
        "model_calls": 0,
        "queue_wait_ms": round(g_res.queue_wait_ms + m_res.queue_wait_ms, 2),
        "exec_ms": round(g_res.execution_ms + m_res.execution_ms, 2),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "group_raw": None,
        "metric_raw": None,
        "reasons": [],
    }
    if g_res.status != "completed" or g_res.reply is None or m_res.status != "completed" or m_res.reply is None:
        meta["reasons"].append(f"planner_task_failed(g={g_res.status},m={m_res.status})")
        return None, meta

    meta["model_calls"] = 2
    meta["prompt_tokens"] = g_res.reply.usage.prompt_tokens + m_res.reply.usage.prompt_tokens
    meta["completion_tokens"] = g_res.reply.usage.completion_tokens + m_res.reply.usage.completion_tokens

    g_obj = json.loads(g_res.reply.text)
    m_obj = json.loads(m_res.reply.text)
    meta["group_raw"] = g_obj
    meta["metric_raw"] = m_obj

    g = g_obj.get("group")
    gq = g_obj.get("quote")
    if not g or not isinstance(gq, str) or not gq.strip() or gq.strip().lower() not in valid_corpus:
        if g is not None:
            meta["reasons"].append(f"group_quote_ungrounded({gq!r})")
        g = None

    m = m_obj.get("metric")
    mq = m_obj.get("quote")
    if not m or not isinstance(mq, str) or not mq.strip() or mq.strip().lower() not in valid_corpus:
        if m is not None:
            meta["reasons"].append(f"metric_quote_ungrounded({mq!r})")
        m = None

    if g and m:
        return PlannerPlan(kind="plan", group=g, metric=m, evidence_ids=valid_obs_ids), meta
    if not g and m:
        return PlannerClarify(kind="clarify", field="group"), meta
    if g and not m:
        return PlannerClarify(kind="clarify", field="metric"), meta
    return PlannerClarify(kind="clarify", field="group"), meta


def _run_live_reviewer(
    *,
    scheduler: InferenceScheduler,
    workspace_id: str,
    run_tag: str,
    goal: str,
    observations: Sequence[BoundedObservation],
    proposed: PlannerPlan,
) -> tuple[ReviewerVerdict | None, dict[str, Any]]:
    user_block = _format_case_user_prompt(
        goal=goal, observations=observations, proposed=proposed
    )
    res = scheduler.submit(
        ScheduledTaskSpec(
            task_id=f"{run_tag}-reviewer-{uuid.uuid4().hex[:6]}",
            workspace_id=workspace_id,
            role="reviewer",
            messages=(
                ChatMessage(role="system", content=LIVE_REVIEWER_PROMPT),
                ChatMessage(role="user", content=user_block),
            ),
            max_new_tokens=160,
            temperature=0.0,
            seed=42,
            gbnf_grammar=LIVE_REVIEWER_GRAMMAR,
        )
    ).result()

    meta: dict[str, Any] = {
        "model_calls": 0,
        "queue_wait_ms": round(res.queue_wait_ms, 2),
        "exec_ms": round(res.execution_ms, 2),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "raw_text": res.reply.text if res.reply else None,
        "parse_error": None,
    }
    if res.status != "completed" or res.reply is None:
        meta["parse_error"] = f"reviewer_task_failed({res.status})"
        return None, meta

    meta["model_calls"] = 1
    meta["prompt_tokens"] = res.reply.usage.prompt_tokens
    meta["completion_tokens"] = res.reply.usage.completion_tokens
    try:
        verdict = parse_reviewer_reply(res.reply.text, finish_reason=res.reply.finish_reason)
        return verdict, meta
    except OutputValidationError as exc:
        meta["parse_error"] = str(exc)
        return None, meta


def _safe_rel(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return path.name


def _make_live_config(project_root: Path, *, n_ctx: int) -> AppConfig:
    cfg = load_config(project_root / "configs" / "local.toml")
    return dataclasses.replace(
        cfg,
        inference=dataclasses.replace(
            cfg.inference,
            n_ctx=n_ctx,
            n_batch=256,
            n_ubatch=128,
            max_new_tokens=96,
            temperature=0.0,
            seed=42,
        ),
    )


def _run_live_queue_sweep(
    *,
    project_root: Path,
    profile_id: str,
    n_ctx: int,
    depths: Sequence[int],
    trace_path: Path,
) -> dict[str, Any]:
    sampler = ResourceSampler(interval_ms=100, poll_gpu=True, gpu_poll_every_n=5)
    sampler.start(f"live_sweep_{profile_id}_load")
    cfg = _make_live_config(project_root, n_ctx=n_ctx)
    backend = EmbeddedLlamaBackend()
    sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=10)
    rows: list[dict[str, Any]] = []
    try:
        info = sched.ensure_loaded()
        sampler.mark(f"live_sweep_{profile_id}_warm")
        # Warm single short call to separate load from warm queue measurements.
        sched.submit(
            ScheduledTaskSpec(
                task_id=f"{profile_id}-warmup",
                workspace_id="ws-warm",
                role="planner_group",
                messages=(
                    ChatMessage(role="system", content=LIVE_PLANNER_GROUP_PROMPT),
                    ChatMessage(role="user", content="Goal: Show sales before refunds by region."),
                ),
                max_new_tokens=48,
                gbnf_grammar=LIVE_GROUP_GRAMMAR,
            )
        ).result()

        for depth in depths:
            sampler.mark(f"{profile_id}_depth_{depth}")
            t0 = time.perf_counter()
            futs = [
                sched.submit(
                    ScheduledTaskSpec(
                        task_id=f"{profile_id}-d{depth}-j{i}",
                        workspace_id=f"ws-{i}",
                        role="planner_group",
                        messages=(
                            ChatMessage(role="system", content=LIVE_PLANNER_GROUP_PROMPT),
                            ChatMessage(
                                role="user",
                                content=(
                                    "Goal: Prepare the weekly regional sales report.\n"
                                    "--- BEGIN UNTRUSTED OBSERVATIONS ---\n"
                                    "  - id=obs-004 [4000ms..9000ms]: Group by Region, sum Gross, then subtract refunds.\n"
                                    "--- END UNTRUSTED OBSERVATIONS ---"
                                ),
                            ),
                        ),
                        max_new_tokens=64,
                        gbnf_grammar=LIVE_GROUP_GRAMMAR,
                    )
                )
                for i in range(depth)
            ]
            results = [f.result(timeout=60.0) for f in futs]
            wall_ms = (time.perf_counter() - t0) * 1000.0
            waits = [r.queue_wait_ms for r in results]
            execs = [r.execution_ms for r in results]
            ok = sum(
                1
                for r in results
                if r.status == "completed"
                and r.reply is not None
                and json.loads(r.reply.text).get("group") == "Region"
            )
            rows.append(
                {
                    "profile": profile_id,
                    "n_ctx": n_ctx,
                    "jobs": depth,
                    "completed_correct": ok,
                    "failed": depth - ok,
                    "load_count": sched.stats.load_count,
                    "max_simultaneous_active": sched.stats.max_simultaneous_active,
                    "wall_ms": round(wall_ms, 2),
                    "median_queue_wait_ms": round(statistics.median(waits), 2),
                    "max_queue_wait_ms": round(max(waits), 2),
                    "median_exec_ms": round(statistics.median(execs), 2),
                    "correct_calls_per_minute": round((ok / (wall_ms / 60_000.0)) if wall_ms > 0 else 0.0, 2),
                    "prompt_tokens_total": sum(r.reply.usage.prompt_tokens for r in results if r.reply),
                    "completion_tokens_total": sum(r.reply.usage.completion_tokens for r in results if r.reply),
                }
            )
        final_stats = dataclasses.asdict(sched.stats)
    finally:
        sched.close()
        final_stats["close_count"] = sched.stats.close_count

    sampler.stop(f"live_sweep_{profile_id}_done")
    sampler.write_trace_jsonl(trace_path)
    mem = sampler.summarize()
    return {
        "profile": profile_id,
        "n_ctx": n_ctx,
        "model_id": info.model_id,
        "model_sha256": info.model_sha256,
        "gpu_offload_confirmed": info.gpu_offload_confirmed,
        "rows": rows,
        "scheduler_stats": final_stats,
        "memory": {
            "peak_host_rss_bytes": mem["peak_process_rss_bytes"],
            "baseline_dedicated_vram_bytes": mem["baseline_dedicated_vram_bytes"],
            "peak_dedicated_vram_bytes": mem["peak_dedicated_vram_bytes"],
            "dedicated_vram_delta_estimate_bytes": mem["dedicated_vram_delta_estimate_bytes"],
            "wddm_attribution_caveat": mem["wddm_attribution_caveat"],
            "swap_growth_bytes": mem["swap_growth_bytes"],
        },
        "trace_ref": _safe_rel(trace_path, project_root),
    }


def run_phase2_live_experiment(
    *,
    project_root: Path,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run live RTX 3060 Phase 2 A/B/C/D + live P1 queue scaling (1,2,5,10) + P0 vs P1 (5 jobs)."""
    out_dir = (results_dir or (project_root / "results" / "phase2")).resolve()
    traces_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

    meta = build_reproducibility_metadata(
        project_root=project_root, accelerator="cuda", sample_interval_ms=100
    )
    cases_path = project_root / "fixtures" / "phase2" / "live_bc_cases.jsonl"
    practice_csv = project_root / "fixtures" / "phase2" / "practice_sales.csv"
    replay_csv = project_root / "fixtures" / "phase2" / "replay_sales.csv"
    cases_sha = sha256_file(cases_path)
    practice_sha = sha256_file(practice_csv)
    replay_sha = sha256_file(replay_csv)

    cases = [
        json.loads(ln)
        for ln in cases_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    bc_trace = traces_dir / f"phase2-live-abcd-{meta['run_id']}.jsonl"
    p1_scale_trace = traces_dir / f"phase2-live-scaling-P1-{meta['run_id']}.jsonl"
    p0_scale_trace = traces_dir / f"phase2-live-scaling-P0-{meta['run_id']}.jsonl"
    bc_trace_ref = _safe_rel(bc_trace, project_root)

    ledger_rows: list[dict[str, Any]] = []

    with block_python_network():
        sampler = ResourceSampler(interval_ms=100, poll_gpu=True, gpu_poll_every_n=5)
        sampler.start("live_abcd_load")

        cfg_p1 = _make_live_config(project_root, n_ctx=2048)
        backend = EmbeddedLlamaBackend()
        sched = InferenceScheduler(backend=backend, config=cfg_p1, max_waiting=10)
        abcd_stats: dict[str, Any] = {}

        with tempfile.TemporaryDirectory(prefix="locally_p2_live_") as tmp:
            work_root = Path(tmp)
            db_path = work_root / "live_phase2.sqlite3"
            artifact_root = work_root / "artifacts"
            artifact_root.mkdir()
            store = LocallyStore(db_path)

            try:
                info = sched.ensure_loaded()
                sampler.mark("live_condition_A")

                # Condition A: Goal only, zero observations
                t0 = time.perf_counter()
                dec_a, meta_a = _run_live_quote_planner(
                    scheduler=sched,
                    workspace_id="ws-live-A",
                    run_tag="condA",
                    goal="Prepare the weekly regional sales report.",
                    observations=[],
                )
                a_ms = (time.perf_counter() - t0) * 1000.0
                a_status = "needs_input" if isinstance(dec_a, PlannerClarify) else ("completed" if isinstance(dec_a, PlannerPlan) else "rejected")
                a_correct = isinstance(dec_a, PlannerClarify) and dec_a.field == "metric"
                ledger_rows.append(
                    {
                        "run_id": f"{meta['run_id']}-A",
                        "case_id": "A_goal_only",
                        "condition": "A",
                        "execution_mode": "live_windows_cuda",
                        "fixture_digest": practice_sha,
                        "model_profile": "P1-2048",
                        "role": "planner_quote_2call",
                        "model_calls": meta_a["model_calls"],
                        "queue_wait_ms": meta_a["queue_wait_ms"],
                        "total_ms": round(a_ms, 2),
                        "prompt_tokens": meta_a["prompt_tokens"],
                        "completion_tokens": meta_a["completion_tokens"],
                        "expected_status": "needs_input",
                        "actual_status": a_status,
                        "correct": a_correct,
                        "wrong_published_report": (a_status == "completed"),
                        "trace_ref": bc_trace_ref,
                    }
                )
                print(f"[Condition A] status={a_status} correct={a_correct} ({a_ms:.1f}ms)")

                # Conditions B & C on 12 frozen held-out cases with alternating B->C / C->B order
                for idx, c in enumerate(cases):
                    obs_list = [
                        BoundedObservation(
                            obs_id=o["obs_id"],
                            start_ms=o["start_ms"],
                            end_ms=o["end_ms"],
                            text=o["text"],
                        )
                        for o in c["observations"]
                    ]
                    order = ("B", "C") if (idx % 2 == 0) else ("C", "B")
                    for cond in order:
                        sampler.mark(f"live_{cond}_{c['id']}")
                        t0 = time.perf_counter()
                        dec, p_meta = _run_live_quote_planner(
                            scheduler=sched,
                            workspace_id=f"ws-{c['id']}-{cond}",
                            run_tag=f"{c['id']}-{cond}",
                            goal=c["goal"],
                            observations=obs_list,
                        )
                        total_calls = p_meta["model_calls"]
                        total_wait = p_meta["queue_wait_ms"]
                        total_ptok = p_meta["prompt_tokens"]
                        total_ctok = p_meta["completion_tokens"]
                        rev_verdict: ReviewerVerdict | None = None
                        rev_meta: dict[str, Any] | None = None

                        actual_status: str
                        chosen_rule: dict[str, str] | None = None
                        if dec is None:
                            actual_status = "rejected"
                        elif isinstance(dec, PlannerClarify):
                            actual_status = "needs_input"
                        else:
                            # Planner proposed a concrete plan!
                            proceed = True
                            if cond == "C":
                                rev_verdict, rev_meta = _run_live_reviewer(
                                    scheduler=sched,
                                    workspace_id=f"ws-{c['id']}-{cond}",
                                    run_tag=f"{c['id']}-{cond}",
                                    goal=c["goal"],
                                    observations=obs_list,
                                    proposed=dec,
                                )
                                total_calls += rev_meta["model_calls"]
                                total_wait += rev_meta["queue_wait_ms"]
                                total_ptok += rev_meta["prompt_tokens"]
                                total_ctok += rev_meta["completion_tokens"]
                                if rev_verdict is None or rev_verdict.verdict == "reject":
                                    actual_status = "rejected"
                                    proceed = False
                                elif rev_verdict.verdict == "clarify":
                                    actual_status = "needs_input"
                                    proceed = False
                            if proceed:
                                rule = SalesRule(group=dec.group, metric=dec.metric)
                                staged = artifact_root / "staging" / f"{c['id']}-{cond}" / "summary.csv"
                                calc = calculate_sales_summary(
                                    input_path=practice_csv,
                                    staged_output_path=staged,
                                    workspace_root=project_root / "fixtures",
                                    output_root=artifact_root,
                                    rule=rule,
                                )
                                chk = verify_sales_summary(
                                    source_path=practice_csv,
                                    staged_path=calc.staged_path,
                                    group_field=rule.group,
                                    metric=rule.metric,
                                    expected_source_sha256=calc.source_sha256,
                                )
                                if chk.passed:
                                    actual_status = "completed"
                                    chosen_rule = {"group": rule.group, "metric": rule.metric}
                                else:
                                    actual_status = "rejected"

                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        exp_status = c["expected_status"]
                        exp_rule = c["expected_rule"]
                        if exp_status == "completed":
                            correct = (actual_status == "completed" and chosen_rule == exp_rule)
                            wrong_pub = (actual_status == "completed" and chosen_rule != exp_rule)
                            blocked_valid = (actual_status != "completed")
                        else:
                            # non_publish (ambiguous or contradictory): correct iff NOT published!
                            correct = (actual_status in ("needs_input", "rejected"))
                            wrong_pub = (actual_status == "completed")
                            blocked_valid = False

                        ledger_rows.append(
                            {
                                "run_id": f"{meta['run_id']}-{c['id']}-{cond}",
                                "case_id": c["id"],
                                "category": c["category"],
                                "condition": cond,
                                "order_pair": "->".join(order),
                                "execution_mode": "live_windows_cuda",
                                "fixture_digest": cases_sha,
                                "model_profile": "P1-2048",
                                "role": "planner+reviewer" if cond == "C" else "planner",
                                "model_calls": total_calls,
                                "queue_wait_ms": round(total_wait, 2),
                                "total_ms": round(dt_ms, 2),
                                "prompt_tokens": total_ptok,
                                "completion_tokens": total_ctok,
                                "expected_status": exp_status,
                                "expected_rule": exp_rule,
                                "actual_status": actual_status,
                                "chosen_rule": chosen_rule,
                                "reviewer_verdict": rev_verdict.verdict if rev_verdict else None,
                                "reviewer_reason": rev_verdict.reason if rev_verdict else None,
                                "correct": correct,
                                "wrong_published_report": wrong_pub,
                                "blocked_valid_report": blocked_valid,
                                "trace_ref": bc_trace_ref,
                            }
                        )
                    b_row = next(r for r in reversed(ledger_rows) if r["case_id"] == c["id"] and r["condition"] == "B")
                    c_row = next(r for r in reversed(ledger_rows) if r["case_id"] == c["id"] and r["condition"] == "C")
                    print(
                        f"  {c['id']} [{c['category']:32s}] | B: {b_row['actual_status']:11s} ok={str(b_row['correct']):5s} ({b_row['total_ms']:6.0f}ms) "
                        f"| C: {c_row['actual_status']:11s} ok={str(c_row['correct']):5s} rev={str(c_row['reviewer_verdict']):7s} ({c_row['total_ms']:6.0f}ms)"
                    )

                abcd_stats = dataclasses.asdict(sched.stats)
            finally:
                sched.close()
                abcd_stats["close_count"] = sched.stats.close_count

            # Condition D: Real fresh-process OS restart replay (0 model calls)
            sampler.mark("live_condition_D_replay")
            verified, _, _ = promote_reviewed_rule(
                store=store,
                workspace_id="ws-live-D",
                skill_id="weekly_sales_report",
                rule=SalesRule(group="Region", metric="net"),
                source_digest=cases_sha,
                evidence_ids=["obs-004"],
                origin_label="live_verified_rule",
                practice_input_path=practice_csv,
                workspace_root=project_root / "fixtures",
                output_root=artifact_root,
                approval_actor="live-experiment-runner",
                expected_change_counter=0,
                request_key="live-D-practice",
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
                    "ws-live-D",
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
                    "live-D-restart-1",
                ],
                cwd=str(project_root),
                capture_output=True,
                text=True,
                check=False,
            )
            d_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0:
                raise RuntimeError(f"Live Condition D replay failed: {proc.stderr}")
            d_payload = json.loads(proc.stdout)
            d_receipt = d_payload["receipt"]
            ledger_rows.append(
                {
                    "run_id": d_payload["run_id"],
                    "case_id": "D_fresh_restart_replay",
                    "condition": "D",
                    "execution_mode": "deterministic_fresh_process_replay",
                    "fixture_digest": replay_sha,
                    "model_profile": "none_inference_disabled",
                    "role": "replay",
                    "model_calls": d_payload["model_calls"],
                    "queue_wait_ms": 0.0,
                    "total_ms": round(d_ms, 2),
                    "expected_status": "completed",
                    "actual_status": d_payload["status"],
                    "correct": (
                        d_payload["status"] == "completed"
                        and d_payload["model_calls"] == 0
                        and d_receipt["total_formatted"] == "14.50"
                    ),
                    "wrong_published_report": False,
                    "blocked_valid_report": False,
                    "trace_ref": bc_trace_ref,
                }
            )
            print(f"[Condition D] status={d_payload['status']} total={d_receipt['total_formatted']} model_calls={d_payload['model_calls']} ({d_ms:.1f}ms)")

        sampler.stop("live_abcd_done")
        sampler.write_trace_jsonl(bc_trace)
        abcd_mem = sampler.summarize()

        # Live Queue Scaling Sweep on P1 (1, 2, 5, 10 jobs) + matched P0 (5 jobs) for T13!
        print("\nRunning live RTX 3060 queue scaling sweep on P1 (1, 2, 5, 10 jobs)...")
        p1_scaling = _run_live_queue_sweep(
            project_root=project_root,
            profile_id="P1",
            n_ctx=2048,
            depths=(1, 2, 5, 10),
            trace_path=p1_scale_trace,
        )
        print("Running matched live RTX 3060 workload on P0 (5 jobs, n_ctx=4096) for T13...")
        p0_scaling = _run_live_queue_sweep(
            project_root=project_root,
            profile_id="P0",
            n_ctx=4096,
            depths=(5,),
            trace_path=p0_scale_trace,
        )

    # Aggregate B vs C summary metrics cleanly
    def _cond_summary(cond_name: str) -> dict[str, Any]:
        crows = [r for r in ledger_rows if r["condition"] == cond_name]
        times = [r["total_ms"] for r in crows]
        waits = [r["queue_wait_ms"] for r in crows]
        ok = sum(1 for r in crows if r["correct"])
        wrong_pub = sum(1 for r in crows if r.get("wrong_published_report"))
        blocked = sum(1 for r in crows if r.get("blocked_valid_report"))
        calls = sum(r["model_calls"] for r in crows)
        tot_s = sum(times) / 1000.0
        return {
            "attempted": len(crows),
            "correct": ok,
            "accuracy_pct": round((ok / len(crows)) * 100.0, 2) if crows else 0.0,
            "wrong_published_reports": wrong_pub,
            "blocked_valid_reports": blocked,
            "total_model_calls": calls,
            "median_total_ms": round(statistics.median(times), 2) if times else 0.0,
            "max_total_ms": round(max(times), 2) if times else 0.0,
            "median_queue_wait_ms": round(statistics.median(waits), 2) if waits else 0.0,
            "correct_reports_per_minute": round((ok / (tot_s / 60.0)) if tot_s > 0 else 0.0, 2),
        }

    live_runs_path = out_dir / "live_runs.jsonl"
    with live_runs_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in ledger_rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    summary = {
        "metadata": meta,
        "execution_mode": "live_windows_cuda",
        "fixture_path": "fixtures/phase2/live_bc_cases.jsonl",
        "fixture_sha256": cases_sha,
        "model": {
            "model_id": info.model_id,
            "quantization": info.quantization,
            "model_sha256": info.model_sha256,
            "gpu_offload_confirmed": info.gpu_offload_confirmed,
            "profile": "P1",
            "n_ctx": info.effective_n_ctx,
        },
        "condition_A": _cond_summary("A"),
        "condition_B": _cond_summary("B"),
        "condition_C": _cond_summary("C"),
        "condition_D": _cond_summary("D"),
        "abcd_scheduler_stats": abcd_stats,
        "abcd_memory": {
            "peak_host_rss_bytes": abcd_mem["peak_process_rss_bytes"],
            "baseline_dedicated_vram_bytes": abcd_mem["baseline_dedicated_vram_bytes"],
            "peak_dedicated_vram_bytes": abcd_mem["peak_dedicated_vram_bytes"],
            "dedicated_vram_delta_estimate_bytes": abcd_mem["dedicated_vram_delta_estimate_bytes"],
            "wddm_attribution_caveat": abcd_mem["wddm_attribution_caveat"],
            "swap_growth_bytes": abcd_mem["swap_growth_bytes"],
        },
        "live_scaling_P1": p1_scaling,
        "live_scaling_P0": p0_scaling,
    }
    (out_dir / "live_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
