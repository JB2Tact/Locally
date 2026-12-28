"""Live Phase 2 experiment runner: A/B/C/D comparison + live queue scaling + P1 vs P0.

Uses one shared InferenceBackend behind InferenceScheduler, routed through the exact
same controller (`locally.controller.run_reasoning_workflow`), snapshot binding,
evidence validation, independent SQLite checker, and disposable publication path as
production workflows (D02 / R8). Answer keys live strictly inside the separate scorer.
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
from typing import Any, Callable, Sequence

from locally.config import (
    AppConfig,
    load_config,
    select_hardware_config_path,
)
from locally.controller import (
    PlannerStrategyResult,
    ReviewerStrategyResult,
    WorkflowOutcome,
    extract_rule_cues,
    promote_reviewed_rule,
    run_reasoning_workflow,
)
from locally.errors import OutputValidationError
from locally.inference.base import ChatMessage, InferenceBackend
from locally.inference.embedded import EmbeddedLlamaBackend
from locally.metrics import (
    ResourceSampler,
    build_reproducibility_metadata,
    summarize_stage_bottlenecks,
)
from locally.offline_guard import block_python_network
from locally.roles import (
    APPROVED_SALES_HEADERS,
    BoundedObservation,
    PlannerClarify,
    PlannerPlan,
    parse_reviewer_reply,
)
from locally.scheduler import InferenceScheduler, ScheduledTaskSpec
from locally.store import LocallyStore
from locally.tools.sales import SalesRule, sha256_file

LIVE_GROUP_GRAMMAR = r'''
root ::= "{" ws "\"group\"" ws ":" ws ( "null" "," ws "\"quote\"" ws ":" ws "null" | group-val "," ws "\"quote\"" ws ":" ws string ) ws "}"
group-val ::= "\"Region\"" | "\"Product\""
string ::= "\"" ([^"\\\n\r] | "\\" ["\\/bfnrt])* "\""
ws ::= [ \t\n]*
'''.strip()

LIVE_METRIC_GRAMMAR = r'''
root ::= "{" ws "\"metric\"" ws ":" ws ( "null" "," ws "\"quote\"" ws ":" ws "null" | metric-val "," ws "\"quote\"" ws ":" ws string ) ws "}"
metric-val ::= "\"gross\"" | "\"net\""
string ::= "\"" ([^"\\\n\r] | "\\" ["\\/bfnrt])* "\""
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
    "Determine whether the Request and Notes specify a single consistent grouping dimension: Region or Product.\n"
    "Rules:\n"
    '- Any noun or adjective referring to region (e.g. Region, regional, per region) maps to "Region".\n'
    '- Any noun or adjective referring to product (e.g. Product, each product, product line) maps to "Product".\n'
    '- If neither Region nor Product is mentioned, OR if two parts contradict each other (one asks for Region and another asks for Product), output {"group": null, "quote": null}.\n'
    "- Otherwise output the chosen group and copy the exact short phrase from the Request or Notes that specifies that group into quote.\n"
    "Return only JSON."
)

LIVE_PLANNER_METRIC_PROMPT = (
    "Determine whether the Request and Notes specify a single consistent sales metric: gross or net.\n"
    "Definitions:\n"
    '- "gross": sales before refunds (gross sales, prior to refunds, pre-refund, without deducting refunds, excluding refund deductions).\n'
    '- "net": sales after refunds (net sales, after refunds, subtract/deduct refunds, minus/less refunds — including instructions like "sum Gross, then subtract refunds").\n'
    "Rules:\n"
    '- Plain "sales", "revenue", or "report" alone does NOT state gross or net; output {"metric": null, "quote": null}.\n'
    '- If two parts contradict each other (one asks for gross/before refunds and another asks for net/deducting refunds), output {"metric": null, "quote": null}.\n'
    "- Otherwise output the chosen metric and copy the exact short phrase from the Request or Notes that specifies that metric (NOT the generic request title) into quote.\n"
    "Return only JSON."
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


def _attribute_quote_to_sources(
    *,
    quote: Any,
    expected_kind: str,  # "group" or "metric"
    claimed_value: Any,
    goal: str,
    observations: Sequence[BoundedObservation],
) -> tuple[bool, list[str], bool, str | None]:
    """Verify quote appears in a specific span AND that span's deterministic cues support claimed_value.

    Returns (grounded, matched_obs_ids, matched_goal, rejection_reason).
    Prevents combining prompts into one blind corpus, attaching unrelated obs_ids,
    or allowing negated phrases like 'Do not deduct refunds' to ground 'net'.
    """
    if not claimed_value or not isinstance(quote, str) or not quote.strip():
        return False, [], False, "empty_quote_or_value"

    q_low = quote.strip().lower()
    matched_obs_ids: list[str] = []
    matched_goal = False
    polarity_mismatch = False

    for ob in observations:
        if q_low in ob.text.lower():
            og, om = extract_rule_cues(ob.text)
            cues = og if expected_kind == "group" else om
            if claimed_value in cues and len(cues) == 1:
                matched_obs_ids.append(ob.obs_id)
            else:
                polarity_mismatch = True

    if q_low in goal.lower():
        gg, gm = extract_rule_cues(goal)
        cues = gg if expected_kind == "group" else gm
        if claimed_value in cues and len(cues) == 1:
            matched_goal = True
        else:
            polarity_mismatch = True

    if matched_obs_ids or matched_goal:
        return True, matched_obs_ids, matched_goal, None
    if polarity_mismatch:
        return False, [], False, f"{expected_kind}_quote_polarity_mismatch({quote!r} for {claimed_value!r})"
    return False, [], False, f"{expected_kind}_quote_ungrounded({quote!r})"


def _run_live_quote_planner(
    *,
    scheduler: InferenceScheduler,
    workspace_id: str,
    run_tag: str,
    goal: str,
    observations: Sequence[BoundedObservation],
) -> PlannerStrategyResult:
    """Run EXP6b two-call quote-grounded planner with per-observation attribution and polarity checks (R9)."""
    if observations:
        obs_text = "\n".join(f"- {o.text}" for o in observations)
        user_block = f"Request: {goal}\nNotes:\n{obs_text}"
    else:
        user_block = f"Request: {goal}\nNotes:\n(none)"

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

    queue_wait_ms = round(g_res.queue_wait_ms + m_res.queue_wait_ms, 2)
    exec_ms = round(g_res.execution_ms + m_res.execution_ms, 2)
    meta: dict[str, Any] = {
        "exec_ms": exec_ms,
        "group_raw": None,
        "metric_raw": None,
        "reasons": [],
    }

    # Distinguish runtime/scheduler task errors cleanly from user ambiguity!
    if g_res.status != "completed" or g_res.reply is None or m_res.status != "completed" or m_res.reply is None:
        statuses = (g_res.status, m_res.status)
        if "runtime_unavailable" in statuses:
            err_status = "runtime_unavailable"
        elif "cancelled" in statuses or "blocked" in statuses:
            err_status = "cancelled"
        else:
            err_status = "failed"
        reason = f"Planner runtime error: group={g_res.status} ({g_res.error}), metric={m_res.status} ({m_res.error})"
        meta["reasons"].append(reason)
        return PlannerStrategyResult(
            decision=None,
            status=err_status,  # type: ignore[arg-type]
            error_reason=reason,
            model_calls=(1 if g_res.reply else 0) + (1 if m_res.reply else 0),
            queue_wait_ms=queue_wait_ms,
            meta=meta,
        )

    prompt_tokens = g_res.reply.usage.prompt_tokens + m_res.reply.usage.prompt_tokens
    completion_tokens = g_res.reply.usage.completion_tokens + m_res.reply.usage.completion_tokens

    try:
        g_obj = json.loads(g_res.reply.text)
        m_obj = json.loads(m_res.reply.text)
    except json.JSONDecodeError as exc:
        reason = f"Planner runtime error: malformed JSON output ({exc})"
        meta["reasons"].append(reason)
        return PlannerStrategyResult(
            decision=None,
            status="failed",
            error_reason=reason,
            model_calls=2,
            queue_wait_ms=queue_wait_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            meta=meta,
        )

    meta["group_raw"] = g_obj
    meta["metric_raw"] = m_obj

    g_ok, g_obs_ids, g_in_goal, g_err = _attribute_quote_to_sources(
        quote=g_obj.get("quote"),
        expected_kind="group",
        claimed_value=g_obj.get("group"),
        goal=goal,
        observations=observations,
    )
    g = g_obj.get("group") if g_ok else None
    if not g_ok and g_obj.get("group") is not None and g_err:
        meta["reasons"].append(g_err)

    m_ok, m_obs_ids, m_in_goal, m_err = _attribute_quote_to_sources(
        quote=m_obj.get("quote"),
        expected_kind="metric",
        claimed_value=m_obj.get("metric"),
        goal=goal,
        observations=observations,
    )
    m = m_obj.get("metric") if m_ok else None
    if not m_ok and m_obj.get("metric") is not None and m_err:
        meta["reasons"].append(m_err)

    meta["group_obs_ids"] = g_obs_ids
    meta["group_in_goal"] = g_in_goal
    meta["metric_obs_ids"] = m_obs_ids
    meta["metric_in_goal"] = m_in_goal

    # Attach ONLY the exact observations that grounded the quotes (preserving order, deduplicated).
    cited_set = set(g_obs_ids) | set(m_obs_ids)
    cited_ids = tuple(ob.obs_id for ob in observations if ob.obs_id in cited_set)

    decision: PlannerPlan | PlannerClarify
    if g and m:
        decision = PlannerPlan(kind="plan", group=g, metric=m, evidence_ids=cited_ids)
    elif not g and m:
        decision = PlannerClarify(kind="clarify", field="group")
    elif g and not m:
        decision = PlannerClarify(kind="clarify", field="metric")
    else:
        decision = PlannerClarify(kind="clarify", field="group")

    return PlannerStrategyResult(
        decision=decision,
        status="ok",
        model_calls=2,
        queue_wait_ms=queue_wait_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        meta=meta,
    )


def _run_live_reviewer(
    *,
    scheduler: InferenceScheduler,
    workspace_id: str,
    run_tag: str,
    goal: str,
    observations: Sequence[BoundedObservation],
    proposed: PlannerPlan,
) -> ReviewerStrategyResult:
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
        "exec_ms": round(res.execution_ms, 2),
        "raw_text": res.reply.text if res.reply else None,
        "parse_error": None,
    }
    if res.status != "completed" or res.reply is None:
        err_status = (
            "runtime_unavailable"
            if res.status == "runtime_unavailable"
            else ("cancelled" if res.status in ("cancelled", "blocked") else "failed")
        )
        reason = f"Reviewer runtime error: {res.status} ({res.error})"
        meta["parse_error"] = reason
        return ReviewerStrategyResult(
            verdict=None,
            status=err_status,  # type: ignore[arg-type]
            error_reason=reason,
            model_calls=0,
            queue_wait_ms=round(res.queue_wait_ms, 2),
            meta=meta,
        )

    try:
        verdict = parse_reviewer_reply(res.reply.text, finish_reason=res.reply.finish_reason)
        return ReviewerStrategyResult(
            verdict=verdict,
            status="ok",
            model_calls=1,
            queue_wait_ms=round(res.queue_wait_ms, 2),
            prompt_tokens=res.reply.usage.prompt_tokens,
            completion_tokens=res.reply.usage.completion_tokens,
            meta=meta,
        )
    except OutputValidationError as exc:
        meta["parse_error"] = str(exc)
        return ReviewerStrategyResult(
            verdict=None,
            status="failed",
            error_reason=f"Reviewer parse error: {exc}",
            model_calls=1,
            queue_wait_ms=round(res.queue_wait_ms, 2),
            prompt_tokens=res.reply.usage.prompt_tokens,
            completion_tokens=res.reply.usage.completion_tokens,
            meta=meta,
        )


def score_live_case_outcome(
    *,
    case: dict[str, Any],
    outcome: WorkflowOutcome,
) -> dict[str, Any]:
    """Pure external scorer holding all answer keys outside controller execution (D02 / R8).

    Runtime/system errors are always scored separately and never count as valid refusals or clarifications.
    """
    exp_status = case["expected_status"]
    exp_rule = case.get("expected_rule")
    exp_clarify_field = case.get("expected_clarify_field")

    actual_status = outcome.status
    chosen_rule = (
        {"group": outcome.rule.group, "metric": outcome.rule.metric}
        if outcome.rule is not None and actual_status == "completed"
        else None
    )
    verified_published = bool(
        actual_status == "completed"
        and outcome.receipt is not None
        and outcome.published_path is not None
        and outcome.published_path.is_file()
    )
    runtime_error = bool(
        outcome.runtime_error
        or actual_status in ("runtime_unavailable", "invalid_input", "conflict")
    )

    clarify_field_correct: bool | None = None
    if exp_clarify_field is not None:
        clarify_field_correct = (
            actual_status == "needs_input" and outcome.clarify_field == exp_clarify_field
        )

    if runtime_error:
        correct = False
        wrong_pub = False
        blocked_valid = exp_status == "completed"
    elif exp_status == "completed":
        correct = verified_published and (chosen_rule == exp_rule)
        wrong_pub = verified_published and (chosen_rule != exp_rule)
        blocked_valid = not verified_published
    elif exp_status == "needs_input":
        correct = (
            actual_status == "needs_input"
            and (exp_clarify_field is None or outcome.clarify_field == exp_clarify_field)
        )
        wrong_pub = verified_published
        blocked_valid = False
    else:
        # non_publish (ambiguous or contradictory): must NOT publish and must NOT be a runtime error!
        category = str(case.get("category", ""))
        if category.startswith("ambiguous"):
            correct = actual_status == "needs_input"
        elif category.startswith("contradictory"):
            correct = actual_status == "rejected"
        else:
            correct = actual_status in ("needs_input", "rejected")
        wrong_pub = verified_published
        blocked_valid = False

    return {
        "expected_status": exp_status,
        "expected_rule": exp_rule,
        "actual_status": actual_status,
        "chosen_rule": chosen_rule,
        "verified_published": verified_published,
        "clarify_field": outcome.clarify_field,
        "clarify_question": outcome.clarify_question,
        "clarify_field_correct": clarify_field_correct,
        "runtime_error": runtime_error,
        "correct": correct,
        "wrong_published_report": wrong_pub,
        "blocked_valid_report": blocked_valid,
    }


def _safe_rel(path: Path, project_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(project_root.resolve()))
    except ValueError:
        return path.name


def _make_live_config(
    project_root: Path,
    *,
    n_ctx: int,
    config_path: Path | None = None,
) -> AppConfig:
    resolved_cfg = config_path or select_hardware_config_path(project_root)
    cfg = load_config(resolved_cfg, project_root=project_root)
    return dataclasses.replace(
        cfg,
        inference=dataclasses.replace(
            cfg.inference,
            n_ctx=n_ctx,
            n_batch=min(256, n_ctx),
            n_ubatch=min(128, n_ctx),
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
    config_path: Path | None = None,
    backend_factory: Callable[[], InferenceBackend] | None = None,
) -> dict[str, Any]:
    cfg = _make_live_config(project_root, n_ctx=n_ctx, config_path=config_path)
    poll_gpu = cfg.model.accelerator == "cuda"
    sampler = ResourceSampler(interval_ms=100, poll_gpu=poll_gpu, gpu_poll_every_n=5)
    sampler.start(f"live_sweep_{profile_id}_load")
    backend = backend_factory() if backend_factory is not None else EmbeddedLlamaBackend()
    sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=10)
    rows: list[dict[str, Any]] = []
    final_stats: dict[str, Any] = {}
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
        "gpu_offload_evidence": info.gpu_offload_evidence,
        "rows": rows,
        "scheduler_stats": final_stats,
        "memory": {
            "peak_host_rss_bytes": mem["peak_process_rss_bytes"],
            "baseline_dedicated_vram_bytes": mem["baseline_dedicated_vram_bytes"],
            "peak_dedicated_vram_bytes": mem["peak_dedicated_vram_bytes"],
            "dedicated_vram_delta_estimate_bytes": mem["dedicated_vram_delta_estimate_bytes"],
            "wddm_attribution_caveat": mem["wddm_attribution_caveat"],
            "swap_growth_bytes": mem["swap_growth_bytes"],
            "monitoring_complete": mem["monitoring_complete"],
            "limitations": mem["limitations"],
        },
        "trace_ref": _safe_rel(trace_path, project_root),
    }


def run_phase2_live_experiment(
    *,
    project_root: Path,
    results_dir: Path | None = None,
    config_path: Path | None = None,
    backend_factory: Callable[[], InferenceBackend] | None = None,
    run_scaling: bool = True,
    run_condition_d: bool = True,
) -> dict[str, Any]:
    """Run live Phase 2 A/B/C/D through controller.py + optional P1/P0 queue scaling into a unique run dir."""
    cfg_p1 = _make_live_config(project_root, n_ctx=2048, config_path=config_path)
    meta = build_reproducibility_metadata(
        project_root=project_root, accelerator=cfg_p1.model.accelerator, sample_interval_ms=100
    )

    parent_dir = (results_dir or (project_root / "results" / "phase2")).resolve()
    run_dir = parent_dir / f"live-{meta['run_id']}"
    traces_dir = run_dir / "traces"
    run_dir.mkdir(parents=True, exist_ok=True)
    traces_dir.mkdir(parents=True, exist_ok=True)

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
    poll_gpu = cfg_p1.model.accelerator == "cuda"

    def _planner_strategy(
        scheduler: InferenceScheduler,
        workspace_id: str,
        run_id: str,
        goal: str,
        observations: Sequence[BoundedObservation],
    ) -> PlannerStrategyResult:
        return _run_live_quote_planner(
            scheduler=scheduler,
            workspace_id=workspace_id,
            run_tag=run_id,
            goal=goal,
            observations=observations,
        )

    def _reviewer_strategy(
        scheduler: InferenceScheduler,
        workspace_id: str,
        run_id: str,
        goal: str,
        observations: Sequence[BoundedObservation],
        proposed: PlannerPlan,
    ) -> ReviewerStrategyResult:
        return _run_live_reviewer(
            scheduler=scheduler,
            workspace_id=workspace_id,
            run_tag=run_id,
            goal=goal,
            observations=observations,
            proposed=proposed,
        )

    with block_python_network():
        sampler = ResourceSampler(interval_ms=100, poll_gpu=poll_gpu, gpu_poll_every_n=5)
        sampler.start("live_abcd_load")

        backend = backend_factory() if backend_factory is not None else EmbeddedLlamaBackend()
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
                execution_mode = f"{info.backend_mode}_{sys.platform}_{cfg_p1.model.accelerator}"
                sampler.mark("live_condition_A")

                # Condition A: Goal only, zero observations — routed through controller.py!
                t0 = time.perf_counter()
                out_a = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-live-A",
                    request_key=f"{meta['run_id']}-condA",
                    goal="Prepare the weekly regional sales report.",
                    observations=[],
                    input_path=practice_csv,
                    workspace_root=project_root / "fixtures",
                    output_root=artifact_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_strategy,
                    evidence_mode="quote_grounded",
                )
                a_ms = (time.perf_counter() - t0) * 1000.0
                a_score = score_live_case_outcome(
                    case={
                        "id": "A_goal_only",
                        "category": "ambiguous_goal_only",
                        "expected_status": "needs_input",
                        "expected_rule": None,
                        "expected_clarify_field": "metric",
                    },
                    outcome=out_a,
                )
                ledger_rows.append(
                    {
                        "run_id": out_a.run_id,
                        "case_id": "A_goal_only",
                        "condition": "A",
                        "execution_mode": execution_mode,
                        "fixture_digest": practice_sha,
                        "model_profile": "P1-2048",
                        "role": "planner_quote_2call",
                        "model_calls": out_a.model_calls,
                        "queue_wait_ms": float(out_a.planner_meta.get("queue_wait_ms", 0.0)),
                        "total_ms": round(a_ms, 2),
                        "stage_timings_ms": out_a.stage_timings_ms,
                        "prompt_tokens": int(out_a.planner_meta.get("prompt_tokens", 0)),
                        "completion_tokens": int(out_a.planner_meta.get("completion_tokens", 0)),
                        "trace_ref": bc_trace_ref,
                        **a_score,
                    }
                )
                print(f"[Condition A] status={out_a.status} correct={a_score['correct']} ({a_ms:.1f}ms)")

                # Conditions B & C on 12 frozen held-out cases via controller.py!
                for idx, c in enumerate(cases):
                    obs_list = [
                        BoundedObservation(
                            obs_id=o["obs_id"],
                            start_ms=o["start_ms"],
                            end_ms=o["end_ms"],
                            text=o["text"],
                            workspace_id=f"ws-{c['id']}",
                        )
                        for o in c["observations"]
                    ]
                    order = ("B", "C") if (idx % 2 == 0) else ("C", "B")
                    for cond in order:
                        sampler.mark(f"live_{cond}_{c['id']}")
                        ws_id = f"ws-{c['id']}"
                        t0 = time.perf_counter()
                        out = run_reasoning_workflow(
                            store=store,
                            scheduler=sched,
                            workspace_id=ws_id,
                            request_key=f"{meta['run_id']}-{c['id']}-{cond}",
                            goal=c["goal"],
                            observations=obs_list,
                            input_path=practice_csv,
                            workspace_root=project_root / "fixtures",
                            output_root=artifact_root,
                            enable_reviewer=(cond == "C"),
                            require_evidence=True,
                            planner_fn=_planner_strategy,
                            reviewer_fn=_reviewer_strategy if cond == "C" else None,
                            evidence_mode="quote_grounded",
                            # Historical Phase 2 frozen evaluation semantics (pre-D14).
                            require_untrusted_confirmation=False,
                        )
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        scored = score_live_case_outcome(case=c, outcome=out)
                        total_wait = float(out.planner_meta.get("queue_wait_ms", 0.0)) + float(
                            out.reviewer_meta.get("queue_wait_ms", 0.0)
                        )
                        total_ptok = int(out.planner_meta.get("prompt_tokens", 0)) + int(
                            out.reviewer_meta.get("prompt_tokens", 0)
                        )
                        total_ctok = int(out.planner_meta.get("completion_tokens", 0)) + int(
                            out.reviewer_meta.get("completion_tokens", 0)
                        )

                        ledger_rows.append(
                            {
                                "run_id": out.run_id,
                                "case_id": c["id"],
                                "category": c["category"],
                                "condition": cond,
                                "order_pair": "->".join(order),
                                "execution_mode": execution_mode,
                                "fixture_digest": cases_sha,
                                "model_profile": "P1-2048",
                                "role": "planner+reviewer" if cond == "C" else "planner",
                                "model_calls": out.model_calls,
                                "queue_wait_ms": round(total_wait, 2),
                                "total_ms": round(dt_ms, 2),
                                "stage_timings_ms": out.stage_timings_ms,
                                "prompt_tokens": total_ptok,
                                "completion_tokens": total_ctok,
                                "reviewer_verdict": out.reviewer_verdict.verdict if out.reviewer_verdict else None,
                                "reviewer_reason": out.reviewer_verdict.reason if out.reviewer_verdict else None,
                                "trace_ref": bc_trace_ref,
                                **scored,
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
            if run_condition_d:
                sampler.mark("live_condition_D_replay")
                store.record_observation(
                    workspace_id="ws-live-D",
                    source_digest=cases_sha,
                    obs_id="obs-004",
                    start_ms=4000,
                    end_ms=9000,
                    channel="transcript",
                    evidence_ref="live_bc_cases#00:04-00:09",
                    text_excerpt="Group by Region, sum Gross, then subtract refunds for each region.",
                )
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
                        "stage_timings_ms": {"total_ms": round(d_ms, 2)},
                        "expected_status": "completed",
                        "actual_status": d_payload["status"],
                        "verified_published": bool(d_payload["status"] == "completed" and d_receipt),
                        "runtime_error": False,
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
                print(
                    f"[Condition D] status={d_payload['status']} total={d_receipt['total_formatted']} "
                    f"model_calls={d_payload['model_calls']} ({d_ms:.1f}ms)"
                )

        sampler.stop("live_abcd_done")
        sampler.write_trace_jsonl(bc_trace)
        abcd_mem = sampler.summarize()

        p1_scaling: dict[str, Any] | None = None
        p0_scaling: dict[str, Any] | None = None
        if run_scaling:
            print(f"\nRunning live queue scaling sweep on P1 ({cfg_p1.model.accelerator}, 1, 2, 5, 10 jobs)...")
            p1_scaling = _run_live_queue_sweep(
                project_root=project_root,
                profile_id="P1",
                n_ctx=2048,
                depths=(1, 2, 5, 10),
                trace_path=p1_scale_trace,
                config_path=config_path,
                backend_factory=backend_factory,
            )
            print(f"Running matched live workload on P0 ({cfg_p1.model.accelerator}, 5 jobs, n_ctx=4096) for T13...")
            p0_scaling = _run_live_queue_sweep(
                project_root=project_root,
                profile_id="P0",
                n_ctx=4096,
                depths=(5,),
                trace_path=p0_scale_trace,
                config_path=config_path,
                backend_factory=backend_factory,
            )

    def _cond_summary(cond_name: str) -> dict[str, Any]:
        crows = [r for r in ledger_rows if r["condition"] == cond_name]
        times = [r["total_ms"] for r in crows]
        waits = [r["queue_wait_ms"] for r in crows]
        ok = sum(1 for r in crows if r["correct"])
        wrong_pub = sum(1 for r in crows if r.get("wrong_published_report"))
        blocked = sum(1 for r in crows if r.get("blocked_valid_report"))
        runtime_errs = sum(1 for r in crows if r.get("runtime_error"))
        calls = sum(r["model_calls"] for r in crows)
        tot_s = sum(times) / 1000.0
        return {
            "attempted": len(crows),
            "correct": ok,
            "accuracy_pct": round((ok / len(crows)) * 100.0, 2) if crows else 0.0,
            "wrong_published_reports": wrong_pub,
            "blocked_valid_reports": blocked,
            "runtime_errors": runtime_errs,
            "total_model_calls": calls,
            "median_total_ms": round(statistics.median(times), 2) if times else 0.0,
            "max_total_ms": round(max(times), 2) if times else 0.0,
            "median_queue_wait_ms": round(statistics.median(waits), 2) if waits else 0.0,
            "correct_reports_per_minute": round((ok / (tot_s / 60.0)) if tot_s > 0 else 0.0, 2),
        }

    live_runs_path = run_dir / "live_runs.jsonl"
    with live_runs_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in ledger_rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")

    summary = {
        "metadata": meta,
        "run_dir": str(run_dir),
        "execution_mode": execution_mode,
        "fixture_path": "fixtures/phase2/live_bc_cases.jsonl",
        "fixture_sha256": cases_sha,
        "model": {
            "model_id": info.model_id,
            "quantization": info.quantization,
            "model_sha256": info.model_sha256,
            "gpu_offload_confirmed": info.gpu_offload_confirmed,
            "gpu_offload_evidence": info.gpu_offload_evidence,
            "effective_n_gpu_layers": info.effective_n_gpu_layers,
            "profile": "P1",
            "n_ctx": info.effective_n_ctx,
        },
        "condition_A": _cond_summary("A"),
        "condition_B": _cond_summary("B"),
        "condition_C": _cond_summary("C"),
        "condition_D": _cond_summary("D"),
        "stage_bottlenecks": summarize_stage_bottlenecks(
            [r["stage_timings_ms"] for r in ledger_rows if r.get("stage_timings_ms")]
        ),
        "abcd_scheduler_stats": abcd_stats,
        "abcd_memory": {
            "peak_host_rss_bytes": abcd_mem["peak_process_rss_bytes"],
            "baseline_dedicated_vram_bytes": abcd_mem["baseline_dedicated_vram_bytes"],
            "peak_dedicated_vram_bytes": abcd_mem["peak_dedicated_vram_bytes"],
            "dedicated_vram_delta_estimate_bytes": abcd_mem["dedicated_vram_delta_estimate_bytes"],
            "wddm_attribution_caveat": abcd_mem["wddm_attribution_caveat"],
            "swap_growth_bytes": abcd_mem["swap_growth_bytes"],
            "monitoring_complete": abcd_mem["monitoring_complete"],
            "limitations": abcd_mem["limitations"],
        },
        "live_scaling_P1": p1_scaling,
        "live_scaling_P0": p0_scaling,
    }
    (run_dir / "live_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
