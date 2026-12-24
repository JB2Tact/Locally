"""Phase 2 workflow controller orchestrating tools, independent checks, store, and roles.

Critical boundaries:
- Replay (Condition D) bypasses InferenceScheduler completely (zero model calls).
- Model output is never treated as permission; controller validates schema, evidence IDs,
  evidence support, and runs the independent SQLite checker before publication.
- Unresolved requests (clarify / reject / checker failure) never publish a report or success receipt.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from locally.checks.sales import SalesCheckResult, verify_sales_summary
from locally.errors import LocallyError, OutputValidationError
from locally.roles import (
    PHASE2_SCHEMA_VERSION,
    BoundedObservation,
    PlannerClarify,
    PlannerPlan,
    ReviewerVerdict,
    build_planner_messages,
    build_reviewer_messages,
    clarification_question_for,
    parse_planner_reply,
    parse_reviewer_reply,
)
from locally.scheduler import (
    EngineUnavailableError,
    InferenceScheduler,
    ScheduledTaskSpec,
    TaskExecutionResult,
)
from locally.store import (
    ActiveSkillRecord,
    LocallyStore,
    RunOutcome,
    RunRecord,
    SkillRevisionRecord,
    StoreConflictError,
)
from locally.tools.sales import (
    TOOL_VERSION,
    SalesCalculationResult,
    SalesInputError,
    SalesLimits,
    SalesRule,
    calculate_sales_summary,
    sha256_file,
)


@dataclass(frozen=True)
class WorkflowOutcome:
    run_id: str
    status: RunOutcome
    reason: str
    model_calls: int
    clarify_field: Literal["group", "metric"] | None = None
    clarify_question: str | None = None
    rule: SalesRule | None = None
    published_path: Path | None = None
    receipt_path: Path | None = None
    receipt: dict[str, Any] | None = None
    planner_decision: PlannerPlan | PlannerClarify | None = None
    reviewer_verdict: ReviewerVerdict | None = None
    check_result: SalesCheckResult | None = None
    run_record: RunRecord | None = None


def _compute_request_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _detect_explicit_goal_conflict(goal: str | None, rule: SalesRule) -> str | None:
    """Block automatic skill reuse if the user's explicit instruction contradicts the saved rule."""
    if not goal:
        return None
    low = goal.lower()
    if rule.group == "Region" and ("by product" in low or "each product" in low or "per product" in low):
        return f"Explicit goal requests Product grouping, conflicting with saved rule group={rule.group}."
    if rule.group == "Product" and ("by region" in low or "each region" in low or "per region" in low):
        return f"Explicit goal requests Region grouping, conflicting with saved rule group={rule.group}."
    if rule.metric == "net" and ("before refunds" in low or "gross sales" in low or "pre-refund" in low):
        return f"Explicit goal requests gross metric, conflicting with saved rule metric={rule.metric}."
    if rule.metric == "gross" and (
        "after refunds" in low or "deduct refunds" in low or "net sales" in low or "subtract refunds" in low
    ):
        return f"Explicit goal requests net metric, conflicting with saved rule metric={rule.metric}."
    return None


def _verify_evidence_support(
    *,
    plan: PlannerPlan,
    observations: Sequence[BoundedObservation],
    require_evidence: bool,
) -> tuple[bool, str]:
    """Validate that cited evidence IDs exist in the current source and actually support the rule."""
    if not require_evidence and not plan.evidence_ids:
        return True, "ok_no_evidence_required"

    if require_evidence and not plan.evidence_ids:
        return False, "Teaching plan must cite at least one evidence_id from the current source."

    by_id = {ob.obs_id: ob for ob in observations}
    missing = [eid for eid in plan.evidence_ids if eid not in by_id]
    if missing:
        return False, f"Forged or unknown evidence_id(s): {missing}"

    cited = [by_id[eid] for eid in plan.evidence_ids]
    annotated_groups = {ob.annotated_group for ob in cited if ob.annotated_group is not None}
    annotated_metrics = {ob.annotated_metric for ob in cited if ob.annotated_metric is not None}

    # Detect contradictory annotations across cited observations.
    if len(annotated_groups) > 1:
        return False, f"Contradictory group evidence across cited observations: {sorted(annotated_groups)}"
    if len(annotated_metrics) > 1:
        return False, f"Contradictory metric evidence across cited observations: {sorted(annotated_metrics)}"

    if require_evidence:
        if annotated_groups and plan.group not in annotated_groups:
            return (
                False,
                f"Cited evidence supports group={sorted(annotated_groups)}, not proposed {plan.group!r}.",
            )
        if annotated_metrics and plan.metric not in annotated_metrics:
            return (
                False,
                f"Cited evidence supports metric={sorted(annotated_metrics)}, not proposed {plan.metric!r}.",
            )
        if not annotated_groups and not annotated_metrics:
            return (
                False,
                "Cited evidence lacks an independently annotated or approved rule convention.",
            )

    return True, "evidence_verified"


def _execute_checked_publication(
    *,
    store: LocallyStore,
    run: RunRecord,
    input_path: Path,
    workspace_root: Path,
    output_root: Path,
    rule: SalesRule,
    model_calls: int,
    limits: SalesLimits | None = None,
    tamper_staged_hook: Callable[[Path], None] | None = None,
) -> WorkflowOutcome:
    """Run calculator -> optional tamper test hook -> independent checker -> atomic publish."""
    staging_dir = output_root / "staging" / run.run_id
    staged_path = staging_dir / "summary.csv"
    published_path = output_root / "published" / run.run_id / "summary.csv"
    receipt_path = output_root / "published" / run.run_id / "receipt.json"
    quarantine_root = output_root / "quarantine"

    try:
        calc: SalesCalculationResult = calculate_sales_summary(
            input_path=input_path,
            staged_output_path=staged_path,
            workspace_root=workspace_root,
            output_root=output_root,
            rule=rule,
            limits=limits,
        )
    except (SalesInputError, LocallyError) as exc:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="invalid_input",
            stage="failed_calculation",
            reason=str(exc),
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="invalid_input",
            reason=str(exc),
            model_calls=model_calls,
            rule=rule,
            run_record=updated,
        )

    if tamper_staged_hook is not None:
        tamper_staged_hook(calc.staged_path)

    check = verify_sales_summary(
        source_path=calc.source_path,
        staged_path=calc.staged_path,
        group_field=rule.group,
        metric=rule.metric,
        expected_source_sha256=calc.source_sha256,
    )
    if not check.passed:
        reason = "Independent checker failed: " + "; ".join(check.reasons)
        updated = store.quarantine_staged_artifact(
            run_id=run.run_id,
            staged_path=calc.staged_path,
            quarantine_root=quarantine_root,
            reason=reason,
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=reason,
            model_calls=model_calls,
            rule=rule,
            check_result=check,
            run_record=updated,
        )

    store.prepare_publication(
        run_id=run.run_id,
        staged_path=calc.staged_path,
        staged_digest=check.staged_sha256,
        published_path=published_path,
        receipt_path=receipt_path,
        total_cents=check.expected_total_cents,
        row_count=check.expected_row_count,
        group_count=check.expected_group_count,
        model_calls=model_calls,
    )
    completed = store.finalize_publication(run_id=run.run_id)
    receipt = store.get_completed_receipt(run.run_id)
    return WorkflowOutcome(
        run_id=run.run_id,
        status="completed",
        reason=completed.reason,
        model_calls=model_calls,
        rule=rule,
        published_path=published_path,
        receipt_path=receipt_path,
        receipt=receipt,
        check_result=check,
        run_record=completed,
    )


def replay_verified_skill(
    *,
    store: LocallyStore,
    workspace_id: str,
    skill_id: str,
    revision: int,
    input_path: Path,
    workspace_root: Path,
    output_root: Path,
    request_key: str,
    goal: str | None = None,
    expected_schema_version: str = PHASE2_SCHEMA_VERSION,
    expected_tool_version: str = TOOL_VERSION,
    limits: SalesLimits | None = None,
    tamper_staged_hook: Callable[[Path], None] | None = None,
) -> WorkflowOutcome:
    """Condition D: Deterministic replay of an explicitly selected verified skill revision.

    Requires NO inference backend, NO model file, NO transcript, and performs 0 model calls.
    """
    input_digest = sha256_file(input_path) if input_path.is_file() else "missing_input"
    fingerprint = _compute_request_fingerprint(
        {
            "mode": "replay",
            "workspace_id": workspace_id,
            "skill_id": skill_id,
            "revision": revision,
            "input_digest": input_digest,
            "goal": goal or "",
        }
    )

    try:
        run, created = store.create_or_get_run(
            workspace_id=workspace_id,
            request_key=request_key,
            request_fingerprint=fingerprint,
            input_digest=input_digest,
            skill_id=skill_id,
            skill_revision=revision,
        )
    except StoreConflictError as exc:
        return WorkflowOutcome(
            run_id="",
            status="conflict",
            reason=str(exc),
            model_calls=0,
        )

    # Idempotent replay of an identical completed request returns the prior receipt immediately.
    if not created and run.status == "completed":
        return WorkflowOutcome(
            run_id=run.run_id,
            status="completed",
            reason="idempotent_existing_result",
            model_calls=run.model_calls,
            published_path=Path(run.published_path) if run.published_path else None,
            receipt_path=Path(run.receipt_path) if run.receipt_path else None,
            receipt=store.get_completed_receipt(run.run_id),
            run_record=run,
        )

    skill = store.get_skill_revision(
        workspace_id=workspace_id, skill_id=skill_id, revision=revision
    )
    if skill is None:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="skill_validation",
            reason=f"Skill revision {skill_id}@{revision} not found in workspace {workspace_id!r}.",
            model_calls=0,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=updated.reason,
            model_calls=0,
            run_record=updated,
        )

    if skill.state != "verified":
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="skill_validation",
            reason=f"Skill revision {skill_id}@{revision} is in state {skill.state!r}, not 'verified'.",
            model_calls=0,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=updated.reason,
            model_calls=0,
            run_record=updated,
        )

    if skill.schema_version != expected_schema_version or skill.tool_version != expected_tool_version:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="skill_validation",
            reason=(
                f"Incompatible skill versions: skill has schema={skill.schema_version!r}, "
                f"tool={skill.tool_version!r}; expected schema={expected_schema_version!r}, "
                f"tool={expected_tool_version!r}."
            ),
            model_calls=0,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=updated.reason,
            model_calls=0,
            run_record=updated,
        )

    rule = SalesRule(group=skill.group_field, metric=skill.metric)  # type: ignore[arg-type]
    conflict_msg = _detect_explicit_goal_conflict(goal, rule)
    if conflict_msg is not None:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="skill_validation",
            reason=conflict_msg,
            model_calls=0,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=conflict_msg,
            model_calls=0,
            rule=rule,
            run_record=updated,
        )

    return _execute_checked_publication(
        store=store,
        run=run,
        input_path=input_path,
        workspace_root=workspace_root,
        output_root=output_root,
        rule=rule,
        model_calls=0,
        limits=limits,
        tamper_staged_hook=tamper_staged_hook,
    )


def run_reasoning_workflow(
    *,
    store: LocallyStore,
    scheduler: InferenceScheduler,
    workspace_id: str,
    request_key: str,
    goal: str,
    observations: Sequence[BoundedObservation],
    input_path: Path,
    workspace_root: Path,
    output_root: Path,
    enable_reviewer: bool = False,
    require_evidence: bool = True,
    max_new_tokens: int = 96,
    limits: SalesLimits | None = None,
) -> WorkflowOutcome:
    """Conditions A (goal only), B (planner + evidence), and C (planner + optional reviewer).

    Uses one shared InferenceScheduler with fresh isolated turns per role and zero retry loops.
    """
    input_digest = sha256_file(input_path) if input_path.is_file() else "missing_input"
    obs_fingerprint = [
        {"id": o.obs_id, "start_ms": o.start_ms, "end_ms": o.end_ms, "text": o.text}
        for o in observations
    ]
    fingerprint = _compute_request_fingerprint(
        {
            "mode": "reasoning",
            "workspace_id": workspace_id,
            "goal": goal,
            "enable_reviewer": enable_reviewer,
            "input_digest": input_digest,
            "observations": obs_fingerprint,
        }
    )

    try:
        run, created = store.create_or_get_run(
            workspace_id=workspace_id,
            request_key=request_key,
            request_fingerprint=fingerprint,
            input_digest=input_digest,
        )
    except StoreConflictError as exc:
        return WorkflowOutcome(
            run_id="",
            status="conflict",
            reason=str(exc),
            model_calls=0,
        )

    if not created and run.status == "completed":
        return WorkflowOutcome(
            run_id=run.run_id,
            status="completed",
            reason="idempotent_existing_result",
            model_calls=run.model_calls,
            published_path=Path(run.published_path) if run.published_path else None,
            receipt_path=Path(run.receipt_path) if run.receipt_path else None,
            receipt=store.get_completed_receipt(run.run_id),
            run_record=run,
        )

    model_calls = 0
    planner_msgs = build_planner_messages(goal=goal, observations=observations)
    planner_task_id = f"{run.run_id}-planner-{uuid.uuid4().hex[:6]}"
    store.upsert_task_record(
        run_id=run.run_id,
        task_id=planner_task_id,
        role="planner",
        dependency_ids=(),
        state="submitted",
        deadline_at=None,
        reservation={"max_new_tokens": max_new_tokens},
        evidence_refs=[o.obs_id for o in observations],
    )

    try:
        planner_res: TaskExecutionResult = scheduler.submit(
            ScheduledTaskSpec(
                task_id=planner_task_id,
                workspace_id=workspace_id,
                role="planner",
                messages=tuple(planner_msgs),
                max_new_tokens=max_new_tokens,
            )
        ).result()
    except EngineUnavailableError as exc:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="runtime_unavailable",
            stage="planner",
            reason=str(exc),
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="runtime_unavailable",
            reason=str(exc),
            model_calls=model_calls,
            run_record=updated,
        )

    store.upsert_task_record(
        run_id=run.run_id,
        task_id=planner_task_id,
        role="planner",
        dependency_ids=(),
        state=planner_res.status,
        deadline_at=None,
        reservation={"reservation_bytes": planner_res.reservation_bytes},
        evidence_refs=[o.obs_id for o in observations],
    )

    if planner_res.status != "completed" or planner_res.reply is None:
        outcome_status: RunOutcome = (
            "runtime_unavailable"
            if planner_res.status == "runtime_unavailable"
            else ("cancelled" if planner_res.status in ("cancelled", "blocked") else "rejected")
        )
        reason = str(planner_res.error or f"Planner task ended in state {planner_res.status!r}.")
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status=outcome_status,
            stage="planner",
            reason=reason,
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status=outcome_status,
            reason=reason,
            model_calls=model_calls,
            run_record=updated,
        )

    model_calls += 1
    try:
        decision = parse_planner_reply(
            planner_res.reply.text, finish_reason=planner_res.reply.finish_reason
        )
    except OutputValidationError as exc:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="planner_validation",
            reason=f"Planner output rejected: {exc}",
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=updated.reason,
            model_calls=model_calls,
            run_record=updated,
        )

    if isinstance(decision, PlannerClarify):
        question = clarification_question_for(decision.field)
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="needs_input",
            stage="clarification",
            reason=f"Missing required choice: {decision.field}",
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="needs_input",
            reason=updated.reason,
            model_calls=model_calls,
            clarify_field=decision.field,
            clarify_question=question,
            planner_decision=decision,
            run_record=updated,
        )

    # Validate evidence IDs and evidence support BEFORE optional reviewer or tool execution.
    ev_ok, ev_reason = _verify_evidence_support(
        plan=decision,
        observations=observations,
        require_evidence=require_evidence,
    )
    if not ev_ok:
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="evidence_validation",
            reason=ev_reason,
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=ev_reason,
            model_calls=model_calls,
            planner_decision=decision,
            run_record=updated,
        )

    verdict: ReviewerVerdict | None = None
    if enable_reviewer:
        rev_msgs = build_reviewer_messages(
            goal=goal, observations=observations, proposed_plan=decision
        )
        rev_task_id = f"{run.run_id}-reviewer-{uuid.uuid4().hex[:6]}"
        store.upsert_task_record(
            run_id=run.run_id,
            task_id=rev_task_id,
            role="reviewer",
            dependency_ids=(planner_task_id,),
            state="submitted",
            deadline_at=None,
            reservation={"max_new_tokens": max_new_tokens},
            evidence_refs=list(decision.evidence_ids),
        )
        rev_res = scheduler.submit(
            ScheduledTaskSpec(
                task_id=rev_task_id,
                workspace_id=workspace_id,
                role="reviewer",
                messages=tuple(rev_msgs),
                max_new_tokens=max_new_tokens,
            )
        ).result()
        store.upsert_task_record(
            run_id=run.run_id,
            task_id=rev_task_id,
            role="reviewer",
            dependency_ids=(planner_task_id,),
            state=rev_res.status,
            deadline_at=None,
            reservation={"reservation_bytes": rev_res.reservation_bytes},
            evidence_refs=list(decision.evidence_ids),
        )
        if rev_res.status != "completed" or rev_res.reply is None:
            outcome_status = (
                "runtime_unavailable"
                if rev_res.status == "runtime_unavailable"
                else ("cancelled" if rev_res.status in ("cancelled", "blocked") else "rejected")
            )
            reason = str(rev_res.error or f"Reviewer task ended in state {rev_res.status!r}.")
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status=outcome_status,
                stage="reviewer",
                reason=reason,
                model_calls=model_calls,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status=outcome_status,
                reason=reason,
                model_calls=model_calls,
                planner_decision=decision,
                run_record=updated,
            )

        model_calls += 1
        try:
            verdict = parse_reviewer_reply(
                rev_res.reply.text, finish_reason=rev_res.reply.finish_reason
            )
        except OutputValidationError as exc:
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status="rejected",
                stage="reviewer_validation",
                reason=f"Reviewer output rejected: {exc}",
                model_calls=model_calls,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status="rejected",
                reason=updated.reason,
                model_calls=model_calls,
                planner_decision=decision,
                run_record=updated,
            )

        # Single verdict; no role-to-role retry loop. On disagreement, clarify or stop.
        if verdict.verdict == "clarify" and verdict.field is not None:
            question = clarification_question_for(verdict.field)
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status="needs_input",
                stage="reviewer_clarification",
                reason=f"Reviewer requested clarification on {verdict.field}: {verdict.reason}",
                model_calls=model_calls,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status="needs_input",
                reason=updated.reason,
                model_calls=model_calls,
                clarify_field=verdict.field,
                clarify_question=question,
                planner_decision=decision,
                reviewer_verdict=verdict,
                run_record=updated,
            )
        if verdict.verdict == "reject":
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status="rejected",
                stage="reviewer_rejected",
                reason=f"Reviewer rejected plan: {verdict.reason}",
                model_calls=model_calls,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status="rejected",
                reason=updated.reason,
                model_calls=model_calls,
                planner_decision=decision,
                reviewer_verdict=verdict,
                run_record=updated,
            )

    rule = SalesRule(group=decision.group, metric=decision.metric)
    outcome = _execute_checked_publication(
        store=store,
        run=run,
        input_path=input_path,
        workspace_root=workspace_root,
        output_root=output_root,
        rule=rule,
        model_calls=model_calls,
        limits=limits,
    )
    return WorkflowOutcome(
        run_id=outcome.run_id,
        status=outcome.status,
        reason=outcome.reason,
        model_calls=outcome.model_calls,
        rule=outcome.rule,
        published_path=outcome.published_path,
        receipt_path=outcome.receipt_path,
        receipt=outcome.receipt,
        planner_decision=decision,
        reviewer_verdict=verdict,
        check_result=outcome.check_result,
        run_record=outcome.run_record,
    )


def promote_reviewed_rule(
    *,
    store: LocallyStore,
    workspace_id: str,
    skill_id: str,
    rule: SalesRule,
    source_digest: str,
    evidence_ids: Sequence[str],
    origin_label: str,
    practice_input_path: Path,
    workspace_root: Path,
    output_root: Path,
    approval_actor: str,
    expected_change_counter: int,
    request_key: str,
) -> tuple[SkillRevisionRecord, ActiveSkillRecord, WorkflowOutcome]:
    """Create draft -> run verified practice -> mark practiced -> conditionally promote."""
    draft = store.create_draft_skill(
        workspace_id=workspace_id,
        skill_id=skill_id,
        group_field=rule.group,
        metric=rule.metric,
        schema_version=PHASE2_SCHEMA_VERSION,
        tool_version=TOOL_VERSION,
        source_digest=source_digest,
        evidence_ids=evidence_ids,
        origin_label=origin_label,
    )

    practice_digest = sha256_file(practice_input_path)
    fingerprint = _compute_request_fingerprint(
        {
            "mode": "practice",
            "workspace_id": workspace_id,
            "skill_id": skill_id,
            "revision": draft.revision,
            "practice_digest": practice_digest,
            "rule": {"group": rule.group, "metric": rule.metric},
        }
    )
    run, _ = store.create_or_get_run(
        workspace_id=workspace_id,
        request_key=request_key,
        request_fingerprint=fingerprint,
        input_digest=practice_digest,
        skill_id=skill_id,
        skill_revision=draft.revision,
    )
    practice_outcome = _execute_checked_publication(
        store=store,
        run=run,
        input_path=practice_input_path,
        workspace_root=workspace_root,
        output_root=output_root,
        rule=rule,
        model_calls=0,
    )
    if practice_outcome.status != "completed":
        raise LocallyError(
            f"Practice run failed ({practice_outcome.status}): {practice_outcome.reason}"
        )

    store.mark_skill_practiced(
        workspace_id=workspace_id,
        skill_id=skill_id,
        revision=draft.revision,
        practice_digest=practice_digest,
        practice_receipt_id=practice_outcome.run_id,
    )
    verified, active = store.promote_skill_revision(
        workspace_id=workspace_id,
        skill_id=skill_id,
        revision=draft.revision,
        approval_actor=approval_actor,
        expected_change_counter=expected_change_counter,
    )
    return verified, active, practice_outcome
