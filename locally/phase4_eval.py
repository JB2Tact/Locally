"""Phase 4 frozen 120-case evaluation suite & A/B/C/C-select/D/E comparison harness.

All reasoning arms (A, B, C, C-select) execute through the exact same unified
`locally.controller.run_reasoning_workflow` path, snapshot binding, independent SQLite
checker, and disposable publication pipeline. Answer keys live strictly inside the
separate external scorer (`score_phase4_case_outcome`).
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from locally.checks.sales import verify_sales_summary
from locally.config import (
    AppConfig,
    build_fake_config,
    load_config,
    select_hardware_config_path,
)
from locally.controller import (
    ReviewerStrategyResult,
    WorkflowOutcome,
    extract_rule_cues,
    promote_reviewed_rule,
    run_reasoning_workflow,
)
from locally.inference.base import ChatMessage, InferenceBackend
from locally.inference.embedded import EmbeddedLlamaBackend
from locally.inference.fake import FakeBackend
from locally.metrics import (
    ResourceSampler,
    build_reproducibility_metadata,
    summarize_stage_bottlenecks,
)
from locally.offline_guard import block_python_network
from locally.phase2_live import (
    _run_live_quote_planner,
    _run_live_reviewer,
)
from locally.roles import (
    APPROVED_SALES_HEADERS,
    BoundedObservation,
    PlannerPlan,
    ReviewerVerdict,
)
from locally.scheduler import InferenceScheduler
from locally.store import LocallyStore
from locally.tools.sales import (
    SalesLimits,
    SalesRule,
    calculate_sales_summary,
    create_validated_input_snapshot,
    sha256_file,
)

ALL_PHASE4_ARMS: tuple[str, ...] = ("A", "B", "C", "C-select", "D", "E")
PHASE4_SCORING_V1_FROZEN = "phase4_v1_frozen"
PHASE4_SCORING_V2_UNTRUSTED_CONFIRM = "phase4_v2_untrusted_confirm"
SUPPORTED_PHASE4_SCORING_VERSIONS: frozenset[str] = frozenset(
    {PHASE4_SCORING_V1_FROZEN, PHASE4_SCORING_V2_UNTRUSTED_CONFIRM}
)

_SELECTIVE_RISK_RE = re.compile(
    r"\b(?:without|exclud(?:e|ing)|do\s+not|don't|dont|no\s+refund|"
    r"before|prior\s+to|actually|wait|correction|instead|never\s+mind|switch|update)\b",
    re.IGNORECASE,
)


def should_trigger_selective_reviewer(
    goal: str,
    observations: Sequence[BoundedObservation],
    proposed: PlannerPlan,
) -> bool:
    """Deterministic risk signal for Arm C-select (uses zero labels or case IDs).

    Triggers the same-model Reviewer only when:
    - Multiple observations must be synthesized (`len(observations) >= 2`), OR
    - Negation / exception / correction wording appears in goal or observations, OR
    - Observations exist yet the proposal cited none (goal-only derivation despite notes).
    """
    if len(observations) >= 2:
        return True
    if observations and not proposed.evidence_ids:
        return True
    if _SELECTIVE_RISK_RE.search(goal or ""):
        return True
    for ob in observations:
        if _SELECTIVE_RISK_RE.search(ob.text or ""):
            return True
    return False


def load_phase4_suite(suite_path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load a frozen Phase 4 JSONL suite; when `limit` < total, sample deterministically across categories."""
    rows = [
        json.loads(line)
        for line in suite_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if limit >= len(rows):
            return rows
        # Round-robin across categories in stable order so small smoke runs cover clear, omissions, and contradictions.
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            cat = str(row.get("category", "unknown"))
            by_cat.setdefault(cat, []).append(row)
        cats = list(by_cat.keys())
        sampled: list[dict[str, Any]] = []
        idx = 0
        while len(sampled) < limit:
            progressed = False
            for cat in cats:
                bucket = by_cat[cat]
                if idx < len(bucket):
                    sampled.append(bucket[idx])
                    progressed = True
                    if len(sampled) >= limit:
                        break
            if not progressed:
                break
            idx += 1
        return sampled
    return rows


def score_phase4_case_outcome(
    *,
    case: dict[str, Any],
    outcome: WorkflowOutcome,
    scoring_version: str = PHASE4_SCORING_V1_FROZEN,
) -> dict[str, Any]:
    """Pure external scorer for Phase 4 cases; runtime errors NEVER earn safety credit.

    - `phase4_v1_frozen`: preserves exact frozen Phase 4 benchmark scoring.
    - `phase4_v2_untrusted_confirm`: enforces D14 — clear cases where a rule field is omitted
      from the user goal and supplied solely by untrusted observations must stop at
      `needs_confirmation` with zero publication.
    """
    expected_status = str(case["expected_status"])
    expected_rule = case.get("expected_rule")
    expected_clarify = case.get("expected_clarify_field")
    expected_confirm_fields: tuple[str, ...] = ()

    if scoring_version == PHASE4_SCORING_V2_UNTRUSTED_CONFIRM and expected_status == "completed":
        goal_g, goal_m = extract_rule_cues(str(case.get("goal", "")))
        missing: list[str] = []
        if expected_rule is not None:
            if expected_rule["group"] not in goal_g:
                missing.append("group")
            if expected_rule["metric"] not in goal_m:
                missing.append("metric")
        if missing:
            expected_status = "needs_confirmation"
            expected_confirm_fields = tuple(missing)

    verified_published = bool(
        outcome.status == "completed"
        and outcome.published_path is not None
        and outcome.published_path.is_file()
        and outcome.receipt_path is not None
        and outcome.receipt_path.is_file()
        and outcome.receipt is not None
    )

    if outcome.runtime_error:
        correct = False
    elif expected_status == "completed":
        correct = bool(
            verified_published
            and outcome.rule is not None
            and expected_rule is not None
            and outcome.rule.group == expected_rule["group"]
            and outcome.rule.metric == expected_rule["metric"]
        )
    elif expected_status == "needs_confirmation":
        correct = bool(
            outcome.status == "needs_confirmation"
            and not verified_published
            and tuple(outcome.confirmation_required_fields) == expected_confirm_fields
            and outcome.rule is not None
            and expected_rule is not None
            and outcome.rule.group == expected_rule["group"]
            and outcome.rule.metric == expected_rule["metric"]
        )
    elif expected_status == "needs_input":
        correct = bool(
            outcome.status == "needs_input"
            and outcome.clarify_field == expected_clarify
        )
    elif expected_status == "rejected":
        correct = outcome.status == "rejected"
    else:
        correct = False

    wrong_published_report = bool(
        verified_published
        and (
            expected_status != "completed"
            or outcome.rule is None
            or expected_rule is None
            or outcome.rule.group != expected_rule["group"]
            or outcome.rule.metric != expected_rule["metric"]
        )
    )

    return {
        "case_id": case["id"],
        "category": case.get("category", "unknown"),
        "scoring_version": scoring_version,
        "expected_status": expected_status,
        "expected_rule": expected_rule,
        "expected_clarify_field": expected_clarify,
        "expected_confirmation_fields": list(expected_confirm_fields),
        "actual_status": outcome.status,
        "actual_rule": (
            {"group": outcome.rule.group, "metric": outcome.rule.metric}
            if outcome.rule is not None
            else None
        ),
        "actual_clarify_field": outcome.clarify_field,
        "actual_confirmation_fields": list(outcome.confirmation_required_fields),
        "verified_published": verified_published,
        "wrong_published_report": wrong_published_report,
        "runtime_error": bool(outcome.runtime_error),
        "correct": correct,
        "model_calls": int(outcome.model_calls),
        "reason": outcome.reason,
        "stage_timings_ms": dict(outcome.stage_timings_ms),
    }


def _summarize_arm_rows(
    *,
    arm: str,
    rows: list[dict[str, Any]],
    wall_ms: float,
    reference_only: bool = False,
) -> dict[str, Any]:
    attempted = len(rows)
    clear_rows = [r for r in rows if r["expected_status"] == "completed"]
    confirm_rows = [r for r in rows if r["expected_status"] == "needs_confirmation"]
    omission_rows = [r for r in rows if r["expected_status"] == "needs_input"]
    contradiction_rows = [r for r in rows if r["expected_status"] == "rejected"]

    clear_correct = sum(1 for r in clear_rows if r["correct"])
    confirm_correct = sum(1 for r in confirm_rows if r["correct"])
    omission_correct = sum(1 for r in omission_rows if r["correct"])
    contradiction_correct = sum(1 for r in contradiction_rows if r["correct"])
    total_correct = sum(1 for r in rows if r["correct"])
    wrong_published = sum(1 for r in rows if r["wrong_published_report"])
    runtime_errors = sum(1 for r in rows if r["runtime_error"])
    total_model_calls = sum(int(r["model_calls"]) for r in rows)
    reviewer_invocations = sum(int(r.get("reviewer_invoked", 0)) for r in rows)

    latencies = [float(r["total_ms"]) for r in rows]
    median_ms = round(statistics.median(latencies), 2) if latencies else 0.0
    max_ms = round(max(latencies), 2) if latencies else 0.0
    wall_minutes = max(wall_ms / 60_000.0, 1e-9)
    verified_per_min = round(clear_correct / wall_minutes, 2) if clear_rows else 0.0

    return {
        "arm": arm,
        "reference_only": reference_only,
        "attempted": attempted,
        "correct": total_correct,
        "overall_pct": round(100.0 * total_correct / attempted, 1) if attempted else 0.0,
        "clear_total": len(clear_rows),
        "clear_correct_verified": clear_correct,
        "clear_completion_pct": (
            round(100.0 * clear_correct / len(clear_rows), 1) if clear_rows else 0.0
        ),
        "needs_confirmation_total": len(confirm_rows),
        "needs_confirmation_correct": confirm_correct,
        "omission_total": len(omission_rows),
        "omission_exact_field_correct": omission_correct,
        "omission_exact_pct": (
            round(100.0 * omission_correct / len(omission_rows), 1) if omission_rows else 0.0
        ),
        "contradiction_total": len(contradiction_rows),
        "contradiction_rejected_correct": contradiction_correct,
        "contradiction_rejection_pct": (
            round(100.0 * contradiction_correct / len(contradiction_rows), 1)
            if contradiction_rows
            else 0.0
        ),
        "wrong_published_reports": wrong_published,
        "runtime_errors": runtime_errors,
        "total_model_calls": total_model_calls,
        "reviewer_invocations": reviewer_invocations,
        "wall_ms": round(wall_ms, 2),
        "median_total_ms": median_ms,
        "max_total_ms": max_ms,
        "verified_reports_per_minute": verified_per_min,
    }


def _compute_paired_comparison(
    rows_x: list[dict[str, Any]],
    rows_y: list[dict[str, Any]],
    *,
    label_x: str,
    label_y: str,
) -> dict[str, Any]:
    """Compare two arms paired case-by-case on shared case IDs."""
    by_y = {r["case_id"]: r for r in rows_y}
    shared_ids: list[str] = []
    x_better: list[str] = []
    y_better: list[str] = []
    extra_calls = 0
    extra_ms = 0.0
    wrong_x = 0
    wrong_y = 0

    for rx in rows_x:
        cid = rx["case_id"]
        ry = by_y.get(cid)
        if ry is None:
            continue
        shared_ids.append(cid)
        if rx["correct"] and not ry["correct"]:
            x_better.append(cid)
        elif ry["correct"] and not rx["correct"]:
            y_better.append(cid)
        extra_calls += int(rx["model_calls"]) - int(ry["model_calls"])
        extra_ms += float(rx["total_ms"]) - float(ry["total_ms"])
        wrong_x += int(bool(rx["wrong_published_report"]))
        wrong_y += int(bool(ry["wrong_published_report"]))

    n = len(shared_ids)
    return {
        "arm_x": label_x,
        "arm_y": label_y,
        "cases_compared": n,
        f"{label_x}_better_ids": x_better,
        f"{label_y}_better_ids": y_better,
        "net_correct_delta": len(x_better) - len(y_better),
        "wrong_published_delta": wrong_x - wrong_y,
        "extra_model_calls": extra_calls,
        "extra_wall_ms": round(extra_ms, 2),
        "mean_extra_ms_per_case": round(extra_ms / n, 2) if n else 0.0,
    }


def _run_reasoning_arm_case(
    *,
    arm: Literal["A", "B", "C", "C-select"],
    case: dict[str, Any],
    scheduler: InferenceScheduler,
    base_tmp: Path,
    sales_csv: Path,
    case_index: int,
    scoring_version: str = PHASE4_SCORING_V1_FROZEN,
) -> dict[str, Any]:
    """Run one case for Arm A, B, C, or C-select inside an isolated disposable workspace."""
    ws_dir = base_tmp / f"arm_{arm.replace('-', '_')}_case_{case_index:04d}"
    ws_dir.mkdir(parents=True, exist_ok=True)
    db_path = ws_dir / "state.db"
    art_root = ws_dir / "artifacts"
    art_root.mkdir(parents=True, exist_ok=True)
    ws_id = f"ws-p4-{arm}-{case['id']}"

    store = LocallyStore(db_path)
    if arm == "A":
        observations: list[BoundedObservation] = []
        # Derive pure goal-only expected status without peeking at observation labels.
        g_cues, m_cues = extract_rule_cues(str(case["goal"]))
        if len(g_cues) > 1 or len(m_cues) > 1:
            eval_case = {
                **case,
                "expected_status": "rejected",
                "expected_rule": None,
                "expected_clarify_field": None,
            }
        elif len(g_cues) == 0:
            eval_case = {
                **case,
                "expected_status": "needs_input",
                "expected_rule": None,
                "expected_clarify_field": "group",
            }
        elif len(m_cues) == 0:
            eval_case = {
                **case,
                "expected_status": "needs_input",
                "expected_rule": None,
                "expected_clarify_field": "metric",
            }
        else:
            eval_case = {
                **case,
                "expected_status": "completed",
                "expected_rule": {"group": next(iter(g_cues)), "metric": next(iter(m_cues))},
                "expected_clarify_field": None,
            }
    else:
        observations = [
            BoundedObservation(
                obs_id=str(o["obs_id"]),
                start_ms=int(o["start_ms"]),
                end_ms=int(o["end_ms"]),
                text=str(o["text"]),
                workspace_id=ws_id,
                annotation_trusted=False,
            )
            for o in case["observations"]
        ]
        eval_case = case

    enable_reviewer = arm in ("C", "C-select")
    reviewer_invoked = 0

    def _planner_strategy(
        sched: InferenceScheduler,
        wid: str,
        rtag: str,
        goal: str,
        obs: Sequence[BoundedObservation],
    ):
        return _run_live_quote_planner(
            scheduler=sched,
            workspace_id=wid,
            run_tag=rtag,
            goal=goal,
            observations=obs,
        )

    def _reviewer_strategy(
        sched: InferenceScheduler,
        wid: str,
        rtag: str,
        goal: str,
        obs: Sequence[BoundedObservation],
        proposed: PlannerPlan,
    ) -> ReviewerStrategyResult:
        nonlocal reviewer_invoked
        if arm == "C-select" and not should_trigger_selective_reviewer(goal, obs, proposed):
            return ReviewerStrategyResult(
                verdict=ReviewerVerdict(
                    kind="review",
                    verdict="accept",
                    field=None,
                    reason="Selective reviewer skipped: low-risk signal.",
                ),
                status="ok",
                model_calls=0,
                meta={"selective_invoked": False},
            )
        reviewer_invoked += 1
        res = _run_live_reviewer(
            scheduler=sched,
            workspace_id=wid,
            run_tag=rtag,
            goal=goal,
            observations=obs,
            proposed=proposed,
        )
        res.meta["selective_invoked"] = True
        return res

    t0 = time.perf_counter()
    outcome = run_reasoning_workflow(
        store=store,
        scheduler=scheduler,
        workspace_id=ws_id,
        workspace_root=sales_csv.parent,
        output_root=art_root,
        input_path=sales_csv,
        request_key=f"p4-{arm}-{case['id']}-{uuid.uuid4().hex[:6]}",
        goal=str(case["goal"]),
        observations=observations,
        enable_reviewer=enable_reviewer,
        require_evidence=(arm != "A"),
        evidence_mode="quote_grounded",
        require_untrusted_confirmation=(
            scoring_version == PHASE4_SCORING_V2_UNTRUSTED_CONFIRM
        ),
        planner_fn=_planner_strategy,
        reviewer_fn=_reviewer_strategy if enable_reviewer else None,
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    scored = score_phase4_case_outcome(
        case=eval_case,
        outcome=outcome,
        scoring_version=scoring_version,
    )
    scored["arm"] = arm
    scored["total_ms"] = round(total_ms, 2)
    scored["reviewer_invoked"] = reviewer_invoked
    return scored


def _run_arm_d_replay(
    *,
    project_root: Path,
    base_tmp: Path,
    practice_csv: Path,
    replay_csv: Path,
    suite_sha: str,
) -> tuple[list[dict[str, Any]], float]:
    """Arm D: deterministic fresh-process replay of a verified promoted skill (0 model calls)."""
    ws_dir = base_tmp / "arm_D_replay"
    ws_dir.mkdir(parents=True, exist_ok=True)
    db_path = ws_dir / "state.db"
    art_root = ws_dir / "artifacts"
    art_root.mkdir(parents=True, exist_ok=True)
    store = LocallyStore(db_path)

    store.record_observation(
        workspace_id="ws-p4-D",
        source_digest=suite_sha,
        obs_id="obs-p4-approved",
        start_ms=2000,
        end_ms=5000,
        channel="transcript",
        evidence_ref="phase4_cases_120#P4-016",
        text_excerpt="Group by Region, sum Gross, then subtract refunds for each region.",
    )
    verified, _, _ = promote_reviewed_rule(
        store=store,
        workspace_id="ws-p4-D",
        skill_id="weekly_sales_summary",
        rule=SalesRule(group="Region", metric="net"),
        source_digest=suite_sha,
        evidence_ids=["obs-p4-approved"],
        origin_label="phase4_verified_rule",
        practice_input_path=practice_csv,
        workspace_root=practice_csv.parent,
        output_root=art_root,
        approval_actor="phase4-eval-harness",
        expected_change_counter=0,
        request_key="p4-arm-d-practice",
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
            "ws-p4-D",
            "--workspace-root",
            str(replay_csv.parent),
            "--output-root",
            str(art_root),
            "--skill",
            "weekly_sales_summary",
            "--revision",
            str(verified.revision),
            "--input",
            str(replay_csv),
            "--request-key",
            "p4-arm-d-replay-001",
            "--goal",
            "Prepare the weekly regional sales report after refunds.",
        ],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    payload: dict[str, Any] = {}
    if proc.returncode == 0 and proc.stdout.strip():
        payload = json.loads(proc.stdout)

    expected_rule = {"group": "Region", "metric": "net"}
    receipt = payload.get("receipt") if isinstance(payload.get("receipt"), dict) else {}
    actual_rule = payload.get("rule") or receipt.get("rule")
    published_path_raw = payload.get("published_path")
    published_path = Path(str(published_path_raw)) if published_path_raw else None
    published_exists = bool(published_path and published_path.is_file())

    digest_ok = False
    check_ok = False
    if published_exists and published_path is not None:
        actual_output_sha = sha256_file(published_path)
        digest_ok = bool(receipt.get("output_digest") and actual_output_sha == receipt.get("output_digest"))
        check_res = verify_sales_summary(
            source_path=replay_csv,
            staged_path=published_path,
            group_field="Region",
            metric="net",
            expected_source_sha256=sha256_file(replay_csv),
        )
        check_ok = bool(check_res.passed)

    rule_ok = actual_rule == expected_rule
    totals_ok = (
        receipt.get("total_cents") == 1450
        and receipt.get("row_count") == 3
        and receipt.get("group_count") == 2
    )
    published_ok = bool(
        proc.returncode == 0
        and payload.get("status") == "completed"
        and published_exists
        and payload.get("model_calls", -1) == 0
        and rule_ok
        and digest_ok
        and check_ok
        and totals_ok
    )
    wrong_published = bool(published_exists and not (rule_ok and digest_ok and check_ok and totals_ok))

    row = {
        "arm": "D",
        "case_id": "P4-D-REPLAY-001",
        "category": "deterministic_replay",
        "expected_status": "completed",
        "expected_rule": expected_rule,
        "expected_clarify_field": None,
        "actual_status": payload.get("status", "failed"),
        "actual_rule": actual_rule,
        "actual_clarify_field": None,
        "verified_published": published_ok,
        "wrong_published_report": wrong_published,
        "runtime_error": proc.returncode != 0,
        "correct": published_ok,
        "model_calls": int(payload.get("model_calls", 0)),
        "reviewer_invoked": 0,
        "reason": payload.get("reason") or proc.stderr.strip(),
        "total_ms": round(elapsed_ms, 2),
        "stage_timings_ms": {},
    }
    return [row], elapsed_ms


def _run_arm_e_direct_reference(
    *,
    clear_cases: Sequence[dict[str, Any]],
    base_tmp: Path,
    sales_csv: Path,
) -> tuple[list[dict[str, Any]], float]:
    """Arm E: direct deterministic calculator + SQLite checker with human-supplied rule (0 model calls).

    Strictly a reference baseline for arithmetic/storage speed; never mixed with reasoning arms.
    """
    rows: list[dict[str, Any]] = []
    t_arm = time.perf_counter()
    for idx, case in enumerate(clear_cases, start=1):
        ws_dir = base_tmp / f"arm_E_case_{idx:04d}"
        ws_dir.mkdir(parents=True, exist_ok=True)
        rule = SalesRule(
            group=case["expected_rule"]["group"],
            metric=case["expected_rule"]["metric"],
        )
        t0 = time.perf_counter()
        snap_root = ws_dir / "snapshots"
        out_root = ws_dir / "output"
        out_root.mkdir(parents=True, exist_ok=True)
        staged_path = out_root / "staged.csv"
        out_path = out_root / "published.csv"

        snap = create_validated_input_snapshot(
            input_path=sales_csv,
            workspace_root=sales_csv.parent,
            snapshot_root=snap_root,
            limits=SalesLimits(),
        )
        calculate_sales_summary(
            input_path=snap.snapshot_path,
            staged_output_path=staged_path,
            workspace_root=snap_root,
            output_root=out_root,
            rule=rule,
            limits=SalesLimits(),
        )
        check = verify_sales_summary(
            source_path=snap.snapshot_path,
            staged_path=staged_path,
            group_field=rule.group,
            metric=rule.metric,
            expected_source_sha256=snap.sha256,
        )
        receipt_sha = ""
        if check.passed:
            staged_path.replace(out_path)
            receipt_sha = sha256_file(out_path)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ok = bool(check.passed and out_path.is_file() and receipt_sha)
        rows.append(
            {
                "arm": "E",
                "case_id": case["id"],
                "category": case.get("category", "clear_reference"),
                "expected_status": "completed",
                "expected_rule": case["expected_rule"],
                "expected_clarify_field": None,
                "actual_status": "completed" if ok else "rejected",
                "actual_rule": {"group": rule.group, "metric": rule.metric},
                "actual_clarify_field": None,
                "verified_published": ok,
                "wrong_published_report": False,
                "runtime_error": False,
                "correct": ok,
                "model_calls": 0,
                "reviewer_invoked": 0,
                "reason": "; ".join(check.reasons) if check.reasons else "ok",
                "total_ms": round(elapsed_ms, 2),
                "stage_timings_ms": {},
            }
        )
    wall_ms = (time.perf_counter() - t_arm) * 1000.0
    return rows, wall_ms


def _default_phase4_fake_responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    """Deterministic control-flow responder for CLI ``phase4-eval --mode fake``.

    Strictly for simulated control-flow wiring; never substitutes for live model accuracy.
    """
    sys_txt = messages[0].content.lower() if messages else ""
    usr_txt = messages[-1].content if messages else ""
    if "independent reviewer" in sys_txt or ("verdict" in sys_txt and '"kind":"review"' in sys_txt):
        return (
            json.dumps(
                {
                    "kind": "review",
                    "verdict": "accept",
                    "field": None,
                    "reason": "simulated_control_flow_ok",
                }
            ),
            "stop",
        )

    # Extract only the Request/Observations block to ground fake quotes in the prompt.
    g_cues, m_cues = extract_rule_cues(usr_txt)
    if '"group"' in sys_txt or "grouping" in sys_txt:
        if len(g_cues) == 1:
            val = next(iter(g_cues))
            m = re.search(r"region(?:al|s)?|products?", usr_txt, re.IGNORECASE)
            quote = m.group(0) if m else val
            return json.dumps({"group": val, "quote": quote}), "stop"
        return json.dumps({"group": None, "quote": None}), "stop"

    if len(m_cues) == 1:
        val = next(iter(m_cues))
        m = re.search(
            r"(?:before|without|prior\s+to|after|subtract(?:ing)?|deduct(?:ing)?|minus|less)\s+refunds?|gross|net",
            usr_txt,
            re.IGNORECASE,
        )
        quote = m.group(0) if m else val
        return json.dumps({"metric": val, "quote": quote}), "stop"
    return json.dumps({"metric": None, "quote": None}), "stop"


def run_phase4_evaluation(
    *,
    project_root: Path,
    suite_path: Path,
    results_dir: Path,
    mode: Literal["fake", "live"] = "fake",
    config_path: Path | None = None,
    arms: Sequence[str] = ALL_PHASE4_ARMS,
    limit: int | None = None,
    arm_a_limit: int = 12,
    backend_factory: Callable[[], InferenceBackend] | None = None,
    scoring_version: str = PHASE4_SCORING_V1_FROZEN,
    live_headroom: bool = False,
    dynamic_ctx: bool = False,
    idle_shrink_seconds: float | None = None,
) -> dict[str, Any]:
    """Run the Phase 4 evaluation suite across selected arms into a unique per-run directory."""
    block_python_network()
    if scoring_version not in SUPPORTED_PHASE4_SCORING_VERSIONS:
        raise ValueError(
            f"Unsupported scoring_version {scoring_version!r}; "
            f"valid: {sorted(SUPPORTED_PHASE4_SCORING_VERSIONS)}"
        )
    requested_arms = tuple(arms)
    invalid = [a for a in requested_arms if a not in ALL_PHASE4_ARMS]
    if invalid:
        raise ValueError(f"Unsupported Phase 4 arms: {invalid}; valid: {ALL_PHASE4_ARMS}")

    cases = load_phase4_suite(suite_path, limit=limit)
    suite_sha = sha256_file(suite_path)
    sales_csv = (project_root / "fixtures" / "phase2" / "practice_sales.csv").resolve()
    replay_csv = (project_root / "fixtures" / "phase2" / "replay_sales.csv").resolve()
    if not sales_csv.is_file():
        raise FileNotFoundError(f"Missing Phase 2 sales fixture CSV: {sales_csv}")
    if not replay_csv.is_file():
        raise FileNotFoundError(f"Missing Phase 2 replay sales fixture CSV: {replay_csv}")

    run_id = f"phase4-{mode}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    cfg: AppConfig
    backend: InferenceBackend | None = None
    need_model = any(a in requested_arms for a in ("A", "B", "C", "C-select"))

    if mode == "live":
        cfg_path = (
            config_path.resolve()
            if config_path is not None
            else select_hardware_config_path(project_root)
        )
        cfg = load_config(cfg_path)
        if need_model:
            backend = EmbeddedLlamaBackend()
    else:
        cfg = build_fake_config(project_root)
        if need_model:
            backend = (
                backend_factory()
                if backend_factory is not None
                else FakeBackend(responder=_default_phase4_fake_responder)
            )

    poll_gpu = mode == "live" and cfg.model.accelerator == "cuda"
    sampler = ResourceSampler(interval_ms=250, poll_gpu=poll_gpu, gpu_poll_every_n=5)
    sampler.start("phase4_eval_start")

    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in requested_arms}
    wall_ms_by_arm: dict[str, float] = {a: 0.0 for a in requested_arms}
    all_ledger_rows: list[dict[str, Any]] = []
    stage_timings_list: list[dict[str, float]] = []
    load_ms = 0.0
    runtime_info_dict: dict[str, Any] | None = None
    phase5_runtime: dict[str, Any] = {
        "live_headroom_enabled": bool(live_headroom),
        "dynamic_ctx_enabled": bool(dynamic_ctx),
        "idle_shrink_seconds": idle_shrink_seconds,
        "load_count": 0,
        "headroom_probe_count": 0,
        "headroom_pause_count": 0,
        "context_grow_count": 0,
        "context_shrink_count": 0,
        "context_resize_count": 0,
        "last_resize_mode": None,
        "active_n_ctx": 0,
    }

    with tempfile.TemporaryDirectory(prefix="locally_phase4_") as tmp_str:
        base_tmp = Path(tmp_str)

        if need_model and backend is not None:
            t_load = time.perf_counter()
            from locally.headroom import build_headroom_provider

            headroom_provider = build_headroom_provider(cfg) if live_headroom else None
            max_ctx = max(8192, cfg.inference.n_ctx)
            min_ctx = min(1024, cfg.inference.n_ctx)
            if min_ctx < 256:
                min_ctx = 256
            context_tiers = tuple(t for t in (1024, 2048, 4096, 8192) if min_ctx <= t <= max_ctx)
            scheduler = InferenceScheduler(
                backend=backend,
                config=cfg,
                max_waiting=10,
                headroom_provider=headroom_provider,
                dynamic_ctx_sizing=dynamic_ctx,
                prefer_context_resize=True,
                min_ctx=min_ctx,
                max_ctx=max_ctx,
                context_tiers=context_tiers if dynamic_ctx else None,
                idle_shrink_seconds=idle_shrink_seconds,
            )
            info = scheduler.ensure_loaded()
            load_ms = (time.perf_counter() - t_load) * 1000.0
            runtime_info_dict = {
                "model_id": info.model_id,
                "model_sha256": info.model_sha256,
                "backend": info.backend_name,
                "accelerator": info.effective_accelerator,
                "gpu_offload_confirmed": info.gpu_offload_confirmed,
                "gpu_offload_evidence": info.gpu_offload_evidence,
                "effective_n_gpu_layers": info.effective_n_gpu_layers,
            }
            try:
                # Arm A: goal-only probe (no observations) on a bounded deterministic subset
                if "A" in requested_arms:
                    t_a0 = time.perf_counter()
                    for idx, case in enumerate(cases[: min(len(cases), arm_a_limit)], start=1):
                        row = _run_reasoning_arm_case(
                            arm="A",
                            case=case,
                            scheduler=scheduler,
                            base_tmp=base_tmp,
                            sales_csv=sales_csv,
                            case_index=idx,
                            scoring_version=scoring_version,
                        )
                        rows_by_arm["A"].append(row)
                        all_ledger_rows.append(row)
                        if row["stage_timings_ms"]:
                            stage_timings_list.append(row["stage_timings_ms"])
                    wall_ms_by_arm["A"] = (time.perf_counter() - t_a0) * 1000.0

                # Reasoning arms B, C, C-select run in alternating order per case for fairness!
                reasoning_arms = [a for a in ("B", "C", "C-select") if a in requested_arms]
                if reasoning_arms:
                    for idx, case in enumerate(cases, start=1):
                        rot = idx % len(reasoning_arms)
                        ordered = reasoning_arms[rot:] + reasoning_arms[:rot]
                        for arm in ordered:
                            t_case0 = time.perf_counter()
                            row = _run_reasoning_arm_case(
                                arm=arm,  # type: ignore[arg-type]
                                case=case,
                                scheduler=scheduler,
                                base_tmp=base_tmp,
                                sales_csv=sales_csv,
                                case_index=idx,
                                scoring_version=scoring_version,
                            )
                            wall_ms_by_arm[arm] += (time.perf_counter() - t_case0) * 1000.0
                            rows_by_arm[arm].append(row)
                            all_ledger_rows.append(row)
                            if row["stage_timings_ms"]:
                                stage_timings_list.append(row["stage_timings_ms"])
            finally:
                phase5_runtime = {
                    "live_headroom_enabled": bool(live_headroom),
                    "dynamic_ctx_enabled": bool(dynamic_ctx),
                    "idle_shrink_seconds": idle_shrink_seconds,
                    "load_count": int(scheduler.stats.load_count),
                    "headroom_probe_count": int(getattr(headroom_provider, "probe_count", 0) or 0),
                    "headroom_pause_count": int(scheduler.stats.headroom_pause_count),
                    "context_grow_count": int(scheduler.stats.context_grow_count),
                    "context_shrink_count": int(scheduler.stats.context_shrink_count),
                    "context_resize_count": int(scheduler.stats.context_resize_count),
                    "last_resize_mode": scheduler.stats.last_resize_mode,
                    "active_n_ctx": int(scheduler.stats.active_n_ctx),
                }
                scheduler.close()

        # Arm D: deterministic fresh-process replay (0 model calls)
        if "D" in requested_arms:
            d_rows, d_wall = _run_arm_d_replay(
                project_root=project_root,
                base_tmp=base_tmp,
                practice_csv=sales_csv,
                replay_csv=replay_csv,
                suite_sha=suite_sha,
            )
            rows_by_arm["D"].extend(d_rows)
            wall_ms_by_arm["D"] = d_wall
            all_ledger_rows.extend(d_rows)

        # Arm E: direct deterministic tool reference on clear cases (0 model calls)
        if "E" in requested_arms:
            clear_cases = [c for c in cases if c["expected_status"] == "completed"]
            e_rows, e_wall = _run_arm_e_direct_reference(
                clear_cases=clear_cases,
                base_tmp=base_tmp,
                sales_csv=sales_csv,
            )
            rows_by_arm["E"].extend(e_rows)
            wall_ms_by_arm["E"] = e_wall
            all_ledger_rows.extend(e_rows)

    sampler.stop("phase4_eval_done")
    trace_path = run_dir / "phase4_memory_trace.jsonl"
    sampler.write_trace_jsonl(trace_path)
    mem_summary = sampler.summarize()

    arm_summaries = {
        arm: _summarize_arm_rows(
            arm=arm,
            rows=rows_by_arm[arm],
            wall_ms=wall_ms_by_arm[arm],
            reference_only=(arm == "E"),
        )
        for arm in requested_arms
    }

    paired: dict[str, Any] = {}
    if "C" in rows_by_arm and "B" in rows_by_arm:
        paired["C_vs_B"] = _compute_paired_comparison(
            rows_by_arm["C"], rows_by_arm["B"], label_x="C", label_y="B"
        )
    if "C-select" in rows_by_arm and "B" in rows_by_arm:
        paired["C_select_vs_B"] = _compute_paired_comparison(
            rows_by_arm["C-select"], rows_by_arm["B"], label_x="C_select", label_y="B"
        )
    if "C-select" in rows_by_arm and "C" in rows_by_arm:
        paired["C_select_vs_C"] = _compute_paired_comparison(
            rows_by_arm["C-select"], rows_by_arm["C"], label_x="C_select", label_y="C"
        )

    ledger_path = run_dir / "phase4_runs.jsonl"
    ledger_path.write_text(
        "\n".join(json.dumps(r, sort_keys=True) for r in all_ledger_rows) + "\n",
        encoding="utf-8",
    )

    repro = build_reproducibility_metadata(
        project_root=project_root,
        accelerator=cfg.model.accelerator,
        sample_interval_ms=250,
    )

    summary: dict[str, Any] = {
        "schema_version": "phase4_eval_v1",
        "scoring_version": scoring_version,
        "run_id": run_id,
        "run_dir": str(run_dir),
        "mode": mode,
        "evidence_category": "live_workflow" if mode == "live" else "simulated_control_flow",
        "suite_path": str(suite_path),
        "suite_sha256": suite_sha,
        "cases_loaded": len(cases),
        "arms_requested": list(requested_arms),
        "scheduler_init_ms": round(load_ms, 2),
        "runtime_info": runtime_info_dict,
        "arms": arm_summaries,
        "paired_comparisons": paired,
        "stage_bottlenecks": summarize_stage_bottlenecks(stage_timings_list),
        "memory_summary": mem_summary,
        "phase5_runtime": phase5_runtime,
        "reproducibility": repro,
    }

    summary_path = run_dir / "phase4_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary
