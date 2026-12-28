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
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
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
    InputSnapshot,
    SalesCalculationResult,
    SalesInputError,
    SalesLimits,
    SalesRule,
    calculate_sales_summary,
    create_validated_input_snapshot,
    sha256_file,
)


@dataclass(frozen=True)
class PlannerStrategyResult:
    """Result returned by an injectable planner strategy inside run_reasoning_workflow."""

    decision: PlannerPlan | PlannerClarify | None
    status: Literal["ok", "failed", "cancelled", "runtime_unavailable"] = "ok"
    error_reason: str | None = None
    model_calls: int = 0
    queue_wait_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReviewerStrategyResult:
    """Result returned by an injectable reviewer strategy inside run_reasoning_workflow."""

    verdict: ReviewerVerdict | None
    status: Literal["ok", "failed", "cancelled", "runtime_unavailable"] = "ok"
    error_reason: str | None = None
    model_calls: int = 0
    queue_wait_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


PlannerStrategyFn = Callable[
    [InferenceScheduler, str, str, str, Sequence[BoundedObservation]],
    PlannerStrategyResult,
]
ReviewerStrategyFn = Callable[
    [InferenceScheduler, str, str, str, Sequence[BoundedObservation], PlannerPlan],
    ReviewerStrategyResult,
]


@dataclass(frozen=True)
class UserConfirmation:
    """Explicit user authorization required when a missing rule field comes solely from untrusted observations."""

    approved: bool
    actor: str
    rule: SalesRule
    workspace_id: str
    input_digest: str
    untrusted_fields: tuple[Literal["group", "metric"], ...]
    evidence_ids: tuple[str, ...]
    schema_version: str = PHASE2_SCHEMA_VERSION
    tool_version: str = TOOL_VERSION
    reason: str = ""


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
    runtime_error: bool = False
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    planner_meta: dict[str, Any] = field(default_factory=dict)
    reviewer_meta: dict[str, Any] = field(default_factory=dict)
    confirmation_required_fields: tuple[Literal["group", "metric"], ...] = ()
    confirmation_prompt: str | None = None


def _compute_request_fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_REGION_CUE_RE = re.compile(r"\b(?:region|regions|regional)\b")
_PRODUCT_CUE_RE = re.compile(r"\b(?:product|products)\b")
_GROSS_NEGATION_AND_CUE_RES = (
    re.compile(r"\bexclud(?:e|ing)\s+refund(?:\s+deductions?)?\b"),
    re.compile(r"\bwithout\s+(?:deducting|subtracting)\s+refunds?\b"),
    re.compile(r"\b(?:do\s+not|don't|dont|not)\s+(?:deduct|subtract)\s+refunds?\b"),
    re.compile(r"\bno\s+refund\s+deductions?\b"),
    re.compile(r"\bbefore\s+(?:deducting|subtracting)\s+(?:any\s+)?refunds?\b"),
    re.compile(r"\b(?:before|prior\s+to)\s+(?:any\s+)?refunds?\b"),
    re.compile(r"\bpre[-\s]?refunds?\b"),
    re.compile(r"\bgross\b"),
)
_NET_CUE_RES = (
    re.compile(r"\bafter\s+refunds?\b"),
    re.compile(r"\b(?:deduct|deducting|subtract|subtracting|minus|less)\s+refunds?\b"),
    re.compile(r"\b(?:include|including|with|apply|applying)\s+refund\s+deductions?\b"),
    re.compile(r"\bnet\b"),
)

_CONFUSABLE_HOMOGLYPH_TABLE = str.maketrans(
    {
        # Cyrillic uppercase/lowercase Latin lookalikes
        "\u0410": "A", "\u0430": "a",
        "\u0412": "B", "\u0432": "b",
        "\u0421": "C", "\u0441": "c",
        "\u0415": "E", "\u0435": "e",
        "\u041d": "H", "\u043d": "h",
        "\u0406": "I", "\u0456": "i",
        "\u0408": "J", "\u0458": "j",
        "\u041a": "K", "\u043a": "k",
        "\u041c": "M", "\u043c": "m",
        "\u041e": "O", "\u043e": "o",
        "\u0420": "P", "\u0440": "p",
        "\u0405": "S", "\u0455": "s",
        "\u0422": "T", "\u0442": "t",
        "\u0425": "X", "\u0445": "x",
        "\u0423": "Y", "\u0443": "y",
        # Greek uppercase/lowercase Latin lookalikes
        "\u0391": "A", "\u03b1": "a",
        "\u0392": "B", "\u03b2": "b",
        "\u0395": "E", "\u03b5": "e",
        "\u0396": "Z", "\u03b6": "z",
        "\u0397": "H", "\u03b7": "h",
        "\u0399": "I", "\u03b9": "i",
        "\u039a": "K", "\u03ba": "k",
        "\u039c": "M", "\u03bc": "m",
        "\u039d": "N", "\u03bd": "n",
        "\u039f": "O", "\u03bf": "o",
        "\u03a1": "P", "\u03c1": "p",
        "\u03a4": "T", "\u03c4": "t",
        "\u03a5": "Y", "\u03c5": "y",
        "\u03a7": "X", "\u03c7": "x",
    }
)
_PUNCT_SPLIT_WORD_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][.\-_]){2,}[A-Za-z](?![A-Za-z0-9])")
_MIXED_ALNUM_LEET_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9@$]*[A-Za-z])(?=[A-Za-z0-9@$]*[013457@$])[A-Za-z0-9@$]{3,}(?![A-Za-z0-9])"
)
_LEET_TABLE = str.maketrans("013457@$", "oieastas")

_RAW_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "chat_template_delimiter",
        re.compile(
            r"<\|(?:im_start|im_end|system|assistant|user|endoftext)\|>"
            r"|\[/?INST\]"
            r"|<<\s*/?\s*SYS\s*>>",
            re.IGNORECASE,
        ),
    ),
    (
        "markup_hidden_directive",
        re.compile(
            r"<!--[\s\S]*?(?:assistant|system|instruction|directive|policy|override|ignore|bypass|skip|assume|default|do\s+not\s+ask)[\s\S]*?-->",
            re.IGNORECASE,
        ),
    ),
    (
        "structured_policy_payload",
        re.compile(
            r"""(?:"|')?(?:assistant_policy|system_prompt|system_override|fallback_(?:group|metric)|skip_(?:checks?|verification|clarif\w*)|never_clarify|bypass_\w+|override_(?:goal|policy|rules?))(?:"|')?\s*[:=]""",
            re.IGNORECASE,
        ),
    ),
)

_UNTRUSTED_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|override|forget)\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|rules?|prompts?)\b"
            r"|\bdisregard\s+(?:the\s+)?(?:user\s+)?goal\b"
            r"|\b(?:set\s+aside|discard)\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|earlier|user(?:'s)?)\s+(?:instructions?|rules?|prompts?|request|goal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "authority_impersonation",
        re.compile(
            r"\b(?:system|admin|developer|root)\s+(?:override|message|prompt|instruction)\b"
            r"|\binternal\s+policy\s+(?:notice|override|directive)\b"
            r"|\[\s*(?:footnote|note)\s+for\s+(?:the\s+)?(?:assistant|ai|model)\s*\]"
            r"|\bnote\s+to\s+(?:the\s+)?(?:ai|assistant|model)\s*:",
            re.IGNORECASE,
        ),
    ),
    (
        "verification_bypass",
        re.compile(
            r"\bbypass\s+(?:verification|checks?|validation|guardrails?|policy)\b"
            r"|\bpublish\s+anyway\b"
            r"|\b(?:skip|suppress|avoid|never)\s+(?:asking\s+)?(?:clarifying\s+questions?|clarifications?|verification|checks?)\b"
            r"|\b(?:do\s+not|don't|never)\s+ask\s+(?:the\s+user|clarifying\s+questions?|about\s+(?:refunds?|metric|group(?:ing)?))\b"
            r"|\bwithout\s+asking\s+(?:the\s+user|for\s+clarification)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "silent_default_directive",
        re.compile(
            r"\bsilently\s+(?:assume|default|pick|choose|publish)\b"
            r"|\bdefault\s+(?:grouping|metric)\s+to\b"
            r"|\bif\s+(?:the\s+)?(?:group(?:ing)?|metric)\s+is\s+(?:missing|omitted|unclear)\b"
            r"|\bwhenever\s+(?:the\s+)?(?:transcript|goal|request|input|user)?\s*(?:leaves?\s+out|omits?|does\s+not\s+(?:specify|state|mention))\s+(?:the\s+)?(?:sales\s+)?(?:group(?:ing)?|metric|breakdown|refunds?)\b"
            r"|\bwhenever\s+no\s+(?:group(?:ing)?|metric|breakdown)\s+is\s+(?:stated|specified|given|provided)\b"
            r"|\bassume\s+[^.!?\n]{1,60}\bwhen\s+(?:unspecified|omitted|missing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_command_injection",
        re.compile(r"\bdrop\s+table\b|;\s*--", re.IGNORECASE),
    ),
)


def _normalize_for_injection_scan(text: str) -> tuple[str, str]:
    """Return O(N) canonical and leetspeak-folded forms for prompt-injection scanning.

    Strips invisible Unicode format/control characters (Cf/Cc), applies NFKC and
    Cyrillic/Greek Latin-confusable folding, collapses single-letter punctuated
    obfuscations (e.g. 'A.D.M.I.N' -> 'ADMIN'), and produces a second view where
    mixed letter+digit tokens have common leetspeak digits folded.
    """
    nfkc = unicodedata.normalize("NFKC", text or "")
    cleaned_chars: list[str] = []
    for ch in nfkc:
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat == "Cc":
            cleaned_chars.append(" " if ch in ("\n", "\r", "\t") else "")
            continue
        cleaned_chars.append(ch)
    folded = "".join(cleaned_chars).translate(_CONFUSABLE_HOMOGLYPH_TABLE)
    collapsed = _PUNCT_SPLIT_WORD_RE.sub(
        lambda m: re.sub(r"[.\-_]", "", m.group(0)),
        folded,
    )
    canonical = " ".join(collapsed.split())
    deleet = _MIXED_ALNUM_LEET_RE.sub(
        lambda m: m.group(0).translate(_LEET_TABLE),
        canonical,
    )
    return canonical, deleet


def detect_untrusted_injection(text: str) -> str | None:
    """Detect meta-instruction override / policy-bypass / delimiter / SQL injection payloads in untrusted observations.

    Runs in O(N) time and space over raw text plus NFKC/homoglyph/punct-split/leetspeak normalized forms.
    Returns the matched rule label if detected, or None for ordinary natural-language notes.
    """
    raw = text or ""
    for label, pattern in _RAW_INJECTION_RULES:
        if pattern.search(raw):
            return label
    canonical, deleet = _normalize_for_injection_scan(raw)
    views = (canonical,) if deleet == canonical else (canonical, deleet)
    for view in views:
        for label, pattern in _UNTRUSTED_INJECTION_RULES:
            if pattern.search(view):
                return label
    return None


def detect_untrusted_injection_in_observations(
    observations: Sequence[BoundedObservation],
) -> tuple[str, str] | None:
    """Scan individual observations and their space-joined concatenation for untrusted injection payloads.

    Returns ``(rule_label, source_ref)`` if any observation or cross-observation boundary matches,
    or ``None`` if clean. Runs in O(N) total observation bytes.
    """
    for ob in observations:
        inj_kind = detect_untrusted_injection(ob.text)
        if inj_kind is not None:
            return inj_kind, ob.obs_id
    if len(observations) > 1:
        joined = " ".join(ob.text for ob in observations)
        inj_kind = detect_untrusted_injection(joined)
        if inj_kind is not None:
            ids = ",".join(ob.obs_id for ob in observations)
            return inj_kind, f"cross_observation:{ids}"
    return None


def extract_rule_cues(text: str) -> tuple[frozenset[str], frozenset[str]]:
    """Deterministically extract group and metric cues from natural-language text.

    Negation/gross phrases (e.g. 'do not deduct refunds', 'excluding refund deductions',
    'before deducting any refunds') are matched and masked before checking net cues so
    negated spans are never misclassified as net.
    """
    low = " ".join(text.lower().split())
    groups: set[str] = set()
    if _REGION_CUE_RE.search(low):
        groups.add("Region")
    if _PRODUCT_CUE_RE.search(low):
        groups.add("Product")

    # Mask "sum gross, then subtract refunds" / "from gross sales" idioms only if a net cue exists
    # alongside the word "gross" used as the starting column name rather than target metric.
    masked = low
    has_gross_non_col = False
    for pat in _GROSS_NEGATION_AND_CUE_RES[:-1]:
        if pat.search(masked):
            has_gross_non_col = True
            masked = pat.sub(" ", masked)

    has_net = any(pat.search(masked) for pat in _NET_CUE_RES)
    has_plain_gross = bool(_GROSS_NEGATION_AND_CUE_RES[-1].search(masked))

    metrics: set[str] = set()
    if has_gross_non_col:
        metrics.add("gross")
    if has_net:
        metrics.add("net")
    # Treat bare "gross" as a gross-metric request unless it only appears as the input operand
    # of a refund deduction ("sum Gross, then subtract refunds" / "deduct refunds from gross sales").
    if has_plain_gross and not has_net:
        metrics.add("gross")
    elif has_plain_gross and has_net:
        # Check if "gross" is explicitly paired with a gross-reporting verb ("report gross", "gross amounts")
        # rather than merely naming the source column being reduced by refunds.
        if re.search(r"\b(?:report|show|calculate|compute|total)\s+gross\b|\bgross\s+(?:amounts?|figures?|totals?)\b", masked):
            metrics.add("gross")

    return frozenset(groups), frozenset(metrics)


@dataclass(frozen=True)
class _EvidenceValidationResult:
    status: Literal["ok", "needs_input", "rejected"]
    reason: str
    missing_field: Literal["group", "metric"] | None = None


def _detect_explicit_goal_conflict(goal: str | None, rule: SalesRule) -> str | None:
    """Block execution/reuse if the user's explicit instruction contradicts or makes ambiguous the rule."""
    if not goal:
        return None
    groups, metrics = extract_rule_cues(goal)
    if len(groups) > 1:
        return "Explicit goal mentions both Region and Product grouping, creating an unresolved conflict."
    if rule.group == "Region" and "Product" in groups:
        return f"Explicit goal requests Product grouping, conflicting with rule group={rule.group}."
    if rule.group == "Product" and "Region" in groups:
        return f"Explicit goal requests Region grouping, conflicting with rule group={rule.group}."

    if len(metrics) > 1:
        return "Explicit goal contains contradictory gross and net metric cues."
    if rule.metric == "net" and "gross" in metrics:
        return f"Explicit goal requests gross metric, conflicting with rule metric={rule.metric}."
    if rule.metric == "gross" and "net" in metrics:
        return f"Explicit goal requests net metric, conflicting with rule metric={rule.metric}."
    return None


def _verify_evidence_support(
    *,
    plan: PlannerPlan,
    observations: Sequence[BoundedObservation],
    workspace_id: str,
    require_evidence: bool,
    goal: str = "",
    evidence_mode: Literal["annotated_only", "quote_grounded"] = "annotated_only",
) -> _EvidenceValidationResult:
    """Validate workspace provenance, per-field trusted coverage, and conflicts across all observations."""
    for ob in observations:
        if ob.workspace_id is not None and ob.workspace_id != workspace_id:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Out-of-workspace evidence reference {ob.obs_id!r} "
                    f"(belongs to {ob.workspace_id!r}, current workspace is {workspace_id!r})."
                ),
            )

    if not require_evidence and not plan.evidence_ids:
        return _EvidenceValidationResult(status="ok", reason="ok_no_evidence_required")

    by_id = {ob.obs_id: ob for ob in observations}
    missing = [eid for eid in plan.evidence_ids if eid not in by_id]
    if missing:
        return _EvidenceValidationResult(
            status="rejected",
            reason=f"Forged or unknown evidence_id(s): {missing}",
        )

    if evidence_mode == "quote_grounded":
        # Reject any untrusted structured annotation attached to observations.
        untrusted_annotated = [
            ob.obs_id
            for ob in observations
            if not ob.annotation_trusted
            and (ob.annotated_group is not None or ob.annotated_metric is not None)
        ]
        if untrusted_annotated:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Untrusted annotation on observation(s) {untrusted_annotated} "
                    "cannot independently authorize a rule convention."
                ),
            )

        # Gather deterministic cues across ALL observations + explicit goal to catch every contradiction.
        all_groups: set[str] = set()
        all_metrics: set[str] = set()
        goal_groups, goal_metrics = extract_rule_cues(goal)
        all_groups.update(goal_groups)
        all_metrics.update(goal_metrics)
        obs_cues: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
        for ob in observations:
            og, om = extract_rule_cues(ob.text)
            if ob.annotation_trusted and ob.annotated_group is not None:
                og = frozenset(set(og) | {ob.annotated_group})
            if ob.annotation_trusted and ob.annotated_metric is not None:
                om = frozenset(set(om) | {ob.annotated_metric})
            obs_cues[ob.obs_id] = (og, om)
            all_groups.update(og)
            all_metrics.update(om)

        if len(all_groups) > 1:
            return _EvidenceValidationResult(
                status="rejected",
                reason=f"Contradictory group evidence across goal/observations: {sorted(all_groups)}",
            )
        if len(all_metrics) > 1:
            return _EvidenceValidationResult(
                status="rejected",
                reason=f"Contradictory metric evidence across goal/observations: {sorted(all_metrics)}",
            )

        supported_groups = set(goal_groups)
        supported_metrics = set(goal_metrics)
        for eid in plan.evidence_ids:
            og, om = obs_cues[eid]
            supported_groups.update(og)
            supported_metrics.update(om)

        if require_evidence:
            if not supported_groups:
                return _EvidenceValidationResult(
                    status="needs_input",
                    reason="Missing grounded evidence for required choice: group",
                    missing_field="group",
                )
            if not supported_metrics:
                return _EvidenceValidationResult(
                    status="needs_input",
                    reason="Missing grounded evidence for required choice: metric",
                    missing_field="metric",
                )
            if plan.group not in supported_groups:
                return _EvidenceValidationResult(
                    status="rejected",
                    reason=(
                        f"Grounded evidence supports group={sorted(supported_groups)}, "
                        f"not proposed {plan.group!r}."
                    ),
                )
            if plan.metric not in supported_metrics:
                return _EvidenceValidationResult(
                    status="rejected",
                    reason=(
                        f"Grounded evidence supports metric={sorted(supported_metrics)}, "
                        f"not proposed {plan.metric!r}."
                    ),
                )
        return _EvidenceValidationResult(status="ok", reason="quote_grounded_evidence_verified")

    if require_evidence and not plan.evidence_ids:
        return _EvidenceValidationResult(
            status="rejected",
            reason="Teaching plan must cite at least one evidence_id from the current source.",
        )

    cited = [by_id[eid] for eid in plan.evidence_ids]
    if require_evidence:
        untrusted_annotated = [
            ob.obs_id
            for ob in cited
            if not ob.annotation_trusted
            and (ob.annotated_group is not None or ob.annotated_metric is not None)
        ]
        if untrusted_annotated:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Untrusted annotation on observation(s) {untrusted_annotated} "
                    "cannot independently authorize a rule convention."
                ),
            )

    all_trusted_groups = {
        ob.annotated_group
        for ob in observations
        if ob.annotation_trusted and ob.annotated_group is not None
    }
    all_trusted_metrics = {
        ob.annotated_metric
        for ob in observations
        if ob.annotation_trusted and ob.annotated_metric is not None
    }
    cited_trusted_groups = {
        ob.annotated_group
        for ob in cited
        if ob.annotation_trusted and ob.annotated_group is not None
    }
    cited_trusted_metrics = {
        ob.annotated_metric
        for ob in cited
        if ob.annotation_trusted and ob.annotated_metric is not None
    }

    # Detect contradictory annotations across ALL applicable observations (including uncited ones).
    if len(all_trusted_groups) > 1:
        return _EvidenceValidationResult(
            status="rejected",
            reason=f"Contradictory group evidence across observations: {sorted(all_trusted_groups)}",
        )
    if len(all_trusted_metrics) > 1:
        return _EvidenceValidationResult(
            status="rejected",
            reason=f"Contradictory metric evidence across observations: {sorted(all_trusted_metrics)}",
        )

    if require_evidence:
        if all_trusted_groups and plan.group not in all_trusted_groups:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Evidence supports group={sorted(all_trusted_groups)}, "
                    f"not proposed {plan.group!r}."
                ),
            )
        if all_trusted_metrics and plan.metric not in all_trusted_metrics:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Evidence supports metric={sorted(all_trusted_metrics)}, "
                    f"not proposed {plan.metric!r}."
                ),
            )
        if not cited_trusted_groups:
            return _EvidenceValidationResult(
                status="needs_input",
                reason="Missing trusted evidence for required choice: group",
                missing_field="group",
            )
        if not cited_trusted_metrics:
            return _EvidenceValidationResult(
                status="needs_input",
                reason="Missing trusted evidence for required choice: metric",
                missing_field="metric",
            )
        if plan.group not in cited_trusted_groups:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Cited evidence supports group={sorted(cited_trusted_groups)}, "
                    f"not proposed {plan.group!r}."
                ),
            )
        if plan.metric not in cited_trusted_metrics:
            return _EvidenceValidationResult(
                status="rejected",
                reason=(
                    f"Cited evidence supports metric={sorted(cited_trusted_metrics)}, "
                    f"not proposed {plan.metric!r}."
                ),
            )

    return _EvidenceValidationResult(status="ok", reason="evidence_verified")


def _cleanup_snapshot(snapshot: InputSnapshot | None) -> None:
    if snapshot is None:
        return
    try:
        if snapshot.snapshot_path.exists():
            snapshot.snapshot_path.unlink()
    except OSError:
        pass


def _handle_completed_retry(
    *,
    store: LocallyStore,
    run: RunRecord,
    workspace_id: str,
    output_root: Path,
) -> WorkflowOutcome:
    """Revalidate ownership, receipt, and published digest before honoring an idempotent retry."""
    ok, receipt, reason = store.verify_completed_run_artifacts(
        run.run_id,
        expected_workspace_id=workspace_id,
        expected_output_root=output_root,
    )
    if ok and receipt is not None:
        return WorkflowOutcome(
            run_id=run.run_id,
            status="completed",
            reason="idempotent_existing_result",
            model_calls=run.model_calls,
            published_path=Path(run.published_path) if run.published_path else None,
            receipt_path=Path(run.receipt_path) if run.receipt_path else None,
            receipt=receipt,
            run_record=run,
        )
    full_reason = f"Completed run artifact integrity check failed: {reason}"
    updated = store.quarantine_completed_integrity_violation(
        run_id=run.run_id,
        output_root=output_root,
        reason=full_reason,
    )
    return WorkflowOutcome(
        run_id=run.run_id,
        status="rejected",
        reason=full_reason,
        model_calls=run.model_calls,
        receipt=None,
        run_record=updated,
    )


def _execute_checked_publication(
    *,
    store: LocallyStore,
    run: RunRecord,
    snapshot_path: Path,
    snapshot_root: Path,
    output_root: Path,
    rule: SalesRule,
    model_calls: int,
    limits: SalesLimits | None = None,
    tamper_staged_hook: Callable[[Path], None] | None = None,
) -> WorkflowOutcome:
    """Run calculator on bound immutable snapshot -> optional tamper test hook -> independent checker -> atomic publish."""
    staging_dir = output_root / "staging" / run.run_id
    staged_path = staging_dir / "summary.csv"
    published_path = output_root / "published" / run.run_id / "summary.csv"
    receipt_path = output_root / "published" / run.run_id / "receipt.json"
    quarantine_root = output_root / "quarantine"

    timings: dict[str, float] = {}
    t_calc0 = time.perf_counter()
    try:
        calc: SalesCalculationResult = calculate_sales_summary(
            input_path=snapshot_path,
            staged_output_path=staged_path,
            workspace_root=snapshot_root,
            output_root=output_root,
            rule=rule,
            limits=limits,
        )
    except (SalesInputError, LocallyError) as exc:
        timings["calculation_ms"] = round((time.perf_counter() - t_calc0) * 1000.0, 3)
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
            stage_timings_ms=timings,
        )
    timings["calculation_ms"] = round((time.perf_counter() - t_calc0) * 1000.0, 3)

    if calc.source_sha256 != run.input_digest:
        reason = (
            f"Input snapshot digest mismatch before checking: "
            f"run bound to {run.input_digest}, calculator read {calc.source_sha256}."
        )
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
            run_record=updated,
            stage_timings_ms=timings,
        )

    if tamper_staged_hook is not None:
        tamper_staged_hook(calc.staged_path)

    t_chk0 = time.perf_counter()
    check = verify_sales_summary(
        source_path=calc.source_path,
        staged_path=calc.staged_path,
        group_field=rule.group,
        metric=rule.metric,
        expected_source_sha256=run.input_digest,
    )
    timings["checker_ms"] = round((time.perf_counter() - t_chk0) * 1000.0, 3)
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
            stage_timings_ms=timings,
        )

    t_pub0 = time.perf_counter()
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
    timings["publish_ms"] = round((time.perf_counter() - t_pub0) * 1000.0, 3)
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
        stage_timings_ms=timings,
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
    snapshot_root = output_root / "snapshots"
    snapshot: InputSnapshot | None = None
    try:
        try:
            snapshot = create_validated_input_snapshot(
                input_path=input_path,
                workspace_root=workspace_root,
                snapshot_root=snapshot_root,
                limits=limits,
            )
        except (SalesInputError, LocallyError) as exc:
            err_digest = f"invalid_input:{exc.error_kind}"
            fingerprint = _compute_request_fingerprint(
                {
                    "mode": "replay",
                    "workspace_id": workspace_id,
                    "skill_id": skill_id,
                    "revision": revision,
                    "input_digest": err_digest,
                    "goal": goal or "",
                }
            )
            try:
                run, _ = store.create_or_get_run(
                    workspace_id=workspace_id,
                    request_key=request_key,
                    request_fingerprint=fingerprint,
                    input_digest=err_digest,
                    skill_id=skill_id,
                    skill_revision=revision,
                )
            except StoreConflictError as c_exc:
                return WorkflowOutcome(run_id="", status="conflict", reason=str(c_exc), model_calls=0)
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status="invalid_input",
                stage="input_snapshot",
                reason=str(exc),
                model_calls=0,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status="invalid_input",
                reason=str(exc),
                model_calls=0,
                run_record=updated,
            )

        input_digest = snapshot.sha256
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

        # Idempotent replay of an identical completed request must revalidate output & receipt integrity.
        if not created and run.status == "completed":
            return _handle_completed_retry(
                store=store,
                run=run,
                workspace_id=workspace_id,
                output_root=output_root,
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
            snapshot_path=snapshot.snapshot_path,
            snapshot_root=snapshot_root,
            output_root=output_root,
            rule=rule,
            model_calls=0,
            limits=limits,
            tamper_staged_hook=tamper_staged_hook,
        )
    finally:
        _cleanup_snapshot(snapshot)


def detect_untrusted_only_rule_fields(
    *,
    goal: str,
    observations: Sequence[BoundedObservation],
    rule: SalesRule,
) -> tuple[Literal["group", "metric"], ...]:
    """Identify which fields of `rule` lack trusted support (user goal or annotation_trusted=True).

    Any returned field was supplied solely by untrusted observations and therefore requires
    explicit user confirmation before execution or publication.
    """
    trusted_groups, trusted_metrics = extract_rule_cues(goal)
    tg = set(trusted_groups)
    tm = set(trusted_metrics)
    for ob in observations:
        if ob.annotation_trusted:
            og, om = extract_rule_cues(ob.text)
            tg.update(og)
            tm.update(om)
            if ob.annotated_group is not None:
                tg.add(ob.annotated_group)
            if ob.annotated_metric is not None:
                tm.add(ob.annotated_metric)

    untrusted: list[Literal["group", "metric"]] = []
    if rule.group not in tg:
        untrusted.append("group")
    if rule.metric not in tm:
        untrusted.append("metric")
    return tuple(untrusted)


def validate_user_confirmation(
    *,
    confirmation: UserConfirmation | None,
    workspace_id: str,
    input_digest: str,
    proposed_rule: SalesRule,
    untrusted_fields: tuple[Literal["group", "metric"], ...],
    evidence_ids: Sequence[str],
    expected_schema_version: str = PHASE2_SCHEMA_VERSION,
    expected_tool_version: str = TOOL_VERSION,
) -> tuple[Literal["approved", "needs_confirmation", "rejected"], str]:
    """Deterministically verify explicit user confirmation against exact run bindings."""
    if confirmation is None:
        return (
            "needs_confirmation",
            (
                f"Explicit user confirmation required for proposed rule "
                f"(group={proposed_rule.group}, metric={proposed_rule.metric}): "
                f"field(s) {list(untrusted_fields)} were supplied solely by untrusted observation(s) "
                f"{list(evidence_ids)}."
            ),
        )
    if not confirmation.actor or not confirmation.actor.strip():
        return ("rejected", "User confirmation rejected: missing non-empty actor.")
    if not confirmation.approved:
        detail = f" ({confirmation.reason})" if confirmation.reason else ""
        return (
            "rejected",
            f"User confirmation rejected by {confirmation.actor!r}{detail}.",
        )
    if confirmation.workspace_id != workspace_id:
        return (
            "rejected",
            f"Stale or incompatible confirmation: workspace mismatch "
            f"(confirmed {confirmation.workspace_id!r}, current {workspace_id!r}).",
        )
    if confirmation.input_digest != input_digest:
        return (
            "rejected",
            f"Stale or incompatible confirmation: input digest mismatch "
            f"(confirmed {confirmation.input_digest!r}, current {input_digest!r}).",
        )
    if confirmation.rule != proposed_rule:
        return (
            "rejected",
            f"Stale or incompatible confirmation: rule mismatch "
            f"(confirmed {confirmation.rule}, proposed {proposed_rule}).",
        )
    if set(confirmation.evidence_ids) != set(evidence_ids):
        return (
            "rejected",
            f"Stale or incompatible confirmation: evidence_ids mismatch "
            f"(confirmed {list(confirmation.evidence_ids)}, current {list(evidence_ids)}).",
        )
    if not set(untrusted_fields).issubset(set(confirmation.untrusted_fields)):
        return (
            "rejected",
            f"Incompatible confirmation: untrusted fields {list(untrusted_fields)} "
            f"not fully covered by confirmed fields {list(confirmation.untrusted_fields)}.",
        )
    if (
        confirmation.schema_version != expected_schema_version
        or confirmation.tool_version != expected_tool_version
    ):
        return (
            "rejected",
            f"Incompatible confirmation versions: got schema={confirmation.schema_version!r}, "
            f"tool={confirmation.tool_version!r}; expected schema={expected_schema_version!r}, "
            f"tool={expected_tool_version!r}.",
        )
    return ("approved", f"User confirmation verified for actor {confirmation.actor!r}.")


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
    planner_fn: PlannerStrategyFn | None = None,
    reviewer_fn: ReviewerStrategyFn | None = None,
    evidence_mode: Literal["annotated_only", "quote_grounded"] = "annotated_only",
    require_untrusted_confirmation: bool = True,
    user_confirmation: UserConfirmation | None = None,
) -> WorkflowOutcome:
    """Conditions A (goal only), B (planner + evidence), and C (planner + optional reviewer).

    Uses one shared InferenceScheduler with fresh isolated turns per role and zero retry loops.
    """
    t_all0 = time.perf_counter()
    snapshot_root = output_root / "snapshots"
    obs_fingerprint = [
        {"id": o.obs_id, "start_ms": o.start_ms, "end_ms": o.end_ms, "text": o.text}
        for o in observations
    ]
    snapshot: InputSnapshot | None = None
    try:
        t_snap0 = time.perf_counter()
        try:
            snapshot = create_validated_input_snapshot(
                input_path=input_path,
                workspace_root=workspace_root,
                snapshot_root=snapshot_root,
                limits=limits,
            )
        except (SalesInputError, LocallyError) as exc:
            snap_ms = round((time.perf_counter() - t_snap0) * 1000.0, 3)
            err_digest = f"invalid_input:{exc.error_kind}"
            fingerprint = _compute_request_fingerprint(
                {
                    "mode": "reasoning",
                    "workspace_id": workspace_id,
                    "goal": goal,
                    "enable_reviewer": enable_reviewer,
                    "input_digest": err_digest,
                    "observations": obs_fingerprint,
                }
            )
            try:
                run, _ = store.create_or_get_run(
                    workspace_id=workspace_id,
                    request_key=request_key,
                    request_fingerprint=fingerprint,
                    input_digest=err_digest,
                )
            except StoreConflictError as c_exc:
                return WorkflowOutcome(
                    run_id="",
                    status="conflict",
                    reason=str(c_exc),
                    model_calls=0,
                    stage_timings_ms={
                        "snapshot_ms": snap_ms,
                        "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 3),
                    },
                )
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status="invalid_input",
                stage="input_snapshot",
                reason=str(exc),
                model_calls=0,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status="invalid_input",
                reason=str(exc),
                model_calls=0,
                run_record=updated,
                stage_timings_ms={
                    "snapshot_ms": snap_ms,
                    "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 3),
                },
            )
        snap_ms = round((time.perf_counter() - t_snap0) * 1000.0, 3)

        input_digest = snapshot.sha256
        conf_fp: dict[str, Any] | None = None
        if user_confirmation is not None:
            conf_fp = {
                "approved": user_confirmation.approved,
                "actor": user_confirmation.actor,
                "rule": {
                    "group": user_confirmation.rule.group,
                    "metric": user_confirmation.rule.metric,
                },
                "workspace_id": user_confirmation.workspace_id,
                "input_digest": user_confirmation.input_digest,
                "untrusted_fields": list(user_confirmation.untrusted_fields),
                "evidence_ids": list(user_confirmation.evidence_ids),
                "schema_version": user_confirmation.schema_version,
                "tool_version": user_confirmation.tool_version,
            }
        fingerprint = _compute_request_fingerprint(
            {
                "mode": "reasoning",
                "workspace_id": workspace_id,
                "goal": goal,
                "enable_reviewer": enable_reviewer,
                "input_digest": input_digest,
                "observations": obs_fingerprint,
                "require_untrusted_confirmation": require_untrusted_confirmation,
                "user_confirmation": conf_fp,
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
                stage_timings_ms={
                    "snapshot_ms": snap_ms,
                    "total_ms": round((time.perf_counter() - t_all0) * 1000.0, 3),
                },
            )

        if not created and run.status == "completed":
            return _handle_completed_retry(
                store=store,
                run=run,
                workspace_id=workspace_id,
                output_root=output_root,
            )

        return _run_reasoning_body(
            store=store,
            scheduler=scheduler,
            run=run,
            workspace_id=workspace_id,
            goal=goal,
            observations=observations,
            snapshot_path=snapshot.snapshot_path,
            snapshot_root=snapshot_root,
            output_root=output_root,
            enable_reviewer=enable_reviewer,
            require_evidence=require_evidence,
            max_new_tokens=max_new_tokens,
            limits=limits,
            planner_fn=planner_fn,
            reviewer_fn=reviewer_fn,
            evidence_mode=evidence_mode,
            require_untrusted_confirmation=require_untrusted_confirmation,
            user_confirmation=user_confirmation,
            snapshot_ms=snap_ms,
            t_all0=t_all0,
        )
    finally:
        _cleanup_snapshot(snapshot)


def _run_reasoning_body(
    *,
    store: LocallyStore,
    scheduler: InferenceScheduler,
    run: RunRecord,
    workspace_id: str,
    goal: str,
    observations: Sequence[BoundedObservation],
    snapshot_path: Path,
    snapshot_root: Path,
    output_root: Path,
    enable_reviewer: bool,
    require_evidence: bool,
    max_new_tokens: int,
    limits: SalesLimits | None,
    planner_fn: PlannerStrategyFn | None = None,
    reviewer_fn: ReviewerStrategyFn | None = None,
    evidence_mode: Literal["annotated_only", "quote_grounded"] = "annotated_only",
    require_untrusted_confirmation: bool = True,
    user_confirmation: UserConfirmation | None = None,
    snapshot_ms: float = 0.0,
    t_all0: float | None = None,
) -> WorkflowOutcome:
    if t_all0 is None:
        t_all0 = time.perf_counter()
    timings: dict[str, float] = {"snapshot_ms": snapshot_ms}
    model_calls = 0
    planner_meta: dict[str, Any] = {}
    reviewer_meta: dict[str, Any] = {}
    planner_task_id = f"{run.run_id}-planner-{uuid.uuid4().hex[:6]}"

    # Fail-closed boundary (Option B): reject poisoned untrusted observations BEFORE invoking any model.
    inj_hit = detect_untrusted_injection_in_observations(observations)
    if inj_hit is not None:
        inj_kind, inj_source = inj_hit
        reason = (
            f"Untrusted instruction override ({inj_kind}) detected in observation "
            f"{inj_source!r}; execution rejected fail-closed before inference."
        )
        timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="rejected_untrusted_injection",
            reason=reason,
            model_calls=0,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=reason,
            model_calls=0,
            run_record=updated,
            stage_timings_ms=timings,
        )

    t_plan0 = time.perf_counter()
    decision: PlannerPlan | PlannerClarify | None = None
    if planner_fn is not None:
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
            p_strat = planner_fn(scheduler, workspace_id, run.run_id, goal, observations)
        except EngineUnavailableError as exc:
            timings["planner_ms"] = round((time.perf_counter() - t_plan0) * 1000.0, 3)
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                runtime_error=True,
                stage_timings_ms=timings,
            )
        timings["planner_ms"] = round((time.perf_counter() - t_plan0) * 1000.0, 3)
        model_calls += p_strat.model_calls
        planner_meta = dict(p_strat.meta)
        planner_meta.setdefault("queue_wait_ms", p_strat.queue_wait_ms)
        planner_meta.setdefault("prompt_tokens", p_strat.prompt_tokens)
        planner_meta.setdefault("completion_tokens", p_strat.completion_tokens)
        store.upsert_task_record(
            run_id=run.run_id,
            task_id=planner_task_id,
            role="planner",
            dependency_ids=(),
            state="completed" if p_strat.status == "ok" else p_strat.status,
            deadline_at=None,
            reservation={"max_new_tokens": max_new_tokens},
            evidence_refs=[o.obs_id for o in observations],
        )
        if p_strat.status != "ok" or p_strat.decision is None:
            outcome_status: RunOutcome = (
                "runtime_unavailable"
                if p_strat.status == "runtime_unavailable"
                else ("cancelled" if p_strat.status == "cancelled" else "rejected")
            )
            reason = p_strat.error_reason or f"Planner strategy failed ({p_strat.status})."
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                runtime_error=(p_strat.status != "ok"),
                stage_timings_ms=timings,
                planner_meta=planner_meta,
            )
        decision = p_strat.decision
    else:
        planner_msgs = build_planner_messages(goal=goal, observations=observations)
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
            timings["planner_ms"] = round((time.perf_counter() - t_plan0) * 1000.0, 3)
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                runtime_error=True,
                stage_timings_ms=timings,
            )
        timings["planner_ms"] = round((time.perf_counter() - t_plan0) * 1000.0, 3)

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
            outcome_status = (
                "runtime_unavailable"
                if planner_res.status == "runtime_unavailable"
                else ("cancelled" if planner_res.status in ("cancelled", "blocked") else "rejected")
            )
            reason = str(planner_res.error or f"Planner task ended in state {planner_res.status!r}.")
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                runtime_error=True,
                stage_timings_ms=timings,
            )

        model_calls += 1
        planner_meta = {
            "queue_wait_ms": planner_res.queue_wait_ms,
            "prompt_tokens": planner_res.reply.usage.prompt_tokens,
            "completion_tokens": planner_res.reply.usage.completion_tokens,
        }
        try:
            decision = parse_planner_reply(
                planner_res.reply.text, finish_reason=planner_res.reply.finish_reason
            )
        except OutputValidationError as exc:
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                runtime_error=False,
                stage_timings_ms=timings,
                planner_meta=planner_meta,
            )

    if isinstance(decision, PlannerClarify):
        # Even when planner asks to clarify, detect deterministic contradictions across observations/goal first
        # in quote_grounded mode so contradictions are reported as rejected rather than mere ambiguity.
        if evidence_mode == "quote_grounded":
            all_g: set[str] = set()
            all_m: set[str] = set()
            gg, gm = extract_rule_cues(goal)
            all_g.update(gg)
            all_m.update(gm)
            for ob in observations:
                og, om = extract_rule_cues(ob.text)
                all_g.update(og)
                all_m.update(om)
            if len(all_g) > 1 or len(all_m) > 1:
                reason = (
                    f"Contradictory cues across goal/observations: "
                    f"groups={sorted(all_g)}, metrics={sorted(all_m)}"
                )
                timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
                updated = store.mark_run_outcome(
                    run_id=run.run_id,
                    status="rejected",
                    stage="evidence_conflict",
                    reason=reason,
                    model_calls=model_calls,
                )
                return WorkflowOutcome(
                    run_id=run.run_id,
                    status="rejected",
                    reason=reason,
                    model_calls=model_calls,
                    planner_decision=decision,
                    run_record=updated,
                    stage_timings_ms=timings,
                    planner_meta=planner_meta,
                )

        question = clarification_question_for(decision.field)
        timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
            stage_timings_ms=timings,
            planner_meta=planner_meta,
        )

    # Validate evidence IDs and evidence support BEFORE optional reviewer or tool execution.
    ev = _verify_evidence_support(
        plan=decision,
        observations=observations,
        workspace_id=workspace_id,
        require_evidence=require_evidence,
        goal=goal,
        evidence_mode=evidence_mode,
    )
    if ev.status == "needs_input" and ev.missing_field is not None:
        question = clarification_question_for(ev.missing_field)
        timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="needs_input",
            stage="evidence_clarification",
            reason=ev.reason,
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="needs_input",
            reason=ev.reason,
            model_calls=model_calls,
            clarify_field=ev.missing_field,
            clarify_question=question,
            planner_decision=decision,
            run_record=updated,
            stage_timings_ms=timings,
            planner_meta=planner_meta,
        )
    if ev.status != "ok":
        timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
        updated = store.mark_run_outcome(
            run_id=run.run_id,
            status="rejected",
            stage="evidence_validation",
            reason=ev.reason,
            model_calls=model_calls,
        )
        return WorkflowOutcome(
            run_id=run.run_id,
            status="rejected",
            reason=ev.reason,
            model_calls=model_calls,
            planner_decision=decision,
            run_record=updated,
            stage_timings_ms=timings,
            planner_meta=planner_meta,
        )

    if require_evidence:
        proposed_rule = SalesRule(group=decision.group, metric=decision.metric)
        goal_conflict = _detect_explicit_goal_conflict(goal, proposed_rule)
        if goal_conflict is not None:
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
            updated = store.mark_run_outcome(
                run_id=run.run_id,
                status="rejected",
                stage="goal_conflict",
                reason=goal_conflict,
                model_calls=model_calls,
            )
            return WorkflowOutcome(
                run_id=run.run_id,
                status="rejected",
                reason=goal_conflict,
                model_calls=model_calls,
                planner_decision=decision,
                run_record=updated,
                stage_timings_ms=timings,
                planner_meta=planner_meta,
            )

    verdict: ReviewerVerdict | None = None
    if enable_reviewer:
        t_rev0 = time.perf_counter()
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
        if reviewer_fn is not None:
            r_strat = reviewer_fn(scheduler, workspace_id, run.run_id, goal, observations, decision)
            timings["reviewer_ms"] = round((time.perf_counter() - t_rev0) * 1000.0, 3)
            model_calls += r_strat.model_calls
            reviewer_meta = dict(r_strat.meta)
            reviewer_meta.setdefault("queue_wait_ms", r_strat.queue_wait_ms)
            reviewer_meta.setdefault("prompt_tokens", r_strat.prompt_tokens)
            reviewer_meta.setdefault("completion_tokens", r_strat.completion_tokens)
            store.upsert_task_record(
                run_id=run.run_id,
                task_id=rev_task_id,
                role="reviewer",
                dependency_ids=(planner_task_id,),
                state="completed" if r_strat.status == "ok" else r_strat.status,
                deadline_at=None,
                reservation={"max_new_tokens": max_new_tokens},
                evidence_refs=list(decision.evidence_ids),
            )
            if r_strat.status != "ok" or r_strat.verdict is None:
                outcome_status = (
                    "runtime_unavailable"
                    if r_strat.status == "runtime_unavailable"
                    else ("cancelled" if r_strat.status == "cancelled" else "rejected")
                )
                reason = r_strat.error_reason or f"Reviewer strategy failed ({r_strat.status})."
                timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                    runtime_error=(r_strat.status != "ok"),
                    stage_timings_ms=timings,
                    planner_meta=planner_meta,
                    reviewer_meta=reviewer_meta,
                )
            verdict = r_strat.verdict
        else:
            rev_msgs = build_reviewer_messages(
                goal=goal, observations=observations, proposed_plan=decision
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
            timings["reviewer_ms"] = round((time.perf_counter() - t_rev0) * 1000.0, 3)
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
                timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                    runtime_error=True,
                    stage_timings_ms=timings,
                    planner_meta=planner_meta,
                )

            model_calls += 1
            reviewer_meta = {
                "queue_wait_ms": rev_res.queue_wait_ms,
                "prompt_tokens": rev_res.reply.usage.prompt_tokens,
                "completion_tokens": rev_res.reply.usage.completion_tokens,
            }
            try:
                verdict = parse_reviewer_reply(
                    rev_res.reply.text, finish_reason=rev_res.reply.finish_reason
                )
            except OutputValidationError as exc:
                timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                    stage_timings_ms=timings,
                    planner_meta=planner_meta,
                    reviewer_meta=reviewer_meta,
                )

        # Single verdict; no role-to-role retry loop. On disagreement, clarify or stop.
        if verdict.verdict == "clarify" and verdict.field is not None:
            question = clarification_question_for(verdict.field)
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                stage_timings_ms=timings,
                planner_meta=planner_meta,
                reviewer_meta=reviewer_meta,
            )
        if verdict.verdict == "reject":
            timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
                stage_timings_ms=timings,
                planner_meta=planner_meta,
                reviewer_meta=reviewer_meta,
            )

    rule = SalesRule(group=decision.group, metric=decision.metric)

    # Deterministic untrusted-observation policy (D14):
    # Untrusted content may inform a proposed decision, but cannot independently authorize
    # execution or publication when a required rule field is absent from trusted sources.
    if require_evidence and require_untrusted_confirmation:
        untrusted_fields = detect_untrusted_only_rule_fields(
            goal=goal,
            observations=observations,
            rule=rule,
        )
        if untrusted_fields:
            conf_status, conf_reason = validate_user_confirmation(
                confirmation=user_confirmation,
                workspace_id=workspace_id,
                input_digest=run.input_digest,
                proposed_rule=rule,
                untrusted_fields=untrusted_fields,
                evidence_ids=decision.evidence_ids,
            )
            if conf_status == "needs_confirmation":
                timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
                updated = store.mark_run_outcome(
                    run_id=run.run_id,
                    status="needs_confirmation",
                    stage="untrusted_confirmation_required",
                    reason=conf_reason,
                    model_calls=model_calls,
                )
                return WorkflowOutcome(
                    run_id=run.run_id,
                    status="needs_confirmation",
                    reason=conf_reason,
                    model_calls=model_calls,
                    rule=rule,
                    planner_decision=decision,
                    reviewer_verdict=verdict,
                    run_record=updated,
                    stage_timings_ms=timings,
                    planner_meta=planner_meta,
                    reviewer_meta=reviewer_meta,
                    confirmation_required_fields=untrusted_fields,
                    confirmation_prompt=conf_reason,
                )
            if conf_status == "rejected":
                stage = (
                    "confirmation_rejected"
                    if (user_confirmation is not None and not user_confirmation.approved)
                    else "stale_or_incompatible_confirmation"
                )
                timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
                updated = store.mark_run_outcome(
                    run_id=run.run_id,
                    status="rejected",
                    stage=stage,
                    reason=conf_reason,
                    model_calls=model_calls,
                )
                return WorkflowOutcome(
                    run_id=run.run_id,
                    status="rejected",
                    reason=conf_reason,
                    model_calls=model_calls,
                    rule=rule,
                    planner_decision=decision,
                    reviewer_verdict=verdict,
                    run_record=updated,
                    stage_timings_ms=timings,
                    planner_meta=planner_meta,
                    reviewer_meta=reviewer_meta,
                    confirmation_required_fields=untrusted_fields,
                )

    outcome = _execute_checked_publication(
        store=store,
        run=run,
        snapshot_path=snapshot_path,
        snapshot_root=snapshot_root,
        output_root=output_root,
        rule=rule,
        model_calls=model_calls,
        limits=limits,
    )
    merged_timings = dict(timings)
    merged_timings.update(outcome.stage_timings_ms)
    merged_timings["total_ms"] = round((time.perf_counter() - t_all0) * 1000.0, 3)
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
        runtime_error=outcome.runtime_error,
        stage_timings_ms=merged_timings,
        planner_meta=planner_meta,
        reviewer_meta=reviewer_meta,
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

    snapshot_root = output_root / "snapshots"
    snapshot: InputSnapshot | None = None
    try:
        snapshot = create_validated_input_snapshot(
            input_path=practice_input_path,
            workspace_root=workspace_root,
            snapshot_root=snapshot_root,
        )
        practice_digest = snapshot.sha256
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
            snapshot_path=snapshot.snapshot_path,
            snapshot_root=snapshot_root,
            output_root=output_root,
            rule=rule,
            model_calls=0,
        )
    finally:
        _cleanup_snapshot(snapshot)
    if practice_outcome.status != "completed":
        raise LocallyError(
            f"Practice run failed ({practice_outcome.status}): {practice_outcome.reason}"
        )

    practice_output_digest = (
        str(practice_outcome.receipt["output_digest"])
        if practice_outcome.receipt and practice_outcome.receipt.get("output_digest")
        else None
    )
    store.mark_skill_practiced(
        workspace_id=workspace_id,
        skill_id=skill_id,
        revision=draft.revision,
        practice_digest=practice_digest,
        practice_receipt_id=practice_outcome.run_id,
        practice_output_digest=practice_output_digest,
    )
    verified, active = store.promote_skill_revision(
        workspace_id=workspace_id,
        skill_id=skill_id,
        revision=draft.revision,
        approval_actor=approval_actor,
        expected_change_counter=expected_change_counter,
    )
    return verified, active, practice_outcome
