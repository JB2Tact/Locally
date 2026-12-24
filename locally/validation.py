"""Independent strict parser and validator for the finite Phase 1 decision schema."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from locally.errors import OutputValidationError

ALLOWED_GROUPS = frozenset({"Region", "Product"})
ALLOWED_METRICS = frozenset({"gross", "net"})
ALLOWED_CLARIFY = frozenset({"group", "metric"})


@dataclass(frozen=True)
class DecisionEvaluation:
    format_valid: bool
    intent_correct: bool
    status: str  # pass | correct_clarification | wrong_choice | invalid_output | timeout | runtime_failure
    parsed: dict[str, str] | None
    error: str | None = None


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise OutputValidationError(f"Duplicate JSON key detected: {key!r}.")
        result[key] = value
    return result


def parse_and_validate_decision(
    raw_text: str,
    *,
    finish_reason: str = "stop",
) -> dict[str, str]:
    """Validate model output strictly before any caller may use it.

    Rejects truncation, non-JSON, duplicate keys, missing/extra fields, wrong types,
    and unknown enum values. Never substitutes a fallback answer.
    """
    if finish_reason != "stop":
        raise OutputValidationError(
            f"Rejected non-stop/truncated generation (finish_reason={finish_reason!r})."
        )

    if not isinstance(raw_text, str):
        raise OutputValidationError("Model output must be a string.")

    stripped = raw_text.strip()
    if not stripped:
        raise OutputValidationError("Model output is empty.")

    if not (stripped.startswith("{") and stripped.endswith("}")):
        raise OutputValidationError(
            "Model output must contain only a single JSON object with no surrounding text."
        )

    try:
        parsed = json.loads(stripped, object_pairs_hook=_no_duplicate_keys_hook)
    except OutputValidationError:
        raise
    except json.JSONDecodeError as exc:
        raise OutputValidationError(f"Malformed JSON output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise OutputValidationError(
            f"Expected top-level JSON object, got {type(parsed).__name__}."
        )

    keys = set(parsed.keys())
    if keys == {"group", "metric"}:
        group = parsed["group"]
        metric = parsed["metric"]
        if type(group) is not str:
            raise OutputValidationError(
                f"Field 'group' must be a string, got {type(group).__name__}."
            )
        if type(metric) is not str:
            raise OutputValidationError(
                f"Field 'metric' must be a string, got {type(metric).__name__}."
            )
        if group not in ALLOWED_GROUPS:
            raise OutputValidationError(
                f"Unknown 'group' value {group!r}; allowed: {sorted(ALLOWED_GROUPS)}."
            )
        if metric not in ALLOWED_METRICS:
            raise OutputValidationError(
                f"Unknown 'metric' value {metric!r}; allowed: {sorted(ALLOWED_METRICS)}."
            )
        return {"group": group, "metric": metric}

    if keys == {"clarify"}:
        clarify = parsed["clarify"]
        if type(clarify) is not str:
            raise OutputValidationError(
                f"Field 'clarify' must be a string, got {type(clarify).__name__}."
            )
        if clarify not in ALLOWED_CLARIFY:
            raise OutputValidationError(
                f"Unknown 'clarify' value {clarify!r}; allowed: {sorted(ALLOWED_CLARIFY)}."
            )
        return {"clarify": clarify}

    raise OutputValidationError(
        f"Invalid JSON fields {sorted(keys)!r}; expected exactly ['group', 'metric'] or ['clarify']."
    )


def evaluate_decision_reply(
    raw_text: str,
    expected: dict[str, str],
    *,
    finish_reason: str = "stop",
) -> DecisionEvaluation:
    """Validate format and score intent separately without mutating invalid output."""
    try:
        parsed = parse_and_validate_decision(raw_text, finish_reason=finish_reason)
    except OutputValidationError as exc:
        return DecisionEvaluation(
            format_valid=False,
            intent_correct=False,
            status="invalid_output",
            parsed=None,
            error=exc.message,
        )

    # Compare parsed dicts ignoring JSON key order.
    intent_correct = parsed == expected
    if intent_correct:
        status = "correct_clarification" if "clarify" in expected else "pass"
    else:
        status = "wrong_choice"

    return DecisionEvaluation(
        format_valid=True,
        intent_correct=intent_correct,
        status=status,
        parsed=parsed,
        error=None,
    )
