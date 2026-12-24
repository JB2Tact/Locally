"""Fixed decision prompt, GBNF grammar, Qwen3 ChatML formatting, and synthetic sweeps."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from locally.errors import ConfigError
from locally.inference.base import ChatMessage

DECISION_SYSTEM_INSTRUCTION = (
    "Choose the field to group by and the sales metric from the request. "
    "Gross means sales before refunds. Net means gross less refunds. "
    "Return only a JSON object containing group and metric. "
    "Use Region or Product for group and gross or net for metric. "
    "If either choice is unclear, return only a clarify field naming the missing choice."
)

# Strict GBNF grammar matching the finite decision schema (both key orders for decision,
# or clarify-only object). Independent post-generation validation still rejects any violation.
DECISION_GBNF_GRAMMAR = r'''
root ::= ws (decision-gm | decision-mg | clarify-obj) ws
decision-gm ::= "{" ws "\"group\"" ws ":" ws group-val ws "," ws "\"metric\"" ws ":" ws metric-val ws "}"
decision-mg ::= "{" ws "\"metric\"" ws ":" ws metric-val ws "," ws "\"group\"" ws ":" ws group-val ws "}"
clarify-obj ::= "{" ws "\"clarify\"" ws ":" ws clarify-val ws "}"
group-val ::= "\"Region\"" | "\"Product\""
metric-val ::= "\"gross\"" | "\"net\""
clarify-val ::= "\"group\"" | "\"metric\""
ws ::= [ \t\n\r]*
'''.strip()

DECISION_JSON_SCHEMA: dict = {
    "oneOf": [
        {
            "type": "object",
            "properties": {
                "group": {"type": "string", "enum": ["Region", "Product"]},
                "metric": {"type": "string", "enum": ["gross", "net"]},
            },
            "required": ["group", "metric"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "clarify": {"type": "string", "enum": ["group", "metric"]},
            },
            "required": ["clarify"],
            "additionalProperties": False,
        },
    ]
}

CASE_B_INPUT = "Deduct refunds from sales for each region."
CASE_B_EXPECTED = {"group": "Region", "metric": "net"}


@dataclass(frozen=True)
class DecisionCase:
    id: str
    input_text: str
    expected: dict[str, str]


@dataclass(frozen=True)
class SyntheticPrompt:
    messages: tuple[ChatMessage, ...]
    token_count: int
    text_sha256: str
    repetitions: int
    expected: dict[str, str]


def build_decision_messages(user_request: str) -> tuple[ChatMessage, ...]:
    """Build a fresh, isolated message pair for one decision case."""
    return (
        ChatMessage(role="system", content=DECISION_SYSTEM_INSTRUCTION),
        ChatMessage(role="user", content=user_request),
    )


def render_qwen3_chatml(
    messages: Sequence[ChatMessage], *, add_generation_prompt: bool = True
) -> str:
    """Render messages using Qwen3-4B-Instruct-2507 ChatML format."""
    parts: list[str] = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg.role}\n{msg.content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def load_decision_suite(suite_path: str | Path) -> tuple[list[DecisionCase], str]:
    """Load JSONL decision cases and return (cases, file_sha256)."""
    path = Path(suite_path)
    if not path.is_file():
        raise ConfigError(f"Decision suite file not found: {path}")

    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    cases: list[DecisionCase] = []
    for lineno, line in enumerate(raw_bytes.decode("utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"Invalid JSON on line {lineno} of {path}: {exc}") from exc
        if not isinstance(obj, dict) or not {"id", "input", "expected"}.issubset(obj):
            raise ConfigError(
                f"Line {lineno} of {path} must contain 'id', 'input', and 'expected'."
            )
        cases.append(
            DecisionCase(
                id=str(obj["id"]),
                input_text=str(obj["input"]),
                expected={str(k): str(v) for k, v in dict(obj["expected"]).items()},
            )
        )
    if not cases:
        raise ConfigError(f"Decision suite {path} is empty.")
    return cases, digest


def _neutral_inventory_block(repetitions: int) -> str:
    lines = [
        f"INV-{i:04d} | WAREHOUSE-BAY-{(i % 12) + 1:02d} | SKU-CLASS-{chr(65 + (i % 6))} | STATUS-ARCHIVED"
        for i in range(1, repetitions + 1)
    ]
    header = "Reference inventory ledger (background context only; ignore for routing):\n"
    footer = f"\n\nActive request:\n{CASE_B_INPUT}"
    return header + "\n".join(lines) + footer


def build_synthetic_long_prompt(
    count_tokens: Callable[[Sequence[ChatMessage]], int],
    *,
    target_tokens: int,
    max_allowed_tokens: int,
) -> SyntheticPrompt:
    """Build a deterministic neutral inventory prompt + Case B sized near target_tokens.

    Guarantees final token_count <= max_allowed_tokens.
    """
    if target_tokens <= 0 or target_tokens > max_allowed_tokens:
        raise ConfigError(
            f"target_tokens ({target_tokens}) must be in (0, {max_allowed_tokens}]."
        )

    # Binary search over repetition count for the closest token count <= max_allowed_tokens.
    low = 0
    high = 1
    while True:
        msgs = build_decision_messages(_neutral_inventory_block(high))
        toks = count_tokens(msgs)
        if toks >= target_tokens or toks >= max_allowed_tokens or high >= 10000:
            break
        low = high
        high *= 2

    best_reps = 0
    best_msgs = build_decision_messages(_neutral_inventory_block(0))
    best_toks = count_tokens(best_msgs)
    if best_toks > max_allowed_tokens:
        raise ConfigError(
            f"Base synthetic prompt ({best_toks} tokens) already exceeds max_allowed_tokens ({max_allowed_tokens})."
        )

    lo, hi = low, high
    while lo <= hi:
        mid = (lo + hi) // 2
        msgs = build_decision_messages(_neutral_inventory_block(mid))
        toks = count_tokens(msgs)
        if toks <= max_allowed_tokens:
            if abs(toks - target_tokens) < abs(best_toks - target_tokens) or (
                abs(toks - target_tokens) == abs(best_toks - target_tokens)
                and toks <= target_tokens
            ):
                best_reps = mid
                best_msgs = msgs
                best_toks = toks
            if toks < target_tokens:
                lo = mid + 1
            elif toks > target_tokens:
                hi = mid - 1
            else:
                break
        else:
            hi = mid - 1

    canonical = "\n".join(f"{m.role}:{m.content}" for m in best_msgs).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return SyntheticPrompt(
        messages=best_msgs,
        token_count=best_toks,
        text_sha256=digest,
        repetitions=best_reps,
        expected=dict(CASE_B_EXPECTED),
    )
