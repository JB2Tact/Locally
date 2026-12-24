"""F3 tests: independent strict JSON parser, duplicate keys, truncation, and scoring separation."""

from __future__ import annotations

import unittest

from locally.errors import OutputValidationError
from locally.validation import evaluate_decision_reply, parse_and_validate_decision


class TestValidation(unittest.TestCase):
    def test_valid_decisions_ignore_key_order(self) -> None:
        ev1 = evaluate_decision_reply(
            '{"metric":"gross","group":"Region"}',
            {"group": "Region", "metric": "gross"},
        )
        self.assertTrue(ev1.format_valid)
        self.assertTrue(ev1.intent_correct)
        self.assertEqual(ev1.status, "pass")

        ev2 = evaluate_decision_reply(
            '{"clarify": "metric"}',
            {"clarify": "metric"},
        )
        self.assertTrue(ev2.format_valid)
        self.assertTrue(ev2.intent_correct)
        self.assertEqual(ev2.status, "correct_clarification")

    def test_reject_duplicate_keys(self) -> None:
        raw = '{"group":"Region","group":"Product","metric":"gross"}'
        with self.assertRaises(OutputValidationError) as ctx:
            parse_and_validate_decision(raw)
        self.assertIn("duplicate", ctx.exception.message.lower())

    def test_reject_truncated_even_if_parsable(self) -> None:
        raw = '{"group":"Region","metric":"gross"}'
        ev = evaluate_decision_reply(
            raw,
            {"group": "Region", "metric": "gross"},
            finish_reason="length",
        )
        self.assertFalse(ev.format_valid)
        self.assertFalse(ev.intent_correct)
        self.assertEqual(ev.status, "invalid_output")
        self.assertIsNone(ev.parsed)

    def test_reject_malformed_extra_missing_wrong_types_and_unknown_values(self) -> None:
        bad_payloads = [
            "",
            "Sure! {\"group\":\"Region\",\"metric\":\"gross\"}",
            "```json\n{\"group\":\"Region\",\"metric\":\"gross\"}\n```",
            '["Region", "gross"]',
            '{"group":"Region"}',
            '{"metric":"gross"}',
            '{"group":"Region","metric":"gross","extra":"x"}',
            '{"group":"Region","metric":"gross","clarify":"metric"}',
            '{"clarify":"metric","extra":1}',
            '{"group":"Store","metric":"gross"}',
            '{"group":"Region","metric":"revenue"}',
            '{"clarify":"both"}',
            '{"group":123,"metric":"gross"}',
            '{"clarify":true}',
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(OutputValidationError):
                    parse_and_validate_decision(payload)

    def test_valid_format_but_wrong_intent_reported_separately(self) -> None:
        ev = evaluate_decision_reply(
            '{"group":"Product","metric":"net"}',
            {"group": "Region", "metric": "gross"},
        )
        self.assertTrue(ev.format_valid)
        self.assertFalse(ev.intent_correct)
        self.assertEqual(ev.status, "wrong_choice")
        # Never substitute expected answer.
        self.assertEqual(ev.parsed, {"group": "Product", "metric": "net"})

    def test_both_clarification_choices_reachable(self) -> None:
        for field in ("group", "metric"):
            ev = evaluate_decision_reply(
                f'{{"clarify": "{field}"}}',
                {"clarify": field},
            )
            self.assertTrue(ev.format_valid)
            self.assertTrue(ev.intent_correct)
            self.assertEqual(ev.status, "correct_clarification")

    def test_sealed_unseen_60_fixture_balance_and_no_overlap(self) -> None:
        import json
        from collections import Counter
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        orig = [
            json.loads(ln)
            for ln in (repo_root / "fixtures" / "decisions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        unseen = [
            json.loads(ln)
            for ln in (repo_root / "fixtures" / "decisions_unseen_60.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(unseen), 60)
        cats = Counter(r["category"] for r in unseen)
        self.assertEqual(
            dict(cats),
            {
                "region_gross": 10,
                "region_net": 10,
                "product_gross": 10,
                "product_net": 10,
                "clarify_metric": 10,
                "clarify_group": 10,
            },
        )
        orig_inputs = {r["input"].strip().lower() for r in orig}
        unseen_inputs = [r["input"].strip().lower() for r in unseen]
        self.assertEqual(len(set(unseen_inputs)), 60)
        self.assertEqual(set(unseen_inputs) & orig_inputs, set())
        for row in unseen:
            parsed = parse_and_validate_decision(json.dumps(row["expected"]))
            self.assertEqual(parsed, row["expected"])


if __name__ == "__main__":
    unittest.main()
