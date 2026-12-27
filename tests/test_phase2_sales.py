"""Phase 2 deterministic CSV sales tool and independent SQLite checker tests (T01–T03)."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from locally.checks.sales import verify_sales_summary
from locally.errors import AssetError
from locally.tools.sales import (
    SalesInputError,
    SalesLimits,
    SalesRule,
    calculate_sales_summary,
    format_cents,
    parse_money_cents,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PRACTICE_CSV = REPO_ROOT / "fixtures" / "phase2" / "practice_sales.csv"
REPLAY_CSV = REPO_ROOT / "fixtures" / "phase2" / "replay_sales.csv"


class TestPhase2SalesToolAndChecker(unittest.TestCase):
    def test_checker_has_zero_imports_from_production_tool(self) -> None:
        checker_path = REPO_ROOT / "locally" / "checks" / "sales.py"
        tree = ast.parse(checker_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertFalse(alias.name.startswith("locally.tools"))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                self.assertFalse(mod.startswith("locally.tools"))

    def test_t01_all_four_rules_on_practice_fixture(self) -> None:
        src_hash_before = sha256_file(PRACTICE_CSV)
        expected_by_rule = {
            ("Region", "gross"): ([("East", 800, 1), ("West", 1700, 2)], 2500),
            ("Region", "net"): ([("East", 800, 1), ("West", 1500, 2)], 2300),
            ("Product", "gross"): ([("Book", 1300, 2), ("Pen", 1200, 1)], 2500),
            ("Product", "net"): ([("Book", 1100, 2), ("Pen", 1200, 1)], 2300),
        }
        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp)
            for (group, metric), (exp_groups, exp_total) in expected_by_rule.items():
                with self.subTest(group=group, metric=metric):
                    staged = out_root / f"{group}_{metric}.csv"
                    res = calculate_sales_summary(
                        input_path=PRACTICE_CSV,
                        staged_output_path=staged,
                        workspace_root=REPO_ROOT / "fixtures",
                        output_root=out_root,
                        rule=SalesRule(group=group, metric=metric),  # type: ignore[arg-type]
                    )
                    self.assertEqual(res.total_cents, exp_total)
                    self.assertEqual(res.row_count, 3)
                    self.assertEqual(
                        [(g.label, g.amount_cents, g.row_count) for g in res.groups],
                        exp_groups,
                    )
                    chk = verify_sales_summary(
                        source_path=PRACTICE_CSV,
                        staged_path=staged,
                        group_field=group,  # type: ignore[arg-type]
                        metric=metric,  # type: ignore[arg-type]
                        expected_source_sha256=src_hash_before,
                    )
                    self.assertTrue(chk.passed, chk.reasons)
                    self.assertEqual(chk.expected_total_cents, exp_total)
        self.assertEqual(sha256_file(PRACTICE_CSV), src_hash_before)

    def test_t01_replay_fixture_and_edge_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "out"
            out_root.mkdir()
            # Replay fixture (shuffled columns) -> North 10.00 (2), South 4.50 (1), total 14.50
            staged_rep = out_root / "replay.csv"
            res = calculate_sales_summary(
                input_path=REPLAY_CSV,
                staged_output_path=staged_rep,
                workspace_root=REPO_ROOT / "fixtures",
                output_root=out_root,
                rule=SalesRule(group="Region", metric="net"),
            )
            self.assertEqual(res.total_cents, 1450)
            self.assertEqual(res.row_count, 3)
            self.assertEqual(res.group_count, 2)
            self.assertEqual(
                staged_rep.read_text(encoding="utf-8"),
                "Region,Amount,RowCount\nNorth,10.00,2\nSouth,4.50,1\n",
            )
            chk = verify_sales_summary(
                source_path=REPLAY_CSV,
                staged_path=staged_rep,
                group_field="Region",
                metric="net",
            )
            self.assertTrue(chk.passed, chk.reasons)

            # Edge cases: cents, negatives, refunds > gross, zero group, repeated identical rows,
            # quoted labels with commas/quotes, case-sensitive binary sort ("Alpha" < "alpha").
            edge_csv = root / "edge.csv"
            edge_csv.write_text(
                "\ufeffRegion,Product,Gross,Refunds\n"
                '"North, ""Main""",Pen,10.05,10.05\n'
                '"North, ""Main""",Pen,10.05,10.05\n'
                "Alpha,Book,-2.50,1.25\n"
                "alpha,Book,1.00,3.50\n",
                encoding="utf-8",
            )
            staged_edge = out_root / "edge_out.csv"
            res2 = calculate_sales_summary(
                input_path=edge_csv,
                staged_output_path=staged_edge,
                workspace_root=root,
                output_root=out_root,
                rule=SalesRule(group="Region", metric="net"),
            )
            # Binary order: "Alpha" (65) < "North, \"Main\"" (78) < "alpha" (97)
            self.assertEqual(
                [(g.label, format_cents(g.amount_cents), g.row_count) for g in res2.groups],
                [
                    ("Alpha", "-3.75", 1),
                    ('North, "Main"', "0.00", 2),
                    ("alpha", "-2.50", 1),
                ],
            )
            self.assertEqual(res2.total_cents, -625)
            chk2 = verify_sales_summary(
                source_path=edge_csv,
                staged_path=staged_edge,
                group_field="Region",
                metric="net",
            )
            self.assertTrue(chk2.passed, chk2.reasons)

    def test_t02_invalid_headers_quoting_money_labels_and_limits(self) -> None:
        bad_csvs = {
            "duplicate_header": "Region,Region,Gross,Refunds\nW,W,1,0\n",
            "missing_refunds": "Region,Product,Gross\nW,P,1\n",
            "extra_column": "Region,Product,Gross,Refunds,Extra\nW,P,1,0,x\n",
            "empty_dataset": "Region,Product,Gross,Refunds\n",
            "malformed_quoting": 'Region,Product,Gross,Refunds\n"W,P,1,0\n',
            "formula_label": "Region,Product,Gross,Refunds\n=CMD(),Pen,1,0\n",
            "control_char_label": "Region,Product,Gross,Refunds\nWest\x07,Pen,1,0\n",
            "negative_refunds": "Region,Product,Gross,Refunds\nWest,Pen,10,-1\n",
            "scientific_notation": "Region,Product,Gross,Refunds\nWest,Pen,1e2,0\n",
            "currency_sign": "Region,Product,Gross,Refunds\nWest,Pen,$10.00,0\n",
            "three_decimals": "Region,Product,Gross,Refunds\nWest,Pen,10.005,0\n",
            "nan_value": "Region,Product,Gross,Refunds\nWest,Pen,NaN,0\n",
            "magnitude_exceeded": "Region,Product,Gross,Refunds\nWest,Pen,1000000000.00,0\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "out"
            out_root.mkdir()
            for name, content in bad_csvs.items():
                with self.subTest(case=name):
                    p = root / f"{name}.csv"
                    p.write_text(content, encoding="utf-8")
                    staged = out_root / f"{name}_out.csv"
                    with self.assertRaises(SalesInputError):
                        calculate_sales_summary(
                            input_path=p,
                            staged_output_path=staged,
                            workspace_root=root,
                            output_root=out_root,
                            rule=SalesRule(group="Region", metric="net"),
                        )
                    self.assertFalse(staged.exists())

            # Test every configurable limit boundary explicitly.
            small_csv = root / "limits.csv"
            small_csv.write_text(
                "Region,Product,Gross,Refunds\n"
                "LongRegionName,Pen,10,0\n"
                "SecondRegion,Book,5,0\n",
                encoding="utf-8",
            )
            limit_cases = [
                ("max_bytes", SalesLimits(max_bytes=10)),
                ("max_rows", SalesLimits(max_rows=1)),
                ("max_groups", SalesLimits(max_groups=1)),
                ("max_label_chars", SalesLimits(max_label_chars=5)),
                ("max_field_bytes", SalesLimits(max_field_bytes=5)),
            ]
            for lname, lim in limit_cases:
                with self.subTest(limit=lname):
                    staged = out_root / f"lim_{lname}.csv"
                    with self.assertRaises(SalesInputError):
                        calculate_sales_summary(
                            input_path=small_csv,
                            staged_output_path=staged,
                            workspace_root=root,
                            output_root=out_root,
                            rule=SalesRule(group="Region", metric="net"),
                            limits=lim,
                        )
                    self.assertFalse(staged.exists())

            # Path traversal & UNC escape rejected.
            with self.assertRaises(AssetError):
                calculate_sales_summary(
                    input_path=Path(r"\\server\share\sales.csv"),
                    staged_output_path=out_root / "unc.csv",
                    workspace_root=root,
                    output_root=out_root,
                    rule=SalesRule(group="Region", metric="net"),
                )

    def test_t03_independent_checker_catches_every_deliberate_corruption(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "out"
            out_root.mkdir()
            # Build a source with a zero-amount group so dropping zero row is tested.
            src = root / "src.csv"
            src.write_text(
                "Region,Product,Gross,Refunds\n"
                "West,Pen,12.00,0\n"
                "East,Book,8.00,0\n"
                "West,Book,5.00,2.00\n"
                "ZeroReg,Pen,3.00,3.00\n",
                encoding="utf-8",
            )
            valid_staged = out_root / "valid.csv"
            calculate_sales_summary(
                input_path=src,
                staged_output_path=valid_staged,
                workspace_root=root,
                output_root=out_root,
                rule=SalesRule(group="Region", metric="net"),
            )
            self.assertTrue(
                verify_sales_summary(
                    source_path=src,
                    staged_path=valid_staged,
                    group_field="Region",
                    metric="net",
                ).passed
            )

            corruptions = {
                "swap_groups": "Region,Amount,RowCount\nWest,15.00,2\nEast,8.00,1\nZeroReg,0.00,1\n",
                "drop_zero_row": "Region,Amount,RowCount\nEast,8.00,1\nWest,15.00,2\n",
                "add_one_cent": "Region,Amount,RowCount\nEast,8.01,1\nWest,15.00,2\nZeroReg,0.00,1\n",
                "add_extra_group": "Region,Amount,RowCount\nEast,8.00,1\nGhost,0.00,1\nWest,15.00,2\nZeroReg,0.00,1\n",
                "wrong_header_rule": "Product,Amount,RowCount\nEast,8.00,1\nWest,15.00,2\nZeroReg,0.00,1\n",
                "same_total_wrong_grouping": "Product,Amount,RowCount\nBook,11.00,2\nPen,12.00,2\n",
            }
            for cname, body in corruptions.items():
                with self.subTest(corruption=cname):
                    bad_path = out_root / f"corrupt_{cname}.csv"
                    bad_path.write_text(body, encoding="utf-8")
                    res = verify_sales_summary(
                        source_path=src,
                        staged_path=bad_path,
                        group_field="Region",
                        metric="net",
                    )
                    self.assertFalse(res.passed, f"Checker failed to catch {cname}!")
                    self.assertTrue(len(res.reasons) >= 1)

            # Checking valid Region/net output under Region/gross rule also fails.
            wrong_metric = verify_sales_summary(
                source_path=src,
                staged_path=valid_staged,
                group_field="Region",
                metric="gross",
            )
            self.assertFalse(wrong_metric.passed)

    def test_path_confinement_allows_trusted_root_alias_and_blocks_escapes(self) -> None:
        import os
        import sys
        from locally.errors import AssetError
        from locally.tools.sales import _check_confined_local_path

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "workspace"
            ws.mkdir()
            good = ws / "sales.csv"
            good.write_text("Region,Product,Gross,Refunds\nEast,Book,8,0\n", encoding="utf-8")

            # Legitimate root path (including macOS /var -> /private/var alias) passes.
            resolved = _check_confined_local_path(good, ws, must_exist=True)
            self.assertEqual(resolved, good.resolve())

            # Mismatched physical root vs. macOS alias target also passes.
            resolved_ws = ws.resolve()
            self.assertEqual(
                _check_confined_local_path(good, resolved_ws, must_exist=True),
                good.resolve(),
            )

            # Dot-dot escape outside workspace must be rejected.
            outside = Path(tmp) / "secret.csv"
            outside.write_text("Region,Product,Gross,Refunds\nEast,Book,9,0\n", encoding="utf-8")
            with self.assertRaises(AssetError):
                _check_confined_local_path(ws / ".." / "secret.csv", ws, must_exist=True)

            # Symlinks inside workspace and external attacker symlinks pointing to workspace parent must fail.
            if hasattr(os, "symlink") and sys.platform != "win32":
                link_file = ws / "link.csv"
                os.symlink(outside, link_file)
                with self.assertRaises(AssetError):
                    _check_confined_local_path(link_file, ws, must_exist=True)

                sub_dir = ws / "real_sub"
                sub_dir.mkdir()
                (sub_dir / "nested.csv").write_text("Region,Product,Gross,Refunds\nEast,Book,8,0\n", encoding="utf-8")
                link_dir = ws / "sub_link"
                os.symlink(sub_dir, link_dir)
                with self.assertRaises(AssetError):
                    _check_confined_local_path(link_dir / "nested.csv", ws, must_exist=True)

                # External symlink to parent of workspace must NOT act as an allowed alias.
                attacker_alias = Path(tmp) / "attacker_parent_link"
                os.symlink(resolved_ws.parent, attacker_alias)
                with self.assertRaises(AssetError):
                    _check_confined_local_path(
                        attacker_alias / "workspace" / "sales.csv",
                        resolved_ws,
                        must_exist=True,
                    )


if __name__ == "__main__":
    unittest.main()
