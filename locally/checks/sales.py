"""Independent SQLite-backed verifier for sales summary CSV outputs.

CRITICAL INVARIANT: This module MUST NOT import or call `locally.tools.sales`.
It independently re-parses the source CSV snapshot into integer cents inside
a temporary on-disk SQLite database, executes fixed non-dynamic SQLite queries,
and reopens the staged output CSV to verify exact group set, sort order, every
amount and row count, grand total, and source digest.
"""

from __future__ import annotations

import csv
import hashlib
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

_EXPECTED_HEADERS = frozenset({"Region", "Product", "Gross", "Refunds"})
_MAX_CENTS_MAG = 99_999_999_999


@dataclass(frozen=True)
class SalesCheckResult:
    passed: bool
    reasons: tuple[str, ...]
    expected_total_cents: int
    expected_row_count: int
    expected_group_count: int
    source_sha256: str
    staged_sha256: str


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65_536), b""):
            digest.update(block)
    return digest.hexdigest()


def _independent_cents(raw: str, *, allow_negative: bool) -> int:
    """Independent ASCII decimal-to-cents converter without regex sharing."""
    s = raw.strip()
    if not s or not s.isascii():
        raise ValueError(f"Invalid money string: {raw!r}")
    neg = False
    if s[0] == "-":
        if not allow_negative:
            raise ValueError(f"Negative money not allowed: {raw!r}")
        neg = True
        s = s[1:]
    elif s[0] == "+":
        raise ValueError(f"Leading plus sign not allowed: {raw!r}")

    if not s:
        raise ValueError(f"Empty numeric part: {raw!r}")

    parts = s.split(".")
    if len(parts) > 2:
        raise ValueError(f"Multiple decimal points: {raw!r}")
    whole_part = parts[0]
    frac_part = parts[1] if len(parts) == 2 else ""
    if not whole_part or not whole_part.isdigit():
        raise ValueError(f"Invalid whole digits: {raw!r}")
    if len(parts) == 2 and (len(frac_part) not in (1, 2) or not frac_part.isdigit()):
        raise ValueError(f"Invalid fractional digits: {raw!r}")

    cents = int(whole_part) * 100 + (int(frac_part.ljust(2, "0")) if frac_part else 0)
    if cents > _MAX_CENTS_MAG:
        raise ValueError(f"Magnitude exceeds cap: {raw!r}")
    return -cents if neg else cents


def _independent_staged_cents(raw: str) -> int:
    """Staged summary amounts MUST have exact 2 decimal places."""
    s = raw.strip()
    if not s or not s.isascii() or s != raw:
        raise ValueError(f"Staged amount has invalid padding/encoding: {raw!r}")
    neg = s.startswith("-")
    body = s[1:] if neg else s
    parts = body.split(".")
    if len(parts) != 2 or not parts[0].isdigit() or len(parts[1]) != 2 or not parts[1].isdigit():
        raise ValueError(f"Staged amount must have exactly 2 decimal places: {raw!r}")
    cents = int(parts[0]) * 100 + int(parts[1])
    return -cents if neg else cents


def verify_sales_summary(
    *,
    source_path: Path,
    staged_path: Path,
    group_field: Literal["Region", "Product"],
    metric: Literal["gross", "net"],
    expected_source_sha256: str | None = None,
) -> SalesCheckResult:
    """Independently verify staged CSV against source CSV via temporary on-disk SQLite."""
    reasons: list[str] = []

    if group_field not in ("Region", "Product"):
        return SalesCheckResult(
            passed=False,
            reasons=(f"Unsupported group_field: {group_field!r}",),
            expected_total_cents=0,
            expected_row_count=0,
            expected_group_count=0,
            source_sha256="",
            staged_sha256="",
        )
    if metric not in ("gross", "net"):
        return SalesCheckResult(
            passed=False,
            reasons=(f"Unsupported metric: {metric!r}",),
            expected_total_cents=0,
            expected_row_count=0,
            expected_group_count=0,
            source_sha256="",
            staged_sha256="",
        )

    if not source_path.is_file():
        return SalesCheckResult(
            passed=False,
            reasons=(f"Source file missing: {source_path}",),
            expected_total_cents=0,
            expected_row_count=0,
            expected_group_count=0,
            source_sha256="",
            staged_sha256="",
        )
    if not staged_path.is_file():
        return SalesCheckResult(
            passed=False,
            reasons=(f"Staged output file missing: {staged_path}",),
            expected_total_cents=0,
            expected_row_count=0,
            expected_group_count=0,
            source_sha256=_digest_file(source_path),
            staged_sha256="",
        )

    source_sha = _digest_file(source_path)
    staged_sha = _digest_file(staged_path)

    if expected_source_sha256 is not None and source_sha != expected_source_sha256:
        reasons.append(
            f"Source digest mismatch: expected {expected_source_sha256}, observed {source_sha}"
        )

    # Load source CSV into a temporary on-disk SQLite database using fixed queries.
    with tempfile.TemporaryDirectory(prefix="locally_sales_check_") as tmpdir:
        db_path = Path(tmpdir) / "check.sqlite3"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute(
                """
                CREATE TABLE tx (
                    row_num INTEGER PRIMARY KEY,
                    group_label TEXT NOT NULL COLLATE BINARY,
                    gross_cents INTEGER NOT NULL,
                    refunds_cents INTEGER NOT NULL
                )
                """
            )
            try:
                with source_path.open("r", encoding="utf-8-sig", newline="") as fh:
                    rdr = csv.reader(fh, delimiter=",", quotechar='"', strict=True)
                    hdr_raw = next(rdr)
                    hdr = [h.strip() for h in hdr_raw]
                    if len(hdr) != 4 or len(set(hdr)) != 4 or set(hdr) != _EXPECTED_HEADERS:
                        reasons.append(f"Source header invalid: {hdr}")
                        return SalesCheckResult(
                            passed=False,
                            reasons=tuple(reasons),
                            expected_total_cents=0,
                            expected_row_count=0,
                            expected_group_count=0,
                            source_sha256=source_sha,
                            staged_sha256=staged_sha,
                        )
                    idx_g = hdr.index(group_field)
                    idx_gross = hdr.index("Gross")
                    idx_ref = hdr.index("Refunds")
                    batch: list[tuple[int, str, int, int]] = []
                    for rnum, row in enumerate(rdr, start=2):
                        if len(row) != 4:
                            raise ValueError(f"Row {rnum} has {len(row)} fields")
                        g_lbl = row[idx_g].strip()
                        if not g_lbl:
                            raise ValueError(f"Row {rnum} empty group label")
                        gross_c = _independent_cents(row[idx_gross], allow_negative=True)
                        ref_c = _independent_cents(row[idx_ref], allow_negative=False)
                        batch.append((rnum, g_lbl, gross_c, ref_c))
                        if len(batch) >= 2000:
                            conn.executemany(
                                "INSERT INTO tx(row_num, group_label, gross_cents, refunds_cents) VALUES (?, ?, ?, ?)",
                                batch,
                            )
                            batch.clear()
                    if batch:
                        conn.executemany(
                            "INSERT INTO tx(row_num, group_label, gross_cents, refunds_cents) VALUES (?, ?, ?, ?)",
                            batch,
                        )
                    conn.commit()
            except Exception as exc:
                reasons.append(f"Independent source parse failed: {exc}")
                return SalesCheckResult(
                    passed=False,
                    reasons=tuple(reasons),
                    expected_total_cents=0,
                    expected_row_count=0,
                    expected_group_count=0,
                    source_sha256=source_sha,
                    staged_sha256=staged_sha,
                )

            # Fixed, non-dynamic SQLite queries per allowed metric.
            if metric == "gross":
                expected_rows = conn.execute(
                    """
                    SELECT group_label, SUM(gross_cents), COUNT(*)
                    FROM tx
                    GROUP BY group_label
                    ORDER BY group_label COLLATE BINARY ASC
                    """
                ).fetchall()
                tot_row = conn.execute("SELECT COUNT(*), COALESCE(SUM(gross_cents), 0) FROM tx").fetchone()
            else:
                expected_rows = conn.execute(
                    """
                    SELECT group_label, SUM(gross_cents - refunds_cents), COUNT(*)
                    FROM tx
                    GROUP BY group_label
                    ORDER BY group_label COLLATE BINARY ASC
                    """
                ).fetchall()
                tot_row = conn.execute(
                    "SELECT COUNT(*), COALESCE(SUM(gross_cents - refunds_cents), 0) FROM tx"
                ).fetchone()
        finally:
            conn.close()

    expected_row_count = int(tot_row[0])
    expected_total_cents = int(tot_row[1])
    expected_group_count = len(expected_rows)

    if expected_row_count == 0:
        reasons.append("Source dataset has zero rows.")

    # Independently reopen and validate staged CSV.
    observed_rows: list[tuple[str, int, int]] = []
    try:
        with staged_path.open("r", encoding="utf-8", newline="") as out_fh:
            out_rdr = csv.reader(out_fh, delimiter=",", quotechar='"', strict=True)
            out_hdr = next(out_rdr)
            expected_hdr = [group_field, "Amount", "RowCount"]
            if out_hdr != expected_hdr:
                reasons.append(f"Staged header mismatch: expected {expected_hdr}, got {out_hdr}")
            for line_no, out_row in enumerate(out_rdr, start=2):
                if len(out_row) != 3:
                    reasons.append(f"Staged row {line_no} has {len(out_row)} columns (expected 3).")
                    continue
                lbl = out_row[0]
                amt_c = _independent_staged_cents(out_row[1])
                if not out_row[2].isdigit() or int(out_row[2]) <= 0:
                    reasons.append(f"Staged row {line_no} invalid RowCount: {out_row[2]!r}")
                    continue
                observed_rows.append((lbl, amt_c, int(out_row[2])))
    except Exception as exc:
        reasons.append(f"Staged CSV parse failed: {exc}")

    # Exact comparison: order, group set, per-group amount & count, row coverage, grand total.
    expected_tuples = [(str(r[0]), int(r[1]), int(r[2])) for r in expected_rows]
    if observed_rows != expected_tuples:
        exp_map = {lbl: (amt, cnt) for lbl, amt, cnt in expected_tuples}
        obs_map = {lbl: (amt, cnt) for lbl, amt, cnt in observed_rows}
        if len(obs_map) != len(observed_rows):
            reasons.append("Staged CSV contains duplicate group rows.")
        if set(obs_map.keys()) != set(exp_map.keys()):
            missing = sorted(set(exp_map.keys()) - set(obs_map.keys()))
            extra = sorted(set(obs_map.keys()) - set(exp_map.keys()))
            reasons.append(f"Group set mismatch: missing={missing}, extra={extra}")
        else:
            for lbl in sorted(exp_map.keys()):
                if obs_map[lbl] != exp_map[lbl]:
                    reasons.append(
                        f"Group {lbl!r} mismatch: expected (cents={exp_map[lbl][0]}, count={exp_map[lbl][1]}), "
                        f"got (cents={obs_map[lbl][0]}, count={obs_map[lbl][1]})"
                    )
            if [r[0] for r in observed_rows] != [r[0] for r in expected_tuples]:
                reasons.append("Staged CSV group sort order does not match binary ascending order.")

    obs_row_sum = sum(r[2] for r in observed_rows)
    obs_cents_sum = sum(r[1] for r in observed_rows)
    if obs_row_sum != expected_row_count:
        reasons.append(
            f"Total RowCount mismatch: expected {expected_row_count}, observed {obs_row_sum}"
        )
    if obs_cents_sum != expected_total_cents:
        reasons.append(
            f"Grand total cents mismatch: expected {expected_total_cents}, observed {obs_cents_sum}"
        )

    # Confirm source snapshot did not change during check.
    if _digest_file(source_path) != source_sha:
        reasons.append("Source CSV changed during independent verification.")

    return SalesCheckResult(
        passed=(len(reasons) == 0),
        reasons=tuple(reasons),
        expected_total_cents=expected_total_cents,
        expected_row_count=expected_row_count,
        expected_group_count=expected_group_count,
        source_sha256=source_sha,
        staged_sha256=staged_sha,
    )
