"""Streaming integer-cents CSV sales summary calculator.

Enforces strict path confinement, header/row/label/money boundaries, and
writes a deterministic staged CSV summary without modifying the source file.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from locally.errors import AssetError, LocallyError

REQUIRED_SALES_HEADERS: frozenset[str] = frozenset({"Region", "Product", "Gross", "Refunds"})
ALLOWED_GROUPS: frozenset[str] = frozenset({"Region", "Product"})
ALLOWED_METRICS: frozenset[str] = frozenset({"gross", "net"})
TOOL_VERSION = "sales.v1"

MAX_MONEY_CENTS = 99_999_999_999  # 999,999,999.99
_MONEY_RE = re.compile(r"^(-?)(\d+)(?:\.(\d{1,2}))?$")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


class SalesInputError(LocallyError):
    """Invalid sales CSV input, path confinement violation, or limit breach."""

    exit_code = 10
    error_kind = "invalid_input"


@dataclass(frozen=True)
class SalesLimits:
    max_bytes: int = 25_000_000
    max_rows: int = 100_000
    max_groups: int = 5_000
    max_label_chars: int = 256
    max_field_bytes: int = 65_536


@dataclass(frozen=True)
class SalesRule:
    group: Literal["Region", "Product"]
    metric: Literal["gross", "net"]

    def __post_init__(self) -> None:
        if self.group not in ALLOWED_GROUPS:
            raise SalesInputError(f"Unsupported group field: {self.group!r}")
        if self.metric not in ALLOWED_METRICS:
            raise SalesInputError(f"Unsupported metric: {self.metric!r}")


@dataclass(frozen=True)
class SalesGroupRow:
    label: str
    amount_cents: int
    row_count: int


@dataclass(frozen=True)
class SalesCalculationResult:
    rule: SalesRule
    source_path: Path
    source_sha256: str
    staged_path: Path
    staged_sha256: str
    groups: tuple[SalesGroupRow, ...]
    total_cents: int
    row_count: int
    group_count: int
    tool_version: str = TOOL_VERSION


def _is_network_path(path: Path) -> bool:
    raw = str(path)
    return raw.startswith("\\\\") or raw.startswith("//")


def _allowed_root_aliases(workspace_root: Path, root_resolved: Path) -> set[Path]:
    """Return physical root and legitimate OS/caller root aliases (never subdirectories)."""
    aliases: set[Path] = {root_resolved, Path(os.path.abspath(str(workspace_root)))}
    if sys.platform == "darwin":
        for private_prefix in (Path("/private/var"), Path("/private/tmp")):
            if root_resolved.is_relative_to(private_prefix):
                aliases.add(Path("/") / root_resolved.relative_to(Path("/private")))
    return aliases


def _check_confined_local_path(
    target: Path,
    workspace_root: Path,
    *,
    must_exist: bool,
) -> Path:
    """Verify target stays strictly inside workspace_root without link/junction escape."""
    if _is_network_path(target) or _is_network_path(workspace_root):
        raise AssetError(f"Network or UNC path rejected: {target}")

    root_resolved = workspace_root.resolve(strict=True)
    allowed_roots = _allowed_root_aliases(workspace_root, root_resolved)
    candidate = target if target.is_absolute() else (root_resolved / target)

    if candidate.is_symlink():
        raise AssetError(f"Symlink rejected in path: {candidate}")

    # Walk every existing path component up to the trusted root to catch symlinks or Windows junctions.
    check = candidate
    for ancestor in [check, *check.parents]:
        if ancestor in allowed_roots:
            break
        if ancestor.exists() or ancestor.is_symlink():
            if ancestor.is_symlink():
                raise AssetError(f"Symlink rejected in path: {ancestor}")
            # Detect Windows NTFS junctions/reparse points via lstat when available.
            try:
                st = os.lstat(ancestor)
                attrs = getattr(st, "st_file_attributes", 0)
                if attrs & 0x400:  # FILE_ATTRIBUTE_REPARSE_POINT
                    raise AssetError(f"Reparse point / junction rejected in path: {ancestor}")
            except OSError:
                pass

    try:
        resolved = candidate.resolve(strict=must_exist)
    except FileNotFoundError as exc:
        raise SalesInputError(f"Input file not found: {candidate}") from exc
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise AssetError(
            f"Path escapes approved workspace root: {resolved} not inside {root_resolved}"
        ) from exc

    if must_exist and not resolved.is_file():
        raise SalesInputError(f"Input path is not a regular file: {resolved}")
    return resolved


@dataclass(frozen=True)
class InputSnapshot:
    original_path: Path
    snapshot_path: Path
    sha256: str
    byte_size: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def create_validated_input_snapshot(
    *,
    input_path: Path,
    workspace_root: Path,
    snapshot_root: Path,
    limits: SalesLimits | None = None,
) -> InputSnapshot:
    """Validate path confinement and byte limits before streaming a private immutable snapshot + SHA-256."""
    lim = limits or SalesLimits()
    src = _check_confined_local_path(input_path, workspace_root, must_exist=True)

    file_size = src.stat().st_size
    if file_size == 0:
        raise SalesInputError("Input CSV file is empty.", details={"row": 0, "field": "header"})
    if file_size > lim.max_bytes:
        raise SalesInputError(
            f"Input CSV size {file_size} bytes exceeds limit {lim.max_bytes} bytes.",
            details={"file_size": file_size, "max_bytes": lim.max_bytes},
        )

    snapshot_root.mkdir(parents=True, exist_ok=True)
    snap_root_resolved = snapshot_root.resolve(strict=True)
    snap_name = f"snap-{uuid.uuid4().hex}.csv"
    tmp_path = snap_root_resolved / f".{snap_name}.tmp"
    final_path = snap_root_resolved / snap_name

    hasher = hashlib.sha256()
    total_bytes = 0
    try:
        with src.open("rb") as in_fh, tmp_path.open("wb") as out_fh:
            while True:
                chunk = in_fh.read(65_536)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > lim.max_bytes:
                    raise SalesInputError(
                        f"Input CSV grew past byte limit {lim.max_bytes} during snapshotting.",
                        details={"max_bytes": lim.max_bytes},
                    )
                hasher.update(chunk)
                out_fh.write(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())

        if total_bytes == 0:
            raise SalesInputError("Input CSV file is empty.", details={"row": 0, "field": "header"})
        os.replace(tmp_path, final_path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    return InputSnapshot(
        original_path=src,
        snapshot_path=final_path,
        sha256=hasher.hexdigest(),
        byte_size=total_bytes,
    )


def parse_money_cents(
    raw: str,
    *,
    field: str,
    row_number: int,
    allow_negative: bool,
) -> int:
    """Parse plain ASCII decimal directly into exact integer cents."""
    if not isinstance(raw, str):
        raise SalesInputError(
            f"Row {row_number} field {field}: non-string value.",
            details={"row": row_number, "field": field},
        )
    text = raw.strip()
    if not text:
        raise SalesInputError(
            f"Row {row_number} field {field}: empty money value.",
            details={"row": row_number, "field": field},
        )
    if not text.isascii():
        raise SalesInputError(
            f"Row {row_number} field {field}: non-ASCII money value {raw!r}.",
            details={"row": row_number, "field": field},
        )
    match = _MONEY_RE.match(text)
    if match is None:
        raise SalesInputError(
            f"Row {row_number} field {field}: invalid decimal money syntax {raw!r}.",
            details={"row": row_number, "field": field},
        )
    sign_str, whole_str, frac_str = match.groups()
    if sign_str == "-" and not allow_negative:
        raise SalesInputError(
            f"Row {row_number} field {field}: negative value not allowed ({raw!r}).",
            details={"row": row_number, "field": field},
        )
    frac_padded = (frac_str or "").ljust(2, "0")
    magnitude = int(whole_str) * 100 + int(frac_padded)
    if magnitude > MAX_MONEY_CENTS:
        raise SalesInputError(
            f"Row {row_number} field {field}: magnitude exceeds 999,999,999.99 ({raw!r}).",
            details={"row": row_number, "field": field},
        )
    return -magnitude if sign_str == "-" else magnitude


def format_cents(cents: int) -> str:
    """Format exact integer cents as a plain ASCII decimal string with 2 decimal places."""
    if not isinstance(cents, int) or isinstance(cents, bool):
        raise ValueError(f"cents must be an int, got {type(cents).__name__}")
    sign = "-" if cents < 0 else ""
    mag = abs(cents)
    return f"{sign}{mag // 100}.{mag % 100:02d}"


def _validate_label(raw: str, *, field: str, row_number: int, max_chars: int) -> str:
    label = raw.strip()
    if not label:
        raise SalesInputError(
            f"Row {row_number} field {field}: empty label.",
            details={"row": row_number, "field": field},
        )
    if len(label) > max_chars:
        raise SalesInputError(
            f"Row {row_number} field {field}: label length {len(label)} exceeds limit {max_chars}.",
            details={"row": row_number, "field": field},
        )
    for ch in label:
        code = ord(ch)
        if code < 32 or code == 127:
            raise SalesInputError(
                f"Row {row_number} field {field}: control character rejected in label.",
                details={"row": row_number, "field": field},
            )
    if label.startswith(_FORMULA_PREFIXES):
        raise SalesInputError(
            f"Row {row_number} field {field}: formula-like label rejected ({label!r}).",
            details={"row": row_number, "field": field},
        )
    return label


def _check_field_sizes(row: list[str], *, row_number: int, max_field_bytes: int) -> None:
    for idx, val in enumerate(row):
        if len(val.encode("utf-8")) > max_field_bytes:
            raise SalesInputError(
                f"Row {row_number} column {idx + 1}: field size exceeds {max_field_bytes} bytes.",
                details={"row": row_number, "column_index": idx},
            )


def _fsync_file(path: Path) -> None:
    with path.open("rb") as fh:
        os.fsync(fh.fileno())


def calculate_sales_summary(
    *,
    input_path: Path,
    staged_output_path: Path,
    workspace_root: Path,
    output_root: Path,
    rule: SalesRule,
    limits: SalesLimits | None = None,
) -> SalesCalculationResult:
    """Stream-aggregate sales CSV in integer cents and write a staged summary CSV."""
    lim = limits or SalesLimits()
    src = _check_confined_local_path(input_path, workspace_root, must_exist=True)
    dst = _check_confined_local_path(staged_output_path, output_root, must_exist=False)

    if src == dst:
        raise SalesInputError("Output path must be separate from source input path.")

    file_size = src.stat().st_size
    if file_size == 0:
        raise SalesInputError("Input CSV file is empty.", details={"row": 0, "field": "header"})
    if file_size > lim.max_bytes:
        raise SalesInputError(
            f"Input CSV size {file_size} bytes exceeds limit {lim.max_bytes} bytes.",
            details={"file_size": file_size, "max_bytes": lim.max_bytes},
        )

    source_sha256 = sha256_file(src)

    # Set csv module field limit generously above lim.max_field_bytes so our explicit
    # UTF-8 byte-size diagnostic reports the exact row/column instead of an opaque csv.Error.
    prev_limit = csv.field_size_limit()
    csv.field_size_limit(max(prev_limit, lim.max_field_bytes * 4 + 1024))

    # Streaming O(G) aggregation: group_label -> [sum_cents, row_count]
    agg: dict[str, list[int]] = {}
    total_rows = 0
    total_cents = 0

    try:
        with src.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh, delimiter=",", quotechar='"', strict=True)
            try:
                raw_header = next(reader)
            except StopIteration as exc:
                raise SalesInputError(
                    "Input CSV contains no header row.",
                    details={"row": 1, "field": "header"},
                ) from exc
            except csv.Error as exc:
                raise SalesInputError(
                    f"Malformed CSV header: {exc}",
                    details={"row": 1, "field": "header"},
                ) from exc

            _check_field_sizes(raw_header, row_number=1, max_field_bytes=lim.max_field_bytes)
            trimmed_headers = [h.strip() for h in raw_header]
            if any(not h for h in trimmed_headers):
                raise SalesInputError(
                    "Empty column name in CSV header.",
                    details={"row": 1, "field": "header"},
                )
            if len(set(trimmed_headers)) != len(trimmed_headers):
                raise SalesInputError(
                    f"Duplicate column name in CSV header: {trimmed_headers}",
                    details={"row": 1, "field": "header"},
                )
            if set(trimmed_headers) != REQUIRED_SALES_HEADERS:
                raise SalesInputError(
                    f"CSV headers must be exactly {sorted(REQUIRED_SALES_HEADERS)}, got {trimmed_headers}.",
                    details={"row": 1, "field": "header"},
                )

            col_idx = {name: i for i, name in enumerate(trimmed_headers)}
            idx_region = col_idx["Region"]
            idx_product = col_idx["Product"]
            idx_gross = col_idx["Gross"]
            idx_refunds = col_idx["Refunds"]

            row_number = 1
            while True:
                row_number += 1
                try:
                    row = next(reader)
                except StopIteration:
                    break
                except csv.Error as exc:
                    raise SalesInputError(
                        f"Row {row_number}: malformed CSV quoting/syntax: {exc}",
                        details={"row": row_number, "field": "row"},
                    ) from exc

                if len(row) != 4:
                    raise SalesInputError(
                        f"Row {row_number}: expected 4 fields, got {len(row)}.",
                        details={"row": row_number, "field": "row"},
                    )
                _check_field_sizes(row, row_number=row_number, max_field_bytes=lim.max_field_bytes)

                total_rows += 1
                if total_rows > lim.max_rows:
                    raise SalesInputError(
                        f"Row count exceeds limit {lim.max_rows}.",
                        details={"row": row_number, "max_rows": lim.max_rows},
                    )

                # Validate BOTH label columns and BOTH money columns on every row
                # so malformed non-selected columns are never silently ignored.
                region_label = _validate_label(
                    row[idx_region],
                    field="Region",
                    row_number=row_number,
                    max_chars=lim.max_label_chars,
                )
                product_label = _validate_label(
                    row[idx_product],
                    field="Product",
                    row_number=row_number,
                    max_chars=lim.max_label_chars,
                )
                gross_cents = parse_money_cents(
                    row[idx_gross],
                    field="Gross",
                    row_number=row_number,
                    allow_negative=True,
                )
                refunds_cents = parse_money_cents(
                    row[idx_refunds],
                    field="Refunds",
                    row_number=row_number,
                    allow_negative=False,
                )

                group_label = region_label if rule.group == "Region" else product_label
                amount_cents = gross_cents if rule.metric == "gross" else (gross_cents - refunds_cents)

                bucket = agg.get(group_label)
                if bucket is None:
                    if len(agg) >= lim.max_groups:
                        raise SalesInputError(
                            f"Row {row_number}: distinct group count exceeds limit {lim.max_groups}.",
                            details={"row": row_number, "max_groups": lim.max_groups},
                        )
                    agg[group_label] = [amount_cents, 1]
                else:
                    bucket[0] += amount_cents
                    bucket[1] += 1
                total_cents += amount_cents
    except UnicodeDecodeError as exc:
        raise SalesInputError(
            f"Input CSV is not valid UTF-8: {exc}",
            details={"field": "encoding"},
        ) from exc
    finally:
        csv.field_size_limit(prev_limit)

    if total_rows == 0:
        raise SalesInputError(
            "Input CSV dataset has zero data rows.",
            details={"row": 1, "field": "dataset"},
        )

    # Sort by group label in defined case-sensitive (Unicode code-point) order.
    sorted_groups = tuple(
        SalesGroupRow(label=label, amount_cents=vals[0], row_count=vals[1])
        for label, vals in sorted(agg.items(), key=lambda kv: kv[0])
    )

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8", newline="") as out_fh:
        writer = csv.writer(
            out_fh,
            delimiter=",",
            quotechar='"',
            quoting=csv.QUOTE_MINIMAL,
            lineterminator="\n",
        )
        writer.writerow([rule.group, "Amount", "RowCount"])
        for grp in sorted_groups:
            writer.writerow([grp.label, format_cents(grp.amount_cents), str(grp.row_count)])
        out_fh.flush()
        os.fsync(out_fh.fileno())

    staged_sha256 = sha256_file(dst)
    # Confirm source snapshot was not modified during calculation.
    if sha256_file(src) != source_sha256:
        raise SalesInputError("Source CSV changed during calculation; aborting.")

    return SalesCalculationResult(
        rule=rule,
        source_path=src,
        source_sha256=source_sha256,
        staged_path=dst,
        staged_sha256=staged_sha256,
        groups=sorted_groups,
        total_cents=total_cents,
        row_count=total_rows,
        group_count=len(sorted_groups),
        tool_version=TOOL_VERSION,
    )
