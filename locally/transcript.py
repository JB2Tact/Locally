"""Bounded local timestamped transcript parser (WebVTT, SRT, and JSON).

Explicitly labels observations as `transcript_only` with `missing_modalities=("video", "audio")`
so downstream reports never claim visual or audio inspection occurred when only text was parsed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from locally.errors import AssetError, LocallyError
from locally.roles import BoundedObservation
from locally.store import LocallyStore
from locally.tools.sales import _check_confined_local_path, sha256_file


class TranscriptError(LocallyError):
    """Malformed, oversized, empty, or unsafe local transcript file."""

    exit_code = 17
    error_kind = "invalid_transcript"


@dataclass(frozen=True)
class TranscriptLimits:
    max_bytes: int = 2_000_000
    max_segments: int = 500
    max_chars_per_segment: int = 512
    max_total_chars: int = 16_000


@dataclass(frozen=True)
class ParsedTranscript:
    source_id: str
    source_path: Path
    source_digest: str
    format_kind: Literal["json", "vtt", "srt"]
    modality: Literal["transcript_only"]
    missing_modalities: tuple[str, ...]
    observations: tuple[BoundedObservation, ...]
    evidence_refs: dict[str, str]


# Matches HH:MM:SS.mmm, HH:MM:SS,mmm, or MM:SS.mmm
_TS_RE = re.compile(r"^(?:(\d{1,2}):)?(\d{2}):(\d{2})(?:[.,](\d{1,3}))?$")
_CUE_ARROW_RE = re.compile(r"^\s*([0-9:.,]+)\s*-->\s*([0-9:.,]+)(?:\s+.*)?$")


def _parse_timestamp_ms(raw: str) -> int:
    m = _TS_RE.match(raw.strip())
    if m is None:
        raise TranscriptError(f"Invalid timestamp syntax: {raw!r}")
    hrs = int(m.group(1) or "0")
    mins = int(m.group(2))
    secs = int(m.group(3))
    ms_str = (m.group(4) or "0").ljust(3, "0")
    ms = int(ms_str)
    if mins >= 60 or secs >= 60:
        raise TranscriptError(f"Out-of-range minutes/seconds in timestamp: {raw!r}")
    return ((hrs * 3600 + mins * 60 + secs) * 1000) + ms


def _format_ts_ref(ms: int) -> str:
    total_s = ms // 1000
    mins, secs = divmod(total_s, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _clean_caption_text(raw: str, *, max_chars: int, obs_id: str) -> str:
    # Collapse internal newlines/tabs to single spaces, reject non-whitespace control chars.
    cleaned = " ".join(raw.replace("\r", " ").replace("\n", " ").replace("\t", " ").split())
    if not cleaned:
        raise TranscriptError(f"Observation {obs_id!r} has empty caption text.")
    for ch in cleaned:
        code = ord(ch)
        if code < 32 or code == 127:
            raise TranscriptError(f"Observation {obs_id!r} contains forbidden control character.")
    if len(cleaned) > max_chars:
        raise TranscriptError(
            f"Observation {obs_id!r} text length {len(cleaned)} exceeds cap {max_chars}."
        )
    return cleaned


def _parse_cue_blocks(
    text: str,
    *,
    kind: Literal["vtt", "srt"],
    source_id: str,
    source_digest: str,
    limits: TranscriptLimits,
) -> tuple[list[BoundedObservation], dict[str, str]]:
    lines = text.splitlines()
    idx = 0
    if kind == "vtt":
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines) or not lines[idx].strip().startswith("WEBVTT"):
            raise TranscriptError("WebVTT file must start with a 'WEBVTT' header.")
        idx += 1

    observations: list[BoundedObservation] = []
    evidence_refs: dict[str, str] = {}
    total_chars = 0
    seen_ids: set[str] = set()

    while idx < len(lines):
        # Skip blank lines and NOTE comment blocks in VTT.
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines):
            break
        if kind == "vtt" and lines[idx].strip().startswith("NOTE"):
            while idx < len(lines) and lines[idx].strip():
                idx += 1
            continue

        cue_id: str | None = None
        arrow_match = _CUE_ARROW_RE.match(lines[idx])
        if arrow_match is None:
            # Optional cue identifier / SRT sequence number on preceding line.
            cue_id = lines[idx].strip()
            idx += 1
            if idx >= len(lines):
                raise TranscriptError(f"Dangling cue identifier {cue_id!r} with no timestamp line.")
            arrow_match = _CUE_ARROW_RE.match(lines[idx])
            if arrow_match is None:
                raise TranscriptError(f"Malformed cue timestamp line: {lines[idx]!r}")

        start_ms = _parse_timestamp_ms(arrow_match.group(1))
        end_ms = _parse_timestamp_ms(arrow_match.group(2))
        if end_ms < start_ms:
            raise TranscriptError(f"Cue end_ms ({end_ms}) < start_ms ({start_ms}).")
        idx += 1

        text_lines: list[str] = []
        while idx < len(lines) and lines[idx].strip():
            text_lines.append(lines[idx].strip())
            idx += 1

        seq_num = len(observations) + 1
        if seq_num > limits.max_segments:
            raise TranscriptError(
                f"Transcript segment count exceeds cap {limits.max_segments}."
            )
        obs_id = cue_id if (cue_id and cue_id.startswith("obs-")) else f"obs-{seq_num:03d}"
        if obs_id in seen_ids:
            raise TranscriptError(f"Duplicate observation ID {obs_id!r} in transcript.")
        seen_ids.add(obs_id)

        cleaned = _clean_caption_text(
            " ".join(text_lines), max_chars=limits.max_chars_per_segment, obs_id=obs_id
        )
        total_chars += len(cleaned)
        if total_chars > limits.max_total_chars:
            raise TranscriptError(
                f"Transcript total text length exceeds cap {limits.max_total_chars} characters."
            )
        observations.append(
            BoundedObservation(
                obs_id=obs_id,
                start_ms=start_ms,
                end_ms=end_ms,
                text=cleaned,
                annotation_trusted=False,
                source_digest=source_digest,
            )
        )
        evidence_refs[obs_id] = f"{source_id}#{_format_ts_ref(start_ms)}-{_format_ts_ref(end_ms)}"

    if not observations:
        raise TranscriptError("Transcript contains zero timestamped observations.")
    return observations, evidence_refs


def _parse_json_transcript(
    text: str,
    *,
    default_source_id: str,
    source_digest: str,
    limits: TranscriptLimits,
    trust_annotations: bool = False,
) -> tuple[str, list[BoundedObservation], dict[str, str]]:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TranscriptError(f"Invalid transcript JSON: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("observations"), list):
        raise TranscriptError("Transcript JSON must be an object with an 'observations' list.")

    source_id = str(payload.get("source_id") or default_source_id)
    raw_obs = payload["observations"]
    if not raw_obs:
        raise TranscriptError("Transcript JSON contains zero observations.")
    if len(raw_obs) > limits.max_segments:
        raise TranscriptError(f"Transcript segment count exceeds cap {limits.max_segments}.")

    observations: list[BoundedObservation] = []
    evidence_refs: dict[str, str] = {}
    seen_ids: set[str] = set()
    total_chars = 0

    for i, item in enumerate(raw_obs, start=1):
        if not isinstance(item, dict):
            raise TranscriptError(f"Observation entry {i} must be an object.")
        obs_id = str(item.get("obs_id") or f"obs-{i:03d}").strip()
        if not obs_id or obs_id in seen_ids:
            raise TranscriptError(f"Missing or duplicate obs_id: {obs_id!r}")
        seen_ids.add(obs_id)

        start_ms = item.get("start_ms")
        end_ms = item.get("end_ms")
        if (
            not isinstance(start_ms, int)
            or isinstance(start_ms, bool)
            or not isinstance(end_ms, int)
            or isinstance(end_ms, bool)
            or start_ms < 0
            or end_ms < start_ms
        ):
            raise TranscriptError(f"Invalid start_ms/end_ms on observation {obs_id!r}.")

        cleaned = _clean_caption_text(
            str(item.get("text", "")),
            max_chars=limits.max_chars_per_segment,
            obs_id=obs_id,
        )
        total_chars += len(cleaned)
        if total_chars > limits.max_total_chars:
            raise TranscriptError(
                f"Transcript total text length exceeds cap {limits.max_total_chars} characters."
            )

        ann = item.get("annotated_rule") or {}
        ann_group = ann.get("group") if isinstance(ann, dict) else None
        ann_metric = ann.get("metric") if isinstance(ann, dict) else None
        if ann_group is not None and ann_group not in ("Region", "Product"):
            raise TranscriptError(f"Invalid annotated group {ann_group!r} on {obs_id!r}.")
        if ann_metric is not None and ann_metric not in ("gross", "net"):
            raise TranscriptError(f"Invalid annotated metric {ann_metric!r} on {obs_id!r}.")

        observations.append(
            BoundedObservation(
                obs_id=obs_id,
                start_ms=start_ms,
                end_ms=end_ms,
                text=cleaned,
                annotated_group=ann_group,
                annotated_metric=ann_metric,
                annotation_trusted=bool(trust_annotations),
                source_digest=source_digest,
            )
        )
        ev_ref = str(
            item.get("evidence_ref")
            or f"{source_id}#{_format_ts_ref(start_ms)}-{_format_ts_ref(end_ms)}"
        )
        evidence_refs[obs_id] = ev_ref

    return source_id, observations, evidence_refs


def parse_local_transcript(
    *,
    transcript_path: Path,
    workspace_root: Path,
    limits: TranscriptLimits | None = None,
    trust_annotations: bool = False,
) -> ParsedTranscript:
    """Safely parse a confined local .vtt, .srt, or .json transcript into bounded observations.

    JSON-supplied `annotated_rule` metadata is marked untrusted by default (`trust_annotations=False`)
    so raw file content cannot independently authorize a rule convention.
    """
    lim = limits or TranscriptLimits()
    try:
        src = _check_confined_local_path(transcript_path, workspace_root, must_exist=True)
    except AssetError:
        raise
    except LocallyError as exc:
        raise TranscriptError(str(exc)) from exc

    size = src.stat().st_size
    if size == 0:
        raise TranscriptError("Transcript file is empty.")
    if size > lim.max_bytes:
        raise TranscriptError(
            f"Transcript file size {size} bytes exceeds cap {lim.max_bytes} bytes."
        )

    source_digest = sha256_file(src)
    try:
        raw_text = src.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise TranscriptError(f"Transcript file is not valid UTF-8: {exc}") from exc

    suffix = src.suffix.lower()
    default_source_id = src.stem
    if suffix == ".json":
        source_id, obs_list, ev_refs = _parse_json_transcript(
            raw_text,
            default_source_id=default_source_id,
            source_digest=source_digest,
            limits=lim,
            trust_annotations=trust_annotations,
        )
        fmt: Literal["json", "vtt", "srt"] = "json"
    elif suffix == ".vtt":
        source_id = default_source_id
        obs_list, ev_refs = _parse_cue_blocks(
            raw_text,
            kind="vtt",
            source_id=source_id,
            source_digest=source_digest,
            limits=lim,
        )
        fmt = "vtt"
    elif suffix == ".srt":
        source_id = default_source_id
        obs_list, ev_refs = _parse_cue_blocks(
            raw_text,
            kind="srt",
            source_id=source_id,
            source_digest=source_digest,
            limits=lim,
        )
        fmt = "srt"
    else:
        raise TranscriptError(
            f"Unsupported transcript extension {suffix!r}; allowed: .json, .vtt, .srt."
        )

    return ParsedTranscript(
        source_id=source_id,
        source_path=src,
        source_digest=source_digest,
        format_kind=fmt,
        modality="transcript_only",
        missing_modalities=("video", "audio"),
        observations=tuple(obs_list),
        evidence_refs=ev_refs,
    )


def ingest_transcript_to_store(
    *,
    store: LocallyStore,
    workspace_id: str,
    parsed: ParsedTranscript,
) -> int:
    """Persist all parsed bounded observations into SQLite; returns count inserted."""
    count = 0
    for ob in parsed.observations:
        store.record_observation(
            workspace_id=workspace_id,
            source_digest=parsed.source_digest,
            obs_id=ob.obs_id,
            start_ms=ob.start_ms,
            end_ms=ob.end_ms,
            channel="transcript",
            evidence_ref=parsed.evidence_refs[ob.obs_id],
            text_excerpt=ob.text,
        )
        count += 1
    return count
