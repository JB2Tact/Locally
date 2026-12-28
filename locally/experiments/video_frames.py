"""D10 / Phase 5 bounded offline video-frame reader and local OCR extractor.

Design boundaries:
- Strictly separate experimental module; does not modify or weaken the verified
  CSV + transcript-only core.
- Local confined files only: rejects remote URLs, non-file protocols, symlinks
  below workspace_root, and files exceeding byte/duration limits before decoding.
- Bounded frame count (default <= 10) and decoded frame byte budget (default <= 8 MB)
  with streaming O(1) frame comparison and frame-change deduplication.
- Visible text extracted via local OCR is ALWAYS tagged `annotation_trusted=False`
  (untrusted content) and never grants execution permission on its own.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from locally.errors import LocallyError
from locally.roles import BoundedObservation
from locally.tools.sales import SalesInputError, _check_confined_local_path, sha256_file

_REMOTE_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://|^pipe:|^data:", re.IGNORECASE)


class VideoInputError(LocallyError):
    """Raised when a local video input violates confinement, protocol, or resource limits."""

    exit_code = 17
    error_kind = "video_input_error"


@dataclass(frozen=True)
class VideoLimits:
    max_file_bytes: int = 25_000_000
    max_duration_seconds: float = 30.0
    max_frames: int = 10
    max_decoded_bytes: int = 8_000_000
    target_width: int = 640
    target_height: int = 360
    sample_fps: float = 1.0
    change_threshold_mae: float = 4.0
    max_excerpt_chars: int = 300
    decode_timeout_seconds: float = 20.0
    ocr_timeout_seconds: float = 10.0


@dataclass(frozen=True)
class VideoExtractionResult:
    modality: str
    source_path: Path
    source_digest: str
    duration_seconds: float | None
    frames_decoded: int
    frames_retained: int
    peak_buffer_bytes: int
    total_decoded_bytes: int
    observations: tuple[BoundedObservation, ...]
    stage_timings_ms: dict[str, float] = field(default_factory=dict)
    limitations: tuple[str, ...] = ()


def _frame_mae(frame_a: bytes, frame_b: bytes, *, stride: int = 16) -> float:
    """Fast pure-Python strided Mean Absolute Error (0..255) between two equal RGB24 frames."""
    n = min(len(frame_a), len(frame_b))
    if n == 0:
        return 0.0
    step = max(1, stride)
    samples = 0
    diff_sum = 0
    for i in range(0, n, step):
        diff_sum += abs(frame_a[i] - frame_b[i])
        samples += 1
    return diff_sum / samples if samples > 0 else 0.0


def _probe_duration_seconds(ffprobe: str, resolved_path: Path, timeout_seconds: float) -> float | None:
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(resolved_path),
        ],
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    try:
        val = float(raw)
        return val if val >= 0 else None
    except ValueError:
        return None


def _ocr_rgb_frame(
    tesseract: str,
    rgb_bytes: bytes,
    *,
    width: int,
    height: int,
    timeout_seconds: float,
) -> str:
    """Pipe an in-memory PPM frame directly to local tesseract stdin (no temp frame files)."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    ppm_bytes = header + rgb_bytes
    proc = subprocess.run(
        [
            tesseract,
            "stdin",
            "stdout",
            "--psm",
            "6",
            "-l",
            "eng",
        ],
        input=ppm_bytes,
        capture_output=True,
        timeout=timeout_seconds,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise VideoInputError(f"Local tesseract OCR failed (exit {proc.returncode}): {stderr}")
    raw_text = proc.stdout.decode("utf-8", errors="replace")
    return " ".join(raw_text.split())


def extract_video_frame_observations(
    *,
    video_path: Path | str,
    workspace_root: Path,
    workspace_id: str,
    limits: VideoLimits | None = None,
    reservation_coordinator: Any | None = None,
    frame_decoder: Callable[[Path, VideoLimits], tuple[float | None, Sequence[tuple[float, bytes]]]] | None = None,
    ocr_runner: Callable[[bytes, int, int, float], str] | None = None,
) -> VideoExtractionResult:
    """Decode bounded downscaled keyframes from a confined local video and extract untrusted OCR observations."""
    t_all0 = time.perf_counter()
    lim = limits or VideoLimits()
    limitations: list[str] = []

    raw_str = str(video_path)
    if _REMOTE_SCHEME_RE.search(raw_str):
        raise VideoInputError(
            f"Remote streams and non-file URIs are forbidden: {raw_str!r}."
        )

    t_val0 = time.perf_counter()
    try:
        resolved = _check_confined_local_path(Path(video_path), workspace_root, must_exist=True)
    except (SalesInputError, LocallyError) as exc:
        raise VideoInputError(str(exc), details=exc.details) from exc

    if not resolved.is_file():
        raise VideoInputError(f"Video file does not exist or is not a regular file: {resolved.name}")

    file_size = resolved.stat().st_size
    if file_size <= 0:
        raise VideoInputError("Video file is empty.")
    if file_size > lim.max_file_bytes:
        raise VideoInputError(
            f"Video file size ({file_size} bytes) exceeds max_file_bytes ({lim.max_file_bytes})."
        )
    source_digest = sha256_file(resolved)
    validate_and_hash_ms = round((time.perf_counter() - t_val0) * 1000.0, 3)

    ffmpeg: str | None = None
    tesseract: str | None = None
    if frame_decoder is None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise VideoInputError("Local ffmpeg binary not found on PATH.")
    if ocr_runner is None:
        tesseract = shutil.which("tesseract")
        if not tesseract:
            raise VideoInputError("Local tesseract binary not found on PATH.")

    stage_ctx = (
        reservation_coordinator.reserve_stage(
            "video_frame_ocr",
            required_host_bytes=lim.max_decoded_bytes,
        )
        if reservation_coordinator is not None
        else contextlib.nullcontext()
    )

    with stage_ctx:
        t_probe0 = time.perf_counter()
        duration_seconds: float | None = None
        if frame_decoder is None:
            ffprobe = shutil.which("ffprobe")
            if ffprobe:
                duration_seconds = _probe_duration_seconds(ffprobe, resolved, timeout_seconds=5.0)
                if duration_seconds is not None and duration_seconds > lim.max_duration_seconds:
                    raise VideoInputError(
                        f"Video duration ({duration_seconds:.2f}s) exceeds max_duration_seconds ({lim.max_duration_seconds:.2f}s)."
                    )
            else:
                limitations.append("ffprobe_unavailable_duration_unverified")
        probe_ms = round((time.perf_counter() - t_probe0) * 1000.0, 3)

        # Stream fixed-size downscaled RGB24 frames via offline file-only protocol whitelist.
        w, h = lim.target_width, lim.target_height
        frame_bytes = w * h * 3
        if frame_bytes > lim.max_decoded_bytes:
            raise VideoInputError(
                f"Single decoded frame ({frame_bytes} bytes) exceeds max_decoded_bytes ({lim.max_decoded_bytes})."
            )

        frame_step_ms = int(round(1000.0 / max(lim.sample_fps, 0.01)))
        retained_keyframes: list[dict[str, Any]] = []
        frames_decoded = 0
        total_decoded_bytes = 0
        peak_buffer_bytes = 0
        prev_frame: bytes | None = None

        t_dec0 = time.perf_counter()
        if frame_decoder is not None:
            duration_seconds, decoded_stream = frame_decoder(resolved, lim)
            if duration_seconds is not None and duration_seconds > lim.max_duration_seconds:
                raise VideoInputError(
                    f"Video duration ({duration_seconds:.2f}s) exceeds max_duration_seconds ({lim.max_duration_seconds:.2f}s)."
                )
            for ts_sec, chunk in decoded_stream:
                if frames_decoded >= lim.max_frames:
                    break
                if total_decoded_bytes + len(chunk) > lim.max_decoded_bytes:
                    limitations.append("decoded_byte_cap_reached")
                    break
                start_ms = int(round(ts_sec * 1000.0))
                end_ms = start_ms + frame_step_ms
                frames_decoded += 1
                total_decoded_bytes += len(chunk)
                if prev_frame is None:
                    retained_keyframes.append(
                        {"start_ms": start_ms, "end_ms": end_ms, "rgb": chunk}
                    )
                else:
                    mae = _frame_mae(prev_frame, chunk)
                    if mae >= lim.change_threshold_mae:
                        retained_keyframes.append(
                            {"start_ms": start_ms, "end_ms": end_ms, "rgb": chunk}
                        )
                    else:
                        retained_keyframes[-1]["end_ms"] = end_ms
                prev_frame = chunk
                cur_buf = sum(len(k["rgb"]) for k in retained_keyframes)
                if cur_buf > peak_buffer_bytes:
                    peak_buffer_bytes = cur_buf
        else:
            assert ffmpeg is not None
            vf = (
                f"fps={lim.sample_fps},"
                f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:white"
            )
            proc = subprocess.Popen(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(resolved),
                    "-vf",
                    vf,
                    "-frames:v",
                    str(lim.max_frames),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None
            try:
                while frames_decoded < lim.max_frames:
                    if total_decoded_bytes + frame_bytes > lim.max_decoded_bytes:
                        limitations.append("decoded_byte_cap_reached")
                        break
                    chunk = proc.stdout.read(frame_bytes)
                    if not chunk or len(chunk) < frame_bytes:
                        break
                    start_ms = frames_decoded * frame_step_ms
                    end_ms = start_ms + frame_step_ms
                    frames_decoded += 1
                    total_decoded_bytes += len(chunk)

                    if prev_frame is None:
                        retained_keyframes.append(
                            {"start_ms": start_ms, "end_ms": end_ms, "rgb": chunk}
                        )
                    else:
                        mae = _frame_mae(prev_frame, chunk)
                        if mae >= lim.change_threshold_mae:
                            retained_keyframes.append(
                                {"start_ms": start_ms, "end_ms": end_ms, "rgb": chunk}
                            )
                        else:
                            retained_keyframes[-1]["end_ms"] = end_ms
                    prev_frame = chunk
                    cur_buf = sum(len(k["rgb"]) for k in retained_keyframes)
                    if cur_buf > peak_buffer_bytes:
                        peak_buffer_bytes = cur_buf
            finally:
                proc.stdout.close()
                try:
                    stderr_bytes = proc.stderr.read() if proc.stderr else b""
                    if proc.stderr:
                        proc.stderr.close()
                    rc = proc.wait(timeout=lim.decode_timeout_seconds)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise VideoInputError("ffmpeg frame decode timed out.")

            if rc != 0 and frames_decoded == 0:
                err_msg = stderr_bytes.decode("utf-8", errors="replace").strip()
                raise VideoInputError(f"ffmpeg failed to decode local video (exit {rc}): {err_msg}")
        decode_and_dedup_ms = round((time.perf_counter() - t_dec0) * 1000.0, 3)

        # Run local OCR ONLY on retained distinct keyframes and deduplicate identical text excerpts.
        t_ocr0 = time.perf_counter()
        observations: list[BoundedObservation] = []
        last_text: str | None = None
        for idx, kf in enumerate(retained_keyframes, start=1):
            if ocr_runner is not None:
                text = " ".join(ocr_runner(kf["rgb"], w, h, lim.ocr_timeout_seconds).split())
            else:
                assert tesseract is not None
                text = _ocr_rgb_frame(
                    tesseract,
                    kf["rgb"],
                    width=w,
                    height=h,
                    timeout_seconds=lim.ocr_timeout_seconds,
                )
            # Release RGB bytes immediately after OCR to minimize peak residency.
            kf["rgb"] = b""
            if not text:
                continue
            clipped = text[: lim.max_excerpt_chars]
            if clipped == last_text and observations:
                prev_ob = observations[-1]
                observations[-1] = BoundedObservation(
                    obs_id=prev_ob.obs_id,
                    start_ms=prev_ob.start_ms,
                    end_ms=kf["end_ms"],
                    text=prev_ob.text,
                    annotation_trusted=False,
                    workspace_id=workspace_id,
                    source_digest=source_digest,
                )
                continue
            last_text = clipped
            observations.append(
                BoundedObservation(
                    obs_id=f"vid-{idx:03d}",
                    start_ms=kf["start_ms"],
                    end_ms=kf["end_ms"],
                    text=clipped,
                    annotation_trusted=False,
                    workspace_id=workspace_id,
                    source_digest=source_digest,
                )
            )
        ocr_ms = round((time.perf_counter() - t_ocr0) * 1000.0, 3)
        total_ms = round((time.perf_counter() - t_all0) * 1000.0, 3)

        return VideoExtractionResult(
            modality="video_ocr_experimental",
            source_path=resolved,
            source_digest=source_digest,
            duration_seconds=duration_seconds,
            frames_decoded=frames_decoded,
            frames_retained=len(retained_keyframes),
            peak_buffer_bytes=peak_buffer_bytes,
            total_decoded_bytes=total_decoded_bytes,
            observations=tuple(observations),
            stage_timings_ms={
                "validate_and_hash_ms": validate_and_hash_ms,
                "probe_ms": probe_ms,
                "decode_and_dedup_ms": decode_and_dedup_ms,
                "ocr_ms": ocr_ms,
                "total_ms": total_ms,
            },
            limitations=tuple(limitations),
        )
