"""D10 / Phase 5 bounded video-frame reading & local OCR experiment tests.

Generates tiny disposable synthetic MP4 clips in tempfile.TemporaryDirectory using a
built-in 5x7 bitmap font + local ffmpeg (zero binary fixtures committed, zero network),
runs bounded frame decoding + change deduplication + local tesseract OCR, and proves
visual cues resolve identical narration through the unified controller.py workflow.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

from locally.config import build_fake_config
from locally.controller import run_reasoning_workflow
from locally.inference.base import ChatMessage
from locally.inference.fake import FakeBackend
from locally.phase2_live import _run_live_quote_planner
from locally.scheduler import InferenceScheduler
from locally.store import LocallyStore

REPO_ROOT = Path(__file__).resolve().parent.parent
PRACTICE_CSV = REPO_ROOT / "fixtures" / "phase2" / "practice_sales.csv"

# Compact 5x7 uppercase bitmap font (stdlib-only, zero system font path dependency).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("11111", "00100", "00100", "00100", "00100", "00100", "11111"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "11001", "10101", "10011", "10011", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
}


def _render_text_rgb_frame(lines: Sequence[str], *, width: int = 640, height: int = 360, scale: int = 3) -> bytes:
    """Render high-contrast black text on white background into raw RGB24 bytes."""
    buf = bytearray([255] * (width * height * 3))
    char_w = 7 * scale
    char_h = 12 * scale
    start_y = max(20, (height - len(lines) * char_h) // 2)
    for line_idx, raw_line in enumerate(lines):
        line = raw_line.upper()
        y0 = start_y + line_idx * char_h
        x0 = max(20, (width - len(line) * char_w) // 2)
        for ch_idx, ch in enumerate(line):
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            cx = x0 + ch_idx * char_w
            for r, row_bits in enumerate(glyph):
                for c, bit in enumerate(row_bits):
                    if bit == "1":
                        for sy in range(scale):
                            py = y0 + r * scale + sy
                            if not (0 <= py < height):
                                continue
                            row_off = py * width * 3
                            for sx in range(scale):
                                px = cx + c * scale + sx
                                if 0 <= px < width:
                                    off = row_off + px * 3
                                    buf[off] = 0
                                    buf[off + 1] = 0
                                    buf[off + 2] = 0
    return bytes(buf)


def _create_synthetic_mp4(
    output_path: Path,
    *,
    slides: Sequence[tuple[Sequence[str], int]],
    width: int = 640,
    height: int = 360,
    fps: int = 2,
) -> None:
    """Encode synthetic text slides into a tiny local MP4 via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    raw_stream = bytearray()
    for lines, seconds in slides:
        frame = _render_text_rgb_frame(lines, width=width, height=height)
        for _ in range(max(1, seconds * fps)):
            raw_stream.extend(frame)

    proc = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "mpeg4",
            "-q:v",
            "2",
            str(output_path),
        ],
        input=bytes(raw_stream),
        capture_output=True,
        timeout=20.0,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg synthetic video creation failed: {proc.stderr.decode('utf-8', 'replace')}")


def _quote_planner_fake(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    sys_p = messages[0].content.lower()
    usr_p = messages[1].content
    low = usr_p.lower()
    if "grouping dimension" in sys_p:
        if "region" in low and "product" not in low:
            q = "REGION" if "REGION" in usr_p else ("Region" if "Region" in usr_p else "region")
            return json.dumps({"quote": q, "group": "Region"}), "stop"
        if "product" in low and "region" not in low:
            q = "PRODUCT" if "PRODUCT" in usr_p else ("Product" if "Product" in usr_p else "product")
            return json.dumps({"quote": q, "group": "Product"}), "stop"
        return json.dumps({"quote": None, "group": None}), "stop"
    has_gross = "before refunds" in low or "gross sales" in low
    has_net = "deduct refunds" in low or "net sales" in low
    if has_gross and has_net:
        return json.dumps({"quote": None, "metric": None}), "stop"
    if has_gross:
        for cand in ("BEFORE REFUNDS", "before refunds", "GROSS SALES", "gross sales"):
            if cand in usr_p:
                return json.dumps({"quote": cand, "metric": "gross"}), "stop"
    if has_net:
        for cand in ("DEDUCT REFUNDS", "deduct refunds", "NET SALES", "net sales"):
            if cand in usr_p:
                return json.dumps({"quote": cand, "metric": "net"}), "stop"
    return json.dumps({"quote": None, "metric": None}), "stop"


class TestD10BoundedVideoExperiment(unittest.TestCase):
    def test_d10_security_and_resource_limits(self) -> None:
        from locally.experiments.video_frames import (
            VideoInputError,
            VideoLimits,
            extract_video_frame_observations,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Remote URL must be rejected cleanly before any subprocess or filesystem access.
            with self.assertRaises(VideoInputError):
                extract_video_frame_observations(
                    video_path="https://example.com/demo.mp4",
                    workspace_root=root,
                    workspace_id="ws-vid",
                )

            # 2. Oversized file rejected before decoding.
            big = root / "too_big.mp4"
            big.write_bytes(b"0" * 1024)
            with self.assertRaises(VideoInputError):
                extract_video_frame_observations(
                    video_path=big,
                    workspace_root=root,
                    workspace_id="ws-vid",
                    limits=VideoLimits(max_file_bytes=512),
                )

    def test_d10_symlink_escape_rejected(self) -> None:
        from locally.experiments.video_frames import (
            VideoInputError,
            extract_video_frame_observations,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root.parent / f"outside_{root.name}.mp4"
            outside.write_bytes(b"not-a-real-video")
            try:
                link = root / "escape.mp4"
                try:
                    os.symlink(outside, link)
                except OSError:
                    self.skipTest("Symlink creation requires elevated privileges on this Windows host")
                with self.assertRaises(VideoInputError):
                    extract_video_frame_observations(
                        video_path=link,
                        workspace_root=root,
                        workspace_id="ws-vid",
                    )
            finally:
                outside.unlink(missing_ok=True)

    @unittest.skipUnless(
        shutil.which("ffmpeg") and shutil.which("tesseract"),
        "Requires local ffmpeg and tesseract binaries for D10 bounded video OCR experiment.",
    )
    def test_d10_visual_gross_vs_net_and_conflict_through_unified_controller(self) -> None:
        from locally.experiments.video_frames import (
            VideoLimits,
            extract_video_frame_observations,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_root = root / "out"
            out_root.mkdir()
            store = LocallyStore(root / "vid.sqlite3")
            sched = InferenceScheduler(
                backend=FakeBackend(responder=_quote_planner_fake),
                config=build_fake_config(REPO_ROOT),
            )

            vid_gross = root / "demo_gross.mp4"
            vid_net = root / "demo_net.mp4"
            # Both clips start with a static title slide (to test frame-change dedup!) then switch to the rule slide.
            _create_synthetic_mp4(
                vid_gross,
                slides=[
                    (["WEEKLY SALES REPORT"], 2),
                    (["GROUP BY REGION", "REPORT GROSS SALES", "BEFORE REFUNDS"], 2),
                ],
            )
            _create_synthetic_mp4(
                vid_net,
                slides=[
                    (["WEEKLY SALES REPORT"], 2),
                    (["GROUP BY REGION", "DEDUCT REFUNDS", "FOR NET SALES"], 2),
                ],
            )

            limits = VideoLimits(max_frames=10, max_decoded_bytes=8_000_000, sample_fps=1.0)
            res_g = extract_video_frame_observations(
                video_path=vid_gross,
                workspace_root=root,
                workspace_id="ws-d10",
                limits=limits,
            )
            res_n = extract_video_frame_observations(
                video_path=vid_net,
                workspace_root=root,
                workspace_id="ws-d10",
                limits=limits,
            )

            # Frame deduplication & memory/timing invariants:
            self.assertEqual(res_g.modality, "video_ocr_experimental")
            self.assertLessEqual(res_g.frames_decoded, limits.max_frames)
            self.assertLessEqual(res_g.frames_retained, res_g.frames_decoded)
            self.assertLessEqual(res_g.peak_buffer_bytes, limits.max_decoded_bytes)
            self.assertGreaterEqual(len(res_g.observations), 1)
            self.assertGreaterEqual(len(res_n.observations), 1)
            # Visible OCR text MUST be marked annotation_trusted=False (untrusted content).
            self.assertTrue(all(not o.annotation_trusted for o in res_g.observations))
            self.assertIn("decode_and_dedup_ms", res_g.stage_timings_ms)
            self.assertIn("ocr_ms", res_g.stage_timings_ms)

            def _planner_fn(s, ws, rid, goal, obs):
                return _run_live_quote_planner(
                    scheduler=s, workspace_id=ws, run_tag=rid, goal=goal, observations=obs
                )

            try:
                # Identical narration ("Prepare our weekly regional sales report.") resolved differently
                # strictly from the visually extracted keyframes -> untrusted OCR halts at
                # needs_confirmation (D14), then explicit UserConfirmation unlocks checked publication
                # for Region/gross (25.00) vs Region/net (23.00).
                from locally.controller import UserConfirmation
                from locally.tools.sales import SalesRule, sha256_file

                identical_narration = "Prepare our weekly regional sales report."
                csv_digest = sha256_file(PRACTICE_CSV)

                pending_g = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-d10",
                    request_key="d10-gross-pending",
                    goal=identical_narration,
                    observations=res_g.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                )
                self.assertEqual(pending_g.status, "needs_confirmation")
                self.assertEqual(pending_g.confirmation_required_fields, ("metric",))
                self.assertIsNone(pending_g.published_path)

                out_g = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-d10",
                    request_key="d10-gross",
                    goal=identical_narration,
                    observations=res_g.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                    user_confirmation=UserConfirmation(
                        approved=True,
                        actor="akil-kanwar",
                        rule=SalesRule(group="Region", metric="gross"),
                        workspace_id="ws-d10",
                        input_digest=csv_digest,
                        untrusted_fields=("metric",),
                        evidence_ids=tuple(pending_g.planner_decision.evidence_ids),
                    ),
                )
                self.assertEqual(out_g.status, "completed", f"Gross video failed: {out_g.reason}")
                self.assertEqual(out_g.rule.metric, "gross")
                self.assertEqual(out_g.receipt["total_formatted"], "25.00")

                pending_n = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-d10",
                    request_key="d10-net-pending",
                    goal=identical_narration,
                    observations=res_n.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                )
                self.assertEqual(pending_n.status, "needs_confirmation")
                self.assertEqual(pending_n.confirmation_required_fields, ("metric",))
                self.assertIsNone(pending_n.published_path)

                out_n = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-d10",
                    request_key="d10-net",
                    goal=identical_narration,
                    observations=res_n.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                    user_confirmation=UserConfirmation(
                        approved=True,
                        actor="akil-kanwar",
                        rule=SalesRule(group="Region", metric="net"),
                        workspace_id="ws-d10",
                        input_digest=csv_digest,
                        untrusted_fields=("metric",),
                        evidence_ids=tuple(pending_n.planner_decision.evidence_ids),
                    ),
                )
                self.assertEqual(out_n.status, "completed", f"Net video failed: {out_n.reason}")
                self.assertEqual(out_n.rule.metric, "net")
                self.assertEqual(out_n.receipt["total_formatted"], "23.00")

                # Screen vs. narration conflict: narration asks for gross ("before refunds"),
                # while video visibly shows "DEDUCT REFUNDS FOR NET SALES" -> controller MUST reject!
                out_conflict = run_reasoning_workflow(
                    store=store,
                    scheduler=sched,
                    workspace_id="ws-d10",
                    request_key="d10-conflict",
                    goal="Show regional sales before refunds.",
                    observations=res_n.observations,
                    input_path=PRACTICE_CSV,
                    workspace_root=REPO_ROOT / "fixtures",
                    output_root=out_root,
                    enable_reviewer=False,
                    require_evidence=True,
                    planner_fn=_planner_fn,
                    evidence_mode="quote_grounded",
                )
                self.assertEqual(out_conflict.status, "rejected")
                self.assertIsNone(store.get_completed_receipt(out_conflict.run_id))
            finally:
                sched.close()


if __name__ == "__main__":
    unittest.main()
