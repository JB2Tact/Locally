"""Separately marked hardware tests (F4): skipped until Qwen3-4B-Instruct-2507 GGUF & llama-cpp-python are provisioned."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from locally.bench import run_probe
from locally.config import load_config, select_hardware_config_path, verify_model_asset
from locally.errors import AssetError
from locally.inference.embedded import probe_embedded_binding

try:
    import pytest  # type: ignore[import-not-found]

    _hardware_mark = pytest.mark.hardware
except ImportError:
    def _hardware_mark(cls):
        return cls


@_hardware_mark
class TestLiveHardwareQwen3(unittest.TestCase):
    def test_live_qwen3_4b_decision_suite(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        cfg_path = select_hardware_config_path(
            repo_root,
            config_override=os.environ.get("LOCALLY_HARDWARE_CONFIG"),
        )
        cfg = load_config(cfg_path, project_root=repo_root)

        binding = probe_embedded_binding()
        if not binding["installed"]:
            self.skipTest("llama-cpp-python not installed from offline wheel bundle yet.")

        try:
            verify_model_asset(cfg)
        except AssetError as exc:
            self.skipTest(f"Live Qwen3-4B-Instruct-2507 GGUF asset not provisioned: {exc.message}")

        report, rc = run_probe(
            cfg,
            repo_root / "fixtures" / "decisions.jsonl",
            write_trace=True,
        )
        self.assertEqual(report["backend_mode"], "live")
        self.assertEqual(rc, 0, f"Live probe failed: {report}")
        self.assertEqual(report["score"]["intent_correct"], 6)
        self.assertTrue(report["score"]["qualifies_for_integration"])


if __name__ == "__main__":
    unittest.main()
