"""F1, F5, F6 tests: CLI commands, missing-model diagnostics, offline network guard, and bench ledger."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from locally.__main__ import main as cli_main
from locally.bench import run_bench, run_probe
from locally.config import load_config
from locally.inference import FakeBackend
from locally.offline_guard import NetworkAccessBlockedError, block_python_network


class TestCliAndOffline(unittest.TestCase):
    def setUp(self) -> None:
        self.repo_root = Path(__file__).resolve().parent.parent

    def test_network_blocker_catches_socket_attempts(self) -> None:
        import socket

        with block_python_network():
            with self.assertRaises(NetworkAccessBlockedError):
                socket.create_connection(("127.0.0.1", 11434), timeout=0.1)

    def test_doctor_reports_missing_artifacts_offline_with_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "configs").mkdir()
            (root / "models" / "manifest.json").write_text(
                (self.repo_root / "models" / "manifest.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            cfg_file = root / "configs" / "missing.toml"
            cfg_file.write_text(
                '[model]\n'
                f'model_root = "{(root / "models").as_posix()}"\n'
                f'path = "{(root / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf").as_posix()}"\n'
                f'manifest = "{(root / "models" / "manifest.json").as_posix()}"\n'
                'accelerator = "cpu"\n'
                'n_gpu_layers = 0\n'
                'backend = "embedded"\n',
                encoding="utf-8",
            )
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with block_python_network():
                with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                    rc = cli_main(["doctor", "--config", str(cfg_file)])
            self.assertNotEqual(rc, 0)
            payload = json.loads(stdout_buf.getvalue())
            self.assertEqual(payload["command"], "doctor")
            self.assertFalse(payload["ready"])
            self.assertTrue(payload["missing_artifacts"])
            self.assertEqual(payload["backend_mode"], "live")
            self.assertGreater(payload["host_memory"]["rss_bytes"] or 0, 0)
            self.assertGreater(payload["host_memory"]["peak_rss_bytes"] or 0, 0)

    def test_probe_runs_all_six_cases_offline_with_fake_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "configs").mkdir()
            cfg_file = root / "configs" / "fake.toml"
            cfg_file.write_text(
                '[model]\n'
                'model_root = "models"\n'
                'path = "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"\n'
                'manifest = "models/manifest.json"\n'
                'accelerator = "cpu"\n'
                'n_gpu_layers = 0\n'
                'backend = "fake"\n\n'
                '[inference]\n'
                'n_ctx = 4096\n'
                'n_batch = 256\n'
                'n_ubatch = 128\n'
                'max_new_tokens = 96\n'
                'temperature = 0.0\n'
                'seed = 42\n'
                'logits_all = false\n\n'
                '[measurement]\n'
                'sample_interval_ms = 50\n'
                'results_dir = "results/phase1"\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_file, project_root=root)
            suite = self.repo_root / "fixtures" / "decisions.jsonl"

            with block_python_network():
                report, rc = run_probe(cfg, suite, backend=FakeBackend(), write_trace=True)

            self.assertEqual(rc, 0)
            self.assertEqual(report["backend_mode"], "fake")
            self.assertEqual(report["score"]["total"], 6)
            self.assertEqual(report["score"]["format_valid"], 6)
            self.assertEqual(report["score"]["intent_correct"], 6)
            # Fake runs must never claim integration qualification.
            self.assertFalse(report["score"]["qualifies_for_integration"])
            self.assertIn("fake/traces/", report["trace_path"])

    def test_probe_returns_nonzero_when_fake_returns_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "configs").mkdir()
            cfg_file = root / "configs" / "fake.toml"
            cfg_file.write_text(
                '[model]\n'
                'model_root = "models"\n'
                'path = "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"\n'
                'manifest = "models/manifest.json"\n'
                'accelerator = "cpu"\n'
                'n_gpu_layers = 0\n'
                'backend = "fake"\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_file, project_root=root)
            suite = self.repo_root / "fixtures" / "decisions.jsonl"
            bad_backend = FakeBackend(
                responder=lambda _msgs: ('{"group":"Region","group":"Product","metric":"gross"}', "stop")
            )
            with block_python_network():
                report, rc = run_probe(cfg, suite, backend=bad_backend, write_trace=False)
            self.assertEqual(rc, 7)
            self.assertEqual(report["score"]["format_valid"], 0)

    def test_bench_matrix_and_early_stop_on_resource_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models").mkdir()
            (root / "configs").mkdir()
            cfg_file = root / "configs" / "fake.toml"
            cfg_file.write_text(
                '[model]\n'
                'model_root = "models"\n'
                'path = "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"\n'
                'manifest = "models/manifest.json"\n'
                'accelerator = "cpu"\n'
                'n_gpu_layers = 0\n'
                'backend = "fake"\n\n'
                '[measurement]\n'
                'sample_interval_ms = 50\n'
                'results_dir = "results/phase1"\n',
                encoding="utf-8",
            )
            cfg = load_config(cfg_file, project_root=root)
            matrix_path = self.repo_root / "configs" / "phase1.toml"

            # Full P0–P5 sweep with fake backend (no network allowed).
            with block_python_network():
                report, rc = run_bench(
                    cfg,
                    matrix_path,
                    spawn_fresh_process=False,
                    backend_factory=FakeBackend,
                )
            self.assertEqual(rc, 0)
            self.assertEqual(report["backend_mode"], "fake")
            self.assertEqual(report["total_trials_recorded"], 36)
            self.assertEqual([p["profile_id"] for p in report["profiles"]], ["P0", "P1", "P2", "P3", "P4", "P5"])
            runs_file = root / "results" / "phase1" / "fake" / "runs.jsonl"
            self.assertTrue(runs_file.is_file())
            rows = [json.loads(ln) for ln in runs_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 36)
            self.assertEqual(sum(1 for r in rows if r["trial_phase"] == "fresh_process_first"), 6)
            self.assertEqual(sum(1 for r in rows if r["trial_phase"] == "warm"), 30)

            # Simulate OOM/resource limit at P2 (n_ctx=8192) -> stops cleanly and records last safe profile.
            with block_python_network():
                oom_report, oom_rc = run_bench(
                    cfg,
                    matrix_path,
                    spawn_fresh_process=False,
                    backend_factory=lambda: FakeBackend(max_n_ctx_supported=4096),
                )
            self.assertNotEqual(oom_rc, 0)
            self.assertEqual(oom_report["last_safe_profile"], "P1")
            self.assertEqual(oom_report["stopped_early_at"], "P2")


if __name__ == "__main__":
    unittest.main()
