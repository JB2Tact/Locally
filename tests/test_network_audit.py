"""OS-level native network audit tests (macOS Seatbelt deny-network + lsof process-tree polling)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@unittest.skipUnless(sys.platform == "darwin", "macOS OS-level network audit requires Darwin")
class TestMacOSNetworkAudit(unittest.TestCase):
    def test_positive_control_and_simulated_workflow_zero_native_sockets(self) -> None:
        from locally.network_audit import run_macos_network_audit, verify_kernel_network_deny_control

        # Positive control: Darwin kernel Seatbelt MUST actively block a real socket call.
        pos = verify_kernel_network_deny_control()
        self.assertTrue(pos["enforced"], f"Seatbelt positive control failed: {pos}")

        # Negative control: run a full subprocess workflow under deny-all-network + lsof polling.
        with tempfile.TemporaryDirectory() as tmp:
            report = run_macos_network_audit(
                command=[
                    sys.executable,
                    "-m",
                    "locally",
                    "phase2-sim",
                    "--results-dir",
                    tmp,
                ],
                cwd=REPO_ROOT,
                poll_interval_ms=50,
            )
            self.assertEqual(report["exit_code"], 0)
            self.assertTrue(report["positive_control"]["enforced"])
            self.assertTrue(report["kernel_deny_enforced"])
            self.assertEqual(report["observed_internet_sockets"], [])
            self.assertGreater(report["lsof_poll_samples"], 0)
            self.assertEqual(report["status"], "pass")

    def test_workload_attempting_network_fails_audit_under_seatbelt(self) -> None:
        from locally.network_audit import run_macos_network_audit

        report = run_macos_network_audit(
            command=[
                sys.executable,
                "-c",
                "import socket; s = socket.socket(); s.connect(('127.0.0.1', 1))",
            ],
            cwd=REPO_ROOT,
            poll_interval_ms=50,
        )
        self.assertTrue(report["kernel_deny_enforced"])
        self.assertNotEqual(report["exit_code"], 0)
        self.assertEqual(report["status"], "fail")
        self.assertIn("PermissionError", report["stderr_tail"])


if __name__ == "__main__":
    unittest.main()
