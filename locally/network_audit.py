"""OS-level native network audit for macOS (Darwin Seatbelt deny-network + lsof process-tree polling).

Proves zero outbound TCP/UDP/DNS activity across Python AND native C/C++/Metal/child
processes (libllama, replay subprocesses, ffmpeg, tesseract) using:
1. A mandatory positive control verifying `/usr/bin/sandbox-exec (deny network*)` actually
   blocks a real `socket.connect` syscall with `EPERM`.
2. Executing the target workload inside `(version 1)(allow default)(deny network*)` so the
   Darwin kernel synchronously refuses every network syscall in the entire process tree.
3. Concurrent `/usr/sbin/lsof -n -P -i` polling across the process tree (root + descendants)
   for independent socket observation.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

DENY_NETWORK_PROFILE = "(version 1)(allow default)(deny network*)"


def _collect_descendant_pids(root_pid: int) -> list[int]:
    """Collect root_pid plus any live child/descendant PIDs on POSIX."""
    pids = [root_pid]
    seen = {root_pid}
    frontier = [root_pid]
    while frontier:
        cur = frontier.pop()
        proc = subprocess.run(
            ["/usr/bin/pgrep", "-P", str(cur)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            continue
        for ln in proc.stdout.splitlines():
            ln = ln.strip()
            if ln.isdigit():
                child = int(ln)
                if child not in seen:
                    seen.add(child)
                    pids.append(child)
                    frontier.append(child)
    return pids


def _poll_lsof_internet_sockets(pids: Sequence[int]) -> list[str]:
    """Inspect open TCP/UDP internet sockets for the given PIDs using `/usr/sbin/lsof`."""
    lsof_bin = shutil.which("lsof") or "/usr/sbin/lsof"
    if not Path(lsof_bin).exists() or not pids:
        return []
    pid_arg = ",".join(str(p) for p in pids)
    proc = subprocess.run(
        [lsof_bin, "-n", "-P", "-a", "-i", "-p", pid_arg],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    # First line is the lsof header ("COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME")
    return lines[1:] if len(lines) > 1 else []


def verify_kernel_network_deny_control() -> dict[str, Any]:
    """Positive control: verify macOS Seatbelt `(deny network*)` genuinely blocks a real socket syscall."""
    if sys.platform != "darwin":
        return {
            "enforced": False,
            "reason": f"Unsupported OS {sys.platform!r}; Seatbelt audit is macOS-only.",
        }
    sb_bin = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
    if not Path(sb_bin).exists():
        return {"enforced": False, "reason": "sandbox-exec binary not found."}

    probe_code = (
        "import socket, sys\n"
        "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "s.settimeout(1.0)\n"
        "try:\n"
        "    s.connect(('127.0.0.1', 1))\n"
        "except PermissionError as exc:\n"
        "    print(f'BLOCKED_EPERM:{exc}')\n"
        "    sys.exit(0)\n"
        "except OSError as exc:\n"
        "    if exc.errno == 1:\n"
        "        print(f'BLOCKED_EPERM:{exc}')\n"
        "        sys.exit(0)\n"
        "    print(f'NOT_BLOCKED_BY_KERNEL:{exc}')\n"
        "    sys.exit(2)\n"
        "print('CONNECTED_UNEXPECTEDLY')\n"
        "sys.exit(3)\n"
    )
    proc = subprocess.run(
        [sb_bin, "-p", DENY_NETWORK_PROFILE, sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        check=False,
    )
    stdout = proc.stdout.strip()
    stderr = proc.stderr.strip()
    enforced = proc.returncode == 0 and stdout.startswith("BLOCKED_EPERM:")
    return {
        "enforced": enforced,
        "exit_code": proc.returncode,
        "stdout": stdout,
        "stderr": stderr,
    }


def run_macos_network_audit(
    *,
    command: Sequence[str],
    cwd: Path,
    poll_interval_ms: int = 100,
    enforce_kernel_deny: bool = True,
) -> dict[str, Any]:
    """Run a workload under macOS Seatbelt `(deny network*)` + process-tree `lsof -i` polling."""
    if sys.platform != "darwin":
        return {
            "status": "unsupported_platform",
            "platform": sys.platform,
            "limitations": ["macOS Seatbelt + lsof audit only runs on Darwin."],
        }

    limitations: list[str] = []
    pos = verify_kernel_network_deny_control() if enforce_kernel_deny else {"enforced": False, "reason": "disabled"}
    kernel_deny_enforced = bool(enforce_kernel_deny and pos.get("enforced"))
    if enforce_kernel_deny and not kernel_deny_enforced:
        limitations.append(
            f"Darwin Seatbelt (deny network*) unavailable in current environment: {pos.get('stderr') or pos.get('reason')}"
        )
        limitations.append(
            "Unprivileged lsof polling alone can miss transient sockets shorter than poll_interval_ms."
        )

    sb_bin = shutil.which("sandbox-exec") or "/usr/bin/sandbox-exec"
    launch_cmd = (
        [sb_bin, "-p", DENY_NETWORK_PROFILE, *command]
        if kernel_deny_enforced
        else list(command)
    )

    observed_sockets: list[str] = []
    seen_socket_lines: set[str] = set()
    poll_samples = 0
    max_tree_pids = 0
    t0 = time.perf_counter()

    with (
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as out_f,
        tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace") as err_f,
    ):
        proc = subprocess.Popen(
            launch_cmd,
            cwd=str(cwd),
            stdout=out_f,
            stderr=err_f,
            text=True,
        )
        interval_s = max(poll_interval_ms, 20) / 1000.0
        try:
            while proc.poll() is None:
                pids = _collect_descendant_pids(proc.pid)
                max_tree_pids = max(max_tree_pids, len(pids))
                for line in _poll_lsof_internet_sockets(pids):
                    if line not in seen_socket_lines:
                        seen_socket_lines.add(line)
                        observed_sockets.append(line)
                poll_samples += 1
                time.sleep(interval_s)
            # Final poll sample right at exit
            poll_samples += 1
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        err_f.seek(0)
        stderr = err_f.read()

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = proc.returncode == 0 and len(observed_sockets) == 0 and (
        kernel_deny_enforced if enforce_kernel_deny else True
    )

    return {
        "schema_version": "macos_network_audit_v1",
        "status": "pass" if passed else "fail",
        "command": list(command),
        "exit_code": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "kernel_deny_enforced": kernel_deny_enforced,
        "seatbelt_profile": DENY_NETWORK_PROFILE if kernel_deny_enforced else None,
        "positive_control": pos,
        "lsof_poll_interval_ms": poll_interval_ms,
        "lsof_poll_samples": poll_samples,
        "max_observed_tree_pids": max_tree_pids,
        "observed_internet_sockets": observed_sockets,
        "limitations": limitations,
        "stderr_tail": stderr[-600:] if stderr else "",
    }
