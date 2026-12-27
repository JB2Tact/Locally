"""Host RAM, Windows GPU (nvidia-smi), Apple Silicon unified memory, and JSONL trace sampling."""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

try:
    import psutil  # type: ignore[import-not-found]
except ImportError:
    psutil = None  # type: ignore[assignment]


@dataclass(frozen=True)
class HostMemorySnapshot:
    rss_bytes: int | None
    children_rss_bytes: int | None
    total_process_rss_bytes: int | None
    peak_rss_bytes: int | None
    vms_bytes: int | None
    system_total_bytes: int | None
    system_available_bytes: int | None
    swap_used_bytes: int | None
    swap_total_bytes: int | None
    collector: str  # "psutil", "stdlib_fallback", or "unavailable"
    children_rss_available: bool | None = None
    system_memory_available: bool | None = None
    swap_memory_available: bool | None = None
    limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class GpuSnapshot:
    available: bool
    device_name: str | None = None
    driver_version: str | None = None
    dedicated_vram_used_bytes: int | None = None
    dedicated_vram_total_bytes: int | None = None
    gpu_util_percent: float | None = None
    background_process_count: int | None = None
    wddm_per_process_unavailable: bool | None = None
    note: str | None = None


@dataclass(frozen=True)
class ResourceSample:
    ts_monotonic_ms: float
    ts_utc: str
    stage: str
    host: HostMemorySnapshot
    gpu: GpuSnapshot | None = None
    apple_unified_note: str | None = None


# ---- Windows stdlib memory fallback (when psutil is not yet installed) ----

class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _DarwinTimeValueT(ctypes.Structure):
    _fields_ = [("seconds", ctypes.c_int32), ("microseconds", ctypes.c_int32)]


class _DarwinMachTaskBasicInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time", _DarwinTimeValueT),
        ("system_time", _DarwinTimeValueT),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


def _sample_darwin_self_memory() -> tuple[int | None, int | None, int | None]:
    """Read current process (rss, vms, resident_max) on macOS via Mach task_info without enumerating other PIDs."""
    if sys.platform != "darwin":
        return None, None, None
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.mach_task_self.restype = ctypes.c_uint32
        libc.task_info.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        libc.task_info.restype = ctypes.c_int32
        info = _DarwinMachTaskBasicInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // ctypes.sizeof(ctypes.c_uint32))
        mach_task_basic_info = 20
        kr = libc.task_info(
            libc.mach_task_self(),
            mach_task_basic_info,
            ctypes.byref(info),
            ctypes.byref(count),
        )
        if kr == 0:
            return int(info.resident_size), int(info.virtual_size), int(info.resident_size_max)
    except Exception:
        pass
    return None, None, None


def sample_host_memory() -> HostMemorySnapshot:
    """Sample process RSS (including owned children when permitted), peak RSS, system RAM, and swap."""
    if psutil is not None:
        limitations: list[str] = []
        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        rss = int(mem.rss)
        vms = int(mem.vms)

        children_rss: int | None = 0
        children_available = True
        try:
            for child in proc.children(recursive=True):
                try:
                    children_rss += int(child.memory_info().rss)
                except Exception:
                    pass
        except Exception as exc:
            children_rss = None
            children_available = False
            limitations.append(f"children_enumeration_denied:{type(exc).__name__}")

        peak_rss = getattr(mem, "peak_wset", None)
        if peak_rss is None and sys.platform != "win32":
            try:
                import resource

                ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                # macOS reports bytes; Linux reports KiB.
                peak_rss = int(ru if sys.platform == "darwin" else ru * 1024)
            except Exception:
                peak_rss = None

        sys_total: int | None = None
        sys_avail: int | None = None
        sys_mem_available = False
        try:
            vm = psutil.virtual_memory()
            sys_total = int(vm.total)
            sys_avail = int(vm.available)
            sys_mem_available = True
        except Exception as exc:
            limitations.append(f"virtual_memory_denied:{type(exc).__name__}")

        swap_used: int | None = None
        swap_total: int | None = None
        swap_mem_available = False
        try:
            sw = psutil.swap_memory()
            swap_used = int(sw.used)
            swap_total = int(sw.total)
            swap_mem_available = True
        except Exception as exc:
            limitations.append(f"swap_memory_denied:{type(exc).__name__}")

        return HostMemorySnapshot(
            rss_bytes=rss,
            children_rss_bytes=children_rss,
            total_process_rss_bytes=(rss + children_rss) if children_rss is not None else rss,
            peak_rss_bytes=int(peak_rss) if peak_rss is not None else None,
            vms_bytes=vms,
            system_total_bytes=sys_total,
            system_available_bytes=sys_avail,
            swap_used_bytes=swap_used,
            swap_total_bytes=swap_total,
            collector="psutil",
            children_rss_available=children_available,
            system_memory_available=sys_mem_available,
            swap_memory_available=swap_mem_available,
            limitations=tuple(limitations),
        )

    # Stdlib fallback for bare environments before offline wheel installation.
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)

            get_current_process = kernel32.GetCurrentProcess
            get_current_process.argtypes = []
            get_current_process.restype = ctypes.c_void_p

            get_proc_mem = psapi.GetProcessMemoryInfo
            get_proc_mem.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
                ctypes.c_uint32,
            ]
            get_proc_mem.restype = ctypes.c_int

            global_mem_status = kernel32.GlobalMemoryStatusEx
            global_mem_status.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
            global_mem_status.restype = ctypes.c_int

            counters = _PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            hproc = get_current_process()
            ok_proc = get_proc_mem(hproc, ctypes.byref(counters), ctypes.sizeof(counters))

            status = _MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(status)
            ok_sys = global_mem_status(ctypes.byref(status))

            rss = int(counters.WorkingSetSize) if ok_proc else None
            peak = int(counters.PeakWorkingSetSize) if ok_proc else None
            vms = int(counters.PrivateUsage) if ok_proc else None
            if ok_sys:
                swap_total = max(0, int(status.ullTotalPageFile) - int(status.ullTotalPhys))
                swap_used = max(
                    0,
                    (int(status.ullTotalPageFile) - int(status.ullAvailPageFile))
                    - (int(status.ullTotalPhys) - int(status.ullAvailPhys)),
                )
                sys_total = int(status.ullTotalPhys)
                sys_avail = int(status.ullAvailPhys)
            else:
                swap_total = None
                swap_used = None
                sys_total = None
                sys_avail = None

            return HostMemorySnapshot(
                rss_bytes=rss,
                children_rss_bytes=None,
                total_process_rss_bytes=rss,
                peak_rss_bytes=peak,
                vms_bytes=vms,
                system_total_bytes=sys_total,
                system_available_bytes=sys_avail,
                swap_used_bytes=swap_used,
                swap_total_bytes=swap_total,
                collector="stdlib_fallback",
                children_rss_available=False,
                system_memory_available=bool(ok_sys),
                swap_memory_available=bool(ok_sys),
                limitations=("children_enumeration_unavailable:stdlib_fallback",),
            )
        except Exception:
            pass

    if sys.platform != "win32":
        try:
            import resource

            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = int(ru if sys.platform == "darwin" else ru * 1024)
            rss, vms, _ = _sample_darwin_self_memory()
            fallback_limits = [
                "children_enumeration_unavailable:stdlib_fallback",
                "system_memory_unavailable:stdlib_fallback",
                "swap_memory_unavailable:stdlib_fallback",
            ]
            if rss is None:
                fallback_limits.append("current_rss_unavailable:stdlib_fallback")
            return HostMemorySnapshot(
                rss_bytes=rss,
                children_rss_bytes=None,
                total_process_rss_bytes=rss,
                peak_rss_bytes=peak,
                vms_bytes=vms,
                system_total_bytes=None,
                system_available_bytes=None,
                swap_used_bytes=None,
                swap_total_bytes=None,
                collector="stdlib_fallback",
                children_rss_available=False,
                system_memory_available=False,
                swap_memory_available=False,
                limitations=tuple(fallback_limits),
            )
        except Exception:
            pass

    return HostMemorySnapshot(
        rss_bytes=None,
        children_rss_bytes=None,
        total_process_rss_bytes=None,
        peak_rss_bytes=None,
        vms_bytes=None,
        system_total_bytes=None,
        system_available_bytes=None,
        swap_used_bytes=None,
        swap_total_bytes=None,
        collector="unavailable",
        children_rss_available=False,
        system_memory_available=False,
        swap_memory_available=False,
        limitations=("host_memory_unavailable",),
    )


def sample_nvidia_gpu(*, include_processes: bool = False) -> GpuSnapshot:
    """Sample Windows/Linux NVIDIA dedicated VRAM via local nvidia-smi executable."""
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return GpuSnapshot(available=False, note="nvidia-smi not found on PATH")

    try:
        proc = subprocess.run(
            [
                nvsmi,
                "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            stdin=subprocess.DEVNULL,
            check=False,
        )
    except Exception as exc:
        return GpuSnapshot(available=False, note=f"nvidia-smi query failed: {exc}")

    if proc.returncode != 0 or not proc.stdout.strip():
        return GpuSnapshot(
            available=False,
            note=f"nvidia-smi exited {proc.returncode}: {proc.stderr.strip()}",
        )

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 5:
        return GpuSnapshot(available=False, note=f"Unexpected nvidia-smi output: {first_line!r}")

    name, driver, used_mib, total_mib, util = parts[:5]
    bg_count: int | None = None
    if include_processes:
        try:
            p2 = subprocess.run(
                [nvsmi, "--query-compute-apps=pid", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=2.0,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if p2.returncode == 0:
                lines = [ln.strip() for ln in p2.stdout.splitlines() if ln.strip()]
                bg_count = len(lines)
        except Exception:
            bg_count = None

    wddm_note = (
        "Windows WDDM may make NVIDIA per-process VRAM unavailable; "
        "treat device VRAM deltas as estimates and record background GPU workloads."
        if sys.platform == "win32"
        else None
    )

    def _mib_to_bytes(val: str) -> int | None:
        try:
            return int(float(val) * 1024 * 1024)
        except ValueError:
            return None

    def _to_float(val: str) -> float | None:
        try:
            return float(val)
        except ValueError:
            return None

    return GpuSnapshot(
        available=True,
        device_name=name,
        driver_version=driver,
        dedicated_vram_used_bytes=_mib_to_bytes(used_mib),
        dedicated_vram_total_bytes=_mib_to_bytes(total_mib),
        gpu_util_percent=_to_float(util),
        background_process_count=bg_count,
        wddm_per_process_unavailable=(sys.platform == "win32"),
        note=wddm_note,
    )


def _sample_apple_memory_note() -> str | None:
    if sys.platform != "darwin":
        return None
    return (
        "Apple Silicon unified memory: host RSS already reflects shared pages; "
        "do not add Metal allocation counters on top of host RSS."
    )


class ResourceSampler:
    """Samples host and accelerator memory every interval_ms and at explicit stage boundaries."""

    def __init__(
        self,
        *,
        interval_ms: int = 100,
        poll_gpu: bool = False,
        gpu_poll_every_n: int = 5,
    ) -> None:
        self._interval_s = max(0.01, interval_ms / 1000.0)
        self._poll_gpu = poll_gpu
        self._gpu_poll_every_n = max(1, gpu_poll_every_n)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._start_ts = time.perf_counter()
        self._samples: list[ResourceSample] = []
        self._current_stage = "idle"
        self._tick = 0

    def start(self, initial_stage: str = "startup") -> ResourceSample:
        self._start_ts = time.perf_counter()
        self._current_stage = initial_stage
        first = self.mark(initial_stage)
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop, name="locally-resource-sampler", daemon=True
        )
        self._thread.start()
        return first

    def _capture(self, stage: str, *, force_gpu: bool = False) -> ResourceSample:
        host = sample_host_memory()
        gpu: GpuSnapshot | None = None
        if self._poll_gpu and (force_gpu or (self._tick % self._gpu_poll_every_n == 0)):
            gpu = sample_nvidia_gpu(include_processes=force_gpu)
        self._tick += 1
        return ResourceSample(
            ts_monotonic_ms=round((time.perf_counter() - self._start_ts) * 1000.0, 2),
            ts_utc=datetime.now(timezone.utc).isoformat(),
            stage=stage,
            host=host,
            gpu=gpu,
            apple_unified_note=_sample_apple_memory_note(),
        )

    def _loop(self) -> None:
        while not self._stop_event.wait(self._interval_s):
            sample = self._capture(self._current_stage, force_gpu=False)
            with self._lock:
                self._samples.append(sample)

    def mark(self, stage: str) -> ResourceSample:
        self._current_stage = stage
        sample = self._capture(stage, force_gpu=self._poll_gpu)
        with self._lock:
            self._samples.append(sample)
        return sample

    def stop(self, final_stage: str = "shutdown") -> list[ResourceSample]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.mark(final_stage)
        with self._lock:
            return list(self._samples)

    @property
    def samples(self) -> list[ResourceSample]:
        with self._lock:
            return list(self._samples)

    def summarize(self) -> dict[str, Any]:
        with self._lock:
            snap_list = list(self._samples)

        rss_values = [
            s.host.total_process_rss_bytes
            for s in snap_list
            if s.host.total_process_rss_bytes is not None
        ]
        peak_hwm_values = [
            s.host.peak_rss_bytes for s in snap_list if s.host.peak_rss_bytes is not None
        ]
        swap_values = [
            s.host.swap_used_bytes for s in snap_list if s.host.swap_used_bytes is not None
        ]
        vram_values = [
            s.gpu.dedicated_vram_used_bytes
            for s in snap_list
            if s.gpu is not None and s.gpu.dedicated_vram_used_bytes is not None
        ]

        stages: dict[str, dict[str, Any]] = {}
        for s in snap_list:
            if s.stage not in stages:
                stages[s.stage] = {
                    "rss_bytes": s.host.total_process_rss_bytes,
                    "swap_used_bytes": s.host.swap_used_bytes,
                    "dedicated_vram_used_bytes": (
                        s.gpu.dedicated_vram_used_bytes if s.gpu else None
                    ),
                }

        baseline_vram = vram_values[0] if vram_values else None
        peak_vram = max(vram_values) if vram_values else None
        vram_delta_est = (
            peak_vram - baseline_vram
            if (baseline_vram is not None and peak_vram is not None)
            else None
        )
        swap_delta = (
            max(swap_values) - swap_values[0] if len(swap_values) >= 2 else 0
        )

        all_limitations = sorted(
            {lim for s in snap_list for lim in s.host.limitations}
        )
        monitoring_complete = bool(snap_list) and all(
            s.host.rss_bytes is not None
            and s.host.children_rss_available is True
            and s.host.system_memory_available is True
            and s.host.swap_memory_available is True
            for s in snap_list
        )

        return {
            "sample_count": len(snap_list),
            "collector": snap_list[0].host.collector if snap_list else "unknown",
            "monitoring_complete": monitoring_complete,
            "limitations": all_limitations,
            "peak_process_rss_bytes": max(rss_values) if rss_values else None,
            "high_water_rss_bytes": max(peak_hwm_values) if peak_hwm_values else None,
            "baseline_swap_used_bytes": swap_values[0] if swap_values else None,
            "peak_swap_used_bytes": max(swap_values) if swap_values else None,
            "swap_growth_bytes": swap_delta if swap_values else None,
            "baseline_dedicated_vram_bytes": baseline_vram,
            "peak_dedicated_vram_bytes": peak_vram,
            "dedicated_vram_delta_estimate_bytes": vram_delta_est,
            "wddm_attribution_caveat": (sys.platform == "win32" and bool(vram_values)),
            "stage_snapshots": stages,
        }

    def write_trace_jsonl(self, trace_path: Path) -> Path:
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            snap_list = list(self._samples)
        with trace_path.open("w", encoding="utf-8") as handle:
            for sample in snap_list:
                handle.write(json.dumps(asdict(sample), sort_keys=True) + "\n")
        return trace_path


def get_git_commit(project_root: Path) -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "unknown"
    try:
        proc = subprocess.run(
            [git_bin, "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=2.0,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "uncommitted"


def collect_dependency_versions() -> dict[str, str | None]:
    pkgs = ("llama-cpp-python", "numpy", "psutil", "pytest")
    out: dict[str, str | None] = {}
    for pkg in pkgs:
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def build_reproducibility_metadata(
    *,
    project_root: Path,
    accelerator: str,
    sample_interval_ms: int,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build reproducible run metadata without leaking private prompts or user paths."""
    return {
        "run_id": run_id or f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "commit": get_git_commit(project_root),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
        },
        "dependencies": collect_dependency_versions(),
        "requested_accelerator": accelerator,
        "sample_interval_ms": sample_interval_ms,
    }


def summarize_stage_bottlenecks(
    timing_rows: Sequence[dict[str, float]],
) -> dict[str, Any]:
    """Aggregate per-stage latency breakdowns to identify optimization bottlenecks (D12)."""
    import statistics as _stats

    valid_rows = [r for r in timing_rows if isinstance(r, dict) and r]
    if not valid_rows:
        return {"samples": 0, "dominant_stage": None, "stages": {}}

    per_stage: dict[str, list[float]] = {}
    for row in valid_rows:
        for k, v in row.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                per_stage.setdefault(k, []).append(float(v))

    total_sum = sum(per_stage.get("total_ms", []))
    non_total_sum = sum(
        sum(vals) for k, vals in per_stage.items() if k != "total_ms"
    )
    denom = total_sum if total_sum > 0 else non_total_sum

    stages_out: dict[str, dict[str, Any]] = {}
    dominant_stage: str | None = None
    dominant_ms = -1.0

    for k in sorted(per_stage.keys()):
        vals = per_stage[k]
        s_total = sum(vals)
        pct = round((s_total / denom) * 100.0, 2) if denom > 0 else 0.0
        stages_out[k] = {
            "count": len(vals),
            "median_ms": round(_stats.median(vals), 3),
            "max_ms": round(max(vals), 3),
            "total_ms": round(s_total, 3),
            "pct_of_total": pct,
        }
        if k != "total_ms" and s_total > dominant_ms:
            dominant_ms = s_total
            dominant_stage = k

    return {
        "samples": len(valid_rows),
        "dominant_stage": dominant_stage,
        "stages": stages_out,
    }
