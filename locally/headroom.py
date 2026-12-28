"""Cross-platform live memory headroom provider for Locally Phase 5 (Milestone 5.1).

Design boundaries:
- 100% local, zero-subprocess fast path (ctypes GlobalMemoryStatusEx / NVML + psutil).
- Never double-count unified memory on Apple Silicon Metal (gpu_free_bytes stays None).
- Fail-honest: unknown or unavailable counters stay None (never coerced to 0).
- TTL-cached (default 250 ms) so burst scheduler dispatches stay O(1).
"""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

from locally.config import AppConfig
from locally.scheduler import HeadroomSnapshot

HostProbeFn = Callable[[], tuple[int | None, int | None]]
GpuProbeFn = Callable[[], int | None]


@dataclass(frozen=True)
class HeadroomProviderConfig:
    """Configuration for live OS/GPU headroom probing."""

    cache_ttl_ms: float = 250.0
    sustained_paging_swap_growth_bytes: int = 128 * 1024 * 1024  # 128 MiB swap growth
    gpu_index: int = 0


# ---------------------------------------------------------------------------
# Fast native host memory & swap probe (zero subprocess overhead)
# ---------------------------------------------------------------------------

class _WindowsMemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def probe_host_memory_bytes() -> tuple[int | None, int | None]:
    """Return ``(host_available_bytes, swap_used_bytes)``; ``None`` if unavailable.

    On Windows, uses ``GlobalMemoryStatusEx`` taking ``min(ullAvailPhys, ullAvailPageFile)``
    so both physical available RAM (reclaimable Standby + Free) and Windows commit-charge
    headroom are respected in ~10 microseconds with zero subprocess spawning.
    On macOS/Linux, uses ``psutil.virtual_memory().available`` (reclaimable-aware).
    """
    avail: int | None = None
    swap_used: int | None = None

    if sys.platform == "win32":
        try:
            st = _WindowsMemoryStatusEx()
            st.dwLength = ctypes.sizeof(_WindowsMemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                phys_avail = int(st.ullAvailPhys)
                commit_avail = int(st.ullAvailPageFile)
                avail = min(phys_avail, commit_avail)
        except Exception:
            avail = None

    try:
        import psutil  # type: ignore[import-not-found]

        if avail is None:
            avail = int(psutil.virtual_memory().available)
        try:
            swap_used = int(psutil.swap_memory().used)
        except Exception:
            swap_used = None
    except Exception:
        pass

    return avail, swap_used


# ---------------------------------------------------------------------------
# Fast native NVIDIA NVML VRAM probe via ctypes (zero subprocess overhead)
# ---------------------------------------------------------------------------

class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProbe:
    """Lazy, thread-safe ctypes wrapper around nvml.dll / libnvidia-ml.so.1."""

    def __init__(self, gpu_index: int = 0) -> None:
        self._gpu_index = gpu_index
        self._lock = threading.Lock()
        self._initialized = False
        self._failed = False
        self._lib: ctypes.CDLL | None = None
        self._handle: ctypes.c_void_p | None = None

    def _ensure_init_locked(self) -> bool:
        if self._initialized:
            return True
        if self._failed:
            return False
        lib_names = ("nvml.dll",) if sys.platform == "win32" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
        lib = None
        for name in lib_names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            self._failed = True
            return False
        try:
            init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
            if init_fn is None or init_fn() != 0:
                self._failed = True
                return False
            get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
                lib, "nvmlDeviceGetHandleByIndex", None
            )
            if get_handle is None:
                self._failed = True
                return False
            handle = ctypes.c_void_p()
            if get_handle(ctypes.c_uint(self._gpu_index), ctypes.byref(handle)) != 0:
                self._failed = True
                return False
            self._lib = lib
            self._handle = handle
            self._initialized = True
            return True
        except Exception:
            self._failed = True
            return False

    def free_vram_bytes(self) -> int | None:
        """Return free VRAM in bytes on the target NVIDIA GPU, or None if unavailable."""
        with self._lock:
            if not self._ensure_init_locked() or self._lib is None or self._handle is None:
                return None
            try:
                mem = _NvmlMemory()
                rc = self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
                if rc != 0:
                    return None
                return int(mem.free)
            except Exception:
                return None


def probe_nvidia_free_vram_bytes(gpu_index: int = 0) -> int | None:
    """One-shot NVIDIA free VRAM probe in bytes, or None if NVML is unavailable."""
    return _NvmlProbe(gpu_index=gpu_index).free_vram_bytes()


# ---------------------------------------------------------------------------
# TTL-cached cross-platform LiveHeadroomProvider
# ---------------------------------------------------------------------------

class LiveHeadroomProvider:
    """Callable cross-platform memory headroom provider compatible with InferenceScheduler."""

    def __init__(
        self,
        *,
        accelerator: str,
        unified_memory: bool,
        config: HeadroomProviderConfig | None = None,
        host_probe: HostProbeFn | None = None,
        gpu_probe: GpuProbeFn | None = None,
        monotonic_fn: Callable[[], float] | None = None,
    ) -> None:
        self._accelerator = accelerator.lower()
        self._unified_memory = unified_memory
        self._config = config or HeadroomProviderConfig()
        self._host_probe = host_probe or probe_host_memory_bytes
        if gpu_probe is not None:
            self._gpu_probe: GpuProbeFn | None = gpu_probe
        elif not self._unified_memory and self._accelerator == "cuda":
            self._gpu_probe = _NvmlProbe(gpu_index=self._config.gpu_index).free_vram_bytes
        else:
            self._gpu_probe = None

        self._monotonic = monotonic_fn or time.monotonic
        self._lock = threading.Lock()
        self._cached_snapshot: HeadroomSnapshot | None = None
        self._cached_at: float | None = None
        self._baseline_swap_bytes: int | None = None
        self.probe_count: int = 0
        self.last_probe_ms: float = 0.0

    def __call__(self, *, force_refresh: bool = False) -> HeadroomSnapshot:
        """Return a fresh or TTL-cached HeadroomSnapshot."""
        with self._lock:
            now = self._monotonic()
            ttl_sec = max(0.0, self._config.cache_ttl_ms / 1000.0)
            if (
                not force_refresh
                and self._cached_snapshot is not None
                and self._cached_at is not None
                and (now - self._cached_at) < ttl_sec
            ):
                return self._cached_snapshot

            t0 = self._monotonic()
            host_avail, swap_used = self._safe_host_probe()
            gpu_free: int | None = None
            # Unified memory (Apple Silicon Metal) counts the shared pool ONCE via host_available_bytes.
            if not self._unified_memory and self._gpu_probe is not None:
                gpu_free = self._safe_gpu_probe()

            sustained_paging = False
            if swap_used is not None:
                if self._baseline_swap_bytes is None:
                    self._baseline_swap_bytes = swap_used
                else:
                    swap_growth = swap_used - self._baseline_swap_bytes
                    if swap_growth >= self._config.sustained_paging_swap_growth_bytes:
                        sustained_paging = True

            snap = HeadroomSnapshot(
                host_available_bytes=host_avail,
                gpu_free_bytes=gpu_free,
                sustained_paging=sustained_paging,
            )
            self._cached_snapshot = snap
            self._cached_at = now
            self.probe_count += 1
            self.last_probe_ms = round((self._monotonic() - t0) * 1000.0, 4)
            return snap

    def _safe_host_probe(self) -> tuple[int | None, int | None]:
        try:
            avail, swap_used = self._host_probe()
            return (
                int(avail) if avail is not None else None,
                int(swap_used) if swap_used is not None else None,
            )
        except Exception:
            return None, None

    def _safe_gpu_probe(self) -> int | None:
        if self._gpu_probe is None:
            return None
        try:
            val = self._gpu_probe()
            return int(val) if val is not None else None
        except Exception:
            return None


def build_headroom_provider(
    config: AppConfig,
    *,
    provider_config: HeadroomProviderConfig | None = None,
    platform_name: str | None = None,
    host_probe: HostProbeFn | None = None,
    gpu_probe: GpuProbeFn | None = None,
    monotonic_fn: Callable[[], float] | None = None,
) -> LiveHeadroomProvider:
    """Build a platform-accurate LiveHeadroomProvider for the given AppConfig."""
    plat = platform_name or sys.platform
    accel = config.model.accelerator.lower()
    unified = plat == "darwin" or accel == "metal"
    return LiveHeadroomProvider(
        accelerator=accel,
        unified_memory=unified,
        config=provider_config,
        host_probe=host_probe,
        gpu_probe=gpu_probe,
        monotonic_fn=monotonic_fn,
    )
