"""Phase 5 Milestone 5.1 failing-first tests: cross-platform live headroom_provider & memory-aware admission."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from locally.config import build_fake_config
from locally.errors import ResourceLimitError
from locally.headroom import (
    HeadroomProviderConfig,
    LiveHeadroomProvider,
    build_headroom_provider,
)
from locally.inference.base import ChatMessage
from locally.inference.fake import FakeBackend
from locally.scheduler import (
    HeadroomSnapshot,
    InferenceScheduler,
    MemoryBudget,
    ScheduledTaskSpec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhase5HeadroomProvider(unittest.TestCase):
    def test_1_unified_memory_mac_counts_single_pool_and_keeps_gpu_free_none(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=2048)
        mac_cfg = replace(cfg, model=replace(cfg.model, accelerator="metal", n_gpu_layers=-1))

        nvml_spy = mock.MagicMock(return_value=8_000_000_000)
        provider = build_headroom_provider(
            mac_cfg,
            platform_name="darwin",
            host_probe=lambda: (6_000_000_000, 0),
            gpu_probe=nvml_spy,
        )
        snap = provider()
        self.assertEqual(snap.host_available_bytes, 6_000_000_000)
        # Unified Apple Silicon pool MUST NOT report separate gpu_free_bytes (never double-count).
        self.assertIsNone(snap.gpu_free_bytes)
        self.assertFalse(snap.sustained_paging)
        nvml_spy.assert_not_called()

    def test_2_discrete_cuda_probes_both_host_and_gpu_and_preserves_unknown_none(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=2048)
        cuda_cfg = replace(cfg, model=replace(cfg.model, accelerator="cuda", n_gpu_layers=-1))

        # Both available
        p_ok = build_headroom_provider(
            cuda_cfg,
            platform_name="win32",
            host_probe=lambda: (5_500_000_000, 100_000_000),
            gpu_probe=lambda: 9_200_000_000,
        )
        snap = p_ok()
        self.assertEqual(snap.host_available_bytes, 5_500_000_000)
        self.assertEqual(snap.gpu_free_bytes, 9_200_000_000)
        self.assertFalse(snap.sustained_paging)

        # Unknown GPU VRAM MUST stay None — NEVER coerced to 0.
        p_unknown = build_headroom_provider(
            cuda_cfg,
            platform_name="win32",
            host_probe=lambda: (5_500_000_000, None),
            gpu_probe=lambda: None,
        )
        snap_u = p_unknown()
        self.assertEqual(snap_u.host_available_bytes, 5_500_000_000)
        self.assertIsNone(snap_u.gpu_free_bytes)
        self.assertFalse(snap_u.sustained_paging)

    def test_3_ttl_cache_avoids_redundant_probes_during_burst(self) -> None:
        clock = [100.0]
        calls = [0]

        def _host_probe() -> tuple[int | None, int | None]:
            calls[0] += 1
            return (4_000_000_000, 0)

        prov = LiveHeadroomProvider(
            accelerator="cpu",
            unified_memory=False,
            config=HeadroomProviderConfig(cache_ttl_ms=250.0),
            host_probe=_host_probe,
            gpu_probe=lambda: None,
            monotonic_fn=lambda: clock[0],
        )
        _ = prov()
        clock[0] += 0.100  # 100ms < 250ms TTL -> cached
        _ = prov()
        self.assertEqual(calls[0], 1)

        clock[0] += 0.200  # 300ms > 250ms TTL -> refreshes
        _ = prov()
        self.assertEqual(calls[0], 2)

    def test_4_sustained_paging_triggers_above_swap_growth_threshold(self) -> None:
        swap_readings = iter([100_000_000, 120_000_000, 200_000_000])
        clock = [10.0]

        def _host_probe() -> tuple[int | None, int | None]:
            return (4_000_000_000, next(swap_readings))

        prov = LiveHeadroomProvider(
            accelerator="cpu",
            unified_memory=False,
            config=HeadroomProviderConfig(
                cache_ttl_ms=0.0,
                sustained_paging_swap_growth_bytes=64 * 1024 * 1024,
            ),
            host_probe=_host_probe,
            gpu_probe=lambda: None,
            monotonic_fn=lambda: clock[0],
        )
        self.assertFalse(prov().sustained_paging)  # baseline = 100 MB
        self.assertFalse(prov().sustained_paging)  # +20 MB < 64 MiB
        self.assertTrue(prov().sustained_paging)   # +100 MB >= 64 MiB -> sustained paging!

    def test_5_scheduler_admission_enforces_cold_load_gpu_weights_and_handles_unknown_honestly(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=2048)
        budget = MemoryBudget.for_config(cfg, unified_memory=False)
        spec = ScheduledTaskSpec(
            task_id="t-vram-low",
            workspace_id="ws-p5",
            role="planner",
            messages=(ChatMessage(role="user", content="hello"),),
            max_new_tokens=32,
        )

        # Case A: Discrete GPU has only 1.5 GB free (< 2.5 GB weights + KV + margin) -> fail closed with 0 loads!
        sched_low_vram = InferenceScheduler(
            backend=FakeBackend(),
            config=cfg,
            memory_budget=budget,
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=1_500_000_000,
                sustained_paging=False,
            ),
        )
        try:
            res = sched_low_vram.submit(spec).result()
            self.assertEqual(res.status, "failed")
            self.assertIsInstance(res.error, ResourceLimitError)
            self.assertEqual(sched_low_vram.stats.load_count, 0)
            self.assertEqual(sched_low_vram.stats.headroom_pause_count, 1)
        finally:
            sched_low_vram.close()

        # Case B: GPU VRAM is unknown (None), host RAM is plentiful -> must NOT falsely reject as 0!
        sched_unknown_gpu = InferenceScheduler(
            backend=FakeBackend(),
            config=cfg,
            memory_budget=budget,
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=None,
                sustained_paging=False,
            ),
        )
        try:
            res_ok = sched_unknown_gpu.submit(
                replace(spec, task_id="t-gpu-unknown")
            ).result()
            self.assertEqual(res_ok.status, "completed")
            self.assertEqual(sched_unknown_gpu.stats.load_count, 1)
        finally:
            sched_unknown_gpu.close()


if __name__ == "__main__":
    unittest.main()
