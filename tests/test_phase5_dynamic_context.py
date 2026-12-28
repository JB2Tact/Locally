"""Phase 5 Milestone 5.2 failing-first tests: weight-preserving dynamic context grow & shrink."""

from __future__ import annotations

import contextlib
import time
import types
import unittest
from pathlib import Path

from locally.config import build_fake_config
from locally.errors import ResourceLimitError
from locally.inference.base import ChatMessage, RuntimeInfo
from locally.inference.embedded import EmbeddedLlamaBackend
from locally.inference.fake import FakeBackend
from locally.scheduler import (
    HeadroomSnapshot,
    InferenceScheduler,
    MemoryBudget,
    ScheduledTaskSpec,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPhase5DynamicContext(unittest.TestCase):
    def test_1_fake_backend_resize_context_grow_shrink_and_oom_rollback(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        backend = FakeBackend(max_n_ctx_supported=4096)
        info0 = backend.load(cfg)
        self.assertEqual(info0.effective_n_ctx, 1024)

        # Grow 1024 -> 4096 without reloading weights
        info1 = backend.resize_context(4096)
        self.assertEqual(info1.effective_n_ctx, 4096)
        self.assertEqual(info1.kv_cache_theoretical_bytes, 4096 * 147_456)
        self.assertEqual(backend.resize_call_count, 1)

        # OOM on 8192 (> max_n_ctx_supported=4096) must fail cleanly AND keep 4096 usable!
        with self.assertRaises(ResourceLimitError):
            backend.resize_context(8192)
        self.assertEqual(backend._runtime_info.effective_n_ctx, 4096)

        # Shrink 4096 -> 1024 without reloading weights
        info2 = backend.resize_context(1024)
        self.assertEqual(info2.effective_n_ctx, 1024)
        self.assertEqual(info2.kv_cache_theoretical_bytes, 1024 * 147_456)
        self.assertEqual(backend.resize_call_count, 2)
        backend.close()

    def test_2_scheduler_coarse_tier_grow_hysteresis_and_explicit_shrink_preserve_weights(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        backend = FakeBackend()
        sched = InferenceScheduler(
            backend=backend,
            config=cfg,
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=8192,
            context_tiers=(1024, 2048, 4096, 8192),
        )
        try:
            # 1. Small prompt stays at 1024 (load_count=1).
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-small-1",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short prompt"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")
            self.assertEqual(sched.stats.load_count, 1)
            self.assertEqual(sched.stats.active_n_ctx, 1024)

            # 2. Large prompt (~2200 tokens + 96 -> snaps to 4096 tier) grows WITHOUT weight reload!
            big_text = "word " * 2200
            r2 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-4096",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content=big_text),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r2.status, "completed")
            self.assertEqual(sched.stats.load_count, 1)  # ZERO weight reload!
            self.assertEqual(sched.stats.context_grow_count, 1)
            self.assertEqual(sched.stats.context_resize_count, 1)
            self.assertEqual(sched.stats.active_n_ctx, 4096)

            # 3. Back-to-back short prompt does NOT thrash/shrink immediately (hysteresis).
            r3 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-small-hysteresis",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short again"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r3.status, "completed")
            self.assertEqual(sched.stats.active_n_ctx, 4096)
            self.assertEqual(sched.stats.context_shrink_count, 0)

            # 4. Explicit shrink_context() reclaims KV back down to 1024 with load_count STILL 1!
            shrunk = sched.shrink_context(1024)
            self.assertIsNotNone(shrunk)
            self.assertEqual(shrunk.effective_n_ctx, 1024)
            self.assertEqual(sched.stats.load_count, 1)
            self.assertEqual(sched.stats.context_shrink_count, 1)
            self.assertEqual(sched.stats.context_resize_count, 2)
            self.assertEqual(sched.stats.active_n_ctx, 1024)
        finally:
            sched.close()

    def test_3_soft_memory_pressure_triggers_automatic_weight_preserving_shrink(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        backend = FakeBackend()
        vram_free = [9_000_000_000]

        sched = InferenceScheduler(
            backend=backend,
            config=cfg,
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=4096,
            context_tiers=(1024, 2048, 4096),
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=vram_free[0],
                sustained_paging=False,
            ),
            soft_pressure_gpu_bytes=2_000_000_000,
        )
        try:
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-press-grow",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")
            self.assertEqual(sched.stats.active_n_ctx, 4096)

            # Simulate soft GPU VRAM pressure (< 2 GB free) while queue is idle.
            vram_free[0] = 1_200_000_000
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and sched.stats.active_n_ctx != 1024:
                time.sleep(0.02)

            self.assertEqual(sched.stats.active_n_ctx, 1024)
            self.assertEqual(sched.stats.load_count, 1)
            self.assertEqual(sched.stats.context_shrink_count, 1)
        finally:
            sched.close()

    def test_4_idle_cooldown_triggers_automatic_weight_preserving_shrink(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        backend = FakeBackend()
        sched = InferenceScheduler(
            backend=backend,
            config=cfg,
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=4096,
            context_tiers=(1024, 2048, 4096),
            idle_shrink_seconds=0.12,
        )
        try:
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-idle-grow",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")
            self.assertEqual(sched.stats.active_n_ctx, 4096)

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and sched.stats.active_n_ctx != 1024:
                time.sleep(0.02)

            self.assertEqual(sched.stats.active_n_ctx, 1024)
            self.assertEqual(sched.stats.load_count, 1)
            self.assertEqual(sched.stats.context_shrink_count, 1)
        finally:
            sched.close()

    def test_5_embedded_resize_enforces_free_before_alloc_and_oom_rollback(self) -> None:
        events: list[str] = []

        class _FakeCtx:
            def __init__(self, *, model, params, verbose=False):
                if params.n_ctx > 4096:
                    events.append(f"alloc_ctx_oom:{params.n_ctx}")
                    raise MemoryError("simulated CUDA KV OOM")
                self.n_ctx_val = params.n_ctx
                self.closed = False
                events.append(f"alloc_ctx:{params.n_ctx}")

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    events.append(f"free_ctx:{self.n_ctx_val}")

        class _FakeBatch:
            def __init__(self, *, n_tokens, embd=0, n_seq_max=1, verbose=False):
                self.n_seq_max = n_seq_max
                self.closed = False
                events.append(f"alloc_batch:{n_seq_max}")

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    events.append(f"free_batch:{self.n_seq_max}")

        fake_internals = types.SimpleNamespace(LlamaContext=_FakeCtx, LlamaBatch=_FakeBatch)
        fake_mod = types.SimpleNamespace(_internals=fake_internals)

        class _FakeLlamaObj:
            def __init__(self) -> None:
                self._stack = contextlib.ExitStack()
                self._model = types.SimpleNamespace(n_ctx_train=lambda: 32768)
                self.context_params = types.SimpleNamespace(n_ctx=2048, n_batch=512, n_ubatch=256)
                self.n_batch = 512
                self._n_vocab = 100
                self._logits_all = False
                self.verbose = False
                self.cache = None
                self._ctx = self._stack.enter_context(
                    contextlib.closing(_FakeCtx(model=self._model, params=self.context_params))
                )
                self._batch = self._stack.enter_context(
                    contextlib.closing(_FakeBatch(n_tokens=512, n_seq_max=2048))
                )
                self._n_ctx = 2048
                self.n_tokens = 12
                self.input_ids = []
                self.scores = []

            @property
            def _scores(self):
                return self.scores[: self.n_tokens]

            def n_ctx(self) -> int:
                return self._ctx.n_ctx_val

            def close(self) -> None:
                self._stack.close()

        backend = EmbeddedLlamaBackend()
        cfg = build_fake_config(REPO_ROOT, n_ctx=2048, n_batch=512, n_ubatch=256)
        backend._config = cfg
        backend._llama_cpp_module = fake_mod
        backend._llm = _FakeLlamaObj()
        backend._closed = False
        backend._runtime_info = RuntimeInfo(
            backend_name="embedded-llama-cpp",
            backend_mode="live",
            binding_version="0.3.31",
            llama_cpp_build_info="test",
            requested_accelerator="cuda",
            effective_accelerator="cuda",
            requested_n_gpu_layers=-1,
            effective_n_gpu_layers=-1,
            gpu_offload_confirmed=True,
            requested_n_ctx=2048,
            effective_n_ctx=2048,
            requested_n_batch=512,
            effective_n_batch=512,
            requested_n_ubatch=256,
            effective_n_ubatch=256,
            n_threads=4,
            logits_all=False,
            chat_template=None,
            model_id="qwen3-4b",
            model_path="synthetic.gguf",
            model_sha256="0" * 64,
            quantization="Q4_K_M",
            load_ms=100.0,
            kv_cache_theoretical_bytes=2048 * 147_456,
            use_mmap=False,
        )

        events.clear()
        info_4096 = backend.resize_context(4096)
        self.assertEqual(info_4096.effective_n_ctx, 4096)
        self.assertEqual(backend.last_resize_mode, "context_only")
        # CRITICAL invariant: old batch & old ctx MUST be freed BEFORE new ctx is allocated!
        self.assertEqual(
            events,
            ["free_batch:2048", "free_ctx:2048", "alloc_ctx:4096", "alloc_batch:4096"],
        )
        self.assertEqual(backend._llm.n_tokens, 0)

        # Now trigger simulated OOM on 8192 -> MUST roll back cleanly to 4096!
        events.clear()
        with self.assertRaises(ResourceLimitError):
            backend.resize_context(8192)
        self.assertEqual(backend._runtime_info.effective_n_ctx, 4096)
        self.assertEqual(backend._llm.n_ctx(), 4096)
        self.assertEqual(
            events,
            [
                "free_batch:4096",
                "free_ctx:4096",
                "alloc_ctx_oom:8192",
                "alloc_ctx:4096",
                "alloc_batch:4096",
            ],
        )
        backend.close()

    def test_6_growth_refused_when_live_gpu_headroom_cannot_fit_delta_kv(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        gpu_free = [9_000_000_000]
        backend = FakeBackend()
        sched = InferenceScheduler(
            backend=backend,
            config=cfg,
            memory_budget=MemoryBudget.for_config(cfg, unified_memory=False),
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=8192,
            context_tiers=(1024, 2048, 4096, 8192),
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=gpu_free[0],
                sustained_paging=False,
            ),
        )
        try:
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-admit-small",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short prompt"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")
            self.assertEqual(sched.stats.active_n_ctx, 1024)

            # 700 MB free: enough for already-loaded incremental dispatch (~640 MB),
            # not enough for 1024 -> 4096 delta KV (~432 MiB) + 512 MiB safety margin.
            gpu_free[0] = 700_000_000
            r2 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-admit-refuse",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r2.status, "failed")
            self.assertIsInstance(r2.error, ResourceLimitError)
            self.assertEqual(sched.stats.load_count, 1)
            self.assertEqual(sched.stats.active_n_ctx, 1024)
            self.assertEqual(sched.stats.context_grow_count, 0)
            self.assertGreaterEqual(sched.stats.headroom_pause_count, 1)

            # Short work that still fits 1024 continues after the refused grow.
            r3 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-admit-still-serves",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short again"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r3.status, "completed")
            self.assertEqual(sched.stats.active_n_ctx, 1024)
            self.assertEqual(sched.stats.load_count, 1)
        finally:
            sched.close()

    def test_7_unknown_gpu_headroom_does_not_block_growth_and_sufficient_headroom_allows_it(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)

        sched_unknown = InferenceScheduler(
            backend=FakeBackend(),
            config=cfg,
            memory_budget=MemoryBudget.for_config(cfg, unified_memory=False),
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=8192,
            context_tiers=(1024, 2048, 4096, 8192),
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=None,
                sustained_paging=False,
            ),
        )
        try:
            r_unknown = sched_unknown.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-unknown-gpu",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r_unknown.status, "completed")
            self.assertEqual(sched_unknown.stats.active_n_ctx, 4096)
            self.assertEqual(sched_unknown.stats.load_count, 1)
        finally:
            sched_unknown.close()

        gpu_free = [9_000_000_000]
        sched_ok = InferenceScheduler(
            backend=FakeBackend(),
            config=cfg,
            memory_budget=MemoryBudget.for_config(cfg, unified_memory=False),
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=8192,
            context_tiers=(1024, 2048, 4096, 8192),
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=gpu_free[0],
                sustained_paging=False,
            ),
        )
        try:
            r_load = sched_ok.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-enough-load",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short prompt"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r_load.status, "completed")
            # After weights are resident, 2 GB free is enough for the 1024 -> 4096 delta.
            gpu_free[0] = 2_000_000_000
            r_ok = sched_ok.submit(
                ScheduledTaskSpec(
                    task_id="p5-grow-enough-gpu",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r_ok.status, "completed")
            self.assertEqual(sched_ok.stats.active_n_ctx, 4096)
            self.assertEqual(sched_ok.stats.load_count, 1)
        finally:
            sched_ok.close()

    def test_8_soft_pressure_refuses_growth_but_keeps_serving_current_tier(self) -> None:
        cfg = build_fake_config(REPO_ROOT, n_ctx=1024, n_batch=256, n_ubatch=128)
        gpu_free = [9_000_000_000]
        sched = InferenceScheduler(
            backend=FakeBackend(),
            config=cfg,
            memory_budget=MemoryBudget.for_config(cfg, unified_memory=False),
            dynamic_ctx_sizing=True,
            prefer_context_resize=True,
            min_ctx=1024,
            max_ctx=8192,
            context_tiers=(1024, 2048, 4096, 8192),
            headroom_provider=lambda: HeadroomSnapshot(
                host_available_bytes=8_000_000_000,
                gpu_free_bytes=gpu_free[0],
                sustained_paging=False,
            ),
            soft_pressure_gpu_bytes=2_000_000_000,
        )
        try:
            r1 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-soft-small",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short prompt"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r1.status, "completed")

            # 1.5 GB free is above the 640 MB incremental dispatch floor, but under the
            # 2 GB soft-pressure threshold, so growth must be refused.
            gpu_free[0] = 1_500_000_000
            r2 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-soft-refuse-grow",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="word " * 2200),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r2.status, "failed")
            self.assertIsInstance(r2.error, ResourceLimitError)
            self.assertEqual(sched.stats.active_n_ctx, 1024)
            self.assertEqual(sched.stats.context_grow_count, 0)

            r3 = sched.submit(
                ScheduledTaskSpec(
                    task_id="p5-soft-still-serves",
                    workspace_id="ws-p5",
                    role="planner",
                    messages=(ChatMessage(role="user", content="short again"),),
                    max_new_tokens=96,
                )
            ).result(timeout=5.0)
            self.assertEqual(r3.status, "completed")
            self.assertEqual(sched.stats.load_count, 1)
        finally:
            sched.close()


if __name__ == "__main__":
    unittest.main()
