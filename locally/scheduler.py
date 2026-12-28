"""Bounded single-active-slot FIFO inference scheduler for Locally Phase 2.

Guarantees:
- At most one active generation on one shared embedded model handle.
- Bounded FIFO waiting queue (default limit 10).
- DAG dependency validation (missing IDs and cycles rejected before scheduling).
- Pre-dispatch full token budget check (templated prompt + max_new_tokens <= effective_n_ctx).
- Unified host + GPU memory headroom & reservation tracking with safety margin.
- Explicit KV/sequence reset between unrelated tasks/workspaces.
- Immediate cancellation for queued tasks and safe active-timeout handling:
  if native cancellation cannot be confirmed, marks engine unavailable and forbids future calls.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Sequence

from locally.config import AppConfig, calculate_context_size
from locally.errors import (
    ContextOverflowError,
    GenerationTimeoutError,
    LocallyError,
    ResourceLimitError,
)
from locally.inference.base import (
    ChatMessage,
    GenerationReply,
    GenerationRequest,
    InferenceBackend,
    RuntimeInfo,
)


class QueueFullError(LocallyError):
    """Waiting queue reached its configured capacity."""

    exit_code = 13
    error_kind = "queue_full"


class DependencyError(LocallyError):
    """Task graph contains missing dependencies or cycles."""

    exit_code = 14
    error_kind = "dependency_error"


class TaskCancelledError(LocallyError):
    """Task was cancelled before or during execution, or blocked by a failed predecessor."""

    exit_code = 15
    error_kind = "cancelled"


class EngineUnavailableError(LocallyError):
    """Engine was marked unavailable after an unconfirmed native cancellation."""

    exit_code = 16
    error_kind = "runtime_unavailable"


@dataclass(frozen=True)
class HeadroomSnapshot:
    """Host and GPU free memory snapshot (bytes). None means unknown."""

    host_available_bytes: int | None
    gpu_free_bytes: int | None
    sustained_paging: bool = False


@dataclass(frozen=True)
class MemoryBudget:
    """Memory accounting policy for the single active inference slot."""

    shared_weights_bytes: int = 2_500_000_000
    kv_slot_bytes: int = 301_989_888  # Qwen3-4B FP16 KV at P1 (2048 * 147,456)
    extra_buffers_bytes: int = 128_000_000
    safety_margin_bytes: int = 512_000_000
    idle_machine_limit_bytes: int = 12_000_000_000
    unified_memory: bool = False

    @classmethod
    def for_config(
        cls,
        config: AppConfig,
        *,
        kv_bytes_per_token: int = 147_456,
        unified_memory: bool | None = None,
    ) -> "MemoryBudget":
        """Build a profile-accurate MemoryBudget for the given AppConfig (R7/D08)."""
        is_unified = (
            (sys.platform == "darwin" or config.model.accelerator == "metal")
            if unified_memory is None
            else unified_memory
        )
        return cls(
            kv_slot_bytes=kv_bytes_per_token * config.inference.n_ctx,
            unified_memory=is_unified,
        )


@dataclass(frozen=True)
class ScheduledTaskSpec:
    task_id: str
    workspace_id: str
    role: str
    messages: tuple[ChatMessage, ...]
    max_new_tokens: int = 96
    temperature: float = 0.0
    seed: int = 42
    gbnf_grammar: str | None = None
    timeout_seconds: float | None = 30.0
    deadline_monotonic: float | None = None
    dependency_ids: tuple[str, ...] = ()
    extra_reservation_bytes: int = 0


@dataclass
class TaskExecutionResult:
    task_id: str
    workspace_id: str
    role: str
    status: str  # "completed" | "cancelled" | "failed" | "blocked" | "runtime_unavailable"
    reply: GenerationReply | None = None
    error: Exception | None = None
    queue_wait_ms: float = 0.0
    execution_ms: float = 0.0
    reservation_bytes: int = 0
    safety_margin_bytes: int = 0


@dataclass
class SchedulerStats:
    load_count: int = 0
    reset_count: int = 0
    generate_count: int = 0
    close_count: int = 0
    max_simultaneous_active: int = 0
    queued_overflow_rejections: int = 0
    cancelled_queued_count: int = 0
    cancelled_active_count: int = 0
    blocked_dependent_count: int = 0
    timeout_count: int = 0
    headroom_pause_count: int = 0
    runtime_unavailable: bool = False
    safety_margin_bytes: int = 0
    context_grow_count: int = 0
    context_shrink_count: int = 0
    context_resize_count: int = 0
    last_resize_mode: str | None = None
    last_resize_ms: float | None = None
    active_n_ctx: int = 0


@dataclass
class _TaskEntry:
    spec: ScheduledTaskSpec
    future: Future[TaskExecutionResult]
    submitted_at: float
    state: str = "pending"  # pending | queued | running | completed | cancelled | failed | blocked
    enqueued_at: float | None = None
    cancel_requested: bool = False


class InferenceScheduler:
    """Single-model, single-active-slot bounded FIFO scheduler with DAG support."""

    def __init__(
        self,
        *,
        backend: InferenceBackend,
        config: AppConfig,
        max_waiting: int = 10,
        max_outstanding: int | None = None,
        max_retained_history: int = 64,
        memory_budget: MemoryBudget | None = None,
        headroom_provider: Callable[[], HeadroomSnapshot] | None = None,
        dynamic_ctx_sizing: bool = False,
        prefer_context_resize: bool = True,
        min_ctx: int = 256,
        max_ctx: int = 8192,
        context_tiers: tuple[int, ...] | None = None,
        idle_shrink_seconds: float | None = None,
        soft_pressure_host_bytes: int | None = None,
        soft_pressure_gpu_bytes: int | None = None,
    ) -> None:
        if max_waiting < 1:
            raise ValueError("max_waiting must be >= 1.")
        effective_outstanding = max_waiting if max_outstanding is None else max_outstanding
        if effective_outstanding < max_waiting:
            raise ValueError("max_outstanding must be >= max_waiting.")
        if max_retained_history < 1:
            raise ValueError("max_retained_history must be >= 1.")
        if min_ctx < 256 or max_ctx < min_ctx:
            raise ValueError("Require 256 <= min_ctx <= max_ctx.")
        if idle_shrink_seconds is not None and idle_shrink_seconds <= 0:
            raise ValueError("idle_shrink_seconds must be > 0 when set.")
        self._backend = backend
        self._config = config
        self._max_waiting = max_waiting
        self._max_outstanding = effective_outstanding
        self._max_retained_history = max_retained_history
        self._memory_budget = memory_budget or MemoryBudget.for_config(config)
        self._headroom_provider = headroom_provider
        self._dynamic_ctx_sizing = dynamic_ctx_sizing
        self._prefer_context_resize = prefer_context_resize
        self._min_ctx = min_ctx
        self._max_ctx = max(max_ctx, config.inference.n_ctx)
        self._context_tiers: tuple[int, ...] | None = (
            tuple(sorted({t for t in context_tiers if t >= 256}))
            if context_tiers is not None
            else None
        )
        self._idle_shrink_seconds = idle_shrink_seconds
        self._soft_pressure_host_bytes = soft_pressure_host_bytes
        self._soft_pressure_gpu_bytes = soft_pressure_gpu_bytes

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._engine_op_lock = threading.Lock()
        self._runtime_info: RuntimeInfo | None = None
        self._closed = False
        self._unavailable = False
        self._active_count = 0
        self._active_task_id: str | None = None
        self._active_reservation_bytes = 0
        self._last_workspace_id: str | None = None
        self._last_task_completed_at: float | None = None

        self._tasks: dict[str, _TaskEntry] = {}
        self._terminal_states: OrderedDict[str, str] = OrderedDict()
        self._waiting_queue: deque[str] = deque()
        self._ready_staging: deque[str] = deque()
        self._pending_deps: dict[str, set[str]] = {}
        self._dependents: dict[str, set[str]] = {}

        self.stats = SchedulerStats(safety_margin_bytes=self._memory_budget.safety_margin_bytes)
        self._worker = threading.Thread(
            target=self._worker_loop, name="locally-scheduler", daemon=True
        )
        self._worker.start()

    @property
    def waiting_count(self) -> int:
        with self._lock:
            return len(self._waiting_queue)

    @property
    def outstanding_count(self) -> int:
        with self._lock:
            return len(self._waiting_queue) + len(self._ready_staging) + len(self._pending_deps)

    @property
    def retained_task_count(self) -> int:
        with self._lock:
            return len(self._tasks) + len(self._terminal_states)

    def _task_state_locked(self, task_id: str) -> str | None:
        ent = self._tasks.get(task_id)
        if ent is not None:
            return ent.state
        return self._terminal_states.get(task_id)

    def _record_terminal_locked(self, task_id: str, state: str) -> None:
        self._tasks.pop(task_id, None)
        self._terminal_states[task_id] = state
        self._terminal_states.move_to_end(task_id)
        while len(self._terminal_states) > self._max_retained_history:
            self._terminal_states.popitem(last=False)

    def _promote_staged_ready_locked(self) -> None:
        now = time.monotonic()
        while self._ready_staging and len(self._waiting_queue) < self._max_waiting:
            tid = self._ready_staging.popleft()
            ent = self._tasks.get(tid)
            if ent is None or ent.cancel_requested or ent.state != "pending":
                continue
            ent.state = "queued"
            ent.enqueued_at = now
            self._waiting_queue.append(tid)

    def ensure_loaded(self) -> RuntimeInfo:
        """Load the single embedded model once per healthy scheduler session."""
        with self._lock:
            if self._closed:
                raise LocallyError("Scheduler has been closed.")
            if self._unavailable:
                raise EngineUnavailableError(
                    "Engine marked unavailable after unconfirmed native cancellation; start a fresh process."
                )
            if self._runtime_info is None:
                info = self._backend.load(self._config)
                self._runtime_info = info
                self.stats.load_count += 1
                self.stats.active_n_ctx = info.effective_n_ctx
            return self._runtime_info

    def _validate_task_batch_dag(self, specs: Sequence[ScheduledTaskSpec]) -> None:
        batch_ids = {s.task_id for s in specs}
        if len(batch_ids) != len(specs):
            raise DependencyError("Duplicate task_id in submitted batch.")

        with self._lock:
            existing_ids = set(self._tasks.keys()) | set(self._terminal_states.keys())
            active_adj = {tid: ent.spec.dependency_ids for tid, ent in self._tasks.items()}

        known_ids = existing_ids | batch_ids
        for s in specs:
            if s.task_id in existing_ids:
                raise DependencyError(f"Task ID {s.task_id!r} already exists in scheduler.")
            for dep in s.dependency_ids:
                if dep not in known_ids:
                    raise DependencyError(
                        f"Task {s.task_id!r} references missing dependency {dep!r}."
                    )

        # Detect cycles in the combined dependency graph via 3-color DFS.
        adj: dict[str, tuple[str, ...]] = dict(active_adj)
        for s in specs:
            adj[s.task_id] = s.dependency_ids

        color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done

        def dfs(node: str) -> None:
            color[node] = 1
            for nxt in adj.get(node, ()):
                c = color.get(nxt, 0)
                if c == 1:
                    raise DependencyError(f"Dependency cycle detected involving task {nxt!r}.")
                if c == 0:
                    dfs(nxt)
            color[node] = 2

        for tid in batch_ids:
            if color.get(tid, 0) == 0:
                dfs(tid)

    def _incremental_reservation_for(self, spec: ScheduledTaskSpec) -> int:
        """Incremental per-task memory required once weights and KV slot are already resident."""
        return (
            self._memory_budget.extra_buffers_bytes
            + spec.extra_reservation_bytes
            + self._memory_budget.safety_margin_bytes
        )

    def _reservation_for(self, spec: ScheduledTaskSpec) -> int:
        """Full active-slot reservation (KV + incremental buffers + safety margin)."""
        return self._memory_budget.kv_slot_bytes + self._incremental_reservation_for(spec)

    def _check_static_fit(self, spec: ScheduledTaskSpec) -> None:
        total_needed = self._memory_budget.shared_weights_bytes + self._reservation_for(spec)
        if total_needed > self._memory_budget.idle_machine_limit_bytes:
            raise ResourceLimitError(
                f"Task {spec.task_id!r} requires {total_needed} bytes, exceeding idle machine limit "
                f"{self._memory_budget.idle_machine_limit_bytes} bytes."
            )

    def submit_batch(self, specs: Sequence[ScheduledTaskSpec]) -> dict[str, Future[TaskExecutionResult]]:
        """Validate DAG and submit one or more tasks while atomically enforcing outstanding/ready caps."""
        if not specs:
            return {}
        self._validate_task_batch_dag(specs)
        for s in specs:
            self._check_static_fit(s)

        now = time.monotonic()
        futures: dict[str, Future[TaskExecutionResult]] = {}

        with self._lock:
            if self._closed:
                raise LocallyError("Scheduler is closed.")
            if self._unavailable:
                raise EngineUnavailableError("Engine is unavailable; refusing new submissions.")

            # Atomically check total outstanding capacity (queued + staged-ready + pending deps).
            incoming_non_terminal = 0
            incoming_ready = 0
            for s in specs:
                failed_dep = any(
                    self._task_state_locked(d) in ("failed", "cancelled", "blocked", "runtime_unavailable")
                    for d in s.dependency_ids
                )
                if failed_dep:
                    continue
                incoming_non_terminal += 1
                unresolved = [d for d in s.dependency_ids if self._task_state_locked(d) != "completed"]
                if not unresolved:
                    incoming_ready += 1

            cur_outstanding = (
                len(self._waiting_queue) + len(self._ready_staging) + len(self._pending_deps)
            )
            if cur_outstanding + incoming_non_terminal > self._max_outstanding:
                self.stats.queued_overflow_rejections += 1
                raise QueueFullError(
                    f"Outstanding task capacity ({self._max_outstanding}) exceeded "
                    f"(current={cur_outstanding}, incoming={incoming_non_terminal})."
                )
            if (
                self._max_outstanding == self._max_waiting
                and len(self._waiting_queue) + incoming_ready > self._max_waiting
            ):
                self.stats.queued_overflow_rejections += 1
                raise QueueFullError(
                    f"Waiting queue capacity ({self._max_waiting}) exceeded "
                    f"(current={len(self._waiting_queue)}, incoming_ready={incoming_ready})."
                )

            for s in specs:
                fut: Future[TaskExecutionResult] = Future()
                entry = _TaskEntry(spec=s, future=fut, submitted_at=now)
                self._tasks[s.task_id] = entry
                futures[s.task_id] = fut

                failed_deps = [
                    d
                    for d in s.dependency_ids
                    if self._task_state_locked(d)
                    in ("failed", "cancelled", "blocked", "runtime_unavailable")
                ]
                if failed_deps:
                    entry.state = "blocked"
                    self.stats.blocked_dependent_count += 1
                    fut.set_result(
                        TaskExecutionResult(
                            task_id=s.task_id,
                            workspace_id=s.workspace_id,
                            role=s.role,
                            status="blocked",
                            error=TaskCancelledError(
                                f"Blocked because required predecessor(s) failed: {failed_deps}"
                            ),
                            safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                        )
                    )
                    self._record_terminal_locked(s.task_id, "blocked")
                    continue

                pending = {
                    d
                    for d in s.dependency_ids
                    if self._task_state_locked(d) != "completed"
                }
                if pending:
                    self._pending_deps[s.task_id] = pending
                    for d in pending:
                        self._dependents.setdefault(d, set()).add(s.task_id)
                else:
                    if len(self._waiting_queue) < self._max_waiting:
                        entry.state = "queued"
                        entry.enqueued_at = now
                        self._waiting_queue.append(s.task_id)
                    else:
                        self._ready_staging.append(s.task_id)

            self._cv.notify_all()
        return futures

    def submit(self, spec: ScheduledTaskSpec) -> Future[TaskExecutionResult]:
        return self.submit_batch([spec])[spec.task_id]

    def cancel(self, task_id: str) -> bool:
        """Cancel a queued/pending task immediately, or mark an active task for cancellation."""
        with self._lock:
            entry = self._tasks.get(task_id)
            if entry is None:
                return False
            if entry.state in ("completed", "failed", "cancelled", "blocked"):
                return False
            entry.cancel_requested = True

            if entry.state in ("queued", "pending"):
                if task_id in self._waiting_queue:
                    self._waiting_queue.remove(task_id)
                if task_id in self._ready_staging:
                    self._ready_staging.remove(task_id)
                self._pending_deps.pop(task_id, None)
                entry.state = "cancelled"
                self.stats.cancelled_queued_count += 1
                if not entry.future.done():
                    entry.future.set_result(
                        TaskExecutionResult(
                            task_id=task_id,
                            workspace_id=entry.spec.workspace_id,
                            role=entry.spec.role,
                            status="cancelled",
                            error=TaskCancelledError(f"Task {task_id!r} cancelled while queued."),
                            safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                        )
                    )
                self._block_dependents_locked(task_id)
                self._record_terminal_locked(task_id, "cancelled")
                self._promote_staged_ready_locked()
                self._cv.notify_all()
                return True

            if entry.state == "running":
                self.stats.cancelled_active_count += 1
                # Active task finishes safely on the worker thread before context reset/release.
                return True
            return False

    def _block_dependents_locked(self, failed_task_id: str) -> None:
        stack = list(self._dependents.pop(failed_task_id, ()))
        while stack:
            dep_id = stack.pop()
            ent = self._tasks.get(dep_id)
            if ent is None or ent.state not in ("pending", "queued"):
                continue
            if dep_id in self._waiting_queue:
                self._waiting_queue.remove(dep_id)
            if dep_id in self._ready_staging:
                self._ready_staging.remove(dep_id)
            self._pending_deps.pop(dep_id, None)
            ent.state = "blocked"
            self.stats.blocked_dependent_count += 1
            if not ent.future.done():
                ent.future.set_result(
                    TaskExecutionResult(
                        task_id=dep_id,
                        workspace_id=ent.spec.workspace_id,
                        role=ent.spec.role,
                        status="blocked",
                        error=TaskCancelledError(
                            f"Blocked by failed/cancelled predecessor {failed_task_id!r}."
                        ),
                        safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                    )
                )
            stack.extend(self._dependents.pop(dep_id, ()))
            self._record_terminal_locked(dep_id, "blocked")

    def _release_ready_dependents_locked(self, completed_task_id: str) -> None:
        if self._closed:
            return
        for dep_id in sorted(self._dependents.pop(completed_task_id, ())):
            rem = self._pending_deps.get(dep_id)
            if rem is None:
                continue
            rem.discard(completed_task_id)
            if not rem:
                self._pending_deps.pop(dep_id, None)
                ent = self._tasks.get(dep_id)
                if ent is not None and ent.state == "pending" and not ent.cancel_requested:
                    self._ready_staging.append(dep_id)
        self._promote_staged_ready_locked()

    def _check_dispatch_headroom(self, spec: ScheduledTaskSpec, *, already_loaded: bool) -> int:
        """Check available memory without double-charging already-resident weights or KV cache."""
        incremental = self._incremental_reservation_for(spec)
        required_host = (
            incremental
            if already_loaded
            else (
                self._memory_budget.shared_weights_bytes + self._reservation_for(spec)
                if self._memory_budget.unified_memory
                else self._reservation_for(spec)
            )
        )
        required_gpu = (
            incremental
            if already_loaded
            else self._memory_budget.shared_weights_bytes + self._reservation_for(spec)
        )

        if self._headroom_provider is None:
            return required_host
        snap = self._headroom_provider()
        if snap.sustained_paging:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError("Admission paused due to sustained host paging.")
        if snap.host_available_bytes is not None and snap.host_available_bytes < required_host:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError(
                f"Insufficient host headroom ({snap.host_available_bytes} < {required_host} bytes)."
            )
        if (
            not self._memory_budget.unified_memory
            and snap.gpu_free_bytes is not None
            and snap.gpu_free_bytes < required_gpu
        ):
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError(
                f"Insufficient GPU headroom ({snap.gpu_free_bytes} < {required_gpu} bytes)."
            )
        return required_host

    def _snapshot_under_soft_pressure(self, snap: HeadroomSnapshot) -> bool:
        if snap.sustained_paging:
            return True
        if (
            self._soft_pressure_host_bytes is not None
            and snap.host_available_bytes is not None
            and snap.host_available_bytes < self._soft_pressure_host_bytes
        ):
            return True
        if (
            not self._memory_budget.unified_memory
            and self._soft_pressure_gpu_bytes is not None
            and snap.gpu_free_bytes is not None
            and snap.gpu_free_bytes < self._soft_pressure_gpu_bytes
        ):
            return True
        return False

    def _check_growth_headroom(
        self,
        *,
        current_n_ctx: int,
        target_n_ctx: int,
        spec: ScheduledTaskSpec,
    ) -> None:
        """Refuse context growth when live headroom cannot cover the additional KV bytes.

        Unknown counters stay unknown: a ``None`` GPU or host reading does not become 0
        and does not by itself reject growth. Soft-pressure thresholds, when configured,
        refuse growth while still allowing tasks that fit the current tier.
        """
        if target_n_ctx <= current_n_ctx or self._headroom_provider is None:
            return
        snap = self._headroom_provider()
        if snap.sustained_paging:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError("Context growth paused due to sustained host paging.")
        if self._snapshot_under_soft_pressure(snap):
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError(
                "Context growth refused due to soft memory pressure; "
                f"keeping n_ctx={current_n_ctx}."
            )

        per_tok = 147_456
        if current_n_ctx > 0 and self._memory_budget.kv_slot_bytes > 0:
            per_tok = max(1, self._memory_budget.kv_slot_bytes // current_n_ctx)
        delta_kv = per_tok * (target_n_ctx - current_n_ctx)
        required = (
            delta_kv
            + spec.extra_reservation_bytes
            + self._memory_budget.safety_margin_bytes
        )
        if self._memory_budget.unified_memory:
            if snap.host_available_bytes is not None and snap.host_available_bytes < required:
                self.stats.headroom_pause_count += 1
                raise ResourceLimitError(
                    f"Insufficient host headroom to grow n_ctx {current_n_ctx}->{target_n_ctx} "
                    f"({snap.host_available_bytes} < {required} bytes)."
                )
            return
        if snap.gpu_free_bytes is not None and snap.gpu_free_bytes < required:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError(
                f"Insufficient GPU headroom to grow n_ctx {current_n_ctx}->{target_n_ctx} "
                f"({snap.gpu_free_bytes} < {required} bytes)."
            )

    def _target_ctx_for_tokens(self, prompt_tokens: int, max_new_tokens: int) -> int:
        required = prompt_tokens + max_new_tokens
        if self._context_tiers:
            for tier in self._context_tiers:
                if tier >= required and tier <= self._max_ctx:
                    return tier
            return min(self._max_ctx, self._context_tiers[-1])
        return calculate_context_size(
            prompt_tokens,
            max_new_tokens,
            min_ctx=self._min_ctx,
            max_ctx=self._max_ctx,
        )

    def _apply_context_resize_locked_op(
        self,
        *,
        target_n_ctx: int,
        extra_reservation_bytes: int = 0,
        is_shrink: bool = False,
    ) -> RuntimeInfo:
        """Resize active context (grow or shrink) while holding _engine_op_lock."""
        new_batch = min(self._config.inference.n_batch, target_n_ctx)
        new_ubatch = min(self._config.inference.n_ubatch, new_batch)
        resized_cfg = replace(
            self._config,
            inference=replace(
                self._config.inference,
                n_ctx=target_n_ctx,
                n_batch=new_batch,
                n_ubatch=new_ubatch,
            ),
        )
        resized_budget = MemoryBudget.for_config(
            resized_cfg,
            unified_memory=self._memory_budget.unified_memory,
        )
        if not is_shrink:
            total_needed = (
                resized_budget.shared_weights_bytes
                + resized_budget.kv_slot_bytes
                + resized_budget.extra_buffers_bytes
                + extra_reservation_bytes
                + resized_budget.safety_margin_bytes
            )
            if total_needed > resized_budget.idle_machine_limit_bytes:
                raise ResourceLimitError(
                    f"Growing n_ctx to {target_n_ctx} requires {total_needed} bytes, "
                    f"exceeding limit {resized_budget.idle_machine_limit_bytes}."
                )

        used_in_place = False
        if self._prefer_context_resize:
            try:
                runtime = self._backend.resize_context(target_n_ctx)
                used_in_place = True
            except NotImplementedError:
                used_in_place = False

        if used_in_place:
            with self._lock:
                self._config = resized_cfg
                self._memory_budget = resized_budget
                self._runtime_info = runtime
                self.stats.active_n_ctx = runtime.effective_n_ctx
                self.stats.context_resize_count += 1
                if is_shrink:
                    self.stats.context_shrink_count += 1
                else:
                    self.stats.context_grow_count += 1
                self.stats.last_resize_mode = getattr(self._backend, "last_resize_mode", "context_only")
                self.stats.last_resize_ms = getattr(self._backend, "last_resize_ms", None)
            return runtime

        # Fallback (Option A): safe close & reload on the single worker thread.
        self._backend.close()
        self.stats.close_count += 1
        with self._lock:
            self._config = resized_cfg
            self._memory_budget = resized_budget
            self._runtime_info = None
        runtime = self.ensure_loaded()
        with self._lock:
            self.stats.context_resize_count += 1
            if is_shrink:
                self.stats.context_shrink_count += 1
            else:
                self.stats.context_grow_count += 1
            self.stats.last_resize_mode = "full_reload"
            self.stats.last_resize_ms = runtime.load_ms
            self.stats.active_n_ctx = runtime.effective_n_ctx
        return runtime

    def shrink_context(self, target_n_ctx: int | None = None) -> RuntimeInfo | None:
        """Shrink active KV context down to target_n_ctx (default min_ctx) without reloading weights.

        Safe to call from external callers (e.g., before starting a media/OCR stage).
        Acquires _engine_op_lock so it never overlaps an active generation.
        """
        target = self._min_ctx if target_n_ctx is None else target_n_ctx
        if target < 256:
            raise ValueError("target_n_ctx must be >= 256.")
        with self._engine_op_lock:
            with self._lock:
                if self._closed or self._unavailable or self._runtime_info is None:
                    return None
                current = self._runtime_info.effective_n_ctx
            if target >= current:
                return self._runtime_info
            return self._apply_context_resize_locked_op(
                target_n_ctx=target,
                is_shrink=True,
            )

    def _should_auto_shrink_when_idle(self) -> bool:
        if not self._dynamic_ctx_sizing:
            return False
        with self._lock:
            if (
                self._closed
                or self._unavailable
                or self._runtime_info is None
                or self._waiting_queue
                or self._active_count > 0
            ):
                return False
            current_ctx = self._runtime_info.effective_n_ctx
            last_done = self._last_task_completed_at
        if current_ctx <= self._min_ctx:
            return False

        # Trigger A: Idle cooldown elapsed since last completed task.
        if (
            self._idle_shrink_seconds is not None
            and last_done is not None
            and (time.monotonic() - last_done) >= self._idle_shrink_seconds
        ):
            return True

        # Trigger B: Soft memory pressure reported by live headroom_provider.
        if self._headroom_provider is not None and (
            self._soft_pressure_host_bytes is not None
            or self._soft_pressure_gpu_bytes is not None
        ):
            try:
                snap = self._headroom_provider()
            except Exception:
                return False
            if self._snapshot_under_soft_pressure(snap):
                return True
        return False

    def _worker_loop(self) -> None:
        while True:
            should_shrink = False
            with self._lock:
                self._promote_staged_ready_locked()
                while not self._waiting_queue and not self._closed:
                    self._cv.wait(timeout=0.05)
                    self._promote_staged_ready_locked()
                    if not self._waiting_queue and not self._closed:
                        should_shrink = self._should_auto_shrink_when_idle()
                        if should_shrink:
                            break
                if should_shrink and not self._waiting_queue and not self._closed:
                    pass
                elif self._closed and not self._waiting_queue:
                    return
                elif not self._waiting_queue:
                    continue
                else:
                    task_id = self._waiting_queue.popleft()
                    should_shrink = False
            if should_shrink:
                try:
                    self.shrink_context(self._min_ctx)
                except Exception:
                    pass
                continue
            with self._lock:
                self._promote_staged_ready_locked()
                entry = self._tasks.get(task_id)
                if entry is None or entry.cancel_requested or entry.state != "queued":
                    continue

                if self._unavailable:
                    entry.state = "runtime_unavailable"
                    if not entry.future.done():
                        entry.future.set_result(
                            TaskExecutionResult(
                                task_id=task_id,
                                workspace_id=entry.spec.workspace_id,
                                role=entry.spec.role,
                                status="runtime_unavailable",
                                error=EngineUnavailableError(
                                    "Engine unavailable due to prior unconfirmed native cancellation."
                                ),
                                safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                            )
                        )
                    self._block_dependents_locked(task_id)
                    self._record_terminal_locked(task_id, "runtime_unavailable")
                    continue

                now = time.monotonic()
                queue_wait_ms = (
                    (now - entry.enqueued_at) * 1000.0 if entry.enqueued_at is not None else 0.0
                )
                if entry.spec.deadline_monotonic is not None and now >= entry.spec.deadline_monotonic:
                    entry.state = "cancelled"
                    if not entry.future.done():
                        entry.future.set_result(
                            TaskExecutionResult(
                                task_id=task_id,
                                workspace_id=entry.spec.workspace_id,
                                role=entry.spec.role,
                                status="cancelled",
                                error=GenerationTimeoutError(f"Task {task_id!r} expired before dispatch."),
                                queue_wait_ms=round(queue_wait_ms, 3),
                                safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                            )
                        )
                    self._block_dependents_locked(task_id)
                    self._record_terminal_locked(task_id, "cancelled")
                    continue

                entry.state = "running"
                self._active_count += 1
                self._active_task_id = task_id
                if self._active_count > self.stats.max_simultaneous_active:
                    self.stats.max_simultaneous_active = self._active_count
                already_loaded = self._runtime_info is not None
                reservation = (
                    self._incremental_reservation_for(entry.spec)
                    if already_loaded
                    else self._reservation_for(entry.spec)
                )
                self._active_reservation_bytes = reservation

            # Execute outside the scheduler lock so submissions & queued cancellations remain responsive,
            # while _engine_op_lock serializes backend calls against explicit shrink_context().
            exec_start = time.monotonic()
            result: TaskExecutionResult
            try:
                with self._engine_op_lock:
                    reservation = self._check_dispatch_headroom(entry.spec, already_loaded=already_loaded)
                    runtime = self.ensure_loaded()

                    # Exact pre-dispatch token budget check (prompt + max_new_tokens <= effective_n_ctx).
                    prompt_tokens = self._backend.count_tokens(entry.spec.messages)
                    required_tokens = prompt_tokens + entry.spec.max_new_tokens
                    if required_tokens > runtime.effective_n_ctx:
                        if self._dynamic_ctx_sizing:
                            needed_ctx = self._target_ctx_for_tokens(
                                prompt_tokens,
                                entry.spec.max_new_tokens,
                            )
                            if needed_ctx > runtime.effective_n_ctx:
                                self._check_growth_headroom(
                                    current_n_ctx=runtime.effective_n_ctx,
                                    target_n_ctx=needed_ctx,
                                    spec=entry.spec,
                                )
                                runtime = self._apply_context_resize_locked_op(
                                    target_n_ctx=needed_ctx,
                                    extra_reservation_bytes=entry.spec.extra_reservation_bytes,
                                    is_shrink=False,
                                )
                        if required_tokens > runtime.effective_n_ctx:
                            raise ContextOverflowError(
                                f"Task {task_id!r} requires {required_tokens} tokens "
                                f"({prompt_tokens} prompt + {entry.spec.max_new_tokens} output), "
                                f"exceeding effective n_ctx={runtime.effective_n_ctx}.",
                                details={
                                    "prompt_tokens": prompt_tokens,
                                    "max_new_tokens": entry.spec.max_new_tokens,
                                    "effective_n_ctx": runtime.effective_n_ctx,
                                },
                            )

                    # Always reset sequence / KV cache state between tasks to guarantee isolation.
                    effective_timeout = entry.spec.timeout_seconds
                    if entry.spec.deadline_monotonic is not None:
                        rem = max(0.001, entry.spec.deadline_monotonic - time.monotonic())
                        effective_timeout = min(effective_timeout, rem) if effective_timeout is not None else rem

                    req = GenerationRequest(
                        messages=list(entry.spec.messages),
                        max_new_tokens=entry.spec.max_new_tokens,
                        temperature=entry.spec.temperature,
                        seed=entry.spec.seed,
                        gbnf_grammar=entry.spec.gbnf_grammar,
                        reset_kv_cache=True,
                        timeout_seconds=effective_timeout,
                    )
                    self.stats.reset_count += 1
                    self.stats.generate_count += 1
                    reply = self._backend.generate(req)
                exec_ms = (time.monotonic() - exec_start) * 1000.0

                if entry.cancel_requested:
                    result = TaskExecutionResult(
                        task_id=task_id,
                        workspace_id=entry.spec.workspace_id,
                        role=entry.spec.role,
                        status="cancelled",
                        reply=None,
                        error=TaskCancelledError(
                            f"Task {task_id!r} cancelled during execution; output discarded after safe stop."
                        ),
                        queue_wait_ms=round(queue_wait_ms, 3),
                        execution_ms=round(exec_ms, 3),
                        reservation_bytes=reservation,
                        safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                    )
                else:
                    result = TaskExecutionResult(
                        task_id=task_id,
                        workspace_id=entry.spec.workspace_id,
                        role=entry.spec.role,
                        status="completed",
                        reply=reply,
                        queue_wait_ms=round(queue_wait_ms, 3),
                        execution_ms=round(exec_ms, 3),
                        reservation_bytes=reservation,
                        safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                    )
            except GenerationTimeoutError as exc:
                exec_ms = (time.monotonic() - exec_start) * 1000.0
                self.stats.timeout_count += 1
                unresolved = bool(exc.details.get("unresolved_cancellation", False))
                if unresolved:
                    with self._lock:
                        self._unavailable = True
                        self.stats.runtime_unavailable = True
                result = TaskExecutionResult(
                    task_id=task_id,
                    workspace_id=entry.spec.workspace_id,
                    role=entry.spec.role,
                    status="runtime_unavailable" if unresolved else "failed",
                    error=EngineUnavailableError(str(exc)) if unresolved else exc,
                    queue_wait_ms=round(queue_wait_ms, 3),
                    execution_ms=round(exec_ms, 3),
                    reservation_bytes=reservation,
                    safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                )
            except Exception as exc:
                exec_ms = (time.monotonic() - exec_start) * 1000.0
                result = TaskExecutionResult(
                    task_id=task_id,
                    workspace_id=entry.spec.workspace_id,
                    role=entry.spec.role,
                    status="failed",
                    error=exc,
                    queue_wait_ms=round(queue_wait_ms, 3),
                    execution_ms=round(exec_ms, 3),
                    reservation_bytes=reservation,
                    safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                )
            finally:
                with self._lock:
                    self._active_count -= 1
                    self._active_task_id = None
                    self._active_reservation_bytes = 0
                    self._last_workspace_id = entry.spec.workspace_id
                    self._last_task_completed_at = time.monotonic()

            with self._lock:
                entry.state = result.status
                if not entry.future.done():
                    entry.future.set_result(result)
                if result.status == "completed":
                    self._release_ready_dependents_locked(task_id)
                else:
                    self._block_dependents_locked(task_id)
                self._record_terminal_locked(task_id, result.status)
                self._cv.notify_all()

    def close(self, *, timeout: float = 10.0) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._active_task_id is not None:
                active_ent = self._tasks.get(self._active_task_id)
                if active_ent is not None:
                    active_ent.cancel_requested = True

            # Resolve EVERY non-running task (queued, staged-ready, and pending dependents) cleanly.
            to_cancel = [
                (tid, ent)
                for tid, ent in list(self._tasks.items())
                if ent.state in ("queued", "pending")
            ]
            for tid, ent in to_cancel:
                ent.state = "cancelled"
                if not ent.future.done():
                    ent.future.set_result(
                        TaskExecutionResult(
                            task_id=tid,
                            workspace_id=ent.spec.workspace_id,
                            role=ent.spec.role,
                            status="cancelled",
                            error=TaskCancelledError("Scheduler closed before dispatch."),
                            safety_margin_bytes=self._memory_budget.safety_margin_bytes,
                        )
                    )
                self._record_terminal_locked(tid, "cancelled")

            self._waiting_queue.clear()
            self._ready_staging.clear()
            self._pending_deps.clear()
            self._dependents.clear()
            self._cv.notify_all()

        self._worker.join(timeout=timeout)
        if self._worker.is_alive():
            # Never free native engine state while the worker thread is still running inside backend!
            with self._lock:
                self._unavailable = True
                self.stats.runtime_unavailable = True
            return

        if not self._unavailable:
            self._backend.close()
            self.stats.close_count += 1
