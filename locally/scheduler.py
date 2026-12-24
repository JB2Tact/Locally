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

import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from locally.config import AppConfig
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
    kv_slot_bytes: int = 300_000_000
    extra_buffers_bytes: int = 128_000_000
    safety_margin_bytes: int = 512_000_000
    idle_machine_limit_bytes: int = 12_000_000_000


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
        memory_budget: MemoryBudget | None = None,
        headroom_provider: Callable[[], HeadroomSnapshot] | None = None,
    ) -> None:
        if max_waiting < 1:
            raise ValueError("max_waiting must be >= 1.")
        self._backend = backend
        self._config = config
        self._max_waiting = max_waiting
        self._memory_budget = memory_budget or MemoryBudget()
        self._headroom_provider = headroom_provider

        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._runtime_info: RuntimeInfo | None = None
        self._closed = False
        self._unavailable = False
        self._active_count = 0
        self._active_task_id: str | None = None
        self._active_reservation_bytes = 0
        self._last_workspace_id: str | None = None

        self._tasks: dict[str, _TaskEntry] = {}
        self._waiting_queue: deque[str] = deque()
        self._pending_deps: dict[str, set[str]] = {}
        self._dependents: dict[str, set[str]] = {}

        self.stats = SchedulerStats(safety_margin_bytes=self._memory_budget.safety_margin_bytes)
        self._worker = threading.Thread(
            target=self._worker_loop, name="locally-scheduler", daemon=True
        )
        self._worker.start()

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
            return self._runtime_info

    def _validate_task_batch_dag(self, specs: Sequence[ScheduledTaskSpec]) -> None:
        batch_ids = {s.task_id for s in specs}
        if len(batch_ids) != len(specs):
            raise DependencyError("Duplicate task_id in submitted batch.")

        with self._lock:
            existing_ids = set(self._tasks.keys())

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
        adj: dict[str, tuple[str, ...]] = {}
        with self._lock:
            for tid, ent in self._tasks.items():
                adj[tid] = ent.spec.dependency_ids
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

    def _reservation_for(self, spec: ScheduledTaskSpec) -> int:
        # Charge shared weights and active KV space once per active slot, plus task extra & safety margin.
        return (
            self._memory_budget.kv_slot_bytes
            + self._memory_budget.extra_buffers_bytes
            + spec.extra_reservation_bytes
            + self._memory_budget.safety_margin_bytes
        )

    def _check_static_fit(self, spec: ScheduledTaskSpec) -> None:
        total_needed = self._memory_budget.shared_weights_bytes + self._reservation_for(spec)
        if total_needed > self._memory_budget.idle_machine_limit_bytes:
            raise ResourceLimitError(
                f"Task {spec.task_id!r} requires {total_needed} bytes, exceeding idle machine limit "
                f"{self._memory_budget.idle_machine_limit_bytes} bytes."
            )

    def submit_batch(self, specs: Sequence[ScheduledTaskSpec]) -> dict[str, Future[TaskExecutionResult]]:
        """Validate DAG and submit one or more tasks. Enqueues only ready tasks."""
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

            # Count how many of these specs will immediately enter the waiting queue.
            ready_now: list[ScheduledTaskSpec] = []
            for s in specs:
                unresolved = [
                    d
                    for d in s.dependency_ids
                    if d not in self._tasks or self._tasks[d].state != "completed"
                ]
                failed_dep = any(
                    d in self._tasks
                    and self._tasks[d].state in ("failed", "cancelled", "blocked", "runtime_unavailable")
                    for d in s.dependency_ids
                )
                if not unresolved and not failed_dep:
                    ready_now.append(s)

            if len(self._waiting_queue) + len(ready_now) > self._max_waiting:
                self.stats.queued_overflow_rejections += 1
                raise QueueFullError(
                    f"Waiting queue capacity ({self._max_waiting}) exceeded "
                    f"(current={len(self._waiting_queue)}, incoming_ready={len(ready_now)})."
                )

            for s in specs:
                fut: Future[TaskExecutionResult] = Future()
                entry = _TaskEntry(spec=s, future=fut, submitted_at=now)
                self._tasks[s.task_id] = entry
                futures[s.task_id] = fut

                failed_deps = [
                    d
                    for d in s.dependency_ids
                    if d in self._tasks
                    and self._tasks[d].state in ("failed", "cancelled", "blocked", "runtime_unavailable")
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
                    continue

                pending = {
                    d
                    for d in s.dependency_ids
                    if d not in self._tasks or self._tasks[d].state != "completed"
                }
                if pending:
                    self._pending_deps[s.task_id] = pending
                    for d in pending:
                        self._dependents.setdefault(d, set()).add(s.task_id)
                else:
                    entry.state = "queued"
                    entry.enqueued_at = now
                    self._waiting_queue.append(s.task_id)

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
                self._pending_deps.pop(task_id, None)
                entry.state = "cancelled"
                self.stats.cancelled_queued_count += 1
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
            self._pending_deps.pop(dep_id, None)
            ent.state = "blocked"
            self.stats.blocked_dependent_count += 1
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

    def _release_ready_dependents_locked(self, completed_task_id: str) -> None:
        now = time.monotonic()
        for dep_id in list(self._dependents.pop(completed_task_id, ())):
            rem = self._pending_deps.get(dep_id)
            if rem is None:
                continue
            rem.discard(completed_task_id)
            if not rem:
                self._pending_deps.pop(dep_id, None)
                ent = self._tasks[dep_id]
                if ent.state == "pending" and not ent.cancel_requested:
                    ent.state = "queued"
                    ent.enqueued_at = now
                    self._waiting_queue.append(dep_id)

    def _check_dispatch_headroom(self, reservation_bytes: int) -> None:
        if self._headroom_provider is None:
            return
        snap = self._headroom_provider()
        if snap.sustained_paging:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError("Admission paused due to sustained host paging.")
        # Require both host and GPU headroom when known; reject if below reservation + safety margin.
        if snap.host_available_bytes is not None and snap.host_available_bytes < reservation_bytes:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError(
                f"Insufficient host headroom ({snap.host_available_bytes} < {reservation_bytes} bytes)."
            )
        if snap.gpu_free_bytes is not None and snap.gpu_free_bytes < reservation_bytes:
            self.stats.headroom_pause_count += 1
            raise ResourceLimitError(
                f"Insufficient GPU headroom ({snap.gpu_free_bytes} < {reservation_bytes} bytes)."
            )

    def _worker_loop(self) -> None:
        while True:
            with self._lock:
                while not self._waiting_queue and not self._closed:
                    self._cv.wait(timeout=0.05)
                if self._closed and not self._waiting_queue:
                    return
                if not self._waiting_queue:
                    continue
                task_id = self._waiting_queue.popleft()
                entry = self._tasks[task_id]
                if entry.cancel_requested or entry.state != "queued":
                    continue

                if self._unavailable:
                    entry.state = "failed"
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
                    continue

                now = time.monotonic()
                queue_wait_ms = (
                    (now - entry.enqueued_at) * 1000.0 if entry.enqueued_at is not None else 0.0
                )
                if entry.spec.deadline_monotonic is not None and now >= entry.spec.deadline_monotonic:
                    entry.state = "cancelled"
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
                    continue

                entry.state = "running"
                self._active_count += 1
                self._active_task_id = task_id
                if self._active_count > self.stats.max_simultaneous_active:
                    self.stats.max_simultaneous_active = self._active_count
                reservation = self._reservation_for(entry.spec)
                self._active_reservation_bytes = reservation

            # Execute outside the scheduler lock so submissions & queued cancellations remain responsive,
            # while only this single worker thread ever drives backend.generate().
            exec_start = time.monotonic()
            result: TaskExecutionResult
            try:
                self._check_dispatch_headroom(reservation)
                runtime = self.ensure_loaded()

                # Exact pre-dispatch token budget check (prompt + max_new_tokens <= effective_n_ctx).
                prompt_tokens = self._backend.count_tokens(entry.spec.messages)
                required_tokens = prompt_tokens + entry.spec.max_new_tokens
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

            with self._lock:
                entry.state = result.status
                entry.future.set_result(result)
                if result.status == "completed":
                    self._release_ready_dependents_locked(task_id)
                else:
                    self._block_dependents_locked(task_id)
                self._cv.notify_all()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # Cancel any remaining queued or pending tasks cleanly.
            for tid in list(self._waiting_queue):
                ent = self._tasks[tid]
                if ent.state == "queued":
                    ent.state = "cancelled"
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
            self._waiting_queue.clear()
            self._cv.notify_all()

        self._worker.join(timeout=10.0)
        if not self._unavailable:
            self._backend.close()
            self.stats.close_count += 1
