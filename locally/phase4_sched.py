"""Phase 4 Section 3 scheduling, logical-role, soak, and alternating P0/P1 benchmark harness.

Implements the five memory and scheduling experiments from `docs/PHASE_4.md` Section 3:
1. `idle`  — Alternate P0 (n_ctx=4096) and P1 (n_ctx=2048) for >= 3 rounds on identical inputs.
2. `queue` — Fixed-workload queue scaling across depths (1, 2, 5, 10) + burst backpressure check.
3. `roles` — 1, 2, 5, 10 distinct logical role records on one shared model (bytes/role + isolation).
4. `soak`  — 100+ bounded-queue tasks tracking RSS drift, retained history, open FDs, and stop limits.
5. `scale` — 50 and 100 simulated logical role records on one active slot (fairness + backpressure).
"""

from __future__ import annotations

import dataclasses
import json
import os
import statistics
import time
import tracemalloc
import uuid
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from locally.config import (
    AppConfig,
    build_fake_config,
    load_config,
    select_hardware_config_path,
)
from locally.inference.base import ChatMessage, InferenceBackend
from locally.inference.embedded import EmbeddedLlamaBackend
from locally.inference.fake import FakeBackend
from locally.metrics import (
    ResourceSampler,
    build_reproducibility_metadata,
    sample_host_memory,
)
from locally.offline_guard import block_python_network
from locally.phase2_live import LIVE_GROUP_GRAMMAR, LIVE_PLANNER_GROUP_PROMPT
from locally.scheduler import (
    InferenceScheduler,
    QueueFullError,
    ScheduledTaskSpec,
    TaskExecutionResult,
)

ALL_SCHED_EXPERIMENTS: tuple[str, ...] = ("idle", "queue", "roles", "soak", "scale")


@dataclass(frozen=True)
class StopConditions:
    """Pre-registered safety stop conditions for Phase 4 scheduling/soak experiments."""

    max_swap_growth_bytes: int = 536_870_912  # 512 MiB
    max_queue_wait_ms: float = 60_000.0
    max_fd_growth: int = 64
    stop_on_isolation_failure: bool = True


@dataclass(frozen=True)
class LogicalRoleRecord:
    """Compact typed record representing an isolated logical role (zero model/KV copies)."""

    role_id: str
    workspace_id: str
    expected_group: Literal["Region", "Product"]
    canary_token: str
    token_budget: int
    system_prompt: str


def jains_fairness_index(counts: Sequence[int | float]) -> float:
    """Compute Jain's fairness index in (0, 1]; 1.0 indicates perfectly equal service."""
    vals = [float(x) for x in counts]
    n = len(vals)
    if n == 0:
        return 1.0
    total = sum(vals)
    sq_total = sum(x * x for x in vals)
    if sq_total <= 0.0:
        return 1.0
    return (total * total) / (n * sq_total)


def count_open_fds() -> int | None:
    """Count open file descriptors / handles for the current process."""
    try:
        import psutil  # type: ignore[import-not-found]

        proc = psutil.Process(os.getpid())
        if hasattr(proc, "num_fds"):
            return int(proc.num_fds())
        if hasattr(proc, "num_handles"):
            return int(proc.num_handles())
    except Exception:
        pass
    if os.path.isdir("/dev/fd"):
        try:
            return len(os.listdir("/dev/fd"))
        except OSError:
            return None
    return None


def _current_rss_bytes() -> int | None:
    snap = sample_host_memory()
    return snap.total_process_rss_bytes if snap.total_process_rss_bytes is not None else snap.rss_bytes


def _override_n_ctx(cfg: AppConfig, n_ctx: int) -> AppConfig:
    return dataclasses.replace(
        cfg,
        inference=dataclasses.replace(cfg.inference, n_ctx=n_ctx),
    )


def _make_role_prompt(role: LogicalRoleRecord, *, mode: Literal["fake", "live"], seq: int) -> str:
    if mode == "live":
        return (
            f"Request: Prepare weekly report #{seq} grouped by {role.expected_group}.\n"
            f"Notes:\n- Summarize all rows by {role.expected_group} only."
        )
    return (
        f"Request: {role.canary_token} weekly report #{seq} by {role.expected_group}.\n"
        f"Notes:\n- Group by {role.expected_group}."
    )


def _check_isolation_response(
    role: LogicalRoleRecord,
    result: TaskExecutionResult,
    *,
    mode: Literal["fake", "live"],
) -> bool:
    if result.status != "completed" or result.reply is None:
        return False
    try:
        obj = json.loads(result.reply.text)
    except Exception:
        return False
    if obj.get("group") != role.expected_group:
        return False
    if mode == "fake" and "marker" in obj and obj.get("marker") != role.canary_token:
        return False
    return True


def _build_backend(
    *,
    mode: Literal["fake", "live"],
    backend_factory: Callable[[], InferenceBackend] | None,
) -> InferenceBackend:
    if mode == "live":
        return EmbeddedLlamaBackend()
    if backend_factory is not None:
        return backend_factory()
    return FakeBackend(responder=_default_scale_responder, delay_seconds=0.0005)


def _default_scale_responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    usr = messages[-1].content
    marker = "default"
    for tok in usr.split():
        if tok.startswith("ROLE_TOKEN_"):
            marker = tok.strip(".,;:")
            break
    grp = "Product" if ("Product" in usr or "product" in usr) else "Region"
    return json.dumps({"group": grp, "quote": grp, "marker": marker}), "stop"


def _make_task_spec(
    *,
    task_id: str,
    role: LogicalRoleRecord,
    mode: Literal["fake", "live"],
    seq: int,
) -> ScheduledTaskSpec:
    return ScheduledTaskSpec(
        task_id=task_id,
        workspace_id=role.workspace_id,
        role=role.role_id,
        messages=(
            ChatMessage(role="system", content=role.system_prompt),
            ChatMessage(role="user", content=_make_role_prompt(role, mode=mode, seq=seq)),
        ),
        max_new_tokens=48,
        temperature=0.0,
        seed=42,
        gbnf_grammar=LIVE_GROUP_GRAMMAR if mode == "live" else None,
    )


def _run_idle_alternating_experiment(
    *,
    base_cfg: AppConfig,
    mode: Literal["fake", "live"],
    rounds: int,
    warm_requests: int,
    backend_factory: Callable[[], InferenceBackend] | None,
    stop_conditions: StopConditions,
) -> tuple[dict[str, Any], str | None]:
    """Experiment 1: Alternate P0 (n_ctx=4096) and P1 (n_ctx=2048) for >= 3 rounds."""
    profiles = (("P0", 4096), ("P1", 2048))
    role = LogicalRoleRecord(
        role_id="idle_probe",
        workspace_id="ws-idle",
        expected_group="Region",
        canary_token="ROLE_TOKEN_IDLE",
        token_budget=256,
        system_prompt=LIVE_PLANNER_GROUP_PROMPT,
    )
    poll_gpu = mode == "live" and base_cfg.model.accelerator == "cuda"
    sessions: list[dict[str, Any]] = []
    stop_reason: str | None = None

    for rnd in range(1, rounds + 1):
        for prof_id, n_ctx in profiles:
            cfg = _override_n_ctx(base_cfg, n_ctx)
            sampler = ResourceSampler(interval_ms=100, poll_gpu=poll_gpu, gpu_poll_every_n=5)
            sampler.start(f"idle_r{rnd}_{prof_id}_start")
            backend = _build_backend(mode=mode, backend_factory=backend_factory)
            sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=4)
            t_load0 = time.perf_counter()
            first_ms = 0.0
            warm_ms: list[float] = []
            try:
                sched.ensure_loaded()
                load_ms = (time.perf_counter() - t_load0) * 1000.0
                sampler.mark(f"idle_r{rnd}_{prof_id}_loaded")

                t_first0 = time.perf_counter()
                r0 = sched.submit(
                    _make_task_spec(task_id=f"idle-r{rnd}-{prof_id}-first", role=role, mode=mode, seq=0)
                ).result()
                first_ms = (time.perf_counter() - t_first0) * 1000.0
                if r0.status != "completed":
                    stop_reason = f"Idle session {prof_id} round {rnd} failed first request: {r0.status}"

                for w in range(1, warm_requests + 1):
                    tw0 = time.perf_counter()
                    rw = sched.submit(
                        _make_task_spec(task_id=f"idle-r{rnd}-{prof_id}-w{w}", role=role, mode=mode, seq=w)
                    ).result()
                    warm_ms.append((time.perf_counter() - tw0) * 1000.0)
                    if rw.status != "completed":
                        stop_reason = f"Idle session {prof_id} round {rnd} warm {w} failed: {rw.status}"
            finally:
                sched.close()

            sampler.stop(f"idle_r{rnd}_{prof_id}_closed")
            mem = sampler.summarize()
            post_close_rss = (
                mem.get("stage_snapshots", {})
                .get(f"idle_r{rnd}_{prof_id}_closed", {})
                .get("rss_bytes")
            )
            swap_growth: int | None = mem.get("swap_growth_bytes")
            sessions.append(
                {
                    "round": rnd,
                    "profile": prof_id,
                    "n_ctx": n_ctx,
                    "load_ms": round(load_ms, 2),
                    "first_request_ms": round(first_ms, 2),
                    "warm_median_ms": round(statistics.median(warm_ms), 2) if warm_ms else 0.0,
                    "warm_max_ms": round(max(warm_ms), 2) if warm_ms else 0.0,
                    "peak_rss_bytes": mem.get("peak_process_rss_bytes"),
                    "post_close_rss_bytes": post_close_rss,
                    "swap_growth_bytes": swap_growth,
                }
            )
            if swap_growth is not None and swap_growth > stop_conditions.max_swap_growth_bytes:
                stop_reason = (
                    f"Swap growth {swap_growth} bytes exceeded limit "
                    f"{stop_conditions.max_swap_growth_bytes} during idle {prof_id} round {rnd}."
                )
            if stop_reason is not None:
                break
        if stop_reason is not None:
            break

    by_profile: dict[str, Any] = {}
    for prof_id, _ in profiles:
        p_rows = [s for s in sessions if s["profile"] == prof_id]
        if p_rows:
            peaks = [r["peak_rss_bytes"] for r in p_rows if r["peak_rss_bytes"] is not None]
            by_profile[prof_id] = {
                "sessions": len(p_rows),
                "median_load_ms": round(statistics.median(r["load_ms"] for r in p_rows), 2),
                "median_first_request_ms": round(
                    statistics.median(r["first_request_ms"] for r in p_rows), 2
                ),
                "median_warm_ms": round(statistics.median(r["warm_median_ms"] for r in p_rows), 2),
                "max_peak_rss_bytes": max(peaks) if peaks else None,
            }

    return {"rounds": rounds, "warm_requests_per_session": warm_requests, "sessions": sessions, "by_profile": by_profile}, stop_reason


def _run_queue_scaling_experiment(
    *,
    base_cfg: AppConfig,
    mode: Literal["fake", "live"],
    depths: Sequence[int],
    total_tasks: int,
    backend_factory: Callable[[], InferenceBackend] | None,
    stop_conditions: StopConditions,
) -> tuple[dict[str, Any], str | None]:
    """Experiment 2: Fixed total workload across queue depths (1, 2, 5, 10) + burst overflow test."""
    cfg = _override_n_ctx(base_cfg, 2048)
    poll_gpu = mode == "live" and cfg.model.accelerator == "cuda"
    depth_rows: list[dict[str, Any]] = []
    stop_reason: str | None = None

    backend = _build_backend(mode=mode, backend_factory=backend_factory)
    sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=max(max(depths), 10), max_retained_history=64)
    sampler = ResourceSampler(interval_ms=100, poll_gpu=poll_gpu, gpu_poll_every_n=5)
    sampler.start("queue_scaling_start")
    try:
        sched.ensure_loaded()
        for depth in depths:
            sampler.mark(f"queue_depth_{depth}")
            waits: list[float] = []
            completed = 0
            failures = 0
            t0 = time.perf_counter()
            submitted = 0
            while submitted < total_tasks:
                batch_sz = min(depth, total_tasks - submitted)
                futs: list[tuple[LogicalRoleRecord, Future[TaskExecutionResult]]] = []
                for j in range(batch_sz):
                    seq = submitted + j
                    grp: Literal["Region", "Product"] = "Region" if seq % 2 == 0 else "Product"
                    role = LogicalRoleRecord(
                        role_id=f"q_role_{seq % depth}",
                        workspace_id=f"ws-q-{seq % depth}",
                        expected_group=grp,
                        canary_token=f"ROLE_TOKEN_Q{seq}",
                        token_budget=256,
                        system_prompt=LIVE_PLANNER_GROUP_PROMPT,
                    )
                    futs.append(
                        (
                            role,
                            sched.submit(
                                _make_task_spec(
                                    task_id=f"q-d{depth}-t{seq}", role=role, mode=mode, seq=seq
                                )
                            ),
                        )
                    )
                for role, fut in futs:
                    res = fut.result()
                    waits.append(res.queue_wait_ms)
                    if _check_isolation_response(role, res, mode=mode):
                        completed += 1
                    else:
                        failures += 1
                submitted += batch_sz
            wall_ms = (time.perf_counter() - t0) * 1000.0
            max_wait = max(waits) if waits else 0.0
            depth_rows.append(
                {
                    "depth": depth,
                    "total_tasks": total_tasks,
                    "completed": completed,
                    "failures": failures,
                    "wall_ms": round(wall_ms, 2),
                    "queue_wait_median_ms": round(statistics.median(waits), 2) if waits else 0.0,
                    "queue_wait_max_ms": round(max_wait, 2),
                    "correct_results_per_min": round(completed / max(wall_ms / 60_000.0, 1e-9), 2),
                    "load_count": sched.stats.load_count,
                    "max_simultaneous_active": sched.stats.max_simultaneous_active,
                    "retained_task_count": sched.retained_task_count,
                }
            )
            if max_wait > stop_conditions.max_queue_wait_ms:
                stop_reason = (
                    f"Queue wait {max_wait:.1f}ms exceeded limit {stop_conditions.max_queue_wait_ms:.1f}ms "
                    f"at depth={depth}."
                )
                break
    finally:
        sched.close()
    sampler.stop("queue_scaling_done")
    mem = sampler.summarize()

    # Dedicated burst overflow test with small bounded queue (max_waiting=3) to prove clean QueueFullError backpressure.
    burst_backend = _build_backend(
        mode="fake" if mode == "fake" else "live",
        backend_factory=(
            (lambda: FakeBackend(responder=_default_scale_responder, delay_seconds=0.015))
            if mode == "fake"
            else backend_factory
        ),
    )
    burst_sched = InferenceScheduler(backend=burst_backend, config=cfg, max_waiting=3, max_outstanding=3)
    burst_completed = 0
    burst_overflows = 0
    try:
        burst_sched.ensure_loaded()
        burst_futs: list[Future[TaskExecutionResult]] = []
        role_b = LogicalRoleRecord(
            role_id="burst",
            workspace_id="ws-burst",
            expected_group="Region",
            canary_token="ROLE_TOKEN_BURST",
            token_budget=256,
            system_prompt=LIVE_PLANNER_GROUP_PROMPT,
        )
        for i in range(10):
            try:
                burst_futs.append(
                    burst_sched.submit(
                        _make_task_spec(task_id=f"burst-{i}", role=role_b, mode=mode, seq=i)
                    )
                )
            except QueueFullError:
                burst_overflows += 1
        for fut in burst_futs:
            res = fut.result()
            if res.status == "completed":
                burst_completed += 1
        burst_max_active = burst_sched.stats.max_simultaneous_active
        burst_stat_overflows = burst_sched.stats.queued_overflow_rejections
    finally:
        burst_sched.close()

    return {
        "depths": depth_rows,
        "burst_overflow": {
            "submitted_attempts": 10,
            "max_waiting": 3,
            "completed": burst_completed,
            "overflow_rejections": max(burst_overflows, burst_stat_overflows),
            "max_simultaneous_active": burst_max_active,
        },
        "peak_rss_bytes": mem.get("peak_process_rss_bytes"),
        "swap_growth_bytes": mem.get("swap_growth_bytes"),
    }, stop_reason


def _run_logical_roles_experiment(
    *,
    base_cfg: AppConfig,
    mode: Literal["fake", "live"],
    role_counts: Sequence[int],
    total_tasks: int,
    backend_factory: Callable[[], InferenceBackend] | None,
    stop_conditions: StopConditions,
) -> tuple[dict[str, Any], str | None]:
    """Experiment 3: 1, 2, 5, 10 distinct logical role records on one shared model."""
    cfg = _override_n_ctx(base_cfg, 2048)
    poll_gpu = mode == "live" and cfg.model.accelerator == "cuda"
    backend = _build_backend(mode=mode, backend_factory=backend_factory)
    sched = InferenceScheduler(backend=backend, config=cfg, max_waiting=10, max_retained_history=64)
    sampler = ResourceSampler(interval_ms=100, poll_gpu=poll_gpu, gpu_poll_every_n=5)
    sampler.start("logical_roles_start")
    runs: list[dict[str, Any]] = []
    stop_reason: str | None = None

    try:
        sched.ensure_loaded()
        for r_count in role_counts:
            sampler.mark(f"roles_{r_count}")
            rss_before = _current_rss_bytes()
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            snap_before = tracemalloc.take_snapshot()

            roles = [
                LogicalRoleRecord(
                    role_id=f"role_{r_count}_{i}",
                    workspace_id=f"ws-role-{r_count}-{i}",
                    expected_group="Region" if i % 2 == 0 else "Product",
                    canary_token=f"ROLE_TOKEN_{r_count}_{i}",
                    token_budget=256,
                    system_prompt=LIVE_PLANNER_GROUP_PROMPT,
                )
                for i in range(r_count)
            ]

            snap_after = tracemalloc.take_snapshot()
            if not was_tracing:
                tracemalloc.stop()
            stats_diff = snap_after.compare_to(snap_before, "lineno")
            alloc_bytes = max(0, sum(s.size_diff for s in stats_diff if s.size_diff > 0))
            bytes_per_role = round(alloc_bytes / max(r_count, 1), 1)
            rss_after_alloc = _current_rss_bytes()

            reset_before = sched.stats.reset_count
            isolation_violations = 0
            completed = 0
            t0 = time.perf_counter()
            for seq in range(total_tasks):
                role = roles[seq % r_count]
                res = sched.submit(
                    _make_task_spec(
                        task_id=f"roles-{r_count}-t{seq}", role=role, mode=mode, seq=seq
                    )
                ).result()
                if _check_isolation_response(role, res, mode=mode):
                    completed += 1
                else:
                    isolation_violations += 1
            wall_ms = (time.perf_counter() - t0) * 1000.0
            reset_delta = sched.stats.reset_count - reset_before

            runs.append(
                {
                    "role_count": r_count,
                    "total_tasks": total_tasks,
                    "completed": completed,
                    "isolation_violations": isolation_violations,
                    "bytes_per_role_record": bytes_per_role,
                    "rss_before_bytes": rss_before,
                    "rss_after_alloc_bytes": rss_after_alloc,
                    "reset_count": reset_delta,
                    "load_count": sched.stats.load_count,
                    "max_simultaneous_active": sched.stats.max_simultaneous_active,
                    "wall_ms": round(wall_ms, 2),
                }
            )
            if isolation_violations > 0 and stop_conditions.stop_on_isolation_failure:
                stop_reason = f"Isolation violation detected ({isolation_violations}) at role_count={r_count}."
                break
    finally:
        sched.close()

    sampler.stop("logical_roles_done")
    mem = sampler.summarize()
    return {
        "runs": runs,
        "peak_rss_bytes": mem.get("peak_process_rss_bytes"),
        "swap_growth_bytes": mem.get("swap_growth_bytes"),
    }, stop_reason


def _run_soak_experiment(
    *,
    base_cfg: AppConfig,
    mode: Literal["fake", "live"],
    soak_tasks: int,
    max_retained_history: int,
    backend_factory: Callable[[], InferenceBackend] | None,
    stop_conditions: StopConditions,
) -> tuple[dict[str, Any], str | None]:
    """Experiment 4: Bounded-queue soak test tracking RSS drift, retained history, open FDs, and stop triggers."""
    cfg = _override_n_ctx(base_cfg, 2048)
    poll_gpu = mode == "live" and cfg.model.accelerator == "cuda"
    backend = _build_backend(mode=mode, backend_factory=backend_factory)
    sched = InferenceScheduler(
        backend=backend,
        config=cfg,
        max_waiting=10,
        max_outstanding=12,
        max_retained_history=max_retained_history,
    )
    sampler = ResourceSampler(interval_ms=200, poll_gpu=poll_gpu, gpu_poll_every_n=5)
    sampler.start("soak_start")

    fds_start: int | None = None
    fds_peak: int | None = None
    completed = 0
    failures = 0
    waits: list[float] = []
    start_warm_rss: int | None = None
    end_floor_rss: int | None = None
    stop_reason: str | None = None
    t0 = time.perf_counter()

    try:
        sched.ensure_loaded()
        start_warm_rss = _current_rss_bytes()
        fds_start = count_open_fds()
        fds_peak = fds_start
        seq = 0
        while seq < soak_tasks:
            wave = min(2, soak_tasks - seq)
            futs: list[tuple[LogicalRoleRecord, Future[TaskExecutionResult]]] = []
            for j in range(wave):
                idx = seq + j
                role = LogicalRoleRecord(
                    role_id=f"soak_r{idx % 5}",
                    workspace_id=f"ws-soak-{idx % 5}",
                    expected_group="Region" if idx % 2 == 0 else "Product",
                    canary_token=f"ROLE_TOKEN_SOAK_{idx}",
                    token_budget=256,
                    system_prompt=LIVE_PLANNER_GROUP_PROMPT,
                )
                futs.append(
                    (
                        role,
                        sched.submit(
                            _make_task_spec(task_id=f"soak-{idx}", role=role, mode=mode, seq=idx)
                        ),
                    )
                )
            for role, fut in futs:
                res = fut.result()
                waits.append(res.queue_wait_ms)
                if _check_isolation_response(role, res, mode=mode):
                    completed += 1
                else:
                    failures += 1
                if res.queue_wait_ms > stop_conditions.max_queue_wait_ms:
                    stop_reason = (
                        f"Queue wait {res.queue_wait_ms:.2f}ms exceeded pre-registered limit "
                        f"{stop_conditions.max_queue_wait_ms:.2f}ms at task {seq}."
                    )
            seq += wave

            cur_fds = count_open_fds()
            if cur_fds is not None and fds_peak is not None:
                fds_peak = max(fds_peak, cur_fds)
                if cur_fds - (fds_start or 0) > stop_conditions.max_fd_growth:
                    stop_reason = (
                        f"Open FD growth {cur_fds - (fds_start or 0)} exceeded limit "
                        f"{stop_conditions.max_fd_growth}."
                    )
            if failures > 0 and stop_conditions.stop_on_isolation_failure:
                stop_reason = f"Soak task isolation/execution failure at seq={seq}."
            if stop_reason is not None:
                break

        end_floor_rss = _current_rss_bytes()
        retained_after = sched.retained_task_count
        load_count = sched.stats.load_count
        max_active = sched.stats.max_simultaneous_active
    finally:
        sched.close()
        close_count = sched.stats.close_count

    wall_ms = (time.perf_counter() - t0) * 1000.0
    fds_end = count_open_fds()
    sampler.stop("soak_done")
    mem = sampler.summarize()
    swap_growth: int | None = mem.get("swap_growth_bytes")
    if stop_reason is None and swap_growth is not None and swap_growth > stop_conditions.max_swap_growth_bytes:
        stop_reason = (
            f"Soak swap growth {swap_growth} bytes exceeded limit "
            f"{stop_conditions.max_swap_growth_bytes}."
        )

    rss_drift = (
        (end_floor_rss - start_warm_rss)
        if (end_floor_rss is not None and start_warm_rss is not None)
        else None
    )
    fd_growth = (
        (fds_end - fds_start) if (fds_end is not None and fds_start is not None) else None
    )

    return {
        "target_tasks": soak_tasks,
        "completed": completed,
        "failures": failures,
        "wall_ms": round(wall_ms, 2),
        "queue_wait_median_ms": round(statistics.median(waits), 2) if waits else 0.0,
        "queue_wait_max_ms": round(max(waits), 2) if waits else 0.0,
        "max_retained_history": max_retained_history,
        "retained_task_count": retained_after,
        "load_count": load_count,
        "max_simultaneous_active": max_active,
        "close_count": close_count,
        "start_warm_rss_bytes": start_warm_rss,
        "end_floor_rss_bytes": end_floor_rss,
        "peak_rss_bytes": mem.get("peak_process_rss_bytes"),
        "rss_drift_bytes": rss_drift,
        "swap_growth_bytes": swap_growth,
        "open_fds_start": fds_start,
        "open_fds_peak": fds_peak,
        "open_fds_end": fds_end,
        "fd_growth": fd_growth,
    }, stop_reason


def _run_scale_simulation(
    *,
    project_root: Path,
    role_counts: Sequence[int],
    max_retained_history: int = 32,
) -> dict[str, Any]:
    """Experiment 5: 50 and 100 simulated logical role records competing for one active slot."""
    cfg = build_fake_config(project_root)
    runs: list[dict[str, Any]] = []

    for r_count in role_counts:
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        snap_before = tracemalloc.take_snapshot()
        roles = [
            LogicalRoleRecord(
                role_id=f"sim_role_{r_count}_{i}",
                workspace_id=f"ws-sim-{r_count}-{i}",
                expected_group="Region" if i % 2 == 0 else "Product",
                canary_token=f"ROLE_TOKEN_SIM_{r_count}_{i}",
                token_budget=256,
                system_prompt=LIVE_PLANNER_GROUP_PROMPT,
            )
            for i in range(r_count)
        ]
        snap_after = tracemalloc.take_snapshot()
        if not was_tracing:
            tracemalloc.stop()
        diff = snap_after.compare_to(snap_before, "lineno")
        bytes_per_role = round(
            max(0, sum(s.size_diff for s in diff if s.size_diff > 0)) / max(r_count, 1), 1
        )

        backend = FakeBackend(responder=_default_scale_responder, delay_seconds=0.0003)
        sched = InferenceScheduler(
            backend=backend,
            config=cfg,
            max_waiting=10,
            max_outstanding=20,
            max_retained_history=max_retained_history,
        )
        per_role_completed = [0] * r_count
        waits: list[float] = []
        backpressure_retries = 0
        isolation_violations = 0
        all_futs: list[tuple[int, LogicalRoleRecord, Future[TaskExecutionResult]]] = []
        t0 = time.perf_counter()

        try:
            sched.ensure_loaded()
            # Two fair rounds across all R logical roles under bounded queue pressure.
            for rnd in range(2):
                for idx, role in enumerate(roles):
                    while True:
                        try:
                            fut = sched.submit(
                                _make_task_spec(
                                    task_id=f"scale-{r_count}-r{rnd}-i{idx}",
                                    role=role,
                                    mode="fake",
                                    seq=rnd * r_count + idx,
                                )
                            )
                            all_futs.append((idx, role, fut))
                            break
                        except QueueFullError:
                            backpressure_retries += 1
                            time.sleep(0.0005)

            for idx, role, fut in all_futs:
                res = fut.result()
                waits.append(res.queue_wait_ms)
                if _check_isolation_response(role, res, mode="fake"):
                    per_role_completed[idx] += 1
                else:
                    isolation_violations += 1

            unresolved = sum(1 for _, _, fut in all_futs if not fut.done())
            retained = sched.retained_task_count
            max_active = sched.stats.max_simultaneous_active
            load_count = sched.stats.load_count
        finally:
            sched.close()

        wall_ms = (time.perf_counter() - t0) * 1000.0
        sorted_waits = sorted(waits)
        p95_wait = sorted_waits[int(0.95 * (len(sorted_waits) - 1))] if sorted_waits else 0.0

        runs.append(
            {
                "role_count": r_count,
                "total_tasks": len(all_futs),
                "completed_total": sum(per_role_completed),
                "isolation_violations": isolation_violations,
                "unresolved_futures": unresolved,
                "backpressure_retries": backpressure_retries,
                "jains_fairness": round(jains_fairness_index(per_role_completed), 6),
                "bytes_per_role_record": bytes_per_role,
                "queue_wait_median_ms": round(statistics.median(waits), 2) if waits else 0.0,
                "queue_wait_p95_ms": round(p95_wait, 2),
                "queue_wait_max_ms": round(max(waits), 2) if waits else 0.0,
                "max_retained_history": max_retained_history,
                "retained_task_count": retained,
                "load_count": load_count,
                "max_simultaneous_active": max_active,
                "wall_ms": round(wall_ms, 2),
            }
        )

    return {"runs": runs}


def run_phase4_scheduling_suite(
    *,
    project_root: Path,
    results_dir: Path,
    mode: Literal["fake", "live"] = "fake",
    config_path: Path | None = None,
    experiments: Sequence[str] = ALL_SCHED_EXPERIMENTS,
    idle_rounds: int = 3,
    idle_warm_requests: int = 3,
    queue_depths: Sequence[int] = (1, 2, 5, 10),
    queue_total_tasks: int = 10,
    role_counts: Sequence[int] = (1, 2, 5, 10),
    roles_total_tasks: int = 10,
    soak_tasks: int = 100,
    scale_role_counts: Sequence[int] = (50, 100),
    stop_conditions: StopConditions | None = None,
    backend_factory: Callable[[], InferenceBackend] | None = None,
) -> dict[str, Any]:
    """Run selected Phase 4 Section 3 scheduling & memory experiments into a unique run directory."""
    block_python_network()
    selected = tuple(experiments)
    invalid = [e for e in selected if e not in ALL_SCHED_EXPERIMENTS]
    if invalid:
        raise ValueError(f"Unsupported experiments: {invalid}; valid: {ALL_SCHED_EXPERIMENTS}")

    stops = stop_conditions or StopConditions()
    run_id = f"phase4-sched-{mode}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_dir = results_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    if mode == "live":
        cfg_path = (
            config_path.resolve()
            if config_path is not None
            else select_hardware_config_path(project_root)
        )
        base_cfg = load_config(cfg_path)
    else:
        base_cfg = build_fake_config(project_root)

    results: dict[str, Any] = {}
    stop_reason: str | None = None

    if "idle" in selected and stop_reason is None:
        results["idle"], stop_reason = _run_idle_alternating_experiment(
            base_cfg=base_cfg,
            mode=mode,
            rounds=idle_rounds,
            warm_requests=idle_warm_requests,
            backend_factory=backend_factory,
            stop_conditions=stops,
        )

    if "queue" in selected and stop_reason is None:
        results["queue"], stop_reason = _run_queue_scaling_experiment(
            base_cfg=base_cfg,
            mode=mode,
            depths=queue_depths,
            total_tasks=queue_total_tasks,
            backend_factory=backend_factory,
            stop_conditions=stops,
        )

    if "roles" in selected and stop_reason is None:
        results["roles"], stop_reason = _run_logical_roles_experiment(
            base_cfg=base_cfg,
            mode=mode,
            role_counts=role_counts,
            total_tasks=roles_total_tasks,
            backend_factory=backend_factory,
            stop_conditions=stops,
        )

    if "soak" in selected and stop_reason is None:
        results["soak"], stop_reason = _run_soak_experiment(
            base_cfg=base_cfg,
            mode=mode,
            soak_tasks=soak_tasks,
            max_retained_history=32,
            backend_factory=backend_factory,
            stop_conditions=stops,
        )

    if "scale" in selected and stop_reason is None:
        results["scale"] = _run_scale_simulation(
            project_root=project_root,
            role_counts=scale_role_counts,
            max_retained_history=32,
        )

    repro = build_reproducibility_metadata(
        project_root=project_root,
        accelerator=base_cfg.model.accelerator,
        sample_interval_ms=100,
    )

    summary: dict[str, Any] = {
        "schema_version": "phase4_sched_v1",
        "run_id": run_id,
        "run_dir": str(run_dir),
        "mode": mode,
        "evidence_category": "live_workflow" if mode == "live" else "simulated_control_flow",
        "experiments_requested": list(selected),
        "stop_conditions": dataclasses.asdict(stops),
        "stopped_early": stop_reason is not None,
        "stop_reason": stop_reason,
        "experiments": results,
        "reproducibility": repro,
    }

    (run_dir / "phase4_sched_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary
