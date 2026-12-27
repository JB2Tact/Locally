"""Doctor diagnostics, A–F decision probe, and Day 3 benchmark matrix execution."""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from locally.config import (
    AppConfig,
    BenchMatrix,
    BenchProfile,
    inspect_lockfile,
    load_bench_matrix,
    verify_model_asset,
)
from locally.errors import (
    AcceleratorError,
    AssetError,
    GenerationTimeoutError,
    LocallyError,
    OutputValidationError,
    ResourceLimitError,
)
from locally.inference import (
    GenerationRequest,
    InferenceBackend,
    create_backend,
)
from locally.inference.embedded import probe_embedded_binding
from locally.metrics import (
    ResourceSampler,
    build_reproducibility_metadata,
    sample_host_memory,
    sample_nvidia_gpu,
)
from locally.prompts import (
    DECISION_GBNF_GRAMMAR,
    DECISION_JSON_SCHEMA,
    build_decision_messages,
    build_synthetic_long_prompt,
    load_decision_suite,
)
from locally.validation import evaluate_decision_reply


def _relative_label(path: Path, root: Path) -> str:
    """Avoid leaking machine-specific user directory paths in reports."""
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return path.name


def run_doctor(config: AppConfig) -> tuple[dict[str, Any], int]:
    """Inspect environment, offline dependencies, hardware, and local model asset without fetching anything."""
    meta = build_reproducibility_metadata(
        project_root=config.project_root,
        accelerator=config.model.accelerator,
        sample_interval_ms=config.measurement.sample_interval_ms,
    )
    host_mem = sample_host_memory()
    gpu_info = (
        sample_nvidia_gpu(include_processes=True)
        if sys.platform != "darwin"
        else None
    )
    binding = probe_embedded_binding()

    checks: dict[str, Any] = {
        "python_3_11_or_newer": sys.version_info >= (3, 11),
        "config_valid": True,
        "binding_installed": binding["installed"],
        "binding_gpu_offload_supported": binding["gpu_offload_supported"],
        "asset_verified": False,
        "accelerator_ready": False,
    }
    missing_artifacts: list[str] = []
    errors: list[str] = []
    exit_code = 0

    asset_info: dict[str, Any] = {
        "model_path": _relative_label(config.model.path, config.project_root),
        "manifest_path": _relative_label(config.model.manifest, config.project_root),
    }

    if config.model.backend == "fake":
        checks["asset_verified"] = True
        checks["accelerator_ready"] = True
        asset_info["mode"] = "fake"
    else:
        try:
            verified = verify_model_asset(config)
            checks["asset_verified"] = True
            kv_bytes = (
                verified.entry.architecture.kv_bytes_for_context(config.inference.n_ctx)
                if verified.entry.architecture is not None
                else None
            )
            asset_info.update(
                {
                    "model_id": verified.entry.model_id,
                    "quantization": verified.entry.quantization,
                    "license": verified.entry.license,
                    "file_size": verified.actual_file_size,
                    "sha256": verified.actual_sha256,
                    "chat_template": verified.entry.chat_template,
                    "kv_cache_bytes_at_n_ctx": kv_bytes,
                    "kv_cache_mib_at_n_ctx": (
                        round(kv_bytes / (1024 * 1024), 2) if kv_bytes is not None else None
                    ),
                }
            )
        except AssetError as exc:
            errors.append(exc.message)
            missing_artifacts.append(
                f"Local GGUF / verified manifest entry for {_relative_label(config.model.path, config.project_root)}"
            )
            exit_code = max(exit_code, exc.exit_code)

        if not binding["installed"]:
            errors.append(str(binding["error"]))
            missing_artifacts.append(
                f"Offline wheel bundle for llama-cpp-python ({config.model.accelerator}) under offline/"
            )
            exit_code = max(exit_code, AcceleratorError.exit_code)
        else:
            if config.model.accelerator == "cpu":
                checks["accelerator_ready"] = True
            elif binding["gpu_offload_supported"] is False:
                errors.append(
                    f"Installed llama-cpp-python does not support GPU offload for {config.model.accelerator!r}."
                )
                exit_code = max(exit_code, AcceleratorError.exit_code)
            else:
                checks["accelerator_ready"] = True

    # Inspect platform lockfiles if present (informational).
    lockfile_checks: dict[str, list[str]] = {}
    for rel in ("offline/win-cuda/requirements.lock", "offline/mac-metal/requirements.lock"):
        lf = config.project_root / rel
        if lf.is_file():
            lockfile_checks[rel] = inspect_lockfile(lf)

    report = {
        "command": "doctor",
        "backend_mode": "fake" if config.model.backend == "fake" else "live",
        "reproducibility": meta,
        "requested_config": {
            "accelerator": config.model.accelerator,
            "n_gpu_layers": config.model.n_gpu_layers,
            "n_ctx": config.inference.n_ctx,
            "n_batch": config.inference.n_batch,
            "n_ubatch": config.inference.n_ubatch,
            "max_new_tokens": config.inference.max_new_tokens,
            "temperature": config.inference.temperature,
            "seed": config.inference.seed,
            "logits_all": config.inference.logits_all,
        },
        "host_memory": asdict(host_mem),
        "gpu": asdict(gpu_info) if gpu_info is not None else None,
        "binding": binding,
        "asset": asset_info,
        "lockfiles": lockfile_checks,
        "checks": checks,
        "missing_artifacts": missing_artifacts,
        "errors": errors,
        "ready": exit_code == 0,
    }
    return report, exit_code


def _results_root_for_mode(config: AppConfig, backend_mode: str) -> Path:
    """Strictly separate fake results from live results."""
    base = config.measurement.results_dir
    if backend_mode == "fake":
        return base / "fake"
    return base


def run_probe(
    config: AppConfig,
    suite_path: str | Path,
    *,
    backend: InferenceBackend | None = None,
    write_trace: bool = True,
) -> tuple[dict[str, Any], int]:
    """Run the A–F decision suite once through a single loaded model and validate strictly."""
    cases, suite_digest = load_decision_suite(suite_path)
    meta = build_reproducibility_metadata(
        project_root=config.project_root,
        accelerator=config.model.accelerator,
        sample_interval_ms=config.measurement.sample_interval_ms,
    )
    run_id = meta["run_id"]
    poll_gpu = (config.model.accelerator == "cuda" and config.model.backend == "embedded")
    sampler = ResourceSampler(
        interval_ms=config.measurement.sample_interval_ms,
        poll_gpu=poll_gpu,
    )
    sampler.start("pre_load")

    active_backend = backend or create_backend(config.model.backend)
    results: list[dict[str, Any]] = []
    runtime_info = None
    exit_code = 0

    try:
        runtime_info = active_backend.load(config)
        sampler.mark("post_load")

        for case in cases:
            messages = build_decision_messages(case.input_text)
            req = GenerationRequest(
                messages=messages,
                max_new_tokens=config.inference.max_new_tokens,
                temperature=config.inference.temperature,
                seed=config.inference.seed,
                gbnf_grammar=DECISION_GBNF_GRAMMAR,
                json_schema=DECISION_JSON_SCHEMA,
                timeout_seconds=config.inference.timeout_seconds,
                case_id=case.id,
                reset_kv_cache=True,
            )
            sampler.mark(f"pre_case_{case.id}")
            try:
                reply = active_backend.generate(req)
                sampler.mark(f"post_case_{case.id}")
                evaluation = evaluate_decision_reply(
                    reply.text,
                    case.expected,
                    finish_reason=reply.finish_reason,
                )
                if not evaluation.format_valid:
                    exit_code = max(exit_code, OutputValidationError.exit_code)
                elif not evaluation.intent_correct:
                    exit_code = max(exit_code, 1)

                results.append(
                    {
                        "case_id": case.id,
                        "expected": case.expected,
                        "raw_text": reply.text,
                        "finish_reason": reply.finish_reason,
                        "format_valid": evaluation.format_valid,
                        "intent_correct": evaluation.intent_correct,
                        "status": evaluation.status,
                        "parsed": evaluation.parsed,
                        "error": evaluation.error,
                        "usage": asdict(reply.usage),
                        "timings": asdict(reply.timings),
                        "backend_mode": reply.backend_mode,
                    }
                )
            except GenerationTimeoutError as exc:
                sampler.mark(f"timeout_case_{case.id}")
                exit_code = max(exit_code, exc.exit_code)
                results.append(
                    {
                        "case_id": case.id,
                        "expected": case.expected,
                        "format_valid": False,
                        "intent_correct": False,
                        "status": "timeout",
                        "parsed": None,
                        "error": exc.message,
                        "details": exc.details,
                    }
                )
                if exc.details.get("unresolved_cancellation"):
                    break
            except LocallyError as exc:
                sampler.mark(f"error_case_{case.id}")
                exit_code = max(exit_code, exc.exit_code)
                results.append(
                    {
                        "case_id": case.id,
                        "expected": case.expected,
                        "format_valid": False,
                        "intent_correct": False,
                        "status": "runtime_failure",
                        "parsed": None,
                        "error": exc.message,
                    }
                )
    finally:
        sampler.mark("pre_close")
        active_backend.close()
        sampler.stop("post_close")

    backend_mode = runtime_info.backend_mode if runtime_info else (
        "fake" if config.model.backend == "fake" else "live"
    )
    mem_summary = sampler.summarize()
    trace_rel: str | None = None
    if write_trace:
        out_root = _results_root_for_mode(config, backend_mode)
        trace_path = out_root / "traces" / f"probe-{run_id}.jsonl"
        sampler.write_trace_jsonl(trace_path)
        trace_rel = _relative_label(trace_path, config.project_root)

    passed_count = sum(1 for r in results if r["intent_correct"] and r["format_valid"])
    format_valid_count = sum(1 for r in results if r["format_valid"])

    report = {
        "command": "probe",
        "backend_mode": backend_mode,
        "reproducibility": meta,
        "suite_sha256": suite_digest,
        "runtime": asdict(runtime_info) if runtime_info else None,
        "score": {
            "total": len(cases),
            "format_valid": format_valid_count,
            "intent_correct": passed_count,
            "qualifies_for_integration": (
                backend_mode == "live"
                and passed_count == len(cases)
                and exit_code == 0
                and bool(mem_summary.get("monitoring_complete"))
            ),
        },
        "cases": results,
        "memory_summary": mem_summary,
        "trace_path": trace_rel,
    }
    return report, exit_code


def execute_single_profile_in_process(
    config: AppConfig,
    profile: BenchProfile,
    *,
    target_prompt_tokens: int,
    first_requests: int,
    warm_requests: int,
    max_swap_growth_bytes: int,
    backend: InferenceBackend | None = None,
    series_name: str = "sweep",
) -> dict[str, Any]:
    """Execute one profile inside the current process: idle -> load -> 1 first + N warm -> close."""
    prof_cfg = config.with_inference_overrides(
        n_ctx=profile.n_ctx,
        n_batch=profile.n_batch,
        n_ubatch=profile.n_ubatch,
    )
    meta = build_reproducibility_metadata(
        project_root=config.project_root,
        accelerator=config.model.accelerator,
        sample_interval_ms=config.measurement.sample_interval_ms,
    )
    run_id = f"{series_name}-{profile.id}-{meta['run_id']}"
    poll_gpu = (config.model.accelerator == "cuda" and config.model.backend == "embedded")
    sampler = ResourceSampler(
        interval_ms=config.measurement.sample_interval_ms,
        poll_gpu=poll_gpu,
    )
    sampler.start("pre_load")

    active_backend = backend or create_backend(config.model.backend)
    runtime_info = None
    trial_rows: list[dict[str, Any]] = []
    failure_mode: str | None = None
    prompt_digest: str | None = None
    prompt_tokens_actual: int | None = None

    try:
        runtime_info = active_backend.load(prof_cfg)
        sampler.mark("post_load")

        max_prompt_tokens = runtime_info.effective_n_ctx - prof_cfg.inference.max_new_tokens
        synth = build_synthetic_long_prompt(
            active_backend.count_tokens,
            target_tokens=min(target_prompt_tokens, max_prompt_tokens),
            max_allowed_tokens=max_prompt_tokens,
        )
        prompt_digest = synth.text_sha256
        prompt_tokens_actual = synth.token_count

        total_reqs = first_requests + warm_requests
        for idx in range(total_reqs):
            phase = "fresh_process_first" if idx < first_requests else "warm"
            req = GenerationRequest(
                messages=synth.messages,
                max_new_tokens=prof_cfg.inference.max_new_tokens,
                temperature=prof_cfg.inference.temperature,
                seed=prof_cfg.inference.seed,
                gbnf_grammar=DECISION_GBNF_GRAMMAR,
                json_schema=DECISION_JSON_SCHEMA,
                timeout_seconds=prof_cfg.inference.timeout_seconds,
                case_id=f"{profile.id}-{phase}-{idx}",
                reset_kv_cache=True,
            )
            sampler.mark(f"pre_{phase}_{idx}")
            reply = active_backend.generate(req)
            post_snap = sampler.mark(f"post_{phase}_{idx}")
            ev = evaluate_decision_reply(
                reply.text, synth.expected, finish_reason=reply.finish_reason
            )

            row = {
                "run_id": run_id,
                "series": series_name,
                "profile_id": profile.id,
                "trial_index": idx,
                "trial_phase": phase,
                "fresh_process_note": (
                    "fresh process (may benefit from OS file cache; not cold disk)"
                    if phase == "fresh_process_first"
                    else "warm weights, cleared KV sequence state, no prompt reuse"
                ),
                "backend_mode": reply.backend_mode,
                "model_id": runtime_info.model_id,
                "model_sha256": runtime_info.model_sha256,
                "accelerator": runtime_info.effective_accelerator,
                "n_ctx": runtime_info.effective_n_ctx,
                "n_batch": runtime_info.effective_n_batch,
                "n_ubatch": runtime_info.effective_n_ubatch,
                "load_ms": runtime_info.load_ms,
                "prompt_digest": prompt_digest,
                "prompt_tokens": reply.usage.prompt_tokens,
                "completion_tokens": reply.usage.completion_tokens,
                "ttft_ms": reply.timings.ttft_ms,
                "total_ms": reply.timings.total_ms,
                "prompt_tokens_per_sec": reply.timings.prompt_tokens_per_sec,
                "completion_tokens_per_sec": reply.timings.completion_tokens_per_sec,
                "prompt_cache_reused": reply.prompt_cache_reused,
                "format_valid": ev.format_valid,
                "intent_correct": ev.intent_correct,
                "status": ev.status,
                "finish_reason": reply.finish_reason,
                "rss_bytes_after": post_snap.host.total_process_rss_bytes,
                "swap_used_bytes_after": post_snap.host.swap_used_bytes,
                "dedicated_vram_bytes_after": (
                    post_snap.gpu.dedicated_vram_used_bytes if post_snap.gpu else None
                ),
            }
            trial_rows.append(row)

            # Stop on sustained swap growth to prevent OOM crash.
            cur_summary = sampler.summarize()
            swap_growth = cur_summary.get("swap_growth_bytes") or 0
            if max_swap_growth_bytes > 0 and swap_growth > max_swap_growth_bytes:
                failure_mode = (
                    f"Stopped early on sustained swap growth ({swap_growth} bytes > "
                    f"threshold {max_swap_growth_bytes} bytes)."
                )
                break
    except ResourceLimitError as exc:
        failure_mode = f"resource_limit: {exc.message}"
    except GenerationTimeoutError as exc:
        failure_mode = f"timeout: {exc.message}"
    except LocallyError as exc:
        failure_mode = f"{exc.error_kind}: {exc.message}"
    finally:
        sampler.mark("pre_close")
        active_backend.close()
        sampler.stop("post_close")

    backend_mode = runtime_info.backend_mode if runtime_info else (
        "fake" if config.model.backend == "fake" else "live"
    )
    out_root = _results_root_for_mode(config, backend_mode)
    trace_path = out_root / "traces" / f"bench-{run_id}.jsonl"
    sampler.write_trace_jsonl(trace_path)
    mem_summary = sampler.summarize()

    first_latencies = [
        r["total_ms"] for r in trial_rows if r["trial_phase"] == "fresh_process_first"
    ]
    warm_latencies = [
        r["total_ms"] for r in trial_rows if r["trial_phase"] == "warm"
    ]

    summary = {
        "run_id": run_id,
        "series": series_name,
        "profile_id": profile.id,
        "question": profile.question,
        "backend_mode": backend_mode,
        "reproducibility": meta,
        "runtime": asdict(runtime_info) if runtime_info else None,
        "prompt_digest": prompt_digest,
        "prompt_tokens": prompt_tokens_actual,
        "first_request_ms": first_latencies[0] if first_latencies else None,
        "warm_median_ms": (
            round(statistics.median(warm_latencies), 3) if warm_latencies else None
        ),
        "warm_max_ms": round(max(warm_latencies), 3) if warm_latencies else None,
        "warm_count": len(warm_latencies),
        "all_valid": all(r["format_valid"] and r["intent_correct"] for r in trial_rows)
        and bool(trial_rows),
        "memory_summary": mem_summary,
        "trace_path": _relative_label(trace_path, config.project_root),
        "failure_mode": failure_mode,
        "trials": trial_rows,
    }
    return summary


def run_bench(
    config: AppConfig,
    matrix_path: str | Path,
    *,
    spawn_fresh_process: bool = True,
    backend_factory=None,
    profiles_filter: set[str] | None = None,
    include_occupancy: bool = False,
    include_leak_check: bool = False,
) -> tuple[dict[str, Any], int]:
    """Execute Day 3 profiles (P0–P5), writing raw trial rows to runs.jsonl and traces/."""
    matrix: BenchMatrix = load_bench_matrix(matrix_path, project_root=config.project_root)
    selected_profiles = [
        p for p in matrix.profiles if profiles_filter is None or p.id in profiles_filter
    ]

    profile_summaries: list[dict[str, Any]] = []
    all_trials: list[dict[str, Any]] = []
    stopped_after: str | None = None
    last_safe_profile: str | None = None
    exit_code = 0

    def _run_profile_entry(
        prof: BenchProfile,
        *,
        target_tokens: int,
        first_reqs: int,
        warm_reqs: int,
        series: str,
    ) -> dict[str, Any]:
        if spawn_fresh_process and backend_factory is None:
            cmd = [
                sys.executable,
                "-m",
                "locally",
                "_bench-profile",
                "--config",
                str(config.config_path),
                "--matrix",
                str(Path(matrix_path).resolve()),
                "--profile",
                prof.id,
                "--target-tokens",
                str(target_tokens),
                "--first-requests",
                str(first_reqs),
                "--warm-requests",
                str(warm_reqs),
                "--series",
                series,
            ]
            proc = subprocess.run(
                cmd,
                cwd=str(config.project_root),
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if proc.stdout.strip():
                try:
                    return json.loads(proc.stdout)
                except json.JSONDecodeError:
                    return {
                        "profile_id": prof.id,
                        "series": series,
                        "failure_mode": f"subprocess_invalid_json (rc={proc.returncode}): {proc.stderr.strip()}",
                        "trials": [],
                    }
            return {
                "profile_id": prof.id,
                "series": series,
                "failure_mode": f"subprocess_failed (rc={proc.returncode}): {proc.stderr.strip()}",
                "trials": [],
            }
        backend = backend_factory() if backend_factory is not None else None
        return execute_single_profile_in_process(
            config,
            prof,
            target_prompt_tokens=target_tokens,
            first_requests=first_reqs,
            warm_requests=warm_reqs,
            max_swap_growth_bytes=matrix.max_swap_growth_bytes,
            backend=backend,
            series_name=series,
        )

    for prof in selected_profiles:
        summary = _run_profile_entry(
            prof,
            target_tokens=matrix.target_prompt_tokens,
            first_reqs=matrix.first_requests,
            warm_reqs=matrix.warm_requests,
            series="sweep",
        )

        profile_summaries.append({k: v for k, v in summary.items() if k != "trials"})
        all_trials.extend(summary.get("trials", []))

        if summary.get("failure_mode"):
            exit_code = max(exit_code, 1)
            if "resource_limit" in str(summary["failure_mode"]) or "swap growth" in str(
                summary["failure_mode"]
            ):
                stopped_after = prof.id
                break
        else:
            last_safe_profile = prof.id

    occupancy_summaries: list[dict[str, Any]] = []
    if include_occupancy and stopped_after is None:
        occ_prof = next(
            (p for p in matrix.profiles if p.id == matrix.occupancy_profile),
            matrix.profiles[0],
        )
        for tok_target in matrix.occupancy_token_targets:
            occ_sum = _run_profile_entry(
                occ_prof,
                target_tokens=tok_target,
                first_reqs=1,
                warm_reqs=0,
                series=f"occupancy_{tok_target}",
            )
            occupancy_summaries.append({k: v for k, v in occ_sum.items() if k != "trials"})
            all_trials.extend(occ_sum.get("trials", []))

    leak_summary: dict[str, Any] | None = None
    if include_leak_check and stopped_after is None:
        leak_prof = next(
            (p for p in matrix.profiles if p.id == matrix.warm_leak_profile),
            matrix.profiles[0],
        )
        raw_leak = _run_profile_entry(
            leak_prof,
            target_tokens=matrix.target_prompt_tokens,
            first_reqs=1,
            warm_reqs=matrix.warm_leak_requests,
            series="warm_leak_20",
        )
        leak_summary = {k: v for k, v in raw_leak.items() if k != "trials"}
        all_trials.extend(raw_leak.get("trials", []))

    backend_mode = "fake" if config.model.backend == "fake" else "live"
    out_root = _results_root_for_mode(config, backend_mode)
    out_root.mkdir(parents=True, exist_ok=True)
    runs_jsonl = out_root / "runs.jsonl"
    with runs_jsonl.open("a", encoding="utf-8") as handle:
        for row in all_trials:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    report = {
        "command": "bench",
        "backend_mode": backend_mode,
        "runs_jsonl": _relative_label(runs_jsonl, config.project_root),
        "total_trials_recorded": len(all_trials),
        "last_safe_profile": last_safe_profile,
        "stopped_early_at": stopped_after,
        "profiles": profile_summaries,
        "occupancy": occupancy_summaries,
        "warm_leak_check": leak_summary,
    }
    return report, exit_code
