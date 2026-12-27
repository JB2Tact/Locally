# Phase 3 • Make the Mac Build Reproducible and the Report Trustworthy

**Status on 26 December 2026:** Slices **3A–3F completed and verified** across Python 3.13 (`57 passed, 1 skipped, 56 subtests passed`) and Python 3.12 (`58 OK, skipped=1`). Slice **3G (Native Metal parity)** is pending an offline arm64 Python 3.12 `llama-cpp-python` Metal wheel bundle.

## 1. Completed Slice Tracker

| Slice | Status | Files Changed | Verified Evidence |
| --- | --- | --- | --- |
| **3A · Baseline** | Done (2026-12-25) | — | Recorded unmodified `b36d767` counts on Python 3.13 & 3.12 (`PROGRESS.md`). |
| **3B · Portable tests** | **Done (2026-12-26)** | `locally/config.py`, `locally/metrics.py`, `locally/bench.py`, `locally/phase2_eval.py`, `locally/tools/sales.py`, `tests/test_config.py`, `tests/test_hardware.py`, `tests/test_phase2_sales.py`, `tests/test_cli_and_offline.py` | Default `/var` temp alias supported safely (sub-root symlinks & escapes still rejected); fake configs decoupled from Windows CUDA; sandboxed `psutil` guarded with `monitoring_complete` + macOS `mach_task_basic_info` fallback. |
| **3C · Trust (`D01`, `R1`, `R2`)** | **Done (2026-12-26)** | `locally/controller.py`, `locally/roles.py`, `locally/transcript.py`, `locally/store.py`, `tests/test_phase2_roles_and_scheduler.py`, `tests/test_phase2_store_and_replay.py` | Partial evidence returns `needs_input` with exact `clarify_field`; uncited conflicts, untrusted JSON annotations, cross-workspace refs, and goal conflicts rejected; transactional observation & practice-run checks in `store.py`. |
| **3D · File identity (`D03`, `R3`, `R4`)** | **Done (2026-12-26)** | `locally/tools/sales.py`, `locally/controller.py`, `locally/store.py`, `tests/test_phase2_store_and_replay.py` | Single-pass validated snapshot bound by SHA-256 through calculation, independent checker, and receipt; completed retries revalidate receipt + published digest and quarantine discrepancies without touching foreign files. |
| **3E · Queue & Sizing (`D05`, `D08`, `R5`–`R7`)** | **Done (2026-12-26)** | `locally/config.py`, `locally/scheduler.py`, `tests/test_phase2_roles_and_scheduler.py` | `calculate_context_size` (256-aligned); `MemoryBudget.for_config` + incremental post-load headroom; atomic `max_outstanding` + `_ready_staging` + bounded terminal history; `close()` resolves all blocked futures and checks `_worker.is_alive()` before freeing native backend. |
| **3F · Unified Live Path (`D02`, `D12`, `R8`–`R10`)** | **Done (2026-12-26)** | `locally/controller.py`, `locally/phase2_live.py`, `locally/__main__.py`, `locally/inference/base.py`, `locally/inference/embedded.py`, `tests/test_phase3_live_and_runtime.py` | Live Conditions A/B/C routed through `controller.run_reasoning_workflow` with separate `score_live_case_outcome`, per-observation quote attribution & polarity verification, `stage_timings_ms`, unique non-clobbering run dirs, `--config` flag, and honest GPU offload / cache metadata. |
| **3G · Native parity** | **Blocked (awaiting offline Metal wheel bundle)** | `offline/mac-metal/requirements.lock`, `offline/mac-metal/wheels/` | GGUF (`2,497,281,120` bytes) SHA-256 verified by `locally doctor --config configs/local.mac.toml`; awaiting offline arm64 Python 3.12 `llama-cpp-python` Metal + `psutil` + `numpy` + `pytest` wheels. |

## 2. Release Review Checklist

- [x] On macOS with both default `/var` and physical temp paths, run full portable suites on Python 3.13 (`57 passed, 1 skipped, 56 subtests`) and Python 3.12 (`58 OK, skipped=1`) without copying configs.
- [x] Restore the `14.50` replay after a fresh process with no model (`phase2-sim` & `test_t06`), verifying output digest, 2 groups, 3 rows, 0 model calls, and stale/conflicting key rejection.
- [x] Reject unsupported conventions, untrusted annotations, uncited conflicts, invalid workspace references, and explicit goal conflicts (`test_r1_...`, `test_r2_...`); partial evidence asks the exact missing question.
- [x] Force input mutation after run start (`R3`) and output tampering before idempotent retry (`R4`); prove snapshot binding, artifact revalidation, and quarantine (`test_r3_...`, `test_r4_...`).
- [x] Run 1 parent + 12 descendants, queued parent cancellation, bounded history retention, and blocked-worker shutdown (`test_r5_r6_r7_...`).
- [x] Route live benchmark through unified `controller.py`, verify per-observation quote attribution/polarity (`R9`), score runtime errors separately (`R8`), record `stage_timings_ms` (`D12`), and verify `EmbeddedLlamaBackend` runtime metadata honesty (`R10`).
- [ ] Re-run portable suite and live CUDA verification on Windows after pulling this branch.
- [ ] Stage pinned offline arm64 Python 3.12 Metal wheels under `offline/mac-metal/`, verify native Metal load + device placement + probe/bench, and run OS-level network traces on Mac & Windows.

**Stop condition honored:** Because the offline arm64 Metal wheel bundle is not yet staged, deterministic fixes and test evidence (`3B`–`3F`) are delivered with the hardware lane (`3G`) explicitly marked pending.
