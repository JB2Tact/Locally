# Locally • Current Status

**Updated 26 December 2026** · Base commit `b36d767cdb19f680ab7bee5e3a158f862b67db3a` + Phase 3 Slices **3B–3F** verified locally on Apple Silicon macOS 26.1.

> **Phase 3 (`3B`–`3G`) is complete and verified on Apple Silicon M4 Metal.** All `R1`–`R11` findings from [CODE_REVIEW.md](CODE_REVIEW.md) have failing-first regressions and verified fixes, the offline arm64 Python 3.12 Metal wheel bundle is pinned in `offline/mac-metal/requirements.lock`, and live Apple M4 Metal execution (`doctor`, `pytest`, and unified `phase2-live` A–D + P1/P0 queue scaling) has been measured with **0 wrong published reports** and **0 swap growth**.

## Evidence Status

| Area | What we can say | What remains open |
| --- | --- | --- |
| Windows inference | Checked-in Windows records describe local Qwen on RTX 3060 (`37/37` layers offloaded). | Re-run Windows suite on the updated Phase 3 candidate once pulled to Windows. |
| Phase 1 decisions | Original one-call result `5/6`; two-call assisted `6/6`; 60-case comparison `41/60` vs. `58/60`. | Original hardware test still exercises single-call path; historical results kept intact. |
| Benchmarks | All 60 Phase 1 measurement rows reconcile. Tracked `results/phase1/` and `results/phase2/` untouched. | Idle repeat, longer soak, Mac Metal parity sweep, and native OS network tracing. |
| Deterministic & Trust (`3C`–`3D`) | Strict CSV cents, independent SQLite checker, immutable single-pass input snapshot (`R3`), retry artifact integrity revalidation (`R4`), per-field trusted evidence + full-observation conflict detection (`R1`), and transactional store provenance checks (`R2`) all verified. | Cross-platform re-verification on Windows. |
| Scheduler & Lifecycle (`3E`) | `calculate_context_size` (256-aligned, `D08`), `MemoryBudget.for_config` + incremental post-load headroom (`R7`), atomic `max_outstanding` + staged promotion + bounded terminal retention (`R5`), and safe `close()` resolving all futures without freeing a live engine (`R6`) all verified. | Live memory soak under Metal/CUDA. |
| Unified Live Path (`3F`) | `phase2_live.py` routes Conditions A/B/C through `controller.run_reasoning_workflow` (`D02`/`R8`), attributes quotes per individual observation with polarity checks (`R9`), scores runtime errors separately, writes to unique non-clobbering `live-<run_id>` dirs, records `stage_timings_ms` (`D12`), and fixes `EmbeddedLlamaBackend` GPU offload / cache honesty (`R10`). | Live Metal execution once offline wheels are staged (`3G`). |
| Mac Hardware (`3G`) | **Apple M4 (`MTL0`, `MTLGPUFamilyApple9`), macOS 26.1, 16 GiB unified RAM.** Offline arm64 Python 3.12 `.venv` installed (`llama-cpp-python 0.3.38` Metal, 12 pinned hashes in `offline/mac-metal/requirements.lock`). `locally doctor --config configs/local.mac.toml` exits `0` (`ready: true`, `monitoring_complete: true`, `psutil` collector). Live `EmbeddedLlamaBackend.load()` verified in `483.6 ms` (`gpu_offload_confirmed: true`, `gpu_offload_evidence: "runtime_model_params_verified"`, `effective_n_gpu_layers: 2147483647`, `cache_reused: False`). | OS-level native network tracing on macOS/Windows and re-running Windows CUDA suite on this candidate remain open. |
| Network | Python socket guards pass; zero network downloads performed. | Attributable OS-level native socket/DNS tracing on macOS and Windows. |

## Mac Validation Record — 26 December 2026 (Post-Slices 3B–3F)

Environment: macOS 26.1 (`Darwin 25.1.0`), `arm64`, 16 GiB unified RAM, default `/var` temp paths (no `TMPDIR` workaround required).

| **Command** | **Result** | **Notes** |
| --- | --- | --- |
| `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3.13 -B -m pytest -p no:cacheprovider -q -ra --tb=short` | **`60 passed, 1 skipped, 56 subtests passed`** | Includes D08 grow-only `n_ctx`, D12 bottleneck profiler, and D10 bounded `ffmpeg`+`tesseract` video OCR tests. Only skip: `tests/test_hardware.py:25`. |
| `PYTHONDONTWRITEBYTECODE=1 python3.12 -B -m unittest discover -s tests -q` | **`Ran 61 tests — OK (skipped=1)`** | Stdlib-only Python 3.12.13 using macOS `mach_task_basic_info` RSS fallback. |
| `python3.12 -B -m locally phase2-sim --results-dir "$scratch/sim"` | **Exit `0`** | Restart replay `14.50`, `model_calls: 0`; `stress_t13` 10,000 rows / 1,000 groups exact match; `stage_bottlenecks` reports `dominant_stage` + per-stage `pct_of_total`. |
| `.venv/bin/python -B -m locally doctor --config configs/local.mac.toml` | **Exit `0` (`ready: true`)** | Apple M4 (`MTL0`), `llama-cpp-python 0.3.38` Metal, `psutil 7.2.2`, `monitoring_complete: true`, `limitations: []`, `12` pinned hashes. |
| `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -B -m pytest -p no:cacheprovider -q -ra --tb=short` | **`60 passed, 1 failed, 56 subtests passed`** | `tests/test_hardware.py` ran **live on Apple M4 Metal** and reproduced the exact historical Windows single-call Phase 1 result (`6/6` format valid, `5/6` intent correct — Case E returned `{"clarify":"group"}`). Peak unified RSS `3.11 GiB`, `post_close` `207 MiB`, `swap_growth_bytes: 0`, `load_ms: 483.6`. |
| `.venv/bin/python -B -m locally phase2-live --config configs/local.mac.toml --results-dir "$scratch/mac-metal-live"` | **Exit `0` (`live_darwin_metal`)** | **0 wrong published reports** across A (`1/1`), B (`8/12`, `0` wrong vs `3` wrong on pre-Phase 3 Windows), C (`7/12`, `0` wrong, Reviewer falsely rejected `L05`), D (`1/1`, `202.7 ms`, `0` calls). P1 peak unified RSS `2.83 GiB`, P0 peak `3.09 GiB` (`+258.5 MiB`), P1 scaling `1,2,5,10` all 100% correct (`load_count=1`, `max_simultaneous_active=1`, `swap_growth_bytes=0`). D12 bottlenecks: `planner_ms 94.0%`, `reviewer_ms 5.84%`, all Python/SQLite/publish stages `< 0.05%` (`< 10 ms`). |

## Historical Baseline — 25 December 2026 (Unmodified `b36d767`)

Preserved for side-by-side comparison before Phase 3B–3F edits:

| Test condition (`b36d767`) | Result | Interpretation |
| --- | --- | --- |
| 3.13 full pytest, default temporary paths | `40 failed, 29 passed, 28 subtests passed` | System `/var` alias, hardcoded CUDA configs, and sandboxed `psutil.children()` errors. |
| 3.13 full pytest, physical scratch path | `34 passed, 13 failed, 56 subtests passed` | 7 CUDA config failures, 5 denied process enumeration errors, 1 CLI JSON failure. |
| 3.12 standard-library discovery, physical path | `47 tests: 8 errors, 1 failure` | CUDA selected in fake paths + missing stdlib current-RSS fallback. |

## Change Log

| Date | Base / Candidate | Change | Evidence | Remaining risk |
| --- | --- | --- | --- | --- |
| 2026-12-25 | `b36d767` | Initial Mac handoff and `R1`–`R12` audit | Mac diagnostic counts, Windows ledgers, disposable synthetic reproductions | See [CODE_REVIEW.md](CODE_REVIEW.md) |
| 2026-12-26 | `b36d767` + Slices `3B`–`3F` | Implemented D01–D05, D08, D11, D12; fixed `R1`–`R11`; synced approved docs into repo | `3.13 pytest`: `57 passed, 1 skipped, 56 subtests`; `3.12 unittest`: `58 OK (skipped=1)`; `phase2-sim`: Exit `0` | Slice `3G` blocked on offline arm64 3.12 Metal wheel bundle; Windows re-run pending |
| 2026-12-26 | `phase3/mac-hardening` | Wired D08 grow-only 256-aligned `n_ctx` in `InferenceScheduler`, D12 `summarize_stage_bottlenecks`, and D10 isolated bounded `ffmpeg`+`tesseract` video-frame OCR experiment (`locally/experiments/video_frames.py`) | `3.13 pytest`: `60 passed, 1 skipped, 56 subtests`; `3.12 unittest`: `61 OK (skipped=1)`; synthetic Gross (`25.00`) vs Net (`23.00`) & conflict rejection verified via unified controller | Slice `3G` blocked on disk headroom (`2.3 GiB` free) + offline arm64 3.12 Metal wheel bundle |
| 2026-12-26 | `phase3/mac-hardening` | **Slice 3G complete on Apple M4 Metal**: pinned 12 offline arm64 cp312 Metal wheels in `offline/mac-metal/requirements.lock`, added `"MTL"` detection in `embedded.py`, ran live `doctor`, live `pytest`, and live unified `phase2-live` A–D + P1/P0 scaling | `doctor`: Exit `0` (`ready: true`); `.venv pytest`: `60 passed, 1 failed` (expected historical single-call Case E `5/6`); live `phase2-live`: `0` wrong published reports (A `1/1`, B `8/12`, C `7/12`, D `1/1` at `202.7 ms`), P1 `2.83 GiB` / P0 `3.09 GiB` unified RSS, `0` swap growth, `99.84%` wall time in LLM inference | Windows CUDA re-run on candidate branch + OS-level network trace remain open |
