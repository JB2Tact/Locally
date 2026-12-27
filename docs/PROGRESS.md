# Locally • Current Status

**Updated 26 December 2026** · Base commit `b36d767cdb19f680ab7bee5e3a158f862b67db3a` + Phase 3 Slices **3B–3F** verified locally on Apple Silicon macOS 26.1.

> **Phase 3 hardening (`3B`–`3F`) is green on Mac across Python 3.13 and Python 3.12.** All `R1`–`R11` findings from [CODE_REVIEW.md](CODE_REVIEW.md) now have failing-first regressions and verified fixes. Native Mac Metal inference (**Slice 3G**) remains blocked solely on staging an offline arm64 Python 3.12 `llama-cpp-python` Metal wheel bundle into `offline/mac-metal/`.

## Evidence Status

| Area | What we can say | What remains open |
| --- | --- | --- |
| Windows inference | Checked-in Windows records describe local Qwen on RTX 3060 (`37/37` layers offloaded). | Re-run Windows suite on the updated Phase 3 candidate once pulled to Windows. |
| Phase 1 decisions | Original one-call result `5/6`; two-call assisted `6/6`; 60-case comparison `41/60` vs. `58/60`. | Original hardware test still exercises single-call path; historical results kept intact. |
| Benchmarks | All 60 Phase 1 measurement rows reconcile. Tracked `results/phase1/` and `results/phase2/` untouched. | Idle repeat, longer soak, Mac Metal parity sweep, and native OS network tracing. |
| Deterministic & Trust (`3C`–`3D`) | Strict CSV cents, independent SQLite checker, immutable single-pass input snapshot (`R3`), retry artifact integrity revalidation (`R4`), per-field trusted evidence + full-observation conflict detection (`R1`), and transactional store provenance checks (`R2`) all verified. | Cross-platform re-verification on Windows. |
| Scheduler & Lifecycle (`3E`) | `calculate_context_size` (256-aligned, `D08`), `MemoryBudget.for_config` + incremental post-load headroom (`R7`), atomic `max_outstanding` + staged promotion + bounded terminal retention (`R5`), and safe `close()` resolving all futures without freeing a live engine (`R6`) all verified. | Live memory soak under Metal/CUDA. |
| Unified Live Path (`3F`) | `phase2_live.py` routes Conditions A/B/C through `controller.run_reasoning_workflow` (`D02`/`R8`), attributes quotes per individual observation with polarity checks (`R9`), scores runtime errors separately, writes to unique non-clobbering `live-<run_id>` dirs, records `stage_timings_ms` (`D12`), and fixes `EmbeddedLlamaBackend` GPU offload / cache honesty (`R10`). | Live Metal execution once offline wheels are staged (`3G`). |
| Mac Hardware (`3G`) | Native arm64, macOS 26.1, 16 GiB RAM. `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`2,497,281,120` bytes) SHA-256 verified by `locally doctor --config configs/local.mac.toml`. | `llama-cpp-python` not installed; `offline/mac-metal/requirements.lock` has 0 pins; Python 3.12 lacks `psutil` (uses macOS `mach_task_basic_info` fallback for process RSS). |
| Network | Python socket guards pass; zero network downloads performed. | Attributable OS-level native socket/DNS tracing on macOS and Windows. |

## Mac Validation Record — 26 December 2026 (Post-Slices 3B–3F)

Environment: macOS 26.1 (`Darwin 25.1.0`), `arm64`, 16 GiB unified RAM, default `/var` temp paths (no `TMPDIR` workaround required).

| **Command** | **Result** | **Notes** |
| --- | --- | --- |
| `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3.13 -B -m pytest -p no:cacheprovider -q -ra --tb=short` | **`60 passed, 1 skipped, 56 subtests passed`** | Includes D08 grow-only `n_ctx`, D12 bottleneck profiler, and D10 bounded `ffmpeg`+`tesseract` video OCR tests. Only skip: `tests/test_hardware.py:25`. |
| `PYTHONDONTWRITEBYTECODE=1 python3.12 -B -m unittest discover -s tests -q` | **`Ran 61 tests — OK (skipped=1)`** | Stdlib-only Python 3.12.13 using macOS `mach_task_basic_info` RSS fallback. |
| `python3.12 -B -m locally phase2-sim --results-dir "$scratch/sim"` | **Exit `0`** | Restart replay `14.50`, `model_calls: 0`; `stress_t13` 10,000 rows / 1,000 groups exact match; `stage_bottlenecks` reports `dominant_stage` + per-stage `pct_of_total`. |
| `python3.12 -B -m locally doctor --config configs/local.mac.toml` | **Exit `4` (`ready: false`)** | `asset_verified: true`, `config_valid: true`, `python_3_11_or_newer: true`, `binding_installed: false` (0 pins in `offline/mac-metal/requirements.lock`; disk free `2.3 GiB` / 99% full). |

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
