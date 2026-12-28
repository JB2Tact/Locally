# Phase 5 Progress & Handoff Report (`Locally`)

> **Project Lead:** Akil Kanwar  
> **Branch:** `phase5/memory-and-dynamic-context` (branched cleanly from `phase4/windows-validation` at `81e1dc3`; Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2) remains untouched)  
> **Status:** Milestones **5.1**, **5.2**, and **5.3** implemented, unit-tested, and live-verified on Windows RTX 3060 CUDA (**92 passed, 5 skipped, 1 deselected, 63 subtests passed**; `0` failures)  
> **Hard Boundaries Preserved:** 100% local in-process inference (no HTTP/daemon/cloud/Ollama/runtime downloads), exact integer-cent math, fail-honest `None` for unknown counters, zero silent CPU fallback, `results/phase1/` and `results/phase2/` untouched.

---

## 1. Commit History on `phase5/memory-and-dynamic-context`

| Commit | Milestone | Summary |
| :--- | :--- | :--- |
| `81e1dc3` (base) | Phase 4 Sealed | `phase4/windows-validation` head (`78 passed`; Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2)) |
| `5971c03` | **Milestone 5.1** | Live cross-platform `headroom_provider` (`locally/headroom.py`) & discrete GPU cold-load VRAM weight admission (`locally/scheduler.py`, `tests/test_phase5_headroom.py`) |
| `4daac9a` | **Milestone 5.2** | Weight-preserving dynamic context grow & shrink (`EmbeddedLlamaBackend.resize_context`, `FakeBackend.resize_context`, coarse-tier hysteresis & idle/pressure shrink in `InferenceScheduler`, live RTX 3060 CUDA verification, `tests/test_phase5_dynamic_context.py`) |
| `a886ed6` | **Milestone 5.3** | `StageMemoryCoordinator` shrink-before-stage reservations (`locally/headroom.py`) & bounded video-frame OCR + `D14` confirmation pipeline (`locally/experiments/video_frames.py`, `tests/test_phase5_stage_reservations_and_ocr.py`) |

---

## 2. Detailed Record of Completed Milestones

### Milestone 5.1 — Cross-Platform Live `headroom_provider` & Memory-Aware Admission (`5971c03`)

**Files added / modified:**
- `locally/headroom.py` *(new)*
- `locally/scheduler.py` *(modified — discrete GPU cold-load VRAM requirement now includes `shared_weights_bytes + _reservation_for(spec)` so cold loads cannot admit when VRAM cannot fit model weights)*
- `tests/test_phase5_headroom.py` *(new — 5 failing-first tests)*

**Architecture & complexity:**
- **Zero-subprocess fast path (\(O(1)\) time, \(O(1)\) space):**
  - **Windows Host RAM:** `ctypes.windll.kernel32.GlobalMemoryStatusEx` returning `min(ullAvailPhys, ullAvailPageFile)` — simultaneously respects physical available RAM (Free + reclaimable Standby) and Windows commit-charge headroom in microseconds.
  - **Windows / Linux NVIDIA VRAM:** Lazy, thread-safe `ctypes` wrapper around `nvml.dll` / `libnvidia-ml.so.1` (`nvmlInit_v2` → `nvmlDeviceGetHandleByIndex_v2` → `nvmlDeviceGetMemoryInfo`).
  - **macOS Apple Silicon Metal (Unified Memory):** Single shared pool counted **once** via `psutil.virtual_memory().available`; `gpu_free_bytes` is strictly kept `None` so unified memory is never double-counted.
  - **Sustained Paging Detection:** Tracks baseline swap used on first non-`None` reading and flips `sustained_paging=True` if swap grows by `>= 128 MiB` (configurable via `HeadroomProviderConfig.sustained_paging_swap_growth_bytes`).
  - **Fail-Honest Unknowns:** Any missing counter or unavailable driver returns `None` — never coerced to `0`.
  - **TTL Cache:** Default `cache_ttl_ms = 250.0` keeps burst scheduler submissions \(O(1)\) without repeated OS/NVML queries; `force_refresh=True` bypasses the cache when post-shrink verification is needed.

**Live Windows RTX 3060 verification (`configs/local.toml`, `use_mmap=false`):**
- `host_available_bytes`: **`5.14 GB`** (native `GlobalMemoryStatusEx`)
- `gpu_free_bytes`: **`10.57 GB`** (native `nvml.dll` against RTX 3060 12 GB)
- `last_probe_ms`: **`< 0.5 ms`** (`0.0 ms` rounded at 4 decimals; zero subprocesses)
- `sustained_paging`: `False`

---

### Milestone 5.2 — Weight-Preserving Dynamic Context Grow & Shrink (`4daac9a`)

**Files modified / added:**
- `locally/inference/base.py` *(added `InferenceBackend.resize_context(new_n_ctx: int) -> RuntimeInfo`)*
- `locally/inference/fake.py` *(implemented `FakeBackend.resize_context` with `resize_call_count`, `last_resize_mode`, `last_resize_ms`, and rollback-safe `ResourceLimitError`)*
- `locally/inference/embedded.py` *(implemented `EmbeddedLlamaBackend.resize_context` via `llama_cpp._internals.LlamaContext` + `LlamaBatch`)*
- `locally/scheduler.py` *(added `prefer_context_resize=True`, `context_tiers`, `idle_shrink_seconds`, `soft_pressure_host_bytes`, `soft_pressure_gpu_bytes`, `_engine_op_lock`, `shrink_context()`, and `SchedulerStats` resize telemetry)*
- `tests/test_phase3_live_and_runtime.py` *(passed `prefer_context_resize=False` in Phase 3's `test_d08` so legacy full-reload contract stays verified alongside Phase 5's default)*
- `tests/test_phase5_dynamic_context.py` *(new — 5 failing-first tests)*

**Key invariants & real-hardware catches:**
1. **Free-Before-Allocate (Peak Memory Guarantee):** `old_batch.close()` and `old_ctx.close()` are strictly invoked **before** allocating the new `LlamaContext(model=llm._model, params=llm.context_params)` so two KV caches never coexist in VRAM or unified RAM.
2. **LIFO Ownership Safety (Live Hardware Catch #1):** Live RTX 3060 testing caught that `llama_cpp._internals.LlamaContext` and `LlamaBatch` expose `.close()` without `__enter__`/`__exit__`. Both are registered onto `llm._stack` via `contextlib.closing(...)`, ensuring `llm.close()` frees them in LIFO order strictly before `llm._model` (`2.50 GB` weights).
3. **Backing Logits Array (Live Hardware Catch #2):** Live RTX 3060 testing caught that `Llama._scores` is a read-only `@property` slicing `self.scores[:self.n_tokens, :]`. Resizing allocates `llm.input_ids` and `llm.scores` (not `llm._scores`), and unit test mocks were tightened to mirror both real C++ wrapper contracts.
4. **OOM Rollback & Cross-Wheel Fallback:** If allocating `new_n_ctx` fails, `EmbeddedLlamaBackend.resize_context` restores `old_n_ctx`/`old_n_batch`/`old_n_ubatch` and re-allocates the prior context cleanly before raising `ResourceLimitError`. If a different `llama-cpp-python` wheel version (e.g., `0.3.38` on macOS) lacks any expected `_internals` attribute, it transparently falls back to `close()` + `load()` (`last_resize_mode = "full_reload_fallback"`).
5. **Hysteresis & Anti-Thrashing:** Back-to-back tasks reuse the expanded tier (`context_tiers`, e.g., `(1024, 2048, 4096, 8192)`) without thrashing. Shrinking triggers **only** on: (a) idle cooldown (`idle_shrink_seconds`), (b) soft memory pressure from `headroom_provider`, or (c) explicit caller / stage request (`scheduler.shrink_context()`).

#### Live Windows RTX 3060 CUDA Hardware Benchmark Results
- **Hardware:** Windows 11 x64 (`10.0.26200`), Intel i7-12700, 16.88 GB RAM, NVIDIA GeForce RTX 3060 12 GB (Driver `610.60`), `llama-cpp-python 0.3.31` (cu130)
- **Model & Config:** `Qwen3-4B-Instruct-2507 Q4_K_M` (`configs/local.toml`, `use_mmap = false`, `n_gpu_layers = -1`, `load_count = 1` across the entire run)
- **Probe task:** Deterministic GBNF structured JSON (`{"group": "Region", "metric": "net"}`) run before and after every resize

| Step | Transition / Stage | Mode | Latency (`ms`) | Speedup vs Cold Load | Host RSS (`MiB`) | PID Dedicated VRAM (`MiB`) | VRAM Delta (`MiB`) | NVML Free VRAM (`MiB`) | JSON Output |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0 | Before load | — | — | — | `25.18` | `0.00` | — | `10,837.23` | — |
| 1 | Cold load (`n_ctx=2048`) | `load` | `923.83` | `1.0×` | `679.14` | `2,832.88` | — | `8,023.12` | — |
| 2 | Gen @ `2048` | `generate` | `681.15` | — | `972.48` | `2,870.88` | baseline | `7,985.50` | **PASS** |
| 3 | **Grow `2048 → 4096`** | `context_only` | **`27.69`** | **`33.4×`** | `962.46 → 975.18` | `3,158.89` | **`+288.01`** | `7,697.50` | **PASS** |
| 4 | **Grow `4096 → 8192`** | `context_only` | **`45.57`** | **`20.3×`** | `966.80 → 978.86` | `3,798.89` | **`+640.00`** | `7,057.50` | **PASS** |
| 5 | **Shrink `8192 → 2048`** | `context_only` | **`24.61`** | **`37.5×`** | `967.36 → 978.48` | **`2,870.88`** | **`-928.01`** | **`7,985.50`** | **PASS** |
| 6 | **Shrink `2048 → 1024`** | `context_only` | **`15.61`** | **`59.2×`** | `967.52 → 979.72` | **`2,726.88`** | **`-144.00`** | **`8,130.69`** | **PASS** |
| 7 | After `backend.close()` | `close` | — | — | `597.45` | `116.85` | freed | `10,740.69` | — |

**Key empirical takeaways:**
- **Zero weight reload:** `2.50 GB` weights remained resident on the RTX 3060 across all 4 resizes (`15.61–45.57 ms` vs `923.83 ms` cold reload).
- **Bit-exact VRAM reclamation & zero leak:** Shrinking `8192 → 2048` returned PID Dedicated VRAM to the **exact** `2,870.88 MiB` baseline and NVML Free VRAM to the **exact** `7,985.50 MiB` baseline (`0.00 MiB` leak). Theoretical FP16 KV cache deltas (`288.00 MiB` for `2048 ↔ 4096`, `144.00 MiB` for `2048 ↔ 1024`) matched measured CUDA VRAM to within `0.01 MiB`.
- **5/5 exact structured JSON outputs** across every context tier with zero corruption or sequence drift.

---

### Milestone 5.3 — Stage-Level Memory Reservations + Shrink-Before-Stage + Untrusted OCR `D14` Flow (`a886ed6`)

**Files modified / added:**
- `locally/headroom.py` *(added `StageReservationGrant` and `StageMemoryCoordinator`)*
- `locally/experiments/video_frames.py` *(added optional `reservation_coordinator`, `frame_decoder`, and `ocr_runner` parameters while preserving 100% backward compatibility with existing `D10` callers)*
- `tests/test_phase5_stage_reservations_and_ocr.py` *(new — 4 failing-first tests)*

**What Milestone 5.3 proves:**
1. **Bounded Stage Reservations (`StageMemoryCoordinator.reserve_stage`):** Tracks `reserved_bytes` / `reserved_gpu_bytes` across active non-LLM local stages (e.g., `video_frame_ocr`) and guarantees release in `finally` even when a stage raises an exception.
2. **Automatic Shrink-Before-Stage:** When host/GPU headroom is tight before a stage begins and an attached `InferenceScheduler` has expanded context (`active_n_ctx > min_ctx`), `StageMemoryCoordinator` automatically invokes weight-preserving `scheduler.shrink_context(min_ctx)` (`load_count` stays `1`), forces a fresh headroom probe (`force_refresh=True`), and admits the stage if enough memory was reclaimed.
3. **Fail-Closed Admission:** If headroom remains insufficient after shrink, or if `sustained_paging=True`, raises `ResourceLimitError` before decoding a single frame (`reserved_bytes == 0`).
4. **End-to-End Bounded Video OCR → `D14` Confirmation → Checked Delivery:** Synthetic frame decode + frame-change deduplication (`3` frames decoded → `2` distinct keyframes retained) + untrusted OCR tagging (`annotation_trusted=False`) → `run_reasoning_workflow` halts at `status="needs_confirmation"` (`confirmation_required_fields=("metric",)`, no report written) → matching `UserConfirmation` bound to `(rule, workspace_id, input_digest, untrusted_fields, evidence_ids)` unlocks verified `status="completed"` delivery (`total_formatted="23.00"` exact integer cents).

---

## 3. Current Verified Test Suite Status

Run on Windows x64 inside the offline Phase 4/5 CUDA venv (`Python 3.11`, `pytest 9.2.0`, `llama-cpp-python 0.3.31`):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -m pytest -p no:cacheprovider -q -ra -m "not hardware"
```

**Actual verified result at HEAD (`a886ed6`):**
- **`92 passed, 5 skipped, 1 deselected, 63 subtests passed`** (`0` failures)
- Breakdown of the `5` expected environment skips:
  - `2` Windows non-elevated symlink skips (`tests/test_config.py`, `tests/test_d10_video_experiment.py`)
  - `1` local `ffmpeg` + `tesseract` binary skip (`tests/test_d10_video_experiment.py`)
  - `2` macOS-only Darwin network audit skips (`tests/test_network_audit.py`)
- `+14` brand-new Phase 5 portable tests (`5` in `test_phase5_headroom.py`, `5` in `test_phase5_dynamic_context.py`, `4` in `test_phase5_stage_reservations_and_ocr.py`).

---

## 4. Remaining Phase 5 Work (Next Session Resume Plan)

### Milestone 5.4 — Cross-Platform Live Validation & Soak Stress
1. **Windows CUDA Phase 5 Dynamic-Resize Soak:** Run a bounded multi-tier live CUDA soak (`50–100` alternating short `1024` / medium `2048` / long `4096` tasks with live `LiveHeadroomProvider` + `dynamic_ctx_sizing=True` + `idle_shrink_seconds`) in a disposable `%LOCALAPPDATA%\Locally\...` workspace, verifying:
   - `load_count == 1`, zero VRAM/RSS drift, zero handle leaks, `100%` GBNF/schema accuracy across resizes.
2. **macOS Apple Silicon Metal Parity Verification (`llama-cpp-python 0.3.38`):**
   - Pull `phase5/memory-and-dynamic-context` on Akil Kanwar's Mac (`python3.13` pytest + `python3.12` unittest).
   - Verify `EmbeddedLlamaBackend.resize_context` on `0.3.38` Metal: confirm whether `context_only` succeeds directly on `0.3.38` (or triggers `full_reload_fallback`), measure Metal resize latency (`ms`) and unified memory reclamation (`psutil` + `vm_stat`), and confirm `gpu_free_bytes is None` (zero double-counting).
3. **Optional Live Video OCR on Windows (`ffmpeg` + `tesseract`):** If local offline `ffmpeg` and `tesseract` binaries are provisioned on Windows, run `tests/test_d10_video_experiment.py` end-to-end without the binary skip (already proven on macOS in Phase 3 `D10`).

### Milestone 5.5 — CLI Integration, Decision Log & Final PR Preparation
1. **CLI opt-in flags (`locally/__main__.py`):** Wire optional `--live-headroom` and `--dynamic-ctx` flags (keeping Phase 4 defaults 100% backward-compatible) so operators can run `phase4-eval` / workflows with live `LiveHeadroomProvider` and tiered dynamic context sizing.
2. **Documentation refresh:**
   - Record **D17** (live cross-platform `headroom_provider` + cold-load VRAM weight admission) and **D18** (weight-preserving `_internals.LlamaContext` dynamic grow/shrink + `StageMemoryCoordinator` shrink-before-stage) in `docs/DECISIONS.md` once Akil Kanwar reviews and locks them in.
   - Refresh `docs/PROGRESS.md` with Phase 5 evidence tables (keeping Phase 1–4 historical records intact).
3. **PR sequencing:**
   - Wait for Akil Kanwar's review/approval on Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2) (`phase4/windows-validation` → `phase3/mac-hardening`) before opening a Phase 5 PR from `phase5/memory-and-dynamic-context`.

---

## 5. Quick Resume Commands

```powershell
# Confirm clean Phase 5 branch state
git status -sb
git log --oneline -5

# Re-run full portable test suite (offline venv)
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -m pytest -p no:cacheprovider -q -ra -m "not hardware"
```
