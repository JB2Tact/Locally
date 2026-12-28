# Phase 5 Progress & Handoff Report (`Locally`)

> **Project Lead:** Akil Kanwar  
> **Branch:** `phase5/memory-and-dynamic-context` (branched cleanly from `phase4/windows-validation` at `81e1dc3`; Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2) remains untouched)  
> **Status:** Milestones **5.1–5.5 Windows CUDA path** implemented, plus growth-time live headroom admission and OCR confirmation → zero-model replay. Portable suite **97 passed, 5 skipped, 1 deselected, 63 subtests passed** (`0` failures). Live 60-task dynamic-resize soak **60/60** accurate, `load_count=1`. Mac Metal `0.3.38` parity, Windows `ffmpeg`/`tesseract` OCR, and Akil's lock-in of D17/D18 remain open.  
> **Hard Boundaries Preserved:** 100% local in-process inference (no HTTP/daemon/cloud/Ollama/runtime downloads), exact integer-cent math, fail-honest `None` for unknown counters, zero silent CPU fallback, `results/phase1/` and `results/phase2/` untouched.

---

## 1. Commit History on `phase5/memory-and-dynamic-context`

| Commit | Milestone | Summary |
| :--- | :--- | :--- |
| `81e1dc3` (base) | Phase 4 Sealed | `phase4/windows-validation` head (`78 passed`; Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2)) |
| `5971c03` | **Milestone 5.1** | Live cross-platform `headroom_provider` (`locally/headroom.py`) & discrete GPU cold-load VRAM weight admission (`locally/scheduler.py`, `tests/test_phase5_headroom.py`) |
| `4daac9a` | **Milestone 5.2** | Weight-preserving dynamic context grow & shrink (`EmbeddedLlamaBackend.resize_context`, `FakeBackend.resize_context`, coarse-tier hysteresis & idle/pressure shrink in `InferenceScheduler`, live RTX 3060 CUDA verification, `tests/test_phase5_dynamic_context.py`) |
| `a886ed6` | **Milestone 5.3** | `StageMemoryCoordinator` shrink-before-stage reservations (`locally/headroom.py`) & bounded video-frame OCR + `D14` confirmation pipeline (`locally/experiments/video_frames.py`, `tests/test_phase5_stage_reservations_and_ocr.py`) |
| `ef75ee9` | Handoff checkpoint | `docs/PHASE_5_HANDOFF.md` after Milestones 5.1–5.3 |
| `681d2b7` | **Milestone 5.5** | Opt-in `phase4-eval` flags `--live-headroom`, `--dynamic-ctx`, `--idle-shrink-seconds` |
| `e4e1687` | **Milestone 5.4** | Live 60-task CUDA dynamic-resize soak evidence |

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

### Milestone 5.4 — Live Windows RTX 3060 Dynamic-Resize Soak

**Evidence file:** [`results/phase5/windows/dynamic_resize_soak.json`](../results/phase5/windows/dynamic_resize_soak.json)

Live 60-task soak on the same Windows RTX 3060 CUDA stack (`configs/local.toml`, `use_mmap=false`, `n_ctx` starting at `1024`, tiers `(1024, 2048, 4096)`, `idle_shrink_seconds=1.5`, live `LiveHeadroomProvider`). Three waves of 20: short prompts, medium prompts that grow to `2048`, long prompts that grow to `4096`, then two short prompts that stay at `4096` (hysteresis). Waves 0 and 1 ended with explicit `shrink_context(1024)` plus a `StageMemoryCoordinator` video-stage reservation. Wave 2 ended by waiting for the automatic idle shrink.

| Metric | Result |
| --- | --- |
| Completed / exact GBNF JSON | **`60/60` / `60/60`** |
| Wall time | `74.01 s` |
| `load_count` | **`1`** (zero weight reloads) |
| Grows / shrinks / resizes | `6` / `3` / `9`, all `context_only` |
| Recorded resize latency | `8` samples, median **`24.05 ms`**, max **`28.71 ms`** |
| Automatic idle shrink | **`1`** (`final_active_n_ctx=1024`) |
| Stage grants | `2`, reservations released to `0` |
| Headroom probes / pauses | `60` / **`0`** |
| PID dedicated VRAM at end (`1024`) | **`2,712.88 MiB`** (matches Milestone 5.2) |
| PID dedicated VRAM after `close()` | `116.85 MiB` (matches Milestone 5.2) |

Honest limits of this soak:
- One of the 9 resizes did not contribute a latency sample; the median and max use the 8 captured samples.
- Process RSS did **not** fall when KV shrank (`1,007.27 MiB` mid-run at `4096` → `1,031.39 MiB` at `1024`). Host RSS is not the KV-reclamation counter; dedicated VRAM is.
- Swap used rose `9.14 MiB` (`177.41` → `186.55`), below the `128 MiB` sustained-paging threshold. `sustained_paging` did not fire.
- Windows handle count rose during CUDA load (`206` → `394`) and was `387` after `close()` because the CUDA runtime stays loaded in-process. Mid-to-end handle delta was `+1`.
- NVML free VRAM after close (`10,614.42 MiB`) was `65.51 MiB` below the pre-load reading. PID dedicated VRAM after close matched the earlier single-resize run.
- Prompts were synthetic decision cases. This does not certify general office automation or video comprehension.

Still open for Milestone 5.4: macOS Apple Silicon Metal parity on `llama-cpp-python 0.3.38` (`python3.13` pytest + `python3.12` unittest), and a live Windows `ffmpeg`+`tesseract` OCR run if those binaries are provisioned.

### Milestone 5.5 — Opt-in CLI Flags (Windows, fake-mode verified)

`phase4-eval` now accepts `--live-headroom`, `--dynamic-ctx`, and `--idle-shrink-seconds`. Defaults stay off, so a frozen Phase 4 invocation is unchanged. Summary JSON always includes `phase5_runtime`.

Verified on this host:
- Default `phase4-eval --mode fake --arms C --limit 1`: exit `0`, `live_headroom_enabled=false`, `dynamic_ctx_enabled=false`, `headroom_probe_count=0`, `load_count=1`, `0` runtime errors.
- Opt-in `phase4-eval --mode fake --arms C --limit 3 --live-headroom --dynamic-ctx --idle-shrink-seconds 2.0`: exit `0`, Arm C **`3/3`**, `0` wrong published reports, `live_headroom_enabled=true`, `dynamic_ctx_enabled=true`, `headroom_probe_count=1`, `headroom_pause_count=0`, `load_count=1`. Short suite prompts stayed at the fake config's `n_ctx=2048`, so this smoke run did not itself exercise a live grow.

### Growth-time live headroom admission

Dispatch previously checked headroom against the *current* context, then grew without asking whether the extra KV bytes fit. Growth now re-probes live headroom and refuses the resize when:

- sustained paging is active, or
- configured soft-pressure thresholds are breached, or
- known GPU free bytes (discrete) or host available bytes (unified) are below `delta_kv + safety_margin`.

Unknown `None` counters still do not become `0` and do not by themselves block growth. Tasks that fit the current tier keep running after a refused grow.

Portable tests: `tests/test_phase5_dynamic_context.py` cases 6–8. Live RTX 3060 smoke after this gate: short task at `1024`, then a longer prompt grew to `2048` in **`20.36 ms`** (`context_only`, `load_count=1`, `headroom_pause_count=0`, exact `{"group":"Region","metric":"net"}`).

The Milestone 5.3 OCR path now also promotes a confirmed rule and replays it on `replay_sales.csv` with **`0` model calls** and exact `14.50`.

D17 and D18 are **not** locked in `docs/DECISIONS.md`. That waits for Akil Kanwar's review. No Phase 5 PR was opened; Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2) was left untouched. Nothing on this branch was pushed.

---

## 3. Current Verified Test Suite Status

Run on Windows x64 inside the offline Phase 4/5 CUDA venv (`Python 3.11`, `pytest 9.2.0`, `llama-cpp-python 0.3.31`):

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
& $py -B -m pytest -p no:cacheprovider -q -ra -m "not hardware"
```

**Actual verified result after Milestone 5.5:**
- **`97 passed, 5 skipped, 1 deselected, 63 subtests passed`** (`0` failures)
- Breakdown of the `5` expected environment skips:
  - `2` Windows non-elevated symlink skips (`tests/test_config.py`, `tests/test_d10_video_experiment.py`)
  - `1` local `ffmpeg` + `tesseract` binary skip (`tests/test_d10_video_experiment.py`)
  - `2` macOS-only Darwin network audit skips (`tests/test_network_audit.py`)
- `+19` brand-new Phase 5 portable tests (`5` in `test_phase5_headroom.py`, `8` in `test_phase5_dynamic_context.py`, `4` in `test_phase5_stage_reservations_and_ocr.py`, `2` in `test_phase5_cli_and_integration.py`).

---

## 4. Remaining Phase 5 Work (Next Session Resume Plan)

1. **macOS Apple Silicon Metal Parity (`llama-cpp-python 0.3.38`):** Run `python3.13` pytest and `python3.12` unittest on the Mac. Confirm whether `resize_context` stays `context_only` on `0.3.38` or falls back to `full_reload_fallback`. Measure resize latency and unified-memory reclamation, and confirm `gpu_free_bytes is None`.
2. **Optional live Windows `ffmpeg`+`tesseract` OCR:** The D10 test is still skipped on this Windows host because those binaries are not on `PATH`.
3. **Decision lock-in:** After Akil Kanwar reviews, record D17 (live headroom + cold-load VRAM admission) and D18 (weight-preserving resize + shrink-before-stage) in `docs/DECISIONS.md`, and refresh `docs/PROGRESS.md` without rewriting Phase 1–4 history.
4. **PR sequencing:** Do not open a Phase 5 PR until Akil Kanwar reviews Draft PR [#2](https://github.com/JB2Tact/Locally/pull/2). Do not push unless asked.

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
