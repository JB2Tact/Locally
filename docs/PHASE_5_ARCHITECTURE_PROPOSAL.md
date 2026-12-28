# Phase 5 • Memory & Scheduling Architecture Proposal

**Status:** **Proposal retained for review.** Implementation has started on `phase5/memory-and-dynamic-context`; see [PHASE_5_HANDOFF.md](PHASE_5_HANDOFF.md). D17/D18 are not locked.  
**Prepared for:** Akil Kanwar · 27 December 2026  
**First Milestone:** Live cross-platform `headroom_provider` (Milestone 5.1)

---

## 1. Current Phase 4 Limitations (Why Static Allocation Stops Scaling in Phase 5)

In Phase 4, Akil Kanwar approved keeping `dynamic_ctx_sizing = False` and the profile-aware static `MemoryBudget.for_config(config)` while retaining the experimental dynamic sizing helpers in `locally/scheduler.py` (`calculate_context_size`, `_maybe_grow_context_unlocked`). That is optimal for the bounded single-CSV Phase 4 workflow, where prompt lengths stay well inside `P1` (`2048`) and no external decoder or OCR worker competes for RAM.

However, static allocation has **four concrete limitations** once Phase 5 introduces local video decoding, OCR extraction, and longer multi-frame prompts:

1. **No live OS headroom admission (`headroom_provider = None`):** `MemoryBudget` checks static compile-time estimates (`weights + KV + overhead <= max_total_bytes`), so it cannot see that a browser, IDE, or FFmpeg/Tesseract worker already consumed `12 GB` of a `16 GB` laptop before `ensure_loaded()` runs.
2. **All-or-nothing context sizing:** Running fixed `P0` (`4096`) reserves `576 MiB` of FP16 KV cache even for 350-token prompts (`288 MiB` more than `P1`), while fixed `P1` (`2048`) rejects valid 2,500-token multi-observation prompts unless the user manually switches profiles.
3. **Stop-the-world model reload on context growth:** `llama_cpp.Llama(...)` binds KV allocation to model construction. Growing `n_ctx` via `_maybe_grow_context_unlocked` closes and reloads the `2.50 GB` GGUF (`~1.0 s` on RTX 3060 `use_mmap=False`; `~0.5 s` on Apple M4 Metal), increments `load_count`, and risks a transient memory spike if driver buffers are not immediately returned.
4. **No cross-stage resource reservation:** Phase 5 pipelines run sequential or pipelined stages (`FFmpeg` decode -> change-detector frame queue -> `Tesseract` OCR -> `Qwen3-4B` planner). Without explicit bounded reservations, peak concurrent memory can quietly breach the `6 GB` tutorial budget.

---

## 2. Milestone 5.1 — Cross-Platform RAM & GPU Resource Monitoring (`headroom_provider`)

**Real example:** On a 16 GB Windows RTX 3060 workstation with a browser using `10 GB` RAM and another app holding `5 GB` VRAM, static `MemoryBudget` approves loading `P0` (`4.33 GB`), causing Windows paging or a CUDA OOM crash mid-load.

### Proposed Architecture
Introduce a pure-observation `ResourceHeadroomSnapshot` dataclass and a platform-specific `headroom_provider` wired into `InferenceScheduler`:

| Platform | Host RAM Signal (Reclaimable-Aware) | GPU / Accelerator Signal | Unknown Handling |
| --- | --- | --- | --- |
| **Windows x64 CUDA** | `psutil.virtual_memory().available` (includes Standby Cache) + `\Memory\Committed Bytes` vs commit limit (`GlobalMemoryStatusEx`) | Per-device free VRAM via NVML (`nvmlDeviceGetMemoryInfo`, optional venv/system DLL) or `nvidia-smi` cached poll + WDDM `\GPU Process Memory(pid_*)` | Any unavailable counter stays `None` (never coerced to `0`); admission policy logs `headroom_unknown` and falls back to static `MemoryBudget` unless `strict_headroom=True`. |
| **macOS Apple Silicon Metal** | `vm_stat` / `psutil.virtual_memory().available` (free + inactive + purgeable unified pages) + `sysctl vm.swapusage` | Single unified pool (never add host + Metal — count shared pages once); track process physical footprint (`phys_footprint` via `task_info` / `rusage`) | Same fail-honest `None` rule. |
| **CPU Diagnostic** | Host `available` RAM + swap delta | `gpu_free_bytes = None` (not applicable) | Explicit `cpu` label. |

- **Time & Space Complexity:** \(O(1)\) per admission check (cached TTL `250–500 ms` so burst queue submissions do not spawn subprocesses per task); \(O(1)\) memory (`< 1 KB` snapshot).
- **Trade-off:** Using OS `available` bytes avoids false rejections caused by Windows Standby File Cache or macOS inactive file cache, at the cost of a ~100–200 MB estimation margin during sudden background allocation spikes (mitigated by a configurable safety floor, e.g., `512 MiB` host + `512 MiB` VRAM).
- **Small Verification Test:** Inject a fake `headroom_provider` returning `available_host_bytes = 256 MiB` -> verify `InferenceScheduler.ensure_loaded()` refuses load cleanly with `ResourceLimitError` (`load_count == 0`) instead of triggering OOM or swap thrashing.

---

## 3. Dynamic Context Sizing

**Constraint:** Qwen3-4B FP16 KV cache costs **`147,456 B/token`** (`36 layers × 8 kv_heads × 128 head_dim × 2 (K+V) × 2 B`).
- `n_ctx = 1024` -> `144 MiB` KV
- `n_ctx = 2048` -> `288 MiB` KV
- `n_ctx = 4096` -> `576 MiB` KV
- `n_ctx = 8192` -> `1,152 MiB` KV

### Proposed Policy (Tiered Bucket Sizing)
Instead of resizing on every 256-token boundary (which causes reload thrashing), quantize context into **coarse power-of-two / half-step tiers**: `[1024, 2048, 3072, 4096, 6144, 8192]`:
- Start at `min_ctx = 2048` (covers 100% of Phase 2/4 prompts with zero resizes, matching `P1`).
- Only promote upward to the smallest tier `>= calculate_context_size(input_tokens, output_limit)` when a task exceeds current `n_ctx` **and** `headroom_provider` confirms `delta_kv_bytes + safety_margin <= free_gpu_bytes`.
- **Hysteresis / shrink-on-idle (optional):** Only shrink back to `min_ctx` after `N` consecutive idle seconds (e.g., `60 s`) or under explicit low-memory pressure — never ping-pong between consecutive requests.
- **Trade-off:** Coarse tiers waste up to `512–1024` tokens (`72–144 MiB`) of KV slack per tier, in exchange for eliminating `>90%` of context recreation events.

---

## 4. Context Recreation (Grow & Shrink) Without Model Weight Reload

**Verified in installed `llama-cpp-python 0.3.31`:** Inspection of `llama_cpp._internals` confirms that `Llama` already separates the read-only `2.50 GB` quantized weights (`self._model: LlamaModel`) from the mutable KV context (`self._ctx: LlamaContext`, created via `llama_init_from_model(self._model.model, params)` and destroyed via `llama_free(self.ctx)`). We do **not** need to write custom C++ or raw C-ABI bindings from scratch to support weight-preserving **grow and shrink**.

### Proposed `EmbeddedLlamaBackend.resize_context(new_n_ctx)` Contract
Under `_gen_lock` (guaranteeing zero active generation):
1. **Free before allocate:** Close old `self._ctx` (`llama_free`) and old `self._batch` *before* allocating the new context so two KV buffers never coexist in VRAM/RAM.
2. **Recreate KV + scratch buffers only:** Update `context_params.n_ctx = new_n_ctx` (clamping `n_batch` and `n_ubatch`), instantiate a fresh `LlamaContext(model=self._model, params=context_params)` + `LlamaBatch(...)` reusing the already-resident `2.50 GB` `self._model`, reallocate the small NumPy `input_ids` / `scores` arrays, and reset `n_tokens = 0`.
3. **Leak-proof lifecycle & OOM rollback:** Track the replacement `_ctx` / `_batch` on an explicit cleanup stack so `backend.close()` releases everything deterministically. If allocating a larger `new_n_ctx` fails with OOM, attempt recovery back to `old_n_ctx` or close cleanly so the backend is never left half-initialized.
4. **Cross-wheel safety gate:** Because `_internals` is a private `llama-cpp-python` surface, verify attribute compatibility across both pinned wheels (`0.3.31` Windows cu130 and `0.3.38` Mac Metal) via dedicated unit + hardware tests, falling back cleanly to safe full reload if a future wheel changes internal attributes.

### Two Candidate Options (Trade-Off Analysis)

| Option | Mechanism | Grow / Shrink Latency | Complexity & Maintenance Risk |
| --- | --- | ---: | --- |
| **Option A (Fallback):** High-level `llama_cpp.Llama` full reload with coarse tiers | Close and reload full `2.50 GB` model on tier change | `~500–1,000 ms` | **Low** — public API only, zero internal-attribute coupling; unsuitable for frequent shrink. |
| **Option B (Recommended for Milestone 5.2):** `EmbeddedLlamaBackend.resize_context(new_n_ctx)` via `_internals.LlamaContext` reusing resident `self._model` + Option A fallback | Free old `LlamaContext` (`llama_free`) and allocate new `LlamaContext` (`llama_init_from_model`) without touching `2.50 GB` weights | **`~20–60 ms`** (KV alloc only, `0` weight I/O) | **Medium** — touches private `_internals` (`_ctx`, `_batch`, `_model`), mitigated by strict compatibility checks + Option A fallback + pinned offline wheels. |

### Hysteresis Rules for Shrinking (Preventing Thrashing)
Even at `~20–60 ms`, shrinking on every single short request can thrash CUDA/Metal allocators. Combine `resize_context` with:
- **Coarse buckets:** `[1024, 2048, 4096, 8192]` (`min_ctx = 2048` default).
- **Grow on demand:** Step up immediately to the smallest bucket fitting `prompt_tokens + max_new_tokens` once `headroom_provider` confirms `delta_kv + safety_margin <= free_memory`.
- **Shrink only on hysteresis triggers:** Step down to `min_ctx` (reclaiming `288 MiB` for `4096 -> 2048`, `864 MiB` for `8192 -> 2048`) only when:
  1. The scheduler has been **idle for `>= 60 s`**, OR
  2. **`headroom_provider` signals soft memory pressure**, OR
  3. **A heavy non-LLM stage (e.g., FFmpeg/OCR) requests a reservation** while `active_n_ctx > min_ctx`.

---

## 5. Memory-Aware Task Admission

### Proposed Two-Gate Admission Flow (`O(1)` per submission)
1. **Queue Admission (at `submit()`):** Keep existing atomic `max_waiting` and `max_outstanding` caps (`R5`, fail-closed with `QueueFullError`). Reject obviously oversized prompts (`prompt_tokens + max_new_tokens > max_ctx`) immediately with `ContextOverflowError` before occupying a queue slot.
2. **Execution Admission (before worker dispatch):**
   - Query `headroom_provider()`.
   - Estimate incremental requirement:
     - Model already loaded & fits current `n_ctx` -> `required = scratch_margin` (`~64 MiB`).
     - Model unloaded -> `required = profile_weights + kv(min_ctx) + safety_margin`.
     - Context growth needed -> `required = delta_kv + compute_graph_margin`.
   - If `available < required`, **do not crash or trigger silent CPU fallback**: transition the task cleanly to `runtime_unavailable` / `ResourceLimitError` with structured telemetry (`required_bytes`, `available_bytes`, `pool="host"|"vram"`).

---

## 6. KV Cache Optimization

| Technique | Memory Saved on Qwen3-4B (`n_ctx = 4096`) | Accuracy / Safety Risk | Recommendation |
| --- | ---: | --- | --- |
| **FP16 KV (`f16`, current baseline)** | `0 MiB` (`576 MiB` total) | Zero quantization drift (verified `120/120` on both OSes) | **Keep as default** while `P0` with `use_mmap=False` is only `4.33 GB` (`≤ 6.00 GB`). |
| **`Q8_0` KV (`type_k=q8_0, type_v=q8_0`)** | `~270 MiB` (`~50%` KV reduction -> `~306 MiB`) | Low drift, **must** re-run frozen `cases_120` + `adversarial_24` before enabling | Candidate Phase 5 experiment only if `n_ctx >= 8192` is needed. |
| **`Q4_0` KV** | `~400 MiB` (`~70%` KV reduction) | Higher risk of quote-grounding/negation drift on 4B models | Reject unless paired benchmark proves `0` wrong reports and `≥119/120`. |
| **KV Reset (`llm.reset()`) between tasks** | Guarantees `0` cross-workspace KV retention | Zero drift; already enforced (`100%` of live turns) | **Mandatory invariant — never disable across workspaces.** |

---

## 7. Bounded Resource Reservations (Phase 5 Multimodal Pipeline)

To stay strictly inside the **`6.00 GB` tutorial budget** during Phase 5 local video-demonstration ingestion (`docs/PHASE_5.md`):
- **Stage Mutual Exclusion (Preferred):** Run `FFmpeg` frame decoding + `Tesseract` OCR **to completion and release child processes** before calling `InferenceScheduler.ensure_loaded()`. Peak footprint becomes \(\max(\text{media\_stage}, \text{llm\_stage})\) instead of \(\text{media\_stage} + \text{llm\_stage}\).
- **Bounded Frame Queue (`O(K)` memory):** Cap decoded keyframes to `max_frames <= 10` downscaled RGB/grayscale buffers AND enforce a strict `max_decoded_bytes` ceiling (e.g., `<= 64 MiB` total decoded frame memory), plus bounded temporary scratch disk (`<= 256 MiB`) cleaned in `finally:` blocks.
- **Reservation Ledger:** Track active reservations in `ResourceReservation(owner, host_bytes, vram_bytes, disk_bytes)` inside the scheduler so concurrent tasks or media workers cannot overcommit shared host RAM.

---

## 8. Low-Memory Recovery & Graceful Degradation

When `headroom_provider` observes host RAM or GPU VRAM dropping below the safety floor (or a native `ResourceLimitError` occurs):

1. **Never silently fall back to CPU (`Design Boundary #1` / `R10`).** GPU configs must fail explicitly rather than silently running 10× slower on CPU.
2. **Tiered Recovery Ladder:**
   - **Level 1 (Soft Pressure — available `< 1.0 GiB`):** Trigger pressure-based `resize_context(min_ctx)` shrink (`~20–60 ms`, reclaiming `288–864 MiB` without unloading weights), reject context growth above `min_ctx`, keep serving requests that fit `min_ctx`, and run `gc.collect()` between turns.
   - **Level 2 (High Pressure — available `< 512 MiB` or sustained swap growth `> 64 MiB`):** Pause new reasoning task admissions (`ResourceLimitError` with actionable message), allow in-flight generation to complete cleanly, and release idle model handles (`scheduler.close()`) if idle timeout expires.
   - **Level 3 (Always-Available Deterministic Core):** Zero-model `Arm D` replay (`replay_verified_skill`) and independent SQLite verification continue working at `< 60 MB` RAM with `0` VRAM — users can always run previously approved procedures even under severe desktop memory pressure.

---

## 9. Proposed Phase 5 Execution Sequence (For Akil Kanwar's Approval)

1. **Milestone 5.1 — Live Cross-Platform `headroom_provider`:** Implement `host_available`, `commit_headroom`, and `gpu_free_vram` (fail-honest `None`) + memory-aware admission tests (no behavioral change to Phase 4 frozen defaults).
2. **Milestone 5.2 — Weight-Preserving Dynamic Context Grow & Shrink (`resize_context`):** Prototype and benchmark `EmbeddedLlamaBackend.resize_context(new_n_ctx)` (`2048 -> 4096 -> 2048` and `8192 -> 2048`) on both Windows RTX 3060 CUDA (`0.3.31`) and Apple M4 Metal (`0.3.38`), verifying `~20–60 ms` resize latency, actual OS-counter VRAM/unified-RAM reclamation (`-288 MiB` / `-864 MiB`), zero model weight reloads (`load_count == 1`), clean OOM rollback, and hysteresis cooldown triggers.
3. **Milestone 5.3 — Bounded Local Video-Frame OCR Demonstration:** Wire stage-separated `FFmpeg` + `Tesseract` keyframe OCR (releasing media workers and/or shrinking LLM context before overlap) with `D14` mandatory user confirmation for OCR-supplied rule fields and zero-model `Arm D` replay on new files.
4. **Milestone 5.4 — Profile-Gated KV Quantization (Optional):** Evaluate `Q8_0` KV cache only if real multi-frame Phase 5 prompts regularly demand `n_ctx >= 8192`, gated on matched `cases_120` + `adversarial_24` parity (`0` wrong reports).
