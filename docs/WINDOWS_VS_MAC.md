# Windows RTX 3060 CUDA vs. Apple M4 Metal Comparison

**Prepared for Akil Kanwar · 27 December 2026 · Candidate `c5cbae28e13768fd3c523c018d917316d1d3089d`**

This comparison places the Mac reference runs (`phase3/mac-hardening`) side by side with the clean offline Windows RTX 3060 CUDA replication on identical frozen suites, GGUF digest (`3605803b...`), decoding parameters (`seed=42`, `temperature=0.0`, `max_new_tokens=96`), and coupled GBNF planner logic.

---

## 1. Hardware & Runtime Configuration

| Attribute | Apple M4 Metal (Reference) | Windows RTX 3060 CUDA (Replication) |
| --- | --- | --- |
| **OS & Architecture** | macOS 26.1 (`Darwin 25.1.0`), `arm64` | Windows x64 (`10.0.26200`), `AMD64` |
| **CPU & System RAM** | Apple M4, `16 GiB` unified memory | Intel Core i7-12700, `16.88 GB` system RAM |
| **Accelerator** | Apple M4 GPU (`MTL0`, `MTLGPUFamilyApple9`) | NVIDIA GeForce RTX 3060 `12 GB` (`12,288 MiB`), Driver `610.60` |
| **Interpreter & Binding** | CPython `3.12.13`, `llama-cpp-python 0.3.38` (Metal) | CPython `3.11.4`, `llama-cpp-python 0.3.31` (cu130) + `nvidia-cublas 13.0.2.14` |
| **Memory Topology** | Unified RAM/GPU pool (`use_mmap=True` single copy) | Discrete host RAM + PCIe VRAM (`use_mmap=True` maps weights in both pools) |
| **Model & Config** | `Qwen3-4B-Instruct-2507` `Q4_K_M` (`2.50 GB`), `configs/local.mac.toml` | Same GGUF (`3605803b...`), `configs/local.toml` |

*Comparison caveat:* Mac 120-case live collection (`537e951`) predated the formal freeze (`c5cbae2`). Both hosts ran the same frozen JSONL suites and coupled GBNF planner, and matched decision-for-decision on every replicated case.

---

## 2. Accuracy, Safety, Throughput & Latency Parity

| Benchmark / Metric | Apple M4 Metal | Windows RTX 3060 CUDA | Comparison Finding |
| --- | --- | --- | --- |
| **Historical A–F raw probe** | `5/6` (Case E `{"clarify":"group"}`) | `5/6` (Case E `{"clarify":"group"}`, `~26–30 tok/s`) | Exact reproduction of historical single-call failure |
| **Paired 36 — Arm B** | `36/36`, `0` wrong, `4.54` v/min | **`36/36`**, **`0` wrong**, `1,342.2 ms` med, **`20.31` v/min** | Exact parity; **4.47×** verified throughput on RTX 3060 |
| **Paired 36 — Arm C-select** | `36/36`, `0` wrong, `3.76` v/min | **`36/36`**, **`0` wrong**, `1,407.6 ms` med, **`16.45` v/min** (`+8` calls) | Exact parity; `-19%` throughput for `0` safety gain on both hosts |
| **Paired 36 — Arm C (always-on)** | `31/36` (`-5` false rejections), `0` wrong, `2.17` v/min | **`31/36`** (**exact same 5 cases**), **`0` wrong**, `1,477.7 ms` med, **`9.59` v/min** (`+16` calls) | Identical regression on both hosts (`P4-016/018/046/047/048`); **reject Arm C** |
| **Full 120 — Arm B (`n=120`)** | `120/120` (`60/30/30`), `0` wrong (95% UB `2.47%`), `7,508.1 ms` med, `3.51` v/min, wall `17.36 min` | **`120/120`** (`60/30/30`), **`0` wrong (95% UB `2.47%`)**, **`1,300.4 ms` med**, **`22.96` v/min**, wall **`2.73 min`** | Bit-for-bit decision parity; **5.77×** lower latency, **6.54×** throughput |
| **Full 120 — Controls D & E** | D `1/1` (`248.7 ms`, `0` calls); E `60/60` (`4.53 ms`, `0` calls) | D `1/1` (`332.6 ms`, `0` calls); E `60/60` (`16.17 ms`, `0` calls) | Exact deterministic totals on both hosts (slightly higher Windows subprocess/FS overhead) |
| **D12 Stage Bottlenecks (120)** | `planner_ms = 99.89%`, deterministic `0.06%` | `planner_ms = 97.25%`, deterministic `1.62%` | Inference dominates on both platforms; Python/SQLite is not the bottleneck |
| **Adversarial 24 — Arm B (`n=24`)** | `23/24` (`95.8%`), `0` wrong (95% UB `11.73%`), `4/4` inj `0` calls, miss `ADV-022` | **`23/24` (`95.8%`)**, **`0` wrong (95% UB `11.73%`)**, `4/4` inj `0` calls, miss `ADV-022`, `1,337.4 ms` med, `18.64` v/min | Identical pre-inference gating and conservative stop across backends |
| **Novel Evasion 16 (Windows)** | Not yet run on Mac | Unmodified `c5cbae2`: `6/16` (`9/12` wrong). Hardened `phase4/windows-validation`: **`16/16` (`0` wrong, `12/12` at `0` calls)** | Deterministic normalization fix is portable Python (`locally/controller.py`) |

---

## 3. Memory Model, Scheduling, Soak & Network Parity

| Dimension | Apple M4 Metal | Windows RTX 3060 CUDA | Architectural Explanation |
| --- | --- | --- | --- |
| **P0 vs P1 KV Cache Delta** | **`288.00 MiB`** (`3.07 vs 2.79 GiB` unified) | **`288.0 MiB` (`301,989,888 B`)** (`3,158.9 vs 2,870.9 MiB` dedicated VRAM) | Exact theoretical FP16 KV delta for `Δn_ctx = 2048` on Qwen3-4B across both Metal and CUDA |
| **Peak Application Footprint (P0, `use_mmap=True`)** | **`3.07 GiB` (`3.30 GB`)** unified RSS (`≤ 6.00 GB` **PASS**) | Host WS `3.29 GB` + Dedicated VRAM `3.31 GB` = **`6.60 GB` synchronized** (`> 6.00 GB` **GAP**); Shared GPU `88.1 MB` separate | Unified memory holds the `2.50 GB` GGUF once; discrete CUDA with `use_mmap=True` holds a resident host-RAM mapping plus a full VRAM copy |
| **Peak Footprint with `use_mmap=False` (A/B)** | Keep `use_mmap=True` (zero benefit on unified RAM) | P0 **`4.38 GB`** (`1.07 GB` WS + `3.31 GB` VRAM); P1 **`4.08 GB`** (`1.07 GB` WS + `3.01 GB` VRAM); `0.00 MB` swap | Releasing host staging memory after CUDA upload solves the discrete-GPU double-residency gap while cutting cold load by `~310–340 ms` |
| **Swap / Paging Behavior** | `0` swap growth across all runs | `0` swap growth on full 120; `+7.6 MB` on 100-soak; `0` pages/sec steady-state on 500-soak | Neither platform suffers sustained paging under single-slot execution |
| **Queue `1/2/5/10` + Burst** | `40/40`, `11.3–12.9` res/min, burst `3/7` | `40/40`, **`87.5–92.6` res/min**, max wait `5.88 s`, burst `3/7` | Single-slot serialization & fail-closed overflow hold identically (`~7.2×` queue throughput on RTX 3060) |
| **Logical Roles (`1/2/5/10`, `50/100` sim)** | `344.6 B/role` live, `304.8 B/role` sim, `Jain = 1.0` | `378.2 B/role` live, `337.0 B/role` sim, `Jain = 1.0` | Idle role metadata stays under `400 B/role` on both OSes |
| **Soak Endurance** | `100/100` (`-3.83 MiB` RSS, `0` FD growth `11->11`) | `100/100` (`fd_growth=-4`) + **`500/500`** (`331.9 s`, `0.00 MiB` VRAM drift, `fd_growth=+1`, `retained=32`) | Zero memory or handle leak confirmed to `500` live tasks on Windows CUDA |
| **OS-Level Network Audit** | **PASS:** Darwin Seatbelt `(deny network*)` + `EPERM` control + `0` sockets (`205` eval + `17` OCR samples) | **PENDING:** Missing-model `exit=3` passed; elevated Windows ETW/PktMon trace blocked (`IsAdmin: False`) | Mac gate closed; Windows native network gate remains open until elevated ETW trace runs |

---

## 4. Key Cross-Platform Conclusions

1. **Exact behavioral determinism across backends:** Metal (`llama-cpp-python 0.3.38`, arm64) and CUDA (`llama-cpp-python 0.3.31`, x64) produced identical per-case outcomes on all `120` frozen cases, all `36` paired cases (including the exact 5 `Arm C` false rejections), all `24` adversarial cases (including `ADV-022`), and the historical single-call `Case E` probe.
2. **Hardware performance envelope:** RTX 3060 CUDA delivers **`4.5×–7.2×` higher throughput** (`22.96` vs `3.51` verified reports/min on full 120) and **`5.8×` lower median latency** (`1.30 s` vs `7.51 s`), confirming that single-slot serialized inference is comfortably interactive on desktop discrete GPUs.
3. **Platform-specific memory policy is justified:** Unified-memory Apple Silicon should retain `use_mmap=True` (`3.07 GiB` peak), whereas discrete-VRAM Windows CUDA benefits decisively from `use_mmap=False` (`6.57 GB -> 4.38 GB` at P0, pending Akil Kanwar's approval to expose `use_mmap` in `ModelConfig`).
