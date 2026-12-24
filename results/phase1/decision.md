# Locally Core — Phase 1 Baseline Decision Report

**Prepared for:** Akil Kanwar  
**Date:** 2026-12-22  
**Model tested:** `Qwen3-4B-Instruct-2507` (`Q4_K_M`, `unsloth/Qwen3-4B-Instruct-2507-GGUF`, `2,497,281,120` bytes, `sha256: 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`)  
**Raw evidence:** `results/phase1/runs.jsonl` (60 trial rows), `results/phase1/traces/`, `results/phase1/day2_probe_and_offline_evidence.json`, `results/phase1/day3_p0_p5_summary.json`, `results/phase1/day3_occupancy_and_leak.json`, `results/phase1/day3_p1_af_recheck.json`

## 1. Executive Decision

- **Agent Integration Status:** **DO NOT INTEGRATE YET (Diagnostic Baseline Only).**
  - Under Section 9 of `Locally-Phase-1.md`, a configuration must pass **6/6** short decision cases (A–F) to qualify for agent integration.
  - `Qwen3-4B-Instruct-2507` (`Q4_K_M`) achieved **6/6 format validity** (100% strict JSON compliance with GBNF grammar) but **5/6 intent correctness** on both `P0` (`n_ctx=4096`) and `P1` (`n_ctx=2048`).
  - Failing case: **Case E** (`"Prepare the weekly regional sales report."`) — expected `{"clarify": "metric"}`, actual `{"clarify": "group"}` (`status: wrong_choice`).
  - On the 1,506-token synthetic benchmark prompt (Case B + inventory ledger), it achieved **36/36 (100%)** format + intent accuracy across P0–P5, **3/3** across occupancy checks, and **20/20** across the warm residency check.
- **Proposed Diagnostic Baseline (Windows CUDA):** **Profile P1 (`n_ctx=2048, n_batch=256, n_ubatch=128`)** when 2,048 tokens suffice, or **Profile P0 (`n_ctx=4096, n_batch=256, n_ubatch=128`)** when 4,096-token context headroom is required.
  - **P1** delivers the lowest dedicated VRAM delta (`+2,826 MiB` vs `+3,302 MiB` for P0, saving `~476 MiB` VRAM) with virtually identical warm median latency (`4,452.6 ms` vs `4,459.8 ms`).
  - **P0** keeps total CUDA0 static buffers at `3,027.35 MiB` (`2,375.91 MiB` weights + `576.00 MiB` FP16 KV cache + `75.44 MiB` compute) and `+3,161–3,302 MiB` measured VRAM delta (`~3.3–3.5 GB`), leaving comfortable headroom under the 6 GB (`6,000,000,000` bytes) eventual pipeline target — provided host-side mmap RSS (`~3,075 MiB`) is accounted for carefully and not double-counted with VRAM.

## 2. Device Summary Table

| Device / model / profile | A–F | Load ms | First request ms | Warm median / max ms | Peak Host RSS | Dedicated VRAM Delta (WDDM Est.) | Offline evidence |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| Windows (i7-12700, RTX 3060 12 GB, CUDA 13.0) · `Qwen3-4B-Instruct-2507` `Q4_K_M` · **P0** (`4096/256/128`) | **5/6** (6/6 JSON) | `2,982.1` *(idle: `1,456.8`)* | `4,460.2` *(1,506 tok)* | `4,459.8` / `4,847.5` | `3,075.4 MiB` | `+3,302.0 MiB` *(base `3,831` → peak `7,133 MiB`)* | Partial: 0 sockets (525 polls), 0 net DLL imports, Python guard pass; kernel ETW requires Admin |
| Windows (i7-12700, RTX 3060 12 GB, CUDA 13.0) · `Qwen3-4B-Instruct-2507` `Q4_K_M` · **P1** (`2048/256/128`) | **5/6** (6/6 JSON) | `3,056.4` | `4,978.9` *(1,506 tok)* | `4,452.6` / `4,623.3` | `3,075.4 MiB` | `+2,826.0 MiB` *(base `3,964` → peak `6,790 MiB`)* | Same |
| macOS (Apple Silicon 16 GB, Metal) · pending | Blocked | — | — | — | — | Unified (pending) | Pending macOS host |

## 3. Windows Day 3 Sweep Table (P0–P5, 36 Timed Requests)

All 6 profiles ran in fresh OS processes with identical synthetic prompt digest `8ec012780633...` (`1,506` actual tokens, `max_new_tokens=96`, `temperature=0.0`, `seed=42`, `logits_all=false`, KV cache reset before every request, no prompt reuse).

| Profile | `n_ctx` | `n_batch` | `n_ubatch` | Load (ms) | First TTFT / Total (ms) | Warm Median TTFT / Total / Max (ms) | Warm Prefill / Decode (tok/s) | Peak RSS (MiB) | VRAM Base → Peak / Delta (MiB) | Swap Growth (MiB) | Valid |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | --- | ---: | --- |
| **P0** | 4,096 | 256 | 128 | `2,982.1` | `2,615.6` / `4,460.2` | `2,735.8` / `4,459.8` / `4,847.5` | `550.5` / `9.1` | `3,075.4` | `3,831` → `7,133` / **`+3,302`** | `0.0` | 6/6 |
| **P1** | 2,048 | 256 | 128 | `3,056.4` | `3,061.4` / `4,978.9` | `2,676.9` / `4,452.6` / `4,623.3` | `562.6` / `9.4` | `3,075.4` | `3,964` → `6,790` / **`+2,826`** | `36.2` | 6/6 |
| **P2** | 8,192 | 256 | 128 | `2,677.6` | `2,668.3` / `3,921.3` | `2,663.0` / `4,315.0` / `4,398.3` | `565.5` / `9.6` | `3,081.9` | `3,902` → `7,719` / **`+3,817`** | `0.0` | 6/6 |
| **P3** | 4,096 | 128 | 128 | `2,366.3` | `2,011.6` / `3,177.2` | `2,691.3` / `4,398.5` / `4,590.8` | `559.6` / `9.4` | `3,081.2` | `3,910` → `7,179` / **`+3,269`** | `0.0` | 6/6 |
| **P4** | 4,096 | 512 | 128 | `2,627.4` | `1,960.1` / `2,993.8` | `2,699.7` / `4,469.8` / `5,024.5` | `557.8` / `9.0` | `3,081.0` | `4,007` → `7,260` / **`+3,253`** | `28.9` | 6/6 |
| **P5** | 4,096 | 256 | 64 | `3,015.3` | `3,317.6` / `5,573.3` | `3,042.5` / `5,062.0` / `5,241.7` | `495.0` / `8.3` | `3,080.3` | `3,928` → `7,219` / **`+3,291`** | `19.9` | 6/6 |

*Note on GPU contention:* During the earlier idle-GPU `pytest` A–F probe (`vram_base = 1,432 MiB`), load took `1,456.8 ms`, warm TTFT was `66–76 ms` (85-token prompt), and short JSON decode throughput was **`28.8–32.8 tok/s`**. During the Day 2/3 sweep, unrelated desktop GPU workloads raised `vram_base` to `3,575–4,007 MiB`, reducing decode throughput to `8.3–9.6 tok/s` under WDDM sharing. As noted in Section 8, short 16-token JSON replies are poor sustained generation benchmarks and WDDM per-process VRAM attribution is unavailable; device deltas are estimates.

## 4. Occupancy & 20-Request Warm Leak Check (P0, `n_ctx=4096`)

| Check | Actual Input Tokens | Pre-load RSS (MiB) | Post-load RSS (MiB) | Peak RSS (MiB) | Post-close RSS (MiB) | VRAM Delta Est. (MiB) | Latency (ms) | Valid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Occupancy 512 | `518` | `25.9` | `2,735.1` | `3,072.1` | `594.4` | `+3,161.0` | `2,092.9` | 1/1 |
| Occupancy 2048 | `2,052` | `25.8` | `2,745.7` | `3,072.7` | `594.3` | `+3,173.0` | `4,636.0` | 1/1 |
| Occupancy 3584 | `3,586` | `25.6` | `2,735.1` | `3,072.0` | `593.8` | `+3,185.0` | `7,986.7` | 1/1 |
| Warm Leak (20×) | `1,506` | `25.6` | `2,735.1` | `3,072.5` | `594.0` | `+3,171.0` | med `4,329.6` / max `4,891.3` | 20/20 |

- **Reserved vs. occupied vs. released memory:**
  - `llama.cpp` pre-allocates the full FP16 KV cache buffer (`576.00 MiB` = `288 MiB K + 288 MiB V`) on `CUDA0` at load time (`37/37` layers offloaded; `2,375.91 MiB` model buffer + `576.00 MiB` KV + `75.44 MiB` compute = `3,027.35 MiB`). Consequently, increasing prompt occupancy from `518` → `3,586` tokens keeps peak RSS flat (`3,072.0–3,072.7 MiB`) and VRAM delta within `24 MiB`.
  - Across 20 consecutive warm requests (`1,506` tokens each), host RSS stayed flat (`3,039.7 MiB` on warm #1 → `3,049.2 MiB` on warm #20; min `3,038.9`, max `3,072.5`) and VRAM stayed flat (`7,128` → `7,130 MiB`, `+2 MiB` total drift): **no memory leak observed**.
  - On `close()`, dedicated VRAM returned completely to idle baseline (`4,584 → 1,395 MiB` in the idle run), and host RSS dropped from `~3,072 MiB` to `~594 MiB` (`~568 MiB` retained CUDA driver/DLL/allocator pages inside the Python process, freed at OS process exit).

## 5. Strongest Rejected Alternatives

1. **`P5` (`n_ctx=4096, n_batch=256, n_ubatch=64`)**: Rejected — halving microbatch size slowed warm median latency by `+13.5%` (`5,062.0 ms` vs `4,459.8 ms`) and prefill throughput by `-10.1%` (`495.0` vs `550.5 tok/s`) with negligible memory reduction (`3,291` vs `3,302 MiB` VRAM delta).
2. **`P2` (`n_ctx=8192, n_batch=256, n_ubatch=128`)**: Rejected as default — doubling context adds `+515 MiB` dedicated VRAM (`+3,817 MiB` delta) that is unnecessary for Phase 1 bounded prompts.
3. **`llama-cpp-python==0.3.37` (`v0.3.37-cu130`)**: **Hard hardware rejection** — official wheel was built on an AVX-512 GitHub Actions runner (`AVX512 = 1`), causing `0xc000001d` (`STATUS_ILLEGAL_INSTRUCTION`) on the Intel Core i7-12700 (`PF_AVX512F_INSTRUCTIONS_AVAILABLE = False`). Pinned official **`llama-cpp-python==0.3.31`** (`v0.3.31-cu130`, `AVX2 = 1`, no AVX-512) instead.

## 6. Blockers & Next Repeatable Tests

1. **Case E Intent Failure (`5/6` on A–F) & Quote-Grounded Extraction Finding** *(see `results/phase1/case_e_diagnosis.md`, `case_e_experiments.json`, `exp6_quote_grounded.json`, `exp6b_decomposed_quote_grounded.json`)*:
   - Controlled diagnostics (EXP1–EXP5) confirmed the validator and GBNF grammar reach both `"group"` and `"metric"`, and showed that under single-shot JSON-only prompting `Qwen3-4B-Instruct-2507` `Q4_K_M` never exceeded `5/6` on A–F and silently defaulted `"sales"` → `"gross"` or guessed `"Region"`/`"Product"` (`0/12`–`4/12` on 12 omission phrasings).
   - **EXP6 / EXP6b (assisted, controller-verified)**: Requiring verbatim quote grounding before enum selection dropped wrong confident actions to **`0/26`**, and decomposing `group` and `metric` into two independent quote-first calls (**EXP6b**, zero keyword lists, substring-only verifier) achieved **`26/26` (`100%`)** across frozen A–F (`6/6`), `omission_12` (`12/12`), and `complete_8` (`8/8`) in `~1.14–1.29 s` total at `P1`.
   - **Unseen 60-Case One-Shot Exam (`fixtures/decisions_unseen_60.jsonl`, `sha256: ad00749b108528e71ed2f9d895232ff4f83e9188ad2c3e5c32680a04847beccb`, threshold `>= 70%`)** *(see `results/phase1/unseen_60_report.md` & `unseen_60_eval.json`)*:
     - Frozen single-shot baseline: **`41 / 60` (`68.33%`, FAIL)** with `18` wrong confident actions (`1/20` on clarifications).
     - Frozen **EXP6b** (2-call quote-grounded + substring verifier): **`58 / 60` (`96.67%`, PASS)** with **`20 / 20` (`100%`)** on clarifications and only `1 / 60` wrong confident action (`U04` double-negative), clearing the 70% gate for Phase 2 live testing with the two-call quote-grounded planner pattern.
2. **Benchmark Ledger Reconciled** *(see `results/phase1/ledger_audit.json`)*: `results/phase1/runs.jsonl` contains `60` unique rows = `36` (`P0`–`P5` sweep) + `3` (`P0` occupancy 512/2048/3584) + `21` (`P0` `warm_leak_20`: 1 first + 20 warm), with `prompt_cache_reused=False` on `60/60` and full 1,506-token prompt SHA-256 `8ec0127806337576e785f5fe6c4a929755933bae6f95888ccbcc3defa1e4d3d6`.
3. **macOS Metal Baseline Pending**: No Apple Silicon host was available in this session; F7 cross-platform comparison remains open until run on macOS with the identical GGUF SHA-256.
4. **Elevated Windows Kernel ETW Trace Pending**: Re-run `probe` under an elevated `netsh trace` session (see `results/phase1/offline.md`) to close the sub-50 ms native connection-attempt gap.
5. **Idle-GPU Benchmark Repeat**: Re-run P1 and P0 in alternating rounds with desktop GPU workloads closed (`vram_base < 1,500 MiB`) to measure uncontended decode throughput alongside the WDDM-shared baseline recorded above.
