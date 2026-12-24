# Locally Core — Phase 2 Status, Simulated Comparison & Handoff

**Date:** 2026-12-23  
**Run ID:** `run-20261223T215149Z-16fedc6b`  
**Execution Mode:** `simulated_fake_backend_plus_real_deterministic_replay`  
**Raw Artifacts:** `results/phase2/runs.jsonl`, `results/phase2/summary.json`, `results/phase2/restart_receipt.json`, `results/phase2/traces/`

> **Scope & Honesty Boundary:** This report records **both** the simulated `FakeBackend` control-flow suite (`results/phase2/runs.jsonl`, `summary.json`) **and** the live Windows RTX 3060 CUDA experiment (`results/phase2/live_runs.jsonl`, `live_summary.json`, authorized after `EXP6b` passed the 60-question unseen exam at `96.67%` / `58/60`). Live runs use `Qwen3-4B-Instruct-2507` (`Q4_K_M`, `37/37` CUDA layers) on Windows WDDM (system-wide `nvidia-smi` VRAM attribution caveat applies). macOS Metal parity (T14), optional video frames, and elevated Windows ETW kernel traces remain open/blocked.

## 1. End-to-End Deterministic & Restart Replay Proof (Real Execution)

- **Reviewed rule saved**: `weekly_sales_report` revision `1` (`Region / net`, `origin_label="human_reviewed_fixture"`, evidence `obs-004`, schema `phase2.v1`, tool `sales.v1`).
- **Fresh OS subprocess replay (`python -m locally replay ...`)** on `fixtures/phase2/replay_sales.csv` (shuffled headers `Refunds,Product,Region,Gross`, no model/config/transcript provided):
  - Published summary: `North,10.00,2` and `South,4.50,1`
  - Receipt (`results/phase2/restart_receipt.json`): **`14.50` total, `3` rows, `2` groups, `0` model calls**, `input_digest: d2f616a19b1694ccb3705b1975193b4f0a639dbdc29bbcd3d426fa5a8cce4090`, `output_digest: 42d89d8f7c5f02b24416030754a353c136949747b20e5a8895c148b1ab5a3dbe`.
- **Transcript ingestion (`locally/transcript.py`)**: Verified `.vtt`, `.srt`, and `.json` parsing with explicit `modality="transcript_only"` and `missing_modalities=("video", "audio")` (`weekly_sales_tutorial.vtt` SHA-256 `7bf1f36bc3ad7b5b1f9cef3d9c1a382edfd7ed1e71cfefaceb29fd1b0acb0ae8`, `3` observations).
- **Large-Table & Group-Cap Stress Check (T13)**:
  - `10,000` rows / `1,000` distinct groups (`309,229` bytes): streaming calculation **`58.41 ms`**, independent on-disk SQLite verification **`53.96 ms`**, exact integer-cents total match **`true`**, peak host RSS **`37.65 MB`**, swap growth **`0` bytes**.
  - `5,001` distinct groups against default `max_groups=5,000`: **cleanly rejected** with zero silent truncation.

## 2. Simulated Shared-Engine Comparison (Conditions B, C, D)

*B and C order alternated across cases (`B→C`, `C→B`, `B→C`) on one shared `FakeBackend` via `InferenceScheduler`. Dedicated VRAM is `null` (not applicable in simulation — never reported as `0`).*

| Measure | B · Planner *(simulated)* | C · Planner + Reviewer *(simulated)* | D · Replay *(real fresh process)* |
| --- | --- | --- | --- |
| Correct / attempted | `2 / 3` *(case3 overconfident guess)* | `3 / 3` *(reviewer triggered clarify)* | **`1 / 1`** (`14.50`, 3 rows, 2 groups) |
| Wrong published reports / blocked valid | `1 / 0` | `0 / 0` | **`0 / 0`** |
| Load count / model calls / max simultaneous | `1` (shared) / `3` / `1` | `1` (shared) / `6` / `1` | **`0 / 0 / 0`** |
| Peak host RSS / dedicated VRAM / swap growth | `69.46 MB` / `null` / `0 B` | `69.46 MB` / `null` / `0 B` | Subprocess isolated / `null` / `0 B` |
| Sequence reset count (`reset_kv_cache=True`) | `10 / 10` across A+B+C | `10 / 10` across A+B+C | N/A (`0` calls) |

### Queue Scaling Sweep (Simulated `FakeBackend`, `15 ms` per call)

- **Variable queue depth (`1, 2, 5, 10` jobs)**: `load_count=1`, `max_simultaneous_active=1`, `failed=0` at every depth; wall time scaled linearly (`15.36 ms` → `30.99 ms` → `77.69 ms` → `161.26 ms`), max queue wait `0 → 16 → 63 → 141 ms`.
- **Fixed total workload (`10` jobs submitted in batches of `1, 2, 5, 10`)**: total wall time remained nearly constant (`157.91 ms` → `158.38 ms` → `163.06 ms` → `164.70 ms`, ~4% overhead), isolating queueing wait (`0 → 7.5 → 32 → 70.5 ms` median) from work volume.

## 3. Live Windows RTX 3060 Experiment (`live_windows_cuda`, Run `run-20261223T220838Z-6d26a94d`)

*Model: `Qwen3-4B-Instruct-2507` (`Q4_K_M`, `sha256: 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`), `P1` (`n_ctx=2048`), `temperature=0.0`, `seed=42`, `gpu_offload_confirmed=true`. Fixture: `fixtures/phase2/live_bc_cases.jsonl` (`sha256: 41460364bee48420c5e0ccaf34b6b8e20d2328f348eeed7ec1f3018d2335468f`, 12 held-out cases: 6 clean, 3 ambiguous, 3 contradictory). B and C order alternated on every case (`B→C` / `C→B`) on one shared model handle.*

| Measure | A · Goal Only *(live)* | B · Planner *(live)* | C · Planner + Reviewer *(live)* | D · Replay *(fresh OS process)* |
| --- | --- | --- | --- | --- |
| Correct / attempted | **`1 / 1`** (`100%`, clarify `metric`) | `7 / 12` (`58.33%`) | **`8 / 12` (`66.67%`)** | **`1 / 1` (`100%`, `14.50`)** |
| Wrong published reports / blocked valid | `0 / 0` | `3 / 2` | **`1 / 3`** | **`0 / 0`** |
| Load count / model calls / max simultaneous | `1` (shared) / `2` / `1` | `1` (shared) / `24` / `1` | `1` (shared) / `30` / `1` | **`0 / 0 / 0`** |
| Median / max total time | `1,479 ms` / `1,479 ms` | `1,529 ms` / `2,097 ms` | `2,190 ms` / `3,455 ms` | **`283 ms` / `283 ms`** |
| Peak host RSS / VRAM delta (WDDM caveat) / swap | `3.06 GiB` / `+2.78 GiB` / `+7.5 MiB` | *(same shared process)* | *(same shared process, 0 extra VRAM)* | Subprocess isolated / `N/A` / `0 B` |
| Correct reports per minute | `40.6` | `22.65` | `18.26` | **`211.81`** |

### Live Findings on Planner vs. Reviewer (Honest Trade-Off)

1. **Where the Reviewer helped**: On contradictory-source cases (`L11` conflicting Region vs. Product observations; `L12` conflicting goal vs. observation), Condition B published wrong reports while Condition C's Reviewer rejected both cleanly — reducing wrong published reports from **`3 → 1` (`-67%`)** with **zero extra VRAM** (`load_count=1`, `max_simultaneous_active=1`, `56/56` sequence resets).
2. **Where the Reviewer fell short (same-model correlated error + false block)**:
   - On `L01` (`"sum Gross, then subtract refunds"`), the Planner chose `gross` and the Reviewer **repeated the same mistake** (`verdict="accept"`), empirically demonstrating Section 6's warning that same-model agreement never replaces an independent check.
   - On `L05` (`"after refunds have been subtracted"`), the Reviewer falsely rejected a valid Planner proposal (`blocked_valid_reports` rose `2 → 3`).
   - Median latency increased **`+43%`** (`1,529 ms` → `2,190 ms`), and earlier Run 1 (`run-20261223T220523Z-09835a0c`) confirmed that `max_new_tokens=96` truncates verbose Reviewer reasons — raising the Reviewer output budget to `160` tokens eliminated truncation inside P1's `2048`-token context.

### Live Queue Scaling (`P1` 1/2/5/10 Jobs) & Matched `P0` vs `P1` Comparison (Live T13)

| Profile (`n_ctx`) | Queued Jobs | Correct / Failed | Load / Max Active | Wall Time | Median / Max Wait | Calls / Min | VRAM Delta (WDDM) | Swap Growth |
| --- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `P1` (`2048`) | `1` | `1 / 0` | `1 / 1` | `997 ms` | `0 / 0 ms` | `60.18` | `+2.70 GiB` | `0 B` |
| `P1` (`2048`) | `2` | `2 / 0` | `1 / 1` | `1,981 ms` | `500 / 1,000 ms` | `60.58` | `+2.70 GiB` | `0 B` |
| `P1` (`2048`) | `5` | `5 / 0` | `1 / 1` | `5,008 ms` | `1,984 / 4,000 ms` | `59.90` | `+2.70 GiB` | `0 B` |
| `P1` (`2048`) | `10` | `10 / 0` | `1 / 1` | `10,278 ms` | `4,610 / 9,250 ms` | `58.38` | `+2.70 GiB` | `0 B` |
| `P0` (`4096`) | `5` | `5 / 0` | `1 / 1` | `4,990 ms` | `2,000 / 3,984 ms` | `60.11` | **`+2.98 GiB`** (`+286 MiB`) | `0 B` |

## 4. Test Matrix Status (Section 8: T01–T14)

| Test ID | Status | Evidence |
| --- | --- | --- |
| **T01** (All 4 rules, cents, negatives, zeros, repeats, quoted labels) | **PASS** (real) | `tests/test_phase2_sales.py` |
| **T02** (BOM, reordered headers, bad headers/quoting/money/labels, all caps) | **PASS** (real) | `tests/test_phase2_sales.py` |
| **T03** (Independent SQLite checker catches all deliberate corruptions) | **PASS** (real) | `tests/test_phase2_sales.py` (AST verified 0 imports from `locally.tools`) |
| **T04** (Clarify without evidence, valid, conflicting, forged ID) | **PASS** (simulated) | `tests/test_phase2_roles_and_scheduler.py` |
| **T05** (Extra keys, duplicate keys, truncation, prompt-injection defense) | **PASS** (simulated) | `tests/test_phase2_roles_and_scheduler.py` |
| **T06** (Fresh-process restart replay `14.50` / `0` calls + safe failures) | **PASS** (real) | `tests/test_phase2_store_and_replay.py` + `restart_receipt.json` |
| **T07** (Idempotent `request_key`, conflict, 20-round 2-create + 8-update races) | **PASS** (real) | `tests/test_phase2_store_and_replay.py` |
| **T08** (Crash recovery before/after rename + corrupt staged quarantine) | **PASS** (real) | `tests/test_phase2_store_and_replay.py` |
| **T09** (Cross-workspace isolation + exact-fit vs `+1` token overflow) | **PASS** (simulated) | `tests/test_phase2_roles_and_scheduler.py` |
| **T10** (10-job queue, overflow, queued/active cancel, DAG, unresolved timeout) | **PASS** (simulated) | `tests/test_phase2_roles_and_scheduler.py` |
| **T11** (B/C load/reset/close counters + D exploding-backend 0-load proof) | **PASS** (simulated + real D) | `tests/test_phase2_roles_and_scheduler.py` |
| **T12** (Offline verification across all 4 lifecycles) | **PASS (Python)** / **OPEN (ETW)** | `results/phase2/offline.md` |
| **T13** (10k-row/1k-group stress + 5,001-group cap + live P1 vs P0 matched load) | **PASS (Windows)** | `results/phase2/summary.json` + `live_summary.json` |
| **T14** (Windows vs macOS cross-platform parity) | **BLOCKED (macOS absent)** | Windows verified (`45 passed` + live CUDA); Apple Silicon host pending |

## 5. Recommendation for Akil Kanwar

1. **Retain the deterministic core, `P1` (`n_ctx=2048`), and zero-model replay**: Replay delivers `211.8` verified reports/min (`283 ms`, `0` model calls) vs. `18–23` reports/min for live reasoning, and `P1` matches `P0` throughput (`~60` calls/min) while saving `~286 MiB` of VRAM with zero swap growth across 10 queued jobs.
2. **Keep the live Reviewer opt-in (contradiction guard), not mandatory yet**: On the 12-case live sample, Reviewer cut wrong publications from `3 → 1` on contradictory observations at zero extra VRAM and `+43%` latency, but added 1 false block (`L05`) and repeated the Planner's `L01` mistake (`+1` net correct: `7→8`, inconclusive on `n=12`). Keep it gated behind multi-observation contradiction checks or evaluate on a larger held-out set / stronger model (e.g., `Qwen3-8B` or `Gemma 3 4B IT`) before making it default.
3. **Remaining open items**: Run an elevated Windows `netsh trace` ETW session for native-layer T12 sign-off and run T14 on an Apple Silicon Mac when hardware is available.
