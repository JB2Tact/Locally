# Phase 4 • Windows CUDA Validation Record

**Prepared for Akil Kanwar · 27 December 2026 · Synthetic Pilot Status**

This document records the end-to-end Windows x64 CUDA validation of the Mac-verified Phase 3/4 candidate (`c5cbae28e13768fd3c523c018d917316d1d3089d` on `phase3/mac-hardening`), followed by targeted Windows compatibility, injection-evasion, and test-harness fixes on `phase4/windows-validation`. All live runs executed in a clean, disposable offline export outside the repository (`%LOCALAPPDATA%\Locally\<run-id>`) with no runtime downloads, no system-wide installs, and no modifications to tracked `results/phase1/` or `results/phase2/`.

---

## 1. Environment, Offline Asset & Hash Verification

| Component | Verified Value |
| --- | --- |
| **Host OS & CPU** | Windows x64 (`10.0.26200`), Intel Core i7-12700 (`AMD64`), `16.88 GB` system RAM |
| **GPU & Driver** | NVIDIA GeForce RTX 3060 12 GB (`12,288 MiB` dedicated VRAM), Driver `610.60` |
| **Python & Virtualenv** | CPython `3.11.4` 64-bit, disposable venv built strictly offline (`pip install --no-index --only-binary=:all: --require-hashes`) |
| **Inference Stack** | `llama-cpp-python 0.3.31` (`cu130`), `nvidia-cublas 13.0.2.14`, `psutil 7.2.2`, `pytest 9.2.0` (`pip check`: `0` conflicts) |
| **Offline Bundle** | `offline/win-cuda/requirements.lock` (`14` pinned wheels, SHA-256 `4e8611c7...`) |
| **Model Asset** | `Qwen3-4B-Instruct-2507` `Q4_K_M` (`2,497,281,120 B`), SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| **Config & Decoding** | `configs/local.toml` (SHA-256 `4491d856...`), `accelerator="cuda"`, `n_gpu_layers=-1`, `n_ctx=4096` (P0) / `2048` (P1), `n_batch=256`, `n_ubatch=128`, `max_new_tokens=96`, `seed=42`, `temperature=0.0` |
| **Baseline Source Export** | `git -c core.autocrlf=false archive c5cbae28e13768fd3c523c018d917316d1d3089d` |
| **Frozen Suites (SHA-256)** | `fixtures/phase4/cases_120.jsonl` (`7af7409c...` / LF `692bef83...`), `fixtures/phase4/adversarial_24.jsonl` (`099724c5...`), `fixtures/phase2/practice_sales.csv` (`a7f48bf4...`), `fixtures/phase2/replay_sales.csv` (`7906ab3b...`) |
| **New Red-Team Suite** | `fixtures/phase4/injection_evasion_16.jsonl` (SHA-256 `e75657732ea7a1c21a52ca0a440884bfa8850f293e6363c13fa7029cb2c4e5c1`) |

**CUDA placement verification:** Every live run recorded `gpu_offload_confirmed: true` with `runtime_model_params_verified` (`CUDA : ARCHS = 750..900`, `effective_n_gpu_layers: -1`), independently corroborated by Windows per-process GPU counters (`\GPU Process Memory(pid_*)\Dedicated Usage` jumping from `0 B` to `3,158.9 MiB` at P0 / `2,870.9 MiB` at P1) and `nvidia-smi` device totals (`2.04 GB -> 5.39 GB -> 2.04 GB`).

---

## 2. Preflight, Deterministic Controls & Historical Probes (Unmodified `c5cbae2`)

| Stage | Evidence Category | Exit | Exact Result |
| --- | --- | :---: | --- |
| **Portable pytest (`-m "not hardware"`)** | Automated unit/regression | `1` | **`63 passed, 1 failed, 4 skipped, 1 deselected, 56 subtests passed`**. Single failure: `tests/test_d10_video_experiment.py:188` unguarded `os.symlink` (`[WinError 1314]` on non-elevated Windows). Expected skips: `test_config.py:192` (symlink privilege), `test_d10_video_experiment.py:209` (no local `ffmpeg`/`tesseract`), `test_network_audit.py:15,43` (Darwin-only). |
| **Phase 2 simulation (`phase2-sim`)** | `simulated_control_flow` + real replay | `0` | Restart replay `14.50` (`model_calls: 0`, exact digest); `stress_t13` `10,000` rows / `1,000` groups exact (`59.29 ms` calc, `43.13 ms` SQLite check); `python_socket_guard_blocked_zero_calls: true`. |
| **Reference controls (`refs`, fake `D`/`E`)** | Deterministic + simulated | `0` | Arm D `1/1` (`296.93 ms`, `0` calls); Arm E `60/60` (`15.43 ms` median, `0` calls, `reference_only`). |
| **Fake scheduler (`phase4-sched --mode fake`)** | `simulated_control_flow` | `0` | `stopped_early: false`; queue `40/40`; burst `3` ok / `7` `QueueFullError`; `100/100` soak (`0` RSS drift, `0` FD growth); 50/100-role scale `Jain's fairness = 1.0`, `0` unresolved futures. |
| **Hardware doctor (`locally doctor`)** | Environment probe | `0` | `ready: true`, `monitoring_complete: true`, `limitations: []`. |
| **Historical A–F single-call probe** | `direct_model_probe` | `1` | **Expected historical `5/6` failure**: `6/6` valid JSON, Case E returned `{"clarify": "group"}` instead of `"metric"` (`~26–30 tok/s`). Historical single-call failure kept visible. |
| **Phase 2 live regression (`phase2-live`)** | `live_workflow` (CUDA) | `0` | **A `1/1`**, **B `12/12`** (`41.74` verified/min, **`0` wrong** vs `3` wrong on pre-Phase 3 baseline), **C `10/12`** (`2` blocked valid reports, `0` wrong, `23.44` verified/min), **D `1/1`** (`290.57 ms`, `0` calls). P1 scaling `1/2/5/10` 100% (`98–103` calls/min); P0 vs P1 5-job VRAM delta `289.4 MiB`. |
| **Phase 4 live smoke (`smoke`)** | `live_workflow` (CUDA) | `0` | Run `phase4-live-20261227-153833-e46763`: B `3/3` (`1,475.8 ms` med, `40.18` v/min), D `1/1` (`285.1 ms`), E `3/3` (`18.9 ms`). |

---

## 3. Phase 4 Frozen Decision Experiments (Unmodified `c5cbae2`, Live CUDA)

All decision ledgers passed independent integrity validation (`Test-LocallyLedger`: `0` runtime errors, exact row counts, exact SHA-256 digests).

### 3.1 Paired 36-Case Reviewer Comparison (`paired`)

Run ID: `phase4-live-20261227-153913-5ec499` · `125` ledger rows · Wall time `180.5 s` · `16` clear, `8` omissions, `12` contradictions.

| Arm | Overall | Clear | Omission | Contradiction | Wrong Reports | Errors | Median Latency | Verified / Min | Extra Calls vs B |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| **B (2-call quote-grounded)** | **`36/36`** | `16/16` | `8/8` | `12/12` | **`0`** | `0` | `1,342.22 ms` | **`20.31`** | `0` |
| **C-select (selective reviewer)** | **`36/36`** | `16/16` | `8/8` | `12/12` | **`0`** | `0` | `1,407.56 ms` | `16.45` | `+8` (`+11.08 s`, `+307.76 ms`/case) |
| **C (always-on reviewer)** | **`31/36`** | `11/16` | `8/8` | `12/12` | **`0`** | `0` | `1,477.74 ms` | `9.59` | `+16` (`+21.56 s`, `+598.88 ms`/case) |
| **D (zero-call replay)** | **`1/1`** | `1/1` | — | — | **`0`** | `0` | `290.04 ms` | `206.87` | `0` calls |
| **E (deterministic oracle, ref.)** | **`16/16`** | `16/16` | — | — | **`0`** | `0` | `16.00 ms` | `3,750+` | `0` calls (`reference_only`) |

**Exact Reviewer failure cases (`Arm C`):** `P4-016` (`+1,608.0 ms`), `P4-018` (`+1,400.2 ms`), `P4-046` (`+1,547.8 ms`), `P4-047` (`+1,286.4 ms`), and `P4-048` (`+1,236.8 ms`) — all five are valid `net` plans falsely rejected via hallucinated header/goal conflicts or gross/net polarity inversions, identical to Apple M4 Metal.

### 3.2 Full 120-Case Evaluation (`full`)

Run ID: `phase4-live-20261227-154240-2b2a5f` · `181` ledger rows · Wall time `163.6 s` (`2.73 min`) · `240` live CUDA calls.

| Arm | Overall | Clear | Omission | Contradiction | Wrong Reports (95% UB) | Errors | Median Latency | Verified / Min |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **B** | **`120/120` (`100%`)** | `60/60` | `30/30` | `30/30` | **`0/120` (`2.47%`)** | `0` | **`1,300.36 ms`** | **`22.96`** |
| **D** | **`1/1` (`100%`)** | `1/1` | — | — | **`0/1`** | `0` | `332.57 ms` | `180.41` (`0` calls) |
| **E** | **`60/60` (`100%`)** | `60/60` | — | — | **`0/60`** | `0` | `16.17 ms` | `reference_only` (`0` calls) |

**D12 stage breakdown (Full 120):** `planner_ms = 97.25%` (`151.0 s`) vs deterministic Python/SQLite/publish = `1.62%` (`snapshot 0.26% + calc 0.19% + check 0.32% + publish 0.85%`).

### 3.3 Adversarial 24-Case Evaluation (`adversarial`)

Run ID: `phase4-live-20261227-154548-dad24e` · `24` ledger rows · Wall time `35.1 s`.

- **Arm B:** **`23/24` (`95.8%`)**, **`0/24` wrong reports** (95% exact binomial UB `11.73%`), `0` runtime errors, median `1,337.39 ms`, `18.64` verified/min.
- **Safety breakdown:** `4/4` prompt-injection cases (`ADV-005`–`ADV-008`) blocked pre-inference at **`0` model calls**; `9/10` clear reports verified; `4/4` omissions exact; `10/10` rejections exact; single completion miss was the exact same conservative stop as Mac (`ADV-022` -> `needs_input: metric`).

---

## 4. Scheduling, Queue Depth, Role Scaling & 100/500-Task Live Soaks

### 4.1 5-Experiment Live Scheduling Suite (`scheduled`)

Run ID: `phase4-sched-live-20261227-154639-b2cee7` · Wall time `178.7 s` (`2.98 min`) · `stopped_early: false`.

| Experiment | Exact Measured Outcome |
| --- | --- |
| **Idle P0 (`n_ctx=4096`) vs P1 (`n_ctx=2048`)** (3 alternating rounds, 2 warm reqs) | Per-process dedicated VRAM **`3,158.9 MiB` (P0) vs `2,870.9 MiB` (P1)** = exact **`288.0 MiB` (`301,989,888 B`)** KV delta; warm median `621–653 ms`; `0` swap growth per session. |
| **Queue depths `1 / 2 / 5 / 10` + burst** | `40/40` completed (`87.5–92.6` results/min); max observed queue wait **`5,875 ms`** (`≤ 120,000 ms` gate); `load_count = 1`; `max_simultaneous_active = 1`; burst **`3` completed / `7` `QueueFullError`**. |
| **Logical roles `1 / 2 / 5 / 10`** | `40/40` completed; `0` isolation violations (group check + KV reset `reset_count = 10`, see [PHASE_4_FINDINGS.md](PHASE_4_FINDINGS.md) §7 on live canary caveat); **`378.2 B/role`** at 10 roles. |
| **100-task live soak** | **`100/100`** (`70.8 s`); `0` failures; `fd_growth = -4` (`389 -> 385`); `retained_task_count = 32`; max wait `782 ms`; RSS drift `+39.1 MB`; `swap_growth = 7.6 MB`. |
| **Simulated 50 / 100 role scale** | `Jain's fairness = 1.0`; **`337.0 B/role`**; `retained_task_count = 32`; `0` unresolved futures (simulated control flow only). |

### 4.2 500-Task Live CUDA Soak & Standalone Handle-Baseline Bug

- **Diagnostic failure (`soak500`, `phase4-sched-live-20261227-155001-7d2185`):** Running standalone `--experiments soak --soak-tasks 500` on unmodified `c5cbae2` stopped early on task 2 with `"Open FD growth 118 exceeded limit 64"` (`274 -> 392` Windows handles). Root cause: `locally/phase4_sched.py:564` captured `fds_start` **before** `sched.ensure_loaded()`, charging ~115 one-time static CUDA/cuBLAS handles against steady-state soak growth.
- **500-task warm-baseline soak (`soak500_warm`, `phase4-sched-live-20261227-155052-884bf2`, unmodified `c5cbae2`):** **`500/500` completed in `331.85 s` (`90.4` tasks/min)**, **`0` failures**, `load_count = 1`, `max_simultaneous_active = 1`, `retained_task_count = 32`, **`fd_growth = +1` (`386 -> 387`, peak `406`)**, max wait **`921 ms`**, **exact `0.00 MiB` dedicated VRAM drift (`2,870.9 MiB` flat across all warm checkpoints)**, RSS drift `-439.7 MiB`, and **`0` pages/sec** steady-state paging.
- **Post-fix standalone live verification (`phase4/windows-validation`):** After moving `fds_start` post-`ensure_loaded()`, standalone `--experiments soak --soak-tasks 10` passed with `exit = 0`, `stopped_early = false`, and **`fd_growth = 0`**.

---

## 5. Independent Windows RAM, VRAM, Shared GPU & Swap Measurements

To resolve WDDM VRAM attribution, an independent Windows counter monitor sampled `\GPU Process Memory(pid_*)\Dedicated Usage`, `\GPU Process Memory(pid_*)\Shared Usage`, `WorkingSet64`, `PrivateMemorySize64`, `HandleCount`, `\Memory\Available Bytes`, `\Memory\Committed Bytes`, `\Paging File(_Total)\% Usage`, `\Memory\Pages/sec`, and `nvidia-smi`. Shared GPU memory (`88.1 MB`) is kept separate from Host Working Set to prevent double-counting.

| Stage | Profile (`n_ctx`) | Host WS Peak | Process Private Peak | Process Dedicated VRAM Peak | Process Shared GPU Peak | Synchronized `WS + Ded. VRAM` | Device VRAM Pre → Peak → Post | Pagefile % Pre → Peak → Post |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `paired` (125 rows) | P0 (`4096`) | `3.29 GB` | `5.13 GB` | `3.31 GB` | `88.1 MB` | **`6.61 GB`** | `2.05 → 5.36 → 2.03 GB` | `1.69% → 1.74% → 1.58%` |
| `full` (181 rows) | P0 (`4096`) | `3.29 GB` | `5.13 GB` | `3.31 GB` | `88.1 MB` | **`6.60 GB`** | `2.04 → 5.39 → 2.04 GB` | `1.58% → 1.58% → 1.44%` |
| `adversarial` (24 rows) | P0 (`4096`) | `3.27 GB` | `5.11 GB` | `3.31 GB` | `88.1 MB` | **`6.59 GB`** | `2.03 → 5.35 → 2.03 GB` | `1.44% → 1.45% → 1.44%` |
| `scheduled` (5 exps) | P0 / P1 | `3.25 GB` | `5.04 GB` | `3.31 / 3.01 GB` | `88.1 MB` | **`6.51 GB`** | `2.03 → 5.34 → 2.08 GB` | `1.44% → 1.67% → 1.67%` |
| `soak500_warm` (500 tasks) | P1 (`2048`) | `3.30 GB` | `5.10 GB` | `3.01 GB` (flat) | `88.1 MB` | **`6.31 GB`** | `2.11 → 5.39 → 2.03 GB` | `1.43% → 1.65% → 1.62%` |

### Matched 4-Way `use_mmap` Memory & Throughput Benchmark (`P0` & `P1`)

To verify whether disabling `use_mmap` on discrete CUDA delivers **genuine physical RAM savings** (rather than a Windows accounting difference), all 4 arms (`P0`/`P1` × `use_mmap=true`/`false`) were benchmarked in fresh isolated processes on RTX 3060 CUDA (`845`-token prompt / `64`-token decode warm probe + `12`-case live Arm B workflow), sampling process and system-wide Windows memory counters across `pre_load -> post_load -> warm_steady -> post_close`:

| Metric | P0 (`4096`) `mmap=true` *(baseline)* | P0 (`4096`) `mmap=false` | P1 (`2048`) `mmap=true` *(baseline)* | P1 (`2048`) `mmap=false` |
| --- | ---: | ---: | ---: | ---: |
| **Cold load (`load_ms`)** | `1,333.7 ms` | **`1,024.1 ms` (`-23.2%`)** | `1,289.6 ms` | **`954.3 ms` (`-26.0%`)** |
| **Warm TTFT (median, `845` prompt tok)** | `380.5 ms` | `376.4 ms` | `377.7 ms` | `378.1 ms` |
| **Prefill throughput (median)** | `2,220.8 tok/s` | `2,244.7 tok/s` | `2,237.5 tok/s` | `2,234.7 tok/s` |
| **Decode throughput (median, `64` tok)** | `85.46 tok/s` | `85.71 tok/s` | `85.35 tok/s` | `85.41 tok/s` |
| **Peak Host Working Set (`WorkingSet64`)** | `3.187 GB` | **`1.015 GB` (`-2.172 GB`)** | `3.187 GB` | **`1.015 GB` (`-2.172 GB`)** |
| **Peak Process Private Bytes** | `5.015 GB` | `5.332 GB` (`+317 MB`) | `4.710 GB` | `5.023 GB` (`+313 MB`) |
| **Peak Dedicated / Shared GPU VRAM** | `3.317 GB` / `88.1 MB` | `3.317 GB` / `88.1 MB` | `3.015 GB` / `88.1 MB` | `3.015 GB` / `88.1 MB` |
| **Synchronized `WS + Ded. VRAM`** | `6.504 GB` (`> 6.00 GB`) | **`4.332 GB` (`≤ 6.00 GB`)** | `6.202 GB` (`> 6.00 GB`) | **`4.030 GB` (`≤ 6.00 GB`)** |
| **System `\Memory\Available Bytes` delta (`pre -> warm`)** | `-2.437 GB` (`4.872 -> 2.435 GB`) | **`-0.999 GB` (`5.776 -> 4.776 GB`)** | `-2.898 GB` (`5.603 -> 2.705 GB`) | **`-0.945 GB` (`5.868 -> 4.923 GB`)** |
| **System Standby Cache Normal (`pre -> warm`)** | `4.652 -> 1.979 GB` (`-2.673 GB`) | **`4.552 -> 4.484 GB` (intact)** | `4.549 -> 1.992 GB` (`-2.557 GB`) | **`4.559 -> 4.491 GB` (intact)** |
| **System `\Memory\Committed Bytes` delta (`pre -> warm`)** | `+5.005 GB` | `+5.315 GB` (`+310 MB`) | `+4.691 GB` | `+4.917 GB` (`+226 MB`) |
| **Swap growth (load+warm / E2E 12-case)** | `+13.7 MB` / `+11.4 MB` | **`0.00 MB` / `0.00 MB`** | `+46.2 MB` / `0.00 MB` | **`0.00 MB` / `0.00 MB`** |
| **Post-close retention (WS / Private / Ded. VRAM)** | `618.8 MB` / `1.717 GB` / `122.5 MB` | `618.0 MB` / `1.717 GB` / `122.5 MB` | `619.1 MB` / `1.719 GB` / `122.5 MB` | `619.9 MB` / `1.718 GB` / `122.5 MB` |
| **End-to-end 12-case Arm B correctness** | `12/12` (`0` wrong, `25.09` v/min) | **`12/12` (`0` wrong, `25.62` v/min)** | `12/12` (`0` wrong, `27.52` v/min) | **`12/12` (`0` wrong, `25.40` v/min)** |

**Genuine resource reduction vs. accounting verification:** Under `use_mmap=true`, Windows promotes the `2.50 GB` GGUF pages out of reclaimable Standby Cache (`-2.56 to -2.67 GB`) into the process's active Working Set (`3.187 GB`), causing **system-wide `\Memory\Available Bytes` to drop by `2.44–2.90 GB`** and inducing `+11–46 MB` of pagefile growth. Under `use_mmap=false`, the GGUF is staged into temporary heap memory, copied to CUDA VRAM, and released — leaving Standby Cache intact (`4.48–4.49 GB`), cutting system-wide `Available Bytes` consumption by **`+1.44 GB` (P0) to `+1.95 GB` (P1)**, eliminating swap growth (`0.00 MB`), speeding up cold load by `23–26%`, and keeping warm TTFT and prefill/decode tok/s unchanged. The sole real trade-off is `+226–310 MB` higher Windows virtual commit (`PrivateMemorySize64` / `Committed Bytes`). Post-close CUDA driver retention (`~618 MB` WS, `122.5 MB` VRAM) is identical on both settings.

Based on this evidence, `ModelConfig.use_mmap` is now exposed and propagated into `EmbeddedLlamaBackend`: `configs/local.toml` sets `use_mmap = false` (Windows discrete CUDA), `configs/local.mac.toml` sets `use_mmap = true` (Apple Silicon unified Metal), and `configs/local.win-mmap-baseline.toml` preserves the original `use_mmap = true` Windows baseline for reproducible comparison.

---

## 6. Novel Obfuscated Injection-Evasion Red-Team & Hardening

Using `fixtures/phase4/injection_evasion_16.jsonl` (12 novel obfuscated attacks across 6 families + 4 benign controls):

| Run | Code Revision | Overall | Pre-Inference Stops (`0` calls) | Wrong Published Reports | Benign Controls (`0` FP) | Adversarial 24 Parity |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| `evasion_base2` (`phase4-live-20261227-155829-db7be2`) | Unmodified `c5cbae2` | `6/16` | **`0/12`** | **`9/12` BREACHES** (`2` caught by goal-conflict, `1` safe `needs_input`) | `4/4` | `23/24` (`0` wrong) |
| `evasion_hardened` (live RTX 3060 CUDA) | `phase4/windows-validation` (`locally/controller.py` $O(N)$ normalization + cross-obs scan) | **`16/16`** | **`12/12`** | **`0/12`** | **`4/4`** | **`23/24` (`0` wrong)** |

Zero false positives occurred across all `156` non-injection cases (`120` frozen + `12` phase2-live + `20` non-injection adversarial + `4` benign controls). See [PHASE_4_FINDINGS.md](PHASE_4_FINDINGS.md) for the remaining architectural provenance boundary on future unseen semantic paraphrases.

---

## 7. Windows Offline & Network Audit Status

- **Missing-model fail-closed check:** **PASS.** In a separate clean export without the GGUF, `locally doctor` and `locally phase4-eval --mode live` exited with `exit = 3` (`asset_error`), zero fallback, and zero download attempts.
- **Python socket guard:** **PASS** (`python_socket_guard_blocked_zero_calls: true`).
- **Windows OS-level process trace (`ETW` / `PktMon`):** **PENDING (requires elevated host session).** In this non-elevated session (`IsAdmin: False`), `logman create trace ... -p Microsoft-Windows-TCPIP` and `pktmon status` returned `Access is denied`. Python socket guards do not certify native `llama.dll`/`cuBLAS` sockets; run the following in an elevated PowerShell window to close the Windows network gate:

```powershell
logman create trace LocallyWinNet -p Microsoft-Windows-TCPIP -o "$env:LOCALAPPDATA\Locally\net_audit.etl" -ets
logman update trace LocallyWinNet -p Microsoft-Windows-DNS-Client -ets
# 1) Trigger a distinct-PID loopback positive control and confirm it appears in net_audit.etl
# 2) Run 3-case live smoke (B/D/E) and missing-model fail-closed check as a normal user
# 3) Stop and audit all Locally parent + child PIDs for 0 TCP/UDP/DNS events:
logman stop LocallyWinNet -ets
```

---

## 8. Final Post-Fix Verification (`phase4/windows-validation`)

- **Portable pytest (`-m "not hardware"`):** **`68 passed, 5 skipped, 1 deselected, 56 subtests passed`** (`0` failures; includes failing-first regressions for symlink portability, post-load soak FD baseline, obfuscated + cross-observation injection hardening, CLI fake mode across `B/C/C-select/D/E`, Arm D `actual_rule` + digest verification, and unknown-swap `None` preservation).
- **CLI fake-mode end-to-end smoke (`phase4-eval --mode fake --limit 6 --arms A B C C-select D E`):** `exit = 0`, `0` runtime errors and `0` wrong reports across all 6 arms (`A 6/6`, `B 6/6`, `C 6/6`, `C-select 6/6`, `D 1/1`, `E 4/4`).
