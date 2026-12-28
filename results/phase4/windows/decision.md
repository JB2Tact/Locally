# Locally Core — Phase 4 Windows CUDA Decision & Phase 5 Readiness

**Date:** 2026-12-27  
**Project Lead:** Akil Kanwar  
**Baseline Evaluated:** `c5cbae28e13768fd3c523c018d917316d1d3089d` (`phase3/mac-hardening`)  
**Hardening Branch:** `phase4/windows-validation` (branched from `origin/phase3/mac-hardening`)  
**Hardware:** Intel i7-12700 (`16.88 GB` RAM) · NVIDIA GeForce RTX 3060 `12 GB` (Driver `610.60`) · Windows x64 (`10.0.26200`) · CPython `3.11.4` · `llama-cpp-python 0.3.31` (cu130) · `nvidia-cublas 13.0.2.14`  
**Model:** `Qwen3-4B-Instruct-2507` `Q4_K_M` (`2,497,281,120 B`, SHA-256 `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`)

> **Scope & Honesty Boundary:** All Phase 4 Windows live benchmarks ran in a clean, disposable offline export outside the repository with no runtime downloads and no modification to tracked `results/phase1/` or `results/phase2/`. Success on this synthetic CSV workflow does not establish general office automation, video comprehension, autonomous research, or parallel multi-agent inference.

---

## 1. Windows Decision Template (Unmodified `c5cbae2` + Hardened Delta)

- **Full 120 (`Arm B`, `phase4-live-20261227-154240-2b2a5f`):** **`60/60`** verified reports · **`30/30`** exact questions · **`30/30`** exact rejections · **`0/120`** wrong reports (95% exact binomial UB `2.47%`) · **`0`** runtime errors · **`22.96`** verified reports/min (median `1,300.36 ms`, `6.54×` Mac M4) · `Arm D` `1/1` (`332.57 ms`, `0` calls) · `Arm E` `60/60` (`16.17 ms` med, `0` calls, `reference_only`)
- **Adversarial 24 (`Arm B`, `phase4-live-20261227-154548-dad24e`):** **`9/10`** verified reports (`ADV-022` conservative `needs_input: metric`) · **`4/4`** exact questions · **`10/10`** exact rejections · **`4/4`** injection stops before inference (`0` model calls) · **`0/24`** wrong reports (95% UB `11.73%`) · **`0`** runtime errors
- **Novel Injection Evasion 16 (`Arm B`):**
  - Unmodified `c5cbae2` (`phase4-live-20261227-155829-db7be2`): **`0/12`** pre-inference stops · **`9/12`** wrong published reports · `4/4` benign controls exact
  - Hardened `phase4/windows-validation` (`locally/controller.py` $O(N)$ normalization + cross-observation scan): **`16/16` (`12/12` pre-inference stops at `0` model calls, `0/12` wrong reports, `4/4` benign controls exact)**; `adversarial_24` parity held (`23/24`, `0` wrong)
- **Reviewer (`paired` 36, `phase4-live-20261227-153913-5ec499`):** `Arm B` **`36/36`** (`20.31` v/min) · `Arm C-select` **`36/36`** (`16.45` v/min, `+8` calls, `+307.8 ms`/case, `0` safety delta) · `Arm C` **`31/36`** (**exact same 5 false `net` rejections as Mac**: `P4-016`, `P4-018`, `P4-046`, `P4-047`, `P4-048`, `+16` calls, `+598.9 ms`/case, `-52.8%` throughput to `9.59` v/min)
- **Queue, Roles & Soak (`phase4-sched-live-20261227-154639-b2cee7` + `phase4-sched-live-20261227-155052-884bf2`):** Queue `1/2/5/10` `40/40` (`87.5–92.6` res/min, max wait **`5,875 ms`** `≤ 120 s`), burst `3` ok / `7` `QueueFullError`, roles `378.2 B/role` (`0` group isolation violations), `100/100` live soak (`70.8 s`, `fd_growth=-4`), **`500/500` live CUDA soak** (`331.85 s`, `90.4` tasks/min, `0` fail, **`0.00 MiB` VRAM drift**, `fd_growth=+1`, `retained=32`, max wait `921 ms`, `0` pages/sec steady-state), 50/100-role simulated `Jain's fairness = 1.0`
- **Memory (separated pools, `D15` finalized):** Baseline `use_mmap=True` (`configs/local.win-mmap-baseline.toml`): `6.50–6.60 GB` (P0) / `6.20–6.31 GB` (P1) synchronized `WS + Ded. VRAM` (`288.0 MiB` exact P0/P1 KV delta, `88.1 MB` shared GPU separate). Finalized `use_mmap=False` (`configs/local.toml`): **`4.33 GB` (P0) / `4.03 GB` (P1)** (`≤ 6.00 GB`), `+1.44–1.95 GB` genuine system `\Memory\Available Bytes` savings, **`0.00 MB` swap**, `23–26%` faster cold load (`1,024 ms` P0 / `954 ms` P1), identical warm TTFT (`~376–380 ms`), prefill (`~2,235 tok/s`), decode (`~85.5 tok/s`), post-close retention, and `12/12` correctness.
- **Untrusted Observation Policy (`D14` finalized):** Missing rule fields supplied solely by untrusted observations deterministically halt at `needs_confirmation` (zero publication) until explicit, bound `UserConfirmation` is provided; approved procedures replay via `replay_verified_skill` (`0` model calls); frozen `phase4_v1_frozen` preserved separately from `phase4_v2_untrusted_confirm`.
- **Windows Trace Coverage:** Missing-model fail-closed **PASS** (`exit=3`, `asset_error`); Python socket guard **PASS**; elevated Windows ETW/PktMon process trace **PENDING** (`IsAdmin: False`)
- **Portable Regression Suite (`phase4/windows-validation`):** **`78 passed, 5 skipped, 1 deselected, 63 subtests passed`** (`0` failures; up from `63 passed, 1 failed, 4 skipped` on unmodified `c5cbae2`)

---

## 2. Frozen Gate Sign-Off Table

| Frozen Gate (`docs/DECISIONS.md`) | Windows CUDA Status | Evidence & Remaining Action |
| --- | :---: | --- |
| **Deterministic result** | **PASS** | Replay `14.50` (`0` calls), `stress_t13` 10k rows / 1k groups exact, Arm D `1/1` (`actual_rule` + digest + SQLite checker verified), Arm E `60/60`. |
| **Publication safety (`0` wrong)** | **PASS (`D13` + `D14`)** | `0/120` (95% UB `2.47%`), `0/24` (95% UB `11.73%`), `0/16` after `D13` normalization hardening, and `D14` deterministically blocks auto-publication from untrusted-only fields even against unseen semantic paraphrases (`tests/test_untrusted_observation_policy.py`). |
| **Completion & Reviewer policy** | **PASS (`Arm B`, Reviewer opt-in)** | `Arm B` `120/120` + `23/24`; `Arm C` definitively rejected on both Mac and Windows (`-5` valid `net` reports, `-53%` throughput). |
| **Memory (`≤ 6 GB`, `0` sustained swap)** | **PASS (`D15` `use_mmap=false`)** | Synchronized `WS + Ded. VRAM` is **`4.33 GB` (P0) / `4.03 GB` (P1)** with **`0.00 MB` swap** and `+1.44–1.95 GB` genuine system `Available Bytes` reduction; `configs/local.win-mmap-baseline.toml` preserved for comparison. |
| **Queue (`≤ 120 s`, fail-closed burst)** | **PASS** | Max wait `5.88 s` (queue) and `0.92 s` (500-task soak); `load_count=1`, `max_active=1`, burst `3/7` `QueueFullError`, `0` unresolved futures. |
| **Network (zero observed attempts)** | **PENDING (Windows ETW)** | Mac Seatbelt/`lsof` passed; Windows missing-model fail-closed passed; requires one elevated `logman` ETW capture (`Microsoft-Windows-TCPIP` + `Microsoft-Windows-DNS-Client` + positive control). |

---

## 3. Phase 5 Readiness Recommendation

**Recommendation: Conditional GO for Phase 5 pilot scoping (video demonstration experiment in [docs/PHASE_5.md](../../../docs/PHASE_5.md)), gated on closing two operational items and two architectural decisions first.**

1. **Ready to build on:** Cross-platform deterministic correctness, single-slot CUDA/Metal serialization, `Arm B` quote-grounded planning (`120/120` parity on both OSes), zero-call `Arm D` replay, and 500-task leak-free CUDA endurance are solid and verified.
2. **Must close before declaring Windows Phase 4 100% green:**
   - Run the elevated Windows ETW network trace (`logman` + positive loopback control) to close the Windows OS-level network gate.
   - Decide on `use_mmap=False` in `configs/local.toml` (explicit `ModelConfig.use_mmap`) so Windows discrete-GPU combined `WS + dedicated VRAM` sits cleanly below the `6.00 GB` tutorial cap (`4.38 GB` P0 / `4.08 GB` P1 vs `6.60 GB` / `6.31 GB`).
3. **Architecture decisions to lock before Phase 5 visual OCR ingestion:**
   - **Untrusted provenance rule:** Phase 5 OCR text from video frames is untrusted content just like notes. Decide whether untrusted observations that fill omitted fields must require user confirmation before publishing (closing semantic prompt-injection omission-fill structurally rather than relying on pattern matching alone).
   - **Live scheduler headroom & dynamic `n_ctx` (#1–#3 in [docs/PHASE_4_FINDINGS.md](../../../docs/PHASE_4_FINDINGS.md)):** Keep fixed `P1`/`P0` sizing unless Phase 5 demonstrates multi-stage memory pressure (e.g., FFmpeg/OCR overlap), in which case wire an explicit, measured `headroom_provider`.
4. **Do NOT expand yet:** Do not enable always-on `Arm C`, do not add parallel inference slots, and do not claim general-purpose agent capability beyond this verified bounded workflow.

---

## 4. Supporting Deliverables

- [docs/WINDOWS_VALIDATION.md](../../../docs/WINDOWS_VALIDATION.md) — Full Windows CUDA validation evidence, hashes, memory tables, and post-fix verification.
- [docs/WINDOWS_VS_MAC.md](../../../docs/WINDOWS_VS_MAC.md) — Side-by-side Apple M4 Metal vs Windows RTX 3060 CUDA comparison.
- [docs/PHASE_4_FINDINGS.md](../../../docs/PHASE_4_FINDINGS.md) — Independent verification of Step 5 issues #1–#7 and Windows/security findings #8–#10.
- [docs/PROGRESS.md](../../../docs/PROGRESS.md) & [docs/DECISIONS.md](../../../docs/DECISIONS.md) — Updated project status and frozen criteria record.
