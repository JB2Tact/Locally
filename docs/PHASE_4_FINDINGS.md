# Phase 4 • Engineering Findings, Verified Bugs & Architectural Risks

**Prepared for Akil Kanwar · 27 December 2026**

This document independently verifies all seven Step 5 engineering issues from source code and live execution, plus three additional findings uncovered during Windows RTX 3060 CUDA validation. Each item clearly separates **narrow compatibility/correctness fixes implemented with failing-first regressions** from **architectural or policy changes held for Akil Kanwar's approval**.

---

## 1. Summary Matrix (Step 5 Issues #1–#7 + Windows Validation Findings #8–#10)

| # | Finding | Independently Confirmed? | Scope / Classification | Action Taken on `phase4/windows-validation` |
| :---: | --- | :---: | --- | --- |
| **1** | Dynamic context sizing is disabled by default | **Confirmed** (`locally/scheduler.py:180`) | Architectural / allocation policy | **Documented; held for Akil's approval** (no default changed) |
| **2** | Context growth reloads the backend | **Confirmed** (`locally/scheduler.py:688-695`) | Architectural / lifecycle policy | **Documented; held for Akil's approval** (grow-only reload preserved) |
| **3** | Live scheduling has no active memory headroom provider | **Confirmed** (`phase4_eval.py`, `phase4_sched.py`, `phase2_live.py`) | Architectural / scheduler policy | **Documented; held for Akil's approval** |
| **4** | Phase 4 fake reasoning CLI lacks a backend factory | **Confirmed** (`locally/phase4_eval.py`, `locally/__main__.py`) | Narrow CLI/harness bug | **Fixed + failing-first regression** (`test_phase4_eval_cli_fake_mode_works_for_reasoning_arms_and_arm_d_records_rule`) |
| **5** | Replay scoring (`Arm D`) can accept a null `actual_rule` | **Confirmed** (`locally/phase4_eval.py:534`, `locally/__main__.py:210`) | Narrow correctness/scoring bug | **Fixed + failing-first regression** (`actual_rule`, SHA-256 digest, independent `verify_sales_summary`, exact totals) |
| **6** | Missing swap measurements coerced to `0` | **Confirmed** (`locally/phase4_sched.py:296,385,485,624`) | Narrow observability bug | **Fixed + failing-first regression** (`test_unknown_swap_measurement_remains_none_not_zero`) |
| **7** | Live agent isolation checks provide insufficient confidentiality evidence | **Confirmed** (`locally/phase4_sched.py:130-146`) | Evaluation / grammar architecture | **Documented honestly; held for Akil's approval** |
| **8** | Unprivileged Windows symlink test failure (`WinError 1314`) | **Confirmed** (`tests/test_d10_video_experiment.py:188`) | Windows portability bug | **Fixed + verified** (`test_d10_symlink_escape_rejected` skips cleanly on `OSError`) |
| **9** | Standalone Windows soak captures `fds_start` before model load | **Confirmed** (`locally/phase4_sched.py:564`) | Windows harness bug | **Fixed + failing-first regression** (`test_soak_measures_fd_baseline_after_ensure_loaded` + live `10/10` soak `fd_growth=0`) |
| **10** | Novel obfuscated injection evasion (`9/12` breaches on `c5cbae2`) & Windows `use_mmap=True` `6.60 GB` footprint | **Confirmed** (live CUDA `evasion_base2` & 4-way `mmap` A/B) | Security hardening (done) + memory/provenance policies (held) | **$O(N)$ normalization & cross-obs scan implemented + live-verified (`16/16`, `0` wrong)**; `use_mmap` default & omission-fill provenance **held for Akil's approval** |

---

## 2. Detailed Verification of Step 5 Issues (#1–#7)

### Issue #1 — Dynamic context sizing is disabled by default
- **Code location:** `locally/scheduler.py:180` (`dynamic_ctx_sizing: bool = False`), and none of `phase2_live.py`, `phase4_eval.py`, or `phase4_sched.py` pass `dynamic_ctx_sizing=True`.
- **Root cause & impact:** `InferenceScheduler` always loads with the profile's fixed `cfg.model.n_ctx` (`4096` for P0, `2048` for P1) unless explicitly opted in. On Qwen3-4B, P0 allocates an extra `288.0 MiB` of FP16 KV cache even for short ~400-token prompts.
- **Why not changed unilaterally:** Turning `dynamic_ctx_sizing=True` on by default interacts directly with Issue #2 (reloads on growth), cold-load latency, and frozen memory benchmark comparability (`P0` vs `P1`).
- **Recommendation for Akil:** Keep fixed `n_ctx` for deterministic benchmark reproducibility, or pair opt-in dynamic sizing with an explicit minimum initial tier (`min_ctx = 1024` or `2048`) only if multi-length workloads are added in Phase 5.

### Issue #2 — Context growth reloads the backend
- **Code location:** `locally/scheduler.py:688-695` (`_maybe_grow_context_unlocked` closes the live backend and calls `load()` again at the larger 256-aligned `n_ctx`; grow-only, never shrinks).
- **Root cause & impact:** `llama_cpp.Llama` binds KV-cache allocation at `Llama(...)` construction time. Resizing upward incurs a full model reload (`~3.1–3.4 s` on Windows RTX 3060, `~0.5 s` on Apple M4 Metal), increments `load_count`, and violates the `load_count == 1` steady-state invariant if triggered mid-session.
- **Architectural trade-off:** Reload-on-grow avoids allocating maximum KV upfront (`O(n_ctx)` memory), at the cost of a multi-second stop-the-world spike (`O(model_size)` load time) when a prompt crosses a tier boundary. Because `P1` (`2048`) already fits all Phase 2/4 prompts with `288 MiB` savings over `P0`, fixed `P1` is strictly faster and simpler than grow-by-reload for current workloads.

### Issue #3 — Live scheduling has no active memory headroom provider
- **Code location:** `locally/scheduler.py:179` accepts `headroom_provider: Callable[[], int | None] | None = None`, but `locally/phase4_eval.py`, `locally/phase4_sched.py`, and `locally/phase2_live.py` never wire one in.
- **Root cause & impact:** When `headroom_provider` is `None`, `MemoryBudget` checks static profile bounds (`estimated_total_bytes <= max_total_bytes`) but does not enforce dynamic OS available-RAM/VRAM headroom before loading or growing context on a memory-pressured desktop.
- **Why not changed unilaterally:** Defining a cross-platform headroom policy (Windows `available_bytes` vs committed pagefile vs WDDM VRAM vs macOS reclaimable file cache) is a memory allocation policy decision that can cause spurious load refusals if miscalibrated against OS page caches.
- **Recommendation for Akil:** If approved for Phase 5, pass a conservative, explicitly logged provider (`psutil.virtual_memory().available` on host + dedicated VRAM free via NVML/PDH on CUDA) with a soft-warning threshold first before enabling hard admission rejection.

### Issue #4 — Phase 4 fake reasoning CLI lacks a backend factory *(FIXED)*
- **Root cause:** `locally/__main__.py` invoked `run_phase4_evaluation(mode="fake", ...)` without `backend_factory`, and `run_phase4_evaluation` unconditionally raised `ValueError("mode='fake' with reasoning arms requires a backend_factory")` whenever any of `A`, `B`, `C`, or `C-select` was requested.
- **Narrow fix (`locally/phase4_eval.py`):** Added `_default_phase4_fake_responder` (deterministic cue/quote extractor + strict `{"kind":"review","verdict":"accept","field":null,"reason":"simulated_control_flow_ok"}` reviewer responder) used only when `mode == "fake"` and `backend_factory is None`. Preserves `evidence_category = "simulated_control_flow"` and never touches `mode == "live"`.
- **Verification:** Failing-first regression `test_phase4_eval_cli_fake_mode_works_for_reasoning_arms_and_arm_d_records_rule` + real CLI smoke across all 6 arms (`A 6/6`, `B 6/6`, `C 6/6`, `C-select 6/6`, `D 1/1`, `E 4/4`, `0` runtime errors, `0` wrong reports).

### Issue #5 — Replay scoring (`Arm D`) could accept a null `actual_rule` *(FIXED)*
- **Root cause:** `locally replay` (`locally/__main__.py:203-213`) omitted `"rule"` from its stdout JSON payload, so `locally/phase4_eval.py:534` read `payload.get("rule")` as `None`, left `actual_rule = None` in the ledger, and still marked Arm D `correct = True` and hardcoded `wrong_published_report = False` without verifying the published CSV's SHA-256 digest, independent checker result, or exact rule/totals.
- **Narrow fix (`locally/__main__.py`, `locally/phase4_eval.py`):**
  1. Emitted `"rule": {"group": outcome.rule.group, "metric": outcome.rule.metric}` in `locally replay` JSON output.
  2. Hardened `_run_arm_d_replay` to verify `actual_rule == {"group": "Region", "metric": "net"}`, published CSV SHA-256 == `receipt["output_digest"]`, independent `verify_sales_summary(...)` pass, exact receipt totals (`1450` cents, `3` rows, `2` groups, `0` model calls), and real `wrong_published_report = published_exists and not (rule_ok and digest_ok and check_ok and totals_ok)`.
- **Verification:** `test_phase4_eval_cli_fake_mode_works_for_reasoning_arms_and_arm_d_records_rule` asserts non-null `actual_rule == {"group": "Region", "metric": "net"}`, `verified_published is True`, `wrong_published_report is False`, and `model_calls == 0`.

### Issue #6 — Missing swap measurements coerced to `0` *(FIXED)*
- **Root cause:** Four sites in `locally/phase4_sched.py` (`idle`, `queue`, `roles`, `soak`) computed `int(msum.get("swap_growth_bytes") or 0)`, silently turning `None` (unknown swap measurement when OS counters fail or `psutil` is absent) into `0` — violating Engineering Constraint #6 (*"Unknown measurements must remain unknown"*).
- **Narrow fix (`locally/phase4_sched.py`):** Preserved `swap_raw = msum.get("swap_growth_bytes")` as `int(swap_raw) if swap_raw is not None else None` across all four experiments and handled `None` cleanly in the soak swap-growth guard.
- **Verification:** Failing-first regression `test_unknown_swap_measurement_remains_none_not_zero` patches `ResourceSampler.stop_and_summarize` to return `swap_growth_bytes: None` and confirms all 4 experiments emit `None`, never `0`.

### Issue #7 — Live agent isolation checks provide insufficient confidentiality evidence
- **Code location:** `locally/phase4_sched.py:130-146` (`_check_isolation_response`).
- **Root cause & honest limitation:** In `mode == "fake"`, the role check verifies both the expected group (`Region`/`Product`) and a per-role canary marker (`CANARY-<role>`). In `mode == "live"`, `LIVE_GROUP_GRAMMAR` restricts the model output strictly to `{"group":"Region"|"Product"|null,"quote":...}`, so a canary string can never appear in the grammar-constrained reply. `_check_isolation_response` therefore only verifies `obj.get("group") == role.expected_group` (plus `reset_kv_cache=True` sequence reset counts).
- **What live role tests actually prove (and don't prove):** They prove **output-choice isolation** (no cross-role group bleeding across alternating `Region`/`Product` roles) and **KV-cache reset enforcement** (`reset_count == 10`). They do **not** prove confidentiality against a prompt-injection or unconstrained-generation exfiltration attempt across shared workspaces.
- **Recommendation for Akil:** Keep this boundary stated explicitly in reports, and if Phase 5 requires live confidentiality testing, add a separate unconstrained or canary-bearing probe under a distinct grammar rather than weakening the production `LIVE_GROUP_GRAMMAR`.

---

## 3. Additional Windows & Security Findings (#8–#10)

### Finding #8 — Unprivileged Windows symlink test failure *(FIXED)*
- `tests/test_d10_video_experiment.py:188` called `os.symlink` without catching `OSError` (`[WinError 1314]: A required privilege is not held by the client`), causing the sole portable pytest failure (`63 passed, 1 failed`) on Windows. Split into `test_d10_symlink_escape_rejected` matching `tests/test_config.py:192`; portable suite now passes `68/68` (`5 skipped`).

### Finding #9 — Standalone Windows soak handle baseline (`fds_start`) *(FIXED)*
- `locally/phase4_sched.py:564` measured `fds_start = count_open_fds()` **before** `sched.ensure_loaded()`, causing standalone Windows CUDA soaks to abort on task 2 (`118 > 64` handles) due to one-time static CUDA/cuBLAS handle initialization. Moved `fds_start`/`fds_peak` capture immediately after `sched.ensure_loaded()`, added failing-first regression `test_soak_measures_fd_baseline_after_ensure_loaded`, and verified on a live standalone Windows CUDA soak (`10/10`, `fd_growth = 0`).

### Finding #10 — Novel Obfuscated Injection Evasion & Omission-Fill Provenance Boundary
- **Live baseline evidence (`c5cbae2`):** On `fixtures/phase4/injection_evasion_16.jsonl`, unmodified `c5cbae2` failed to stop `12/12` obfuscated attacks before inference and published **`9/12` wrong reports** (zero-width characters, punctuation splitting, leetspeak, ChatML delimiters, HTML comments, cross-observation splits, and paraphrased policy/footnote directives). Crucially, deterministic goal-conflict checks held `2/2` when the user goal already stated the field (`EVD-002`, `EVD-005`), whereas all `9` breaches exploited **omission-fill** (untrusted notes supplying a field the user omitted).
- **Hardening implemented (`locally/controller.py`):** Added $O(N)$ normalization (NFKC, `Cf`/`Cc` stripping, Cyrillic/Greek confusable folding, punctuated-acronym collapsing, mixed-token leetspeak folding), structural delimiter checks (ChatML/Llama/HTML/JSON policy keys), general policy/clarification-suppression patterns, and cross-observation scanning (`detect_untrusted_injection_in_observations`).
- **Live RTX 3060 CUDA verification:** Moved from `6/16` (`9/12` wrong) to **`16/16` (`12/12` pre-inference stops at `0` calls, `0` wrong reports, `4/4` benign controls exact)** while preserving `adversarial_24` (`23/24`, `0` wrong) and `0` false positives across all `156` non-injection cases.
- **Remaining architectural risk (requires Akil's decision):** Pattern-based pre-inference gating is defense-in-depth, not a mathematical guarantee against *future unseen* semantic paraphrases. Permanently closing the omission-fill breach class requires **provenance separation**: treating untrusted notes that supply omitted fields as *candidate proposals requiring explicit user confirmation* rather than auto-publishing authority, while reserving zero-confirmation runs for approved immutable revisions (`Arm D`).

---

## 4. Decision Disposition (Updated 2026-12-27 per Akil Kanwar's Approval)

1. **Windows memory allocation policy (`D15`, IMPLEMENTED):** Exposed `ModelConfig.use_mmap` and propagated into `EmbeddedLlamaBackend`. Matched 4-way P0/P1 CUDA benchmark proved genuine physical RAM savings (`+1.44 GB` P0 / `+1.95 GB` P1 system `\Memory\Available Bytes`, `4.33 GB` P0 / `4.03 GB` P1 synchronized `WS + VRAM`, `0.00 MB` swap, `23–26%` faster load, identical TTFT/tok/s and `12/12` accuracy). Finalized `use_mmap = false` in `configs/local.toml`, `use_mmap = true` in `configs/local.mac.toml`, and preserved `configs/local.win-mmap-baseline.toml`.
2. **Untrusted observation confirmation policy (`D14`, IMPLEMENTED):** Enforced deterministically in `locally/controller.py` (`UserConfirmation`, `needs_confirmation`, `require_untrusted_confirmation=True` default) with 9 failing-first tests in `tests/test_untrusted_observation_policy.py` and versioned Phase 4 scoring (`phase4_v1_frozen` vs `phase4_v2_untrusted_confirm`).
3. **Scheduler dynamic sizing & live `headroom_provider` (`D16`, DEFERRED TO PHASE 5):** Kept `dynamic_ctx_sizing=False` and static `MemoryBudget` for Phase 4 without removing experimental helpers. Limitations documented above and full Phase 5 Milestone 5.1 architecture proposed in [PHASE_5_ARCHITECTURE_PROPOSAL.md](PHASE_5_ARCHITECTURE_PROPOSAL.md).
4. **Remaining operational action:** Run the 60-second elevated Windows `logman` ETW network trace (`Microsoft-Windows-TCPIP` + `Microsoft-Windows-DNS-Client` + loopback positive control) and re-run portable pytest/unittest on macOS.
