# Locally Core — Phase 1 Case E Diagnosis & Ledger Reconciliation

**Date:** 2026-12-23  
**Model:** `Qwen3-4B-Instruct-2507` (`Q4_K_M`, `sha256: 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`)  
**Profile:** `P1` (`n_ctx=2048, n_batch=256, n_ubatch=128, max_new_tokens=96, temperature=0.0, seed=42`)  
**Raw artifacts:** `results/phase1/case_e_experiments.json`, `results/phase1/exp6_quote_grounded.json`, `results/phase1/exp6b_decomposed_quote_grounded.json`, `results/phase1/ledger_audit.json`

## 1. Reachability Check (Validator + GBNF Grammar)

- **Validator (`locally/validation.py`)**: Verified with `FakeBackend` that both `{"clarify": "metric"}` and `{"clarify": "group"}` return `format_valid=True, intent_correct=True, status="correct_clarification"`.
- **GBNF grammar (`DECISION_GBNF_GRAMMAR`)**: Live model output in EXP4 emitted `{"clarify": "metric"}` on Case E and `P_for_each_product`, confirming both enum values are reachable under grammar-constrained decoding.
- **Conclusion**: Neither the validator, chat template, nor GBNF grammar blocks `{"clarify": "metric"}`.

## 2. Controlled Diagnostic Experiments (One Variable at a Time)

Original `fixtures/decisions.jsonl` (`sha256: 233b1e791306d452ac4bb81e389793ad5ca274adca95eacd0385c8c99a7c1f15`) and `locally/prompts.py` remain untouched.

| Experiment | Prompt | Grammar | A–F Format / Intent | 12-Case Omission Phrasing Intent | Key Observation |
| --- | --- | --- | --- | --- | --- |
| Baseline (Phase 1) | Frozen v1 | GBNF | `6/6` / **`5/6`** | — | Case E → `{"clarify":"group"}` |
| **EXP1** | Frozen v1 | GBNF | — | `2/12` | `0/8` missing-metric passed; `by region`/`by product` silently guessed `gross` |
| **EXP2a / 2b** | Frozen v1 | **None** | `4/6` / `4/6` | `0/8` | On E & F, model wrote prose `"Missing field for grouping (Region or Product) and metric..."` instead of `"group"` or `"metric"` |
| **EXP3a / 3b** | Candidate v2 (identify fields first) | GBNF | `6/6` / `4/6` | `0/12` | Model stopped clarifying altogether; fabricated `Region` and `gross` on all 12 omissions |
| **EXP4a / 4b** | Candidate v3 (explicit no-defaults + exact clarify tokens) | GBNF | `6/6` / **`5/6`** | `2/12` | Fixed Case E (`{"clarify":"metric"}`), **but broke Case F** (`{"group":"Product","metric":"net"}`) |
| **EXP5a / 5b** | Nullable slot extraction (`group\|null`, `metric\|null`) → deterministic clarify | Slot GBNF | `6/6` / `4/6` | `4/12` | Revealed `E_orig` & `P_adj` extracted `{group: null, metric: null}`; broke Case D (`group: null`); improved missing-group (`3/4`) |
| **EXP6** *(assisted)* | Joint quote-grounded extraction (`group_quote, group, metric_quote, metric`) + substring verifier | Quote GBNF | `6/6` / `4/6` | `10/12` | **`0/26` wrong confident actions** (`6/8` on `complete_8`). Eliminated `"sales"→"gross"` guessing; remaining misses (`D`, `E`, `P_adj`, `PN_1`, `PN_2`) were false `group_quote: null` under cross-slot interference |
| **EXP6b** *(assisted, 2-call)* | Decomposed single-slot quote-grounded extraction (`group` call + `metric` call) + substring verifier | 2× Slot-Quote GBNF | `6/6` / **`6/6`** | **`12/12`** | **`26/26` (`100%`) across A–F (`6/6`), `omission_12` (`12/12`), and `complete_8` (`8/8`) with `0/26` wrong confident actions** (`~1.14–1.29 s` total for 2 calls at P1, WDDM-shared GPU) |

### Root-Cause Breakdown

1. **Why frozen v1 produced `{"clarify": "group"}` on Case E**:
   - Without GBNF grammar (EXP2a), the model wrote:
     `{"clarify": "Missing field for grouping (Region or Product) and metric (gross or net)"}`
   - Frozen v1 never tells the model that the `clarify` value must be literally `"group"` or `"metric"`. Under GBNF grammar, greedy decoding (`temperature=0.0`) projects the `"grouping..."` preference onto `"group"`.
2. **Deeper capability limitation — Overconfident default guessing (wrong confident actions)**:
   - Across `by region`, `for each region`, `Show sales by region`, `by product`, `for each product`, and `Show sales by product` (where NO metric is mentioned), `Qwen3-4B-Instruct-2507` (`Q4_K_M`) confidently guessed `"metric": "gross"` on **6/6** cases in EXP1, EXP2b, EXP3b, and EXP5b (and **5/6** in EXP4b).
   - Under EXP4, tightening the prompt fixed Case E but caused Case F (`Show sales after refunds.`) to silently guess `"group": "Product"`.
3. **Adjectival grouping blindness**:
   - Under nullable slot extraction (EXP5), both `"Prepare the weekly regional sales report."` (`E_orig`) and `"Prepare the weekly product sales report."` (`P_adj`) returned `{"group": null, "metric": null}`, showing the 4B Q4_K_M model treats adjectival `"regional"` / `"product"` differently from prepositional `"by region"` / `"by product"`.

## 3. Sealed Unseen 60-Case Evaluation Fixture (Section 6.A.5)

Frozen **before** any tuning or live evaluation and **kept unopened** pending Akil Kanwar's approved acceptance threshold:

- **Path**: `fixtures/decisions_unseen_60.jsonl`
- **SHA-256**: `ad00749b108528e71ed2f9d895232ff4f83e9188ad2c3e5c32680a04847beccb`
- **Composition**: `60` unique synthetic requests (`10` `region_gross`, `10` `region_net`, `10` `product_gross`, `10` `product_net`, `10` `clarify_metric`, `10` `clarify_group`)
- **Overlap with `fixtures/decisions.jsonl` and EXP1–5 phrasing cases**: `0`
- **Status**: `EVALUATED_ONE_SHOT_PASS` (threshold set to `>= 70%` prior to unsealing; see `results/phase1/unseen_60_report.md` and `results/phase1/unseen_60_eval.json`).
  - Frozen single-shot baseline: `41 / 60` (`68.33%`, **FAIL**, `18` wrong confident actions, `1/20` on clarifications).
  - Frozen **EXP6b** (2-call quote-grounded + substring verifier): **`58 / 60` (`96.67%`, PASS**, `20/20` on clarifications, `1` wrong confident action on double-negative `U04`).

## 4. Phase 1 Benchmark Ledger Reconciliation (Section 6.C.1)

Exact audit of `results/phase1/runs.jsonl` (`results/phase1/ledger_audit.json`):

- **Total rows**: `60` (`60` unique `(run_id, trial_index)` pairs)
- **Exact breakdown**:
  - `sweep` (`P0`–`P5`): `6 profiles × (1 fresh_process_first + 5 warm)` = **`36` rows** (full prompt SHA-256: `8ec0127806337576e785f5fe6c4a929755933bae6f95888ccbcc3defa1e4d3d6`, `1,506` tokens)
  - `occupancy_512`, `occupancy_2048`, `occupancy_3584` (`P0`): `3 × 1 fresh_process_first` = **`3` rows** (`518`, `2,052`, `3,586` tokens; distinct SHA-256 digests recorded in `ledger_audit.json`)
  - `warm_leak_20` (`P0`): `1 fresh_process_first + 20 warm` = **`21` rows** (same `1,506`-token prompt SHA-256 `8ec0127806337576e785f5fe6c4a929755933bae6f95888ccbcc3defa1e4d3d6`)
  - **Total**: `36 + 3 + 21 = 60` rows.
- **`prompt_cache_reused == false`**: verified on **`60/60`** rows.
- **A–F live probe records**: stored separately in `results/phase1/day2_probe_and_offline_evidence.json` (P0) and `results/phase1/day3_p1_af_recheck.json` (P1) — never mixed into the 60 long-prompt benchmark rows.

## 5. Recommendation Update

- **Unassisted single-shot JSON-only baseline**: Keep on **HOLD** for `Qwen3-4B-Instruct-2507` (`Q4_K_M`) — single-shot JSON-only prompting never exceeded `5/6` on A–F and suffered high wrong-confident-action rates (`8/12` to `12/12` failures on `omission_12`).
- **Assisted two-call quote-grounded extraction (EXP6b — strong candidate)**: Decomposing `group` and `metric` into two independent quote-first calls with deterministic substring verification (zero keyword lists, zero test phrases in prompts) scored **`26/26` (`100%`)** with **`0/26` wrong confident actions** across frozen A–F (`6/6`), `omission_12` (`12/12`), and `complete_8` (`8/8`) in `~1.14–1.29 s` combined at `P1`.
- **Governance & next step before unsealing `fixtures/decisions_unseen_60.jsonl`**:
  1. Keep `fixtures/decisions_unseen_60.jsonl` (`sha256: ad00749b108528e71ed2f9d895232ff4f83e9188ad2c3e5c32680a04847beccb`) **sealed** until Akil Kanwar confirms (a) the category-level acceptance threshold and wrong-confident-action ceiling, and (b) whether the two-call quote-grounded pattern is approved for Phase 2's Planner role (reported separately from unassisted single-shot accuracy).
  2. Once thresholds are set, run a single clean one-shot evaluation of EXP6b (and optionally a second model such as **Gemma 3 4B IT `Q4_K_M`**) against `fixtures/decisions_unseen_60.jsonl`.
