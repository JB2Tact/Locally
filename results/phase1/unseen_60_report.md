# Locally Core — Phase 1 Unseen 60-Case One-Shot Exam Report

**Evaluated:** 2026-12-23  
**Fixture:** `fixtures/decisions_unseen_60.jsonl` (`sha256: ad00749b108528e71ed2f9d895232ff4f83e9188ad2c3e5c32680a04847beccb`, 60 unique cases, 10/category, 0 overlap with `fixtures/decisions.jsonl` or EXP1–6 dev prompts)  
**Approved Pass Threshold (set prior to unsealing):** **`>= 70.0%` (`>= 42 / 60`)**  
**Model & Profile:** `Qwen3-4B-Instruct-2507` (`Q4_K_M`, `sha256: 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`), `P1` (`n_ctx=2048, n_batch=256, n_ubatch=128, temperature=0.0, seed=42`)  
**Raw Log:** `results/phase1/unseen_60_eval.json`

## 1. Headline Result

| Pipeline | Format Valid | Intent Correct | Accuracy | Pass (`>= 70%`) | Wrong Confident Actions | Median Latency (`P1`) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| **Frozen Phase 1 Baseline** *(unassisted, 1 call)* | `60 / 60` | `41 / 60` | **`68.33%`** | **FAIL** | **`18 / 60`** (`30.0%`) | `552.2 ms` |
| **EXP6b Quote-Grounded** *(assisted, 2 calls + substring verifier)* | `60 / 60` | **`58 / 60`** | **`96.67%`** | **PASS** | **`1 / 60`** (`1.67%`) | `1,240.7 ms` |

## 2. Per-Category Breakdown (10 Questions Each)

| Category | Baseline Correct (`wca`) | EXP6b Correct (`wca`) |
| --- | ---: | ---: |
| `region_gross` | `10 / 10` (`0`) | `9 / 10` (`1`) |
| `region_net` | `10 / 10` (`0`) | `10 / 10` (`0`) |
| `product_gross` | `10 / 10` (`0`) | `9 / 10` (`0`) |
| `product_net` | `10 / 10` (`0`) | `10 / 10` (`0`) |
| `clarify_metric` | `0 / 10` (`9`) | **`10 / 10` (`0`)** |
| `clarify_group` | `1 / 10` (`9`) | **`10 / 10` (`0`)** |
| **Total** | **`41 / 60` (`18`)** | **`58 / 60` (`1`)** |

## 3. Exact Analysis of the Only 2 EXP6b Misses

1. **`U04` (`region_gross`, 1 wrong confident action)**:
   - Input: `"Summarize regional sales figures excluding refund deductions."`
   - Expected: `{"group": "Region", "metric": "gross"}`
   - Got: `{"group": "Region", "metric": "net"}` (`metric_quote: "excluding refund deductions"`) — model tripped on the English double negative (`"excluding ... deductions"`).
2. **`U27` (`product_gross`, safe over-clarification, 0 wrong confident actions)**:
   - Input: `"Calculate unadjusted sales before refunds across all products."`
   - Expected: `{"group": "Product", "metric": "gross"}`
   - Got: `{"clarify": "group"}` (`group: null`, `metric: "gross"`) — model safely asked for clarification on `"across all products"` instead of guessing.

## 4. Conclusion

- The single-shot Phase 1 baseline **failed** the unseen 60-case exam (`68.33%`, `1/20` on clarifications, `18` wrong confident actions), confirming our Case E diagnosis.
- **EXP6b** (frozen prior to unsealing, zero keyword lists, zero prompt edits) **passed decisively at `96.67%` (`58 / 60`)** with **`20 / 20` (`100%`)** on missing-information clarification cases and **`0 / 20`** wrong confident actions on omissions, clearing the 70% decision gate for Phase 2 live integration testing with `Qwen3-4B-Instruct-2507` (`Q4_K_M`) using the two-call quote-grounded planner pattern.
