# Phase 1 • One embedded model

**Historical baseline and later experiments** · Windows CUDA, 22–23 December 2026 · reviewed against checkout `b36d767`. The original three-day goal was one reproducible offline inference path with memory and latency measurements. Windows logs were reviewed here, not rerun.

## 1. Reproducible identity

| Item | Value |
| --- | --- |
| Machine | Intel Core i7-12700, 16 GB RAM, NVIDIA RTX 3060 12 GB VRAM, Windows x64 |
| Runtime | CPython 3.11.4, llama-cpp-python 0.3.31 cu130, driver 610.60 and CUDA 13.3 UMD as reported by the engineer |
| Model | `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` · 2,497,281,120 bytes · manifest records Apache-2.0 |
| Approved SHA-256 | `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597` |
| Source | [Qwen model](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Unsloth quantization](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF). Record immutable upstream revision on the next bundle. |
| Configuration | `configs/local.toml` is P0 CUDA. `configs/local.mac.toml` is P0 Metal. `configs/local.cpu.toml` is the explicit diagnostic fallback. `configs/phase1.toml` defines the sweep. |
| Controls | 96-token reply allowance, temperature 0, seed 42, 100 ms sampling, FP16 KV sizing. These assist comparison without guaranteeing bitwise reproducibility. |

**Installation history.** A project-local NVIDIA cuBLAS wheel supplied missing DLLs. The 0.3.37-cu130 wheel crashed with illegal instruction 0xc000001d. An AVX-512 mismatch was suspected on this AVX2 host. Keep the working pin until a separately tested upgrade passes. Verify any claim about the exact faulting instruction independently.

The checked-in Windows lock contains 14 pins and wheel hashes. The checkout has no wheel binaries. Use the lock itself as authority rather than manually transcribing hashes.

| Purpose | Locked packages |
| --- | --- |
| Inference and monitoring | llama-cpp-python 0.3.31, nvidia-cublas 13.0.2.14, numpy 2.4.6, psutil 7.2.2 |
| Runtime helpers | diskcache 5.6.4, jinja2 3.1.6, markupsafe 3.0.4, typing-extensions 4.16.0 |
| Test tools | pytest 9.2.0, colorama 0.4.6, iniconfig 2.3.1, packaging 26.4, pluggy 1.7.0, pygments 2.21.1 |

### Repeat on Windows only

Use a fresh local test copy with no pre-existing environment or historical result files. Keep the archived checkout untouched. Supply the approved Windows wheels under `offline/win-cuda/wheels` and model under `models` separately. Check the lock for exact local pins and no remote directives. Stop on setup errors. The raw probe and hardware test may legitimately return nonzero.

```powershell
py -3.11 -V
nvidia-smi
$asset = '.\models\Qwen3-4B-Instruct-2507-Q4_K_M.gguf'
$expected = '3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597'
if ((Get-FileHash -Algorithm SHA256 $asset).Hash -ne $expected) { throw 'Wrong model' }
if (Test-Path .\.venv) { throw 'Use a fresh test copy' }
py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip --isolated --disable-pip-version-check install --no-index --only-binary=:all: --require-hashes --find-links .\offline\win-cuda\wheels -r .\offline\win-cuda\requirements.lock
& $py -m pip check
& $py -m locally doctor --config configs/local.toml
& $py -m pytest -q -m "not hardware"
& $py -m locally probe --config configs/local.toml --suite fixtures/decisions.jsonl
& $py -m pytest -q
```

For a separate diagnostic sweep in the same disposable test copy, after validating device placement and headroom:

```powershell
& $py -m locally bench --config configs/local.toml --matrix configs/phase1.toml --include-occupancy --include-leak-check
```

## 2. Decision quality

The original A–F exercise asked whether to group a report by region or product, and whether to subtract refunds. Keys must be exact, no duplicate or extra fields. Judge parsed meaning separately from valid JSON.

| Case | Meaning | Expected response | Original |
| --- | --- | --- | --- |
| A | Before refunds by region | Region / gross | Pass |
| B | Deduct refunds by region | Region / net | Pass |
| C | Before refunds by product | Product / gross | Pass |
| D | After refunds by product | Product / net | Pass |
| E | Weekly regional sales | Clarify metric | Asked for group |
| F | After refunds, no grouping | Clarify group | Pass |

Both P0 and P1 passed 6/6 formatting and 5/6 intent. The initial nonhardware suite reported 25 passed and one skip. The full suite added a live failure. More tests were added later. The checkout's hardware test still exercises the original prompt, so do not report it as fixed by an unrelated assisted experiment.

**What changed.** Removing the grammar or changing instructions sometimes moved the error between E and F. A joint quote experiment improved omissions. EXP6b split the work into one call for grouping and one for metric, requiring each decision to cite text that actually occurs in the input. This passed the six examples, 12 omissions and eight complete development examples. Asking for a quote reduces unsupported guesses. It cannot prove that the quote means what the model inferred.

| Later 60-case test on P1 | One call | EXP6b assisted |
| --- | ---: | ---: |
| All decisions correct | 41/60 | 58/60 |
| Missing-information cases correct | 1/20 | 20/20 |
| Wrong confident choices | 18 | 1 |
| Median latency | 552.2 ms | 1,240.7 ms |

The archived report used ≥70% for this specific comparison. U04 misread “excluding refund deductions” as net. U27 asked for a group despite “across all products.” These examples and the 60 cases are now known regression data. Some older status text says sealed. The completed evaluation supersedes that text. The checkout contains results and a related Phase 2 planner, but no dedicated CLI for recreating the exact EXP6b 60-case comparison. Preserve prompts, harness and raw outputs in the next experiment.

## 3. Memory and latency

The long benchmark repeated one 1,506-token input. Each profile used a fresh process, first request and five warm requests. These 36 successes are timing data for one prompt. They do not measure 36 distinct tasks. Device-wide VRAM deltas include unrelated desktop noise.

| Profile | Context / batch / microbatch | Load ms | First total ms | Warm median / max ms | Peak host RSS MiB | VRAM change MiB | Swap change MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P0 | 4096 / 256 / 128 | 2982.1 | 4460.2 | 4459.8 / 4847.5 | 3075.4 | +3302 | 0 |
| P1 | 2048 / 256 / 128 | 3056.4 | 4978.9 | 4452.6 / 4623.3 | 3075.4 | +2826 | 36.2 |
| P2 | 8192 / 256 / 128 | 2677.6 | 3921.3 | 4315.0 / 4398.3 | 3081.9 | +3817 | 0 |
| P3 | 4096 / 128 / 128 | 2366.3 | 3177.2 | 4398.5 / 4590.8 | 3081.2 | +3269 | 0 |
| P4 | 4096 / 512 / 128 | 2627.4 | 2993.8 | 4469.8 / 5024.5 | 3081.0 | +3253 | 28.9 |
| P5 | 4096 / 256 / 64 | 3015.3 | 5573.3 | 5062.0 / 5241.7 | 3080.3 | +3291 | 19.9 |

- P1 had the lowest observed GPU delta. **Host RSS was unchanged versus P0**. Select P1 only for prompts that fit. Keep P0 as the wider reference. P2 was fastest on this small sample with more memory. P5 increased the warm median by 13.5%.
- Native Windows diagnostics reported 2,375.91 MiB GPU weights, 576 MiB FP16 KV space, 75.44 MiB compute and 304.28 MiB CPU mapping at P0. These are overlapping views of allocations. Do not add them again to measured process or device totals.
- The KV calculation is `2 × 36 layers × 8 KV heads × 128 × 2 bytes = 147,456 bytes/token`. At P1/P0/P2 that predicts 288/576/1,152 MiB. The 476 MiB P0–P1 device difference exceeds the 288 MiB expected KV difference. Other allocations and GPU activity matter.
- At 518, 2,052 and 3,586 input tokens on P0, peak RSS stayed near 3,072 MiB. This supports the up-front reservation explanation. Resetting conversation state can leave allocated memory available for reuse.
- Over 20 warm calls RSS moved from 3,039.7 to 3,049.2 MiB and device usage rose 2 MiB. About 594 MiB host RSS remained after close. Short-term stability is encouraging. Verify ownership and the long-term floor separately.
- Short questions on an idle GPU showed 66–76 ms to first token and 28.8–32.8 tokens/s. Under desktop contention the engineer saw 155–402 ms and 7.1–13.1 tokens/s. Alternate P0 and P1 in matched idle rounds before choosing a default.

## 4. Audit trail

- `results/phase1/runs.jsonl` contains 36 sweep + 3 occupancy + 1 first residence request + 20 warm = **60**. A–F and the later 60 different questions are separate experiments. The Phase 1 ledger reports no prompt reuse. The current backend supplies a constant flag, so verify actual token work independently.
- `results/phase1/day2_probe_and_offline_evidence.json`, `day3_p1_af_recheck.json`, `day3_p0_p5_summary.json` and `day3_occupancy_and_leak.json` contain the early measurements. `case_e_diagnosis.md`, `exp6b_decomposed_quote_grounded.json`, `unseen_60_report.md` and `unseen_60_eval.json` contain later evaluations.
- `results/phase1/offline.md` reports 525 live socket polls, 32 missing-model polls, zero sockets, Python guard checks and a limited native import audit. Brief failed native attempts could escape observation. Windows kernel coverage remains open. The original missing-model run exited 3. The current Mac doctor with both binding and model missing exited 4.
- [Mac setup](MAC_SETUP.md) lists the next parity tests. [Phase 2](PHASE_2.md) explains why 58/60 on short questions does not translate into the same success rate on demonstrations.
