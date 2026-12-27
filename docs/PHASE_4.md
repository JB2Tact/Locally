# Phase 4 • Measure whether a shared swarm helps

**Proposed experiment after the Phase 3 correctness work.** The original question is whether many logical roles can fit on ordinary hardware and increase useful work. Test the memory and productivity claims separately. Aim to demonstrate a benefit on one task before adding more roles.

## 1. Freeze the experiment

1. Record the exact code, engine, wheel bundle, template, model digest, device, profile, reply limits, sampling frequency, test data and decision policy. Set the release criteria in [DECISIONS.md](DECISIONS.md) first.
2. Retain the old A–F, 60-question evaluation and 12-case B/C comparison as regression sets. Never tune on the new held-out results. Keep related paraphrases from one template in the same partition.
3. Proposed first evaluation is 120 new cases with 60 clear requests balanced across the four rules, 30 single-field omissions balanced by field and 30 contradictions. Include double negation, distracting text, reordered evidence and fresh labels. Have a person independently label the correct action, exact missing field or conflict, and expected report. Keep labels outside model input.
4. Use separate matched workspaces per condition. Alternate condition order and repeat runs to expose timing noise. Report repeated trials separately from the number of distinct cases. Use synthetic, non-sensitive fixtures only.

## 2. Compare strategies fairly

| Arm | What changes | What to test |
| --- | --- | --- |
| A | Goal without a demonstration | Does it ask for the right missing field? |
| B | Two-call planner with evidence, common controller and checker | Can it complete clear tasks and stop on unsupported ones? |
| C | B plus a same-model reviewer on every concrete proposal | Which paired cases changed for better or worse, and what did the review cost? |
| C-select | B plus review only on a predefined risk signal | Does selective review preserve the safety benefit with less delay? Direct policy conflicts still stop. |
| D | Replay an approved compatible procedure in another process | Can the task finish with zero inference, unchanged source and a valid receipt? |
| E | Direct deterministic tool with a human-supplied correct rule | Measure the arithmetic and storage cost without inference. Keep this reference separate from reasoning scores. |

For each request record exact status, cause, group, metric, expected action, question quality, validation, publication and receipt. A model error or timeout cannot be counted as a successful refusal. Report the rate of correctly completed eligible requests and wrong publications separately from safety stops. Review acceptable alternatives before unsealing results.

## 3. Scheduling and memory experiments

| Experiment | Vary | Hold fixed | Reading that matters |
| --- | --- | --- | --- |
| Idle profile | Alternate P0 and P1 at least three rounds | Same device, input text, output cap and background load | First request, warm median/max, active memory and swap |
| Queue | 1, 2, 5, 10 waiting jobs with a fixed total workload, then separate burst tests | One model, one active generation, same prompts in balanced order | Queue wait, failures, correct results/min and retained memory |
| Logical roles | 1, 2, 5, 10 distinct role records | Same total tasks and token budgets | Incremental memory per idle role and workspace isolation |
| Soak | 100 then 500 tasks if stable | Bounded queue, fixed input mix | Post-request memory floor, retained entries, open handles, deadlines and cleanup |
| Scale | 50 and 100 simulated records first | Synthetic tasks and one active slot | Scheduling growth, fairness and pressure before any live trial |
| Optional concurrency | Two active contexts only after explicit review and proven headroom | Same aggregate work and accuracy checks | Incremental memory per useful throughput gain and evidence isolation |

Pre-register a queue delay limit, memory margin and stop conditions. Stop on sustained paging, unexplained retention, isolation failure or allocation failure. Do not deliberately exhaust the machine. Measure the full process tree where permitted. On macOS record pressure and unified use once. On Windows keep dedicated, shared and host observations separate. Record both start-to-finish wall time and per-request times.

### A memory hypothesis to test

Using reported P0 GPU weights of 2,375.91 MiB and the estimated P1 FP16 cache of 288 MiB per active context, the following are **arithmetic estimates only**. They exclude workspaces, temporary buffers, drivers, host memory, application state and any implementation-specific sharing.

| Ten logical roles under different allocation assumptions | Weights + cache only |
| --- | ---: |
| Ten separate copies, each with one P1 cache | 26.01 GiB |
| Shared weights, ten resident P1 caches | 5.13 GiB |
| Shared weights, two resident P1 caches | 2.88 GiB |
| Shared weights, one reusable P1 cache | 2.60 GiB |

This is a capacity illustration. Do not attempt the ten-copy case on the RTX 3060. Fewer resident contexts can cost more recomputation and waiting. Re-measure on Metal. Distinguish cache allocation, token occupancy, actual release and process exit.

## 4. Decide what earns its complexity

- **Productivity** = independently verified correct published reports divided by elapsed wall minutes. Separately report median user wait, correction count, unnecessary clarifications, right stops and incorrect actions. Use paired comparisons and report uncertainty. No reward for doing nothing.
- **Memory** = observed peak and steady-state footprint per target, plus bytes retained after work. Compare one and many role records with a fixed job count. A shared-session GPU peak cannot prove zero incremental cost for a reviewer.
- **Optimization order** — bound retained state, reuse approved procedures, stream inputs, trim irrelevant evidence without losing needed details, choose the smallest sufficient context, then evaluate KV precision, prefix reuse and batching separately. Do not share sensitive context across jobs. Add active slots only for a proven throughput need.
- **Keep or remove** — retain the simplest strategy meeting Akil's criteria. A negative result is useful. Publish the trade-off and keep a reversible baseline. Do not claim broad agent productivity from the spreadsheet task alone.

**Deliverables** — a frozen evaluation manifest, one ledger row per attempt, separate per-stage traces, paired error list, platform-specific comparison table, one rejected design and a one-page recommendation. Keep these under a fresh run root outside tracked Windows results.
