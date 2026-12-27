# Phase 2 • Shared roles and saved procedures

**Status** Implemented pilot with known defects. This supersedes the earlier plan's assumption that Phase 2 had yet to start. The desktop repository has simulated tests, real deterministic replay and a Windows live experiment. Compare [architecture](ARCHITECTURE.md) and [open findings](CODE_REVIEW.md) before editing.

## 1. What a user can already demonstrate

The fixture tutorial at 00:04–00:09 says “Group by Region, sum Gross, then subtract refunds for each region.” The application has code for parsing the transcript, proposing a rule, calculating a summary, independently checking it, storing a reviewed revision and replaying it. The restart example uses **a human-reviewed rule supplied directly**. It does not prove that the live planner learned it correctly.

### Practice fixture

```csv
Region,Product,Gross,Refunds
West,Pen,12,0
East,Book,8,0
West,Book,5,2
```

| Group and metric | Correct results | Total |
| --- | --- | ---: |
| Region gross | East 8.00, West 17.00 | 25.00 |
| Region net | East 8.00, West 15.00 | 23.00 |
| Product gross | Book 13.00, Pen 12.00 | 25.00 |
| Product net | Book 11.00, Pen 12.00 | 23.00 |

A total of 23.00 cannot tell us whether the grouping is right. Verify all group labels, individual counts and amounts, row coverage and the intended convention.

### After restart

```csv
Refunds,Product,Region,Gross
1.25,Book,North,10.00
0,Pen,South,4.50
2.00,Pen,North,3.25
```

The fresh process loads revision 1 of `weekly_sales_report` with Region/net. North is (10.00 − 1.25) + (3.25 − 2.00) = 10.00 for two rows. South is 4.50 for one row. The verified receipt records **14.50**, two groups, three rows and zero model calls. The Mac control output digest matches the Windows receipt. The live Windows D observation was about 283 ms for one run. A sustained replay rate has not been measured.

### Scope and constraints

- The supported tool is a grouped CSV summary. No desktop control, native workbook features, or general software mastery. Group by Region/Product, choose gross/net. Parse plain amounts as cents, allow signed gross and nonnegative refunds, preserve duplicate and zero-value sales. Reject malformed headers, labels, amounts or records.
- The calculator's configured limits are 25,000,000 input bytes, 100,000 rows, 5,000 groups, 256 characters per label and 65,536 field bytes. Confirm matching limits in the independent checker when changing these.
- Local VTT, SRT and JSON observations are transcript-only. No image or audio was processed. Keep trusted labels separate from user-supplied annotations.
- Store reviewed revisions, evidence references, practice results, active pointer and run receipts in SQLite. A fresh revision is needed to change a verified convention. Recheck a saved rule's scope and integrity on reuse.

## 2. Do two roles help?

The Windows ledger `results/phase2/live_runs.jsonl` records 26 rows across four conditions. A asks for the report without supporting information. B adds evidence and asks Qwen twice, once per field. C starts the same way and invokes a reviewer only on concrete plans. D is deterministic replay in another process.

| Measure | A · Goal only | B · Planner | C · Planner and reviewer | D · Saved rule |
| --- | ---: | ---: | ---: | ---: |
| Correct decisions under recorded scoring | 1/1 | 7/12 | 8/12 | 1/1 |
| Correct staged reports on clear cases | — | 3/6 | 2/6 | 1 actual replay |
| Stops credited on ambiguous/conflicting cases | — | 4/6 | 6/6 | — |
| Wrong completed choices | 0 | 3 | 1 | 0 |
| Clear requests blocked | 0 | 2 | 3 | 0 |
| Total model calls | 2 | 24 | 30 | 0 |
| Median total ms | 1,479 | 1,529 | 2,190 | 283 |

**Read the scoring carefully.** B and C write staged summaries in temporary directories. The ledger's `wrong_published_report` means a wrong result would have proceeded in this experiment. It does not establish an external publication. For a case expected to stop, any rejection or clarification earned credit. The scorer did not require a useful question. A failed model call must have its own outcome in the next evaluation.

The reported 22.65 and 18.26 per minute count correct outcomes including stops. Counting correct staged reports across the entire mixed workload instead gives approximately **9.71/min for B and 4.57/min for C**, calculated as correct staged completions divided by the sum of the 12 recorded case durations in minutes. This is a derived sample rate, not an end-to-end production rate.

| Cases | What changed | Engineering lesson |
| --- | --- | --- |
| L01 | Both chose gross despite “then subtract refunds.” The reviewer accepted it. | Same-model agreement can preserve a shared error. |
| L02, L03 | Both selected the correct rule. | Keep simple positive controls. |
| L04, L06 | Both asked for input despite a complete request. | Excess caution can block valid work. |
| L05 | B chose the correct rule and C rejected it. | Track newly introduced false blocks. |
| L07–L10 | Both stopped. | Validate exactly what the assistant asks next. |
| L11, L12 | The reviewer stopped two conflicting cases that B incorrectly completed. | Test explicit conflict detection before paying for a second reasoning role on every request. |

C's median latency was about 43% higher. Only 12 paired cases were used. Keep review opt-in pending a fresh comparison. The originally simulated B 2/3 and C 3/3 used prewritten replies and measure control flow only.

## 3. What the memory experiment proves

The Windows A–C session recorded one loaded engine and 56 sequential generations, with maximum active count one. Peak shared-session host RSS was about 3.06 GiB and estimated device change about 2.78 GiB. That single observation cannot determine incremental reviewer VRAM. A cache reset request is distinct from measured cache reclamation.

| P1 queued jobs | Wall time | Median wait | Correct short calls |
| ---: | ---: | ---: | ---: |
| 1 | 997 ms | 0 ms | 1 |
| 2 | 1,981 ms | 500 ms | 2 |
| 5 | 5,008 ms | 1,984 ms | 5 |
| 10 | 10,278 ms | 4,610 ms | 10 |

These jobs repeat a short grouping question. The P1 series had about +2.70 GiB estimated device usage. The separate P0 run with five jobs had about +2.98 GiB. The queue lets jobs wait without loading ten models. This experiment did not show simultaneous generation, ten independent agents solving distinct tasks or increasing throughput as depth rose.

## 4. Tests to retain

| Original checks | Coverage found | What to add |
| --- | --- | --- |
| T01–03 | CSV semantics, limits, independent SQL comparison and corrupted summaries | Validate the selected convention independently of totals. |
| T04–05 | Simulated clarification, forged IDs, JSON rejection, injection resistance | Partial, conflicting, untrusted and uncited evidence with the real controller. |
| T06–08 | Fresh process, revision immutability, stale writes, reconciliation and quarantine | Retry after tampering, digest change during a run and missing practice evidence. |
| T09–11 | Simulated workspace markers, context boundaries, queue, cancellation and counters | Delayed fan-out, shutdown, bounded retention and native cross-workspace isolation. |
| T12 | Python socket guard across synthetic paths | Process-level coverage on both operating systems. |
| T13 | 10,000-row fixture, 1,000 groups and rejection at 5,001. Windows P0/P1 measurements. | Whole-system footprint with attributable samples and a longer run. |
| T14 | Matching Windows and Mac deterministic replay digest on the reviewed fixture | Full unchanged Mac suite and Metal parity remain open. |

**Evidence map.** Read `results/phase2/decision.md` alongside `summary.json`, `runs.jsonl`, `live_summary.json`, `live_runs.jsonl`, `restart_receipt.json` and `offline.md` in that directory. Raw traces are ignored by Git. Both Phase 2 CLI runners overwrite named outputs by default. Always use a separate results directory.

The next milestone is a single verified path for evidence, calculation and receipt. See [Phase 3](PHASE_3.md).
