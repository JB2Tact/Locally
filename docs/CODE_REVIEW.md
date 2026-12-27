# Engineering review • Reproduce the highest-impact failures first

**Scope** Local Git commit `b36d767`, Python source and tests, checked-in Windows results, and disposable Mac tests on 25 December 2026. No product source was edited. “Reproduced” means an observed synthetic case. “Inspection” identifies a code path requiring a regression test. Test descriptions below are proposed additions, not existing test files.

## 1. Fix before trusting a report

### R1 · An incomplete observation can approve a complete rule — reproduced

**Location** `locally/controller.py`, `_verify_evidence_support` and `_detect_explicit_goal_conflict`. Also inspect JSON annotation input in `locally/transcript.py`.

- **Experiment.** Cite a single observation annotated only with Region. Propose Region/net. Supply another relevant observation for Product without citing it. The support check returned `evidence_verified`. A saved Region/net rule also produced no detected conflict for “Report gross amounts for every product.”
- **Why.** Validation compares only present annotations among cited records. Missing metric evidence is tolerated if a group is present. Conflict detection uses a limited set of phrases. An imported annotation is not inherently trusted.
- **Regression.** Cover missing metric, missing group, uncited conflicting observation, forged and out-of-workspace references, goal overriding a stored choice and ambiguous negation. Each unresolved field must cause a useful question or refusal. No calculation, promotion or successful receipt.
- **Design option.** Bind each field to a trusted source or explicit user choice, examine contradictions across applicable observations and keep the source excerpt. Avoid a growing list of phrase-specific fixes.

### R2 · A nonexistent evidence record can become a verified skill — reproduced

**Location** `locally/controller.py`, `promote_reviewed_rule` and `locally/store.py`, `create_draft_skill`, `mark_skill_practiced` and `promote_skill_revision`.

A fresh disposable database accepted a rule with an unrecorded observation ID and a synthetic source digest of 64 zeroes. Practice arithmetic succeeded and the skill became `verified`. Successful arithmetic does not validate where a convention came from.

**Regression.** In a transaction, check a real observation with matching workspace and source digest, valid verification authority, exact revision, a completed practice run and matching input/output digests. Wrong or absent records leave the revision inactive. Test two simultaneous first creates and stale promotions again.

### R3 · The receipt can describe a different file — reproduced

**Location** `locally/controller.py`, `replay_verified_skill`, `run_reasoning_workflow` and `_execute_checked_publication`. Inspect practice as well.

1. Use a disposable copy of the replay CSV. Start a request and capture its run record.
2. In a test hook immediately after run creation, change North's 10.00 entry to 15.00.
3. The reviewed code returned **completed, 19.50**, with a receipt still naming the earlier input digest. The independent checker saw the newer input too. It compared against the calculator's digest rather than the initial run identity.

**Expected.** Use an immutable validated snapshot consistently and return 14.50 for that snapshot, or report a conflict. Never return 19.50 under the old fingerprint. Apply path and size checks before any file hashing. Include replacements, altered contents and path escape tests. Check that the selected snapshot is the same one used for the workflow fingerprint, checker and receipt.

### R4 · A retry can claim success for a modified output — reproduced

**Location** Completed-request branches in `locally/controller.py` and `LocallyStore.get_completed_receipt` in `locally/store.py`.

After a successful replay, replacing the generated CSV with different synthetic bytes and resubmitting the same key returned `completed` and `idempotent_existing_result`. The current file's digest differed from the receipt.

**Regression.** Test changed and deleted output, missing or damaged receipt, wrong run path and intact retry. Only an intact retry can return prior success. Verify ownership, workspace and digests. Quarantine discrepancies or require explicit regeneration. Never silently overwrite a foreign file.

## 2. Fix before claiming bounded memory

### R5 · Dependency release can exceed the waiting limit — reproduced with a fake backend

In `locally/scheduler.py`, `submit_batch` counts immediately ready jobs. `_release_ready_dependents_locked` appends newly ready jobs without applying the same capacity control.

Test with a cap of ten, one root and twelve children dependent on that root. Pause the first child during generation and inspect the queue. **One was active and eleven were waiting.** The completed run retained all thirteen entries. Set explicit limits for ready, pending and retained work. Check a batch atomically or implement bounded promotion. Test nested fan-out and simultaneous submissions. Remove large completed payloads without losing required dependency outcomes.

### R6 · Closing can leave a caller waiting forever — reproduced with a fake backend

Hold one unrelated generation open. Submit a queued parent and its dependent. Start `close()`, then release the active job. The parent was cancelled and the worker exited, but the dependent's future did not resolve.

**Regression.** Every accepted future reaches a terminal state exactly once, including blocked descendants. Timeout waiting for closure must never authorize freeing an active native context. The current ten-second join lacks a worker-liveness check before backend close. Test this latter risk with a controlled stub, never a forced native crash.

### R7 · Admission is based on incomplete memory accounting — inspection

The default `MemoryBudget` uses 300,000,000 bytes for KV even at P0. P0's 576 MiB equals 603,979,776 bytes. Live scheduler construction does not supply the optional headroom provider. A limit on simultaneous calls cannot bound retained history, memory consumed elsewhere or extra media workers.

**Regression.** Simulate low host memory, unknown GPU free bytes, sustained paging, profile change and recovery. Count resident memory once. For unified memory use one available pool. Bound history and measure queue wait, admission errors, task retention and steady-state memory over a longer series.

## 3. Fix before relying on benchmark claims

| ID | Finding | Required verification |
| --- | --- | --- |
| R8 | `locally/phase2_live.py` runs its own planner and stage-only calculator/checker. Its scorer credits generic rejection or clarification on stop cases. | Use one controller with injected strategy and sandboxed destination. Score failures, precise question, correct choices and actual verified publications separately. |
| R9 | `_run_live_quote_planner` accepts a substring of the combined prompt and attaches all observation IDs. It cannot establish which source supported which interpretation. | Match source spans per field. Test negated wording, conflicting later evidence and unsupported choices. Make request errors distinguishable from user ambiguity. |
| R10 | `locally/inference/embedded.py` can set GPU confirmation from backend capability and report requested layers as effective. The prompt-cache flag is constant. | Record device and observed layer count from runtime evidence or mark unknown. Check actual input token work and cross-workspace reset. |
| R11 | Mac tests hit hardcoded CUDA, temp path rejection and inaccessible process counters. | See [Mac runbook](MAC_SETUP.md). Preserve path confinement, accurate platform tags and a clear distinction between current RSS and high-water RSS. |
| R12 | Windows reports and Mac fixtures can have different file hashes for the same text. | Retain raw bytes and an optional canonical text hash. Never normalize binaries. Keep historical fixture versions and results unchanged. |

### Line-ending investigation

Converting only LF to CRLF **in memory** reproduced archived Windows SHA-256 values for the six listed files. These prefixes help locate the records. Compare full digests when validating them.

| Fixture under `fixtures/` | Mac LF prefix | Windows CRLF prefix |
| --- | --- | --- |
| `decisions.jsonl` | fa2fcaf9ab8fe7 | 233b1e791306d4 |
| `decisions_unseen_60.jsonl` | 93911bf811998d | ad00749b108528 |
| `phase2/live_bc_cases.jsonl` | d725711af0045d | 41460364bee484 |
| `phase2/practice_sales.csv` | a7f48bf459ea9f | 0befe75ebc693e |
| `phase2/replay_sales.csv` | 7906ab3b8c65e3 | d2f616a19b1694 |
| `phase2/weekly_sales_tutorial.vtt` | 03290bbc6b3e09 | 7bf1f36bc3ad7b |

**Release recommendation.** Keep the current version as a local engineering pilot with synthetic inputs. Fix R1–R6 before entrusting it with new autonomous work. R7–R12 govern performance claims, cross-platform evidence and the next benchmark. Review the acceptance plan in [Phase 3](PHASE_3.md).
