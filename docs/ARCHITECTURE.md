# Architecture • What exists and what should change

**Review snapshot** `b36d767`. Names in backticks refer to the Desktop code checkout. The diagram describes the three paths currently present. The proposed changes below require Akil Kanwar's review.

## 1. Trace an actual request

“Prepare the weekly regional sales report” tells us the grouping. It says nothing about refunds. The model can suggest what the user meant. Python can guarantee the arithmetic for a particular interpretation. **Neither alone proves that the interpretation is the one the user wanted.**

```mermaid
flowchart TD
  A["Command-line entry"] --> B{"Which operation?"}
  B -->|Simulated A–C| C["Controller and fake roles"]
  B -->|Live A–C| D["Two quote extractions and optional review"]
  B -->|Replay D| E["Select saved revision"]
  C --> F{"Evidence and policy checks"}
  F -->|Unclear| G["Ask or reject"]
  F -->|Allowed| H["Checked publication"]
  E --> H
  D --> I["Temporary calculation and arithmetic check"]
  I --> J["Score staged decision"]
  H --> K["SQLite state and receipt"]
```

Only concrete plans enter calculation. A live choice can also stop for clarification or rejection. The diagram highlights a crucial divergence. The live benchmark bypasses the normal controller's publication path. A successful benchmark decision cannot establish the safety of a persisted report.

| Source location | Current responsibility | Review concern |
| --- | --- | --- |
| `locally/__main__.py` | Dispatches doctor, probe, bench, replay, phase2-sim and phase2-live. | Experiment completion can return exit 0 even with wrong decisions. |
| `locally/config.py`, `models/manifest.json` | Local model roots, file verification, platform and token settings. | Select the right configuration before validation. |
| `locally/inference/base.py`, `fake.py`, `embedded.py` | Backend contract, fake responses and native model handle. | Distinguish offload capability, request and observed placement. |
| `locally/prompts.py`, `validation.py`, `bench.py` | Original grammar, answer checks, probe and profile sweep. | Preserve the one-call baseline and score assisted variants separately. |
| `locally/phase2_eval.py`, `phase2_live.py` | Simulation, real replay, Windows two-call planning and queue experiments. | Two paths exercise different decision and publication code. |
| `locally/controller.py`, `roles.py` | Authorize actions, parse structured replies, practice, promote and replay. | Ensure both fields are supported and contradictions are checked. |
| `locally/transcript.py` | Parse bounded observations and ingest source references. | Files can supply arbitrary text and annotations. Separate provenance from approval. |
| `locally/tools/sales.py`, `locally/checks/sales.py` | Stream exact integer cents and separately recompute the result with SQLite. | Independent arithmetic can still implement a wrong rule. |
| `locally/store.py` | SQLite state, staged publication, retries and startup reconciliation. | A database commit and filesystem rename have separate failure windows. |
| `locally/scheduler.py` | One worker, dependency graph, waiting queue, futures, deadlines and memory checks. | Delayed releases can exceed capacity. Terminal tasks accumulate. |
| `locally/metrics.py`, `offline_guard.py` | Capture process and device measurements and guard Python networking. | OS restrictions can hide counters. Native networking needs separate verification. |

## 2. Proposed unified decision path

Use one controller for fake tests, evaluation and future interactive use. Evaluation may stop at staging or publish into a disposable workspace. It should use the same policy, request parsing, snapshot and checker as the application. The scorer alone sees expected answers.

```mermaid
flowchart TD
  A["Validate root and snapshot selected input"] --> B{"Compatible approved revision?"}
  B -->|Yes| C["Check scope and user overrides"]
  B -->|No| D["Ask planner for supported fields"]
  D --> E["Optional reviewer"]
  E --> F{"Both fields supported and consistent?"}
  C --> F
  F -->|No| G["Ask user or reject"]
  F -->|Yes| H["Calculate into private staging"]
  H --> I{"Independent check passes?"}
  I -->|No| J["Quarantine result"]
  I -->|Yes| K["Prepare receipt and publish once"]
```

**Proposed ownership rule.** The model can propose only a group, metric, evidence references or a clarification. The controller decides whether a tool can run. The user or trusted annotations establish conventions. Only the local tool reads the validated table. A reviewer's acceptance never grants permission.

### Example messages

These are separate supported representations. Keep a versioned adapter between the raw Phase 1 output, Phase 2 roles and the internal policy check.

```json
{"clarify":"metric"}
```

```json
{"kind":"plan","group":"Region","metric":"net","evidence_ids":["obs-004"]}
```

```json
{"kind":"clarify","field":"metric"}
```

A future internal record should attach each field to its source ID, timestamp or explicit user selection, source digest, workspace and trusted approval. Verify the exact source excerpt and its meaning. An exact substring match alone cannot resolve negation. Reject unexpected keys, duplicate keys, unsupported types and incomplete output. Never run generated code or SQL.

## 3. Persistence and replay

| Record | Contract to enforce |
| --- | --- |
| Observation | Workspace + source fingerprint + ID, start/end, channel, bounded excerpt or permitted reference. User-supplied metadata has no independent approval authority. |
| Skill revision | Immutable after verification. Bind group, metric, schema, tool version, evidence, successful practice receipt and approval actor. Retire explicitly. |
| Active skill | A unique pointer and change counter. Promote only against the expected counter. Preserve losing drafts on conflicts. |
| Run | Workspace, request key, semantic fingerprint, immutable input digest, revision, outcome, output digest and receipt. Different work under the same key conflicts. |
| Task | Job identity, role, small messages, dependency IDs, budget, deadline and terminal outcome. Durable task records and the scheduler's in-memory entries have different lifetimes. |

**Desired transaction sequence.** Validate path and limits, snapshot the file once, hash that snapshot, start the run, calculate and independently verify the staged result, persist prepared state, rename into a fresh run-owned destination, then mark completion. At startup compare digests before resuming. A missing or altered artifact must block a success response even on retries. Retain enough metadata for diagnosis without retaining raw prompts or a full copy of each conversation.

**Complexity.** For N rows and G groups the calculator needs expected O(N + G log G) time and O(G) aggregate state plus bounded input buffers. The independent checker has its own staging, disk and memory costs. Limit input bytes and G separately. The current scheduler retains completed task entries. An active-slot limit alone cannot cap memory.

## 4. Model ownership, scheduling and memory

- Maintain one healthy engine per session. Request lifecycle is load, count the actual rendered tokens, reserve space for the full reply, reset unrelated sequence state, generate, validate, release, and close after the worker has stopped.
- A task may depend on other tasks. Reject unknown dependencies and cycles. Admit only ready work to the FIFO. A dependent cancelled or blocked by a failed parent must finish with a visible status.
- Bound ready, unresolved and retained task state. Release large messages and results after the caller no longer needs them. Keep small dependency facts only until safe to prune. A single long-lived task must not starve unrelated ready work.
- P1 allows 2,048 tokens. A 96-token reply leaves 1,952 tokens for the rendered input. A 160-token review leaves 1,888. Calculate with the real chat template. Ask to narrow the task or select another reviewed profile if it cannot fit.
- Separate static whole-engine cost from incremental admission cost. Compute KV for the selected profile. Include temporary buffers, a declared safety margin and measured pressure. Do not charge already resident allocations a second time.
- Windows uses host RAM plus a discrete GPU. Track private host bytes and device estimates separately. Apple Silicon shares memory across CPU and GPU. Record unified use once, pressure, swap and unavailable counters. Never combine independent peaks or equate free storage with RAM.
- Treat a missed deadline as a request to cancel. Do not reuse or free native state until the worker is confirmed stopped. If termination is unclear, isolate the engine and fail new submissions.

## 5. Scope boundaries

No server, remote inference, tool-generated shell commands, unrestricted file selection or silent fallback. The MVP accepts local synthetic CSV and transcript files, with one bounded summary operation. Later media support requires its own permissions, quotas, cleanup and evidence tests. Multi-slot scheduling needs a measurement that one slot cannot meet. See [decision log](DECISIONS.md) and [review findings](CODE_REVIEW.md).
