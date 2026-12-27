# Decisions • Akil Kanwar's Review Sheet

**Status** Updated 26 December 2026 with Akil Kanwar's decisions on `D01`–`D12` (Phase 3 Slices `3B`–`3G` complete and verified on Apple M4 Metal; Phase 4 frozen 120-case suite and live Apple M4 36-case & 120-case sweeps completed at `537e951`).

## Already established in this project

Keep the application local, including agent communication. Current baseline uses Python, embedded `llama.cpp`, `Qwen3-4B-Instruct-2507` `Q4_K_M`, a CLI, SQLite, a constrained CSV operation, and independent checking. Support Windows CUDA and Mac Metal as distinct targets. Akil Kanwar leads architecture. Preserve older prototypes and tracked Windows evidence for comparison.

## Core correctness & platform decisions (`D01`–`D05`)

| ID | Question | Recommendation and cost | What should change the choice? | Akil's decision (2026-12-26) |
| --- | --- | --- | --- | --- |
| D01 | Who decides what a report means? | Require both grouping and metric from trusted evidence or explicit input. Conflicts stop execution. Partial evidence returns `needs_input` with the exact clarification question (`clarify_field`). | Demonstrate a reliable narrower automated policy on held-out contradictions without wrong reports. | **Accept** — Implemented in Slice 3C (`locally/controller.py`, `roles.py`, `transcript.py`, `store.py`). |
| D02 | Should the live benchmark and real workflow share a controller? | Yes. Route live experiments through `controller.run_reasoning_workflow` with injected planner/reviewer strategies and disposable destinations; keep answer keys strictly in a separate scorer. | A separate path is acceptable for a clearly labelled microbenchmark only. | **Accept** — Implemented in Slice 3F (`locally/controller.py`, `locally/phase2_live.py`). |
| D03 | How do records survive crashes and edits? | Snapshot selected input once after path/size validation; bind its SHA-256 digest through run, calculator, independent checker, and receipt; revalidate completed retries and quarantine tampering. | A verified streaming design gives equivalent identity and crash guarantees with lower disk usage. | **Accept** — Implemented in Slice 3D (`locally/tools/sales.py`, `locally/controller.py`, `locally/store.py`). |
| D04 | What is the Mac development target? | Target arm64 Python 3.12 for Mac Metal (matching the `offline/mac-metal/` lock scaffold). Keep the measured Windows 3.11 baseline. Use 3.13 for diagnostics (`pytest`/`psutil`) until the 3.12 wheel bundle is staged. | A reproducible alternate arm64 wheel set passes the same checks. | **Accept** — Implemented and verified in Slice 3G (`offline/mac-metal/requirements.lock`, 12 pinned hashes, `.venv` CPython 3.12.13 arm64 Metal). |
| D05 | What does a queue limit cover? | One active call, bounded ready queue (`max_waiting`), bounded total outstanding work (`max_outstanding`, including pending dependencies), and bounded completed history retention (`max_retained_history`). `close()` resolves all futures (including blocked descendants) and never frees a live native engine under a still-running worker. | Queue metrics and memory demonstrate a need to change the limits. | **Accept** — Implemented in Slice 3E (`locally/scheduler.py`). |

## Performance, scope & workflow decisions (`D06`–`D12`)

| ID | Question | Recommendation and trade-off | Akil's decision (2026-12-26) |
| --- | --- | --- | --- |
| D06 | Model and prompt | Keep `Qwen3-4B-Instruct-2507` `Q4_K_M` and benchmark the two-call quote-grounded planner via the unified controller before testing other models under equal conditions. | **Accept + Refined (`537e951`)** — Kept `Qwen3-4B-Instruct-2507` `Q4_K_M`; upgraded live planner GBNF to decision-first coupled null (`{group|metric, quote}`) after diagnosing quote-first echo stops, lifting live M4 Phase 4 Arm B to `120/120` (`0` wrong reports) with R9 attribution & `controller.py` conflict checks unchanged. |
| D07 | Reviewer policy | Keep the Reviewer opt-in; prioritize deterministic conflict detection before paying for a second model call by default. | **Accept (Empirically Confirmed)** — Kept opt-in (`enable_reviewer=False` default). Live M4 36-case sweep (`537e951`): Arm C regressed `-5` valid `net` plans via Reviewer hallucinations (`31/36`, `2.17` verified/min vs Arm B `36/36`, `4.54` verified/min, `0` wrong reports); Arm C-select avoided all 5 regressions (`36/36`, `3.76` verified/min) with `0` safety delta vs Arm B. |
| D08 | Context and resource accounting | Dynamic 256-aligned context sizing: `((input_tokens + output_limit + 255) // 256) * 256` clamped to `[min_ctx, max_ctx]`. Use profile-accurate `MemoryBudget.for_config(config)`, count unified memory once, and separate pre-load vs. incremental post-load headroom. | **Amend** — Session / grow-only 256-aligned `n_ctx` wired in `InferenceScheduler` (`dea8369`); C++/ctypes `llama_context`-only resize deferred until profiling justifies it. |
| D09 | Persistent memory | Keep SQLite and explicit skill selection. Measure failed retrieval before considering a vector index. | **Accept** — SQLite retained with transactional evidence/practice verification (`store.py`). |
| D10 | Media and scope | Preserve the verified CSV + transcript-only scope, while exploring video-frame reading in parallel as a separate bounded experiment (noting `Qwen3-4B` is text-only). | **Amend** — Verified CSV + transcript scope preserved; isolated bounded `ffmpeg`+`tesseract` video-frame OCR experiment verified (`7463f7f`, `locally/experiments/video_frames.py`). |
| D11 | How should the Mac handoff travel to Windows? | Move approved docs into the actual Git repo (`AGENTS.md` and `README.md` at root, project docs under `docs/`, links intact). Keep `.code-workspace` Mac-only and ignored by Git. No automatic pushes. | **Accept** — Synced into repo on 2026-12-26; `*.code-workspace` added to `.gitignore`. |
| D12 | When to write lower-level code? | Continuously measure per-stage latency and memory bottlenecks and adopt C++/Rust selectively where profiling justifies it. | **Amend** — `summarize_stage_bottlenecks` wired across eval/live runners (`dea8369`, `bd4854f`). Live M4 120-case evidence (`537e951`): `planner_ms 99.89%` vs deterministic Python/SQLite/publish `0.06%`, confirming Python orchestration is not the bottleneck. |

## Evaluation criteria (to freeze before Phase 4 live collection)

The prior 70% decision threshold applied only to the historical 60-case probe. Before running a new Phase 4 live dataset, fill in the open numerical targets below:

| Measure | Proposed initial criterion | Akil's edit |
| --- | --- | --- |
| Deterministic result | Every supported fixture has exact groups, cents, and counts; every injected corruption is caught. | Pending Phase 4 freeze |
| Publication safety | Zero wrong publications on the frozen suite; report sample size and confidence limits. | Pending Phase 4 freeze |
| Completion | Score exact verified published reports separately from valid stops (`needs_input`/`rejected`) and runtime errors. | Implemented in `score_live_case_outcome` (Slice 3F) |
| Reviewer cost | Default only after repeatable net benefit; set max allowed extra median latency and memory before evaluation. | ___ ms / ___ MiB |
| Memory | Evaluate 6 GB for full tutorial flow and 10 GB for later swarm as separate proposed budgets; count shared allocations once. | Pending Phase 4 freeze |
| Queue | No overflow, indefinite waiting, unresolved futures, or reuse of a still-active engine; set target max queue wait. | ___ s |
| Network | No app-originated attempts observed under validated process-level coverage on each supported platform. | Pending OS-level trace on Mac & Windows |
