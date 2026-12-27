# Project context • Why build Locally?

**Owner** Akil Kanwar · **Working format** A local command-line research prototype, Windows and Apple Silicon · **Original constraint** A focused two-week build and hands-on system design learning.

## The problem

A person repeatedly performs a task in existing software. Can they demonstrate it once, then use a local assistant to apply the procedure to different data? Can several specialized roles work together without each loading another large model? The project has two equally important measures of progress.

- **Productivity** counts correct completed work, time to useful output, unnecessary questions and human corrections. More activity alone can mean wasted effort.
- **Resource efficiency** measures peak memory, memory retained over time, waiting time, tokens and correct work per minute under matched conditions. A low GPU figure is insufficient if host RAM or swap increases.

The longer-term audience includes students, professionals and researchers working with existing applications. A future example is helping a researcher organize published evidence or inspect outputs of a validated digital cell simulator. A language model cannot establish the scientific validity of a simulation or a clinical conclusion. No cell model, healthcare tool or scientific integration is present in this checkout.

## From idea to prototype

| Earlier question | Where the project landed | Why |
| --- | --- | --- |
| Can we train a swarm on a personal computer? | Start with a compressed, instruction-tuned local model and a tested procedure store. | A working prototype fits the time and hardware budget. Training from scratch is outside the pilot. |
| Gemma or Qwen? | Qwen3-4B-Instruct-2507 Q4_K_M is the tested text baseline. Gemma 3 4B remains a possible comparison. | The Windows bundle and experiments already exist. There is no matched benchmark establishing overall superiority. |
| Hugging Face, Ollama or llama.cpp? | Hugging Face hosts model files. The approved GGUF is from Unsloth. Python embeds llama.cpp through llama-cpp-python. | Asset distribution and execution are different jobs. Embedding removes the need for a server and exposes context and lifecycle controls. |
| How much low-level code should we own? | Own scheduling, budgets, prompt construction, evidence, checks, persistence and measurement. Leave tensor operations and cache implementation to the runtime. | A backend boundary permits later low-level experiments without rewriting every agent. |
| SQLite or Chroma? | SQLite stores structured records, procedures, references and receipts. Model inputs are selected by the host. | Explicit revision selection works for the pilot. Evaluate semantic retrieval only after a measured lookup problem. |
| Can agents watch videos? | Parse local timestamps and transcripts first. Test sparse frames, OCR and local speech separately later. | An entire decoded video is expensive. A transcript omits actions visible only on screen. |
| What about Neuralese? | Keep small human-readable messages as the baseline. | Learned representations need a separate research experiment with compatibility, auditability and memory measurements. |

## What an agent means here

A role consists of instructions, a bounded task, permission to propose specific outputs, private state and a completion condition. The planner extracts a rule. The optional reviewer can challenge it. The scheduler grants access to the shared model. A calculator and an independent checker are deterministic software. Ten queued jobs do not imply ten agents reasoning in parallel.

**Use the smallest effective team.** An already reviewed procedure can often run with zero generations. Use one planner for new choices. Add review when its measured reduction in errors is worth the extra waiting time. Tasks such as extracting evidence from independent documents may permit parallelism. A sequence where every step depends on the preceding result generally benefits from ordered execution.

## What learning means

1. A user supplies a local demonstration or caption. The system records a source digest, timestamp and evidence ID.
2. A planner proposes an allowed procedure. If the demonstration fails to establish a field, the assistant asks for the missing decision.
3. A person or trusted annotation confirms the convention. Independent practice data distinguishes the allowed alternatives. The model cannot see the answer key.
4. Store an immutable revision, scope, evidence and practice result. The model weights remain unchanged.
5. On an unfamiliar file, verify compatibility and replay the approved rule. Collect corrections as explicit candidate revisions. A new procedure must earn approval independently.

Parts of this loop exist. The current replay demonstration injects a reviewed fixture rule. The complete transition from an arbitrary demonstration to a safe reusable procedure is **unproved**. Later options include better retrieval, correction libraries, approved training examples, adapter fine-tuning and more experimental communication. Preserve a test set kept apart from training.

## Pilot scope and time

The original sprint prioritized an offline Windows baseline, one verified table tool, persistence, transcript evidence and a serial role comparison. Cross-device reproduction and optional visual evidence follow. The Mac work exposes additional engineering tasks. [Phase 3](PHASE_3.md) is a proposed next sprint, not a claim about how many calendar days remain. If time is scarce, protect correct replay, clear user questions and resource limits. Defer UI, video, new models and concurrent inference first.

**Design review habit.** For each decision write the expected outcome, what could make it fail, the smallest experiment, the measurement, and what would change your mind. Start with [DECISIONS.md](DECISIONS.md).
