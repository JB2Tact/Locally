# Phase 5 • Learn from a local demonstration

**Proposed extension after the checked workflow is dependable.** The goal is to make a demonstration useful on a new file without loading a whole recording into RAM. Current support is transcript-only. This document describes future work.

## 1. The experiment that would justify video

Create two short synthetic recordings of a sales workflow. Both narrations say “Prepare our weekly report.” One recording visibly selects gross sales. The other selects net. A transcript alone cannot determine this difference.

| Condition | Input | Desired behavior |
| --- | --- | --- |
| Goal only | User request | Ask for the missing convention. |
| Text | Goal plus identical narration | Still ask where the evidence is absent. |
| Visual evidence | Goal, narration and relevant timestamped visual observations | Select the demonstrated convention and identify supporting frames. |
| Disagreement | Screen and speech conflict | Ask rather than act on an unsupported assumption. |
| Transfer | Approved revision, new CSV, restarted process and no media or model | Reproduce the independently verified answer with zero inference calls. |

Hand-label the decisive event times before tuning. Include a short menu flash, scrolling, repeated screens, silence and a visually important step. Keep unseen recordings separate from development recordings. Avoid claims about “watching” video if an answer was supplied by captions or annotations alone.

## 2. Candidate pipeline

1. **Input contract.** Accept only explicitly selected local files. Check format, duration, resolution, byte limit and scratch space. Reject remote streams and source references. Make cancellation and cleanup observable.
2. **Speech and text.** Start with the existing VTT/SRT parser. If a local speech tool is separately approved and provisioned, transcribe bounded audio windows and preserve timing. Evaluate transcript errors on conventions, especially negations.
3. **Visual stream.** Evaluate an offline decoder such as FFmpeg and a small frame-change detector. Start with a bounded queue and up to ten downscaled frames. Track decoded byte size as well as count. Compare fixed sampling, change detection and a targeted rescan. A short event can fall between samples.
4. **Extract evidence.** Apply local OCR only to selected regions. Store timestamp ranges, channel, digest, permitted reference, confidence and a compact excerpt. Deduplicate repeated observations. Treat visible text as untrusted content. Evaluate a separate local vision model only for unresolved cues. The selected Qwen text GGUF does not itself read video frames.
5. **Manage memory.** Release decoder, OCR and speech workers before loading another heavy model when possible. Measure actual overlap. Backpressure the producer when the queue is full. Keep recordings and raw frames out of routine logs.
6. **Practice and review.** Use the Phase 3 controller. Require evidence for both fields, approval of the convention and independent practice. A failed candidate remains inactive. Record a user correction as a new draft. Never learn executable actions from arbitrary text.
7. **Replay.** In a fresh process with inference and original media absent, verify the procedure on unseen inputs. Measure time saved, interventions, errors and memory. A saved reference to a timestamp must be labelled as historical when its source is absent.

## 3. Evidence for the decision

- Measure decisive events recovered / labelled, false observations, alignment errors, confusion between gross and net, correct clarifications, completed checked reports and human correction time.
- On short and longer recordings, record peak application footprint, pressure, swap, peak frame queue bytes, scratch disk, time per minute of video and cleanup after cancellation. Keep the proposed 6 GB end-to-end tutorial budget distinct from the later 10 GB swarm experiment.
- Test malformed captions, missing audio, dropped frames, unsupported operations, contradictory evidence, an instruction embedded in a cell and interrupted replay. Confirm no network attempts across child processes and no extra file permissions.
- Continue only if visual evidence improves the cases requiring it within reviewed resource limits. If visual evidence is unreliable, keep the transcript-and-confirmation experience.

## 4. Future options, each requiring its own decision

| Direction | First question | Evidence before further investment |
| --- | --- | --- |
| Additional software | Can a second local adapter expose one narrow, independently checkable action? | Permission boundary, separate oracle, rollback, new-file transfer and benefit over doing it manually. |
| Skill retrieval | Can selecting the right approved revision become slow or inaccurate? | Compare explicit choice, structured SQLite search and local semantic retrieval on labelled queries. Respect workspace isolation. |
| Personalized training | Do repeated errors persist after improving evidence and retrieval? | Consent and provenance for training data, separate evaluation set, local resource estimate, comparison to the unchanged model and rollback. |
| Swarm scheduling | Is one active slot limiting useful throughput? | Matched Phase 4 comparison, resource headroom and tested isolation. |
| Neuralese | Would direct internal-state messages outperform compact structured records? | A controlled research design measuring memory, compatibility, correctness, interpretability, transfer and failure recovery. No current dependency. |
| Research applications | Can the system assist with non-sensitive literature organization or reviewing outputs from established tools? | Expert review, transparent sources, versioned input provenance and independent validation. No claim of clinical or biological discovery. |

**End state for this phase** — a short offline demonstration where one specific visual action changes a checked outcome, plus a measured failure case and a transferable reviewed procedure. Keep the project at the simpler milestone if the evidence does not support expansion.
