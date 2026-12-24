# Locally Core — Phase 2 Offline & Network Verification (T12)

**Date:** 2026-12-23  
**Host:** Windows 11 Build `26200` (AMD64, Python `3.11.4`, non-elevated shell)  
**Scope:** Phase 2 deterministic CSV tool, independent SQLite checker, SQLite store, transcript ingestion, fresh-process restart replay, and simulated shared-engine scheduler (`FakeBackend`).

## 1. Python-Level Network Guard (`block_python_network()`)

Verified across **all four** T12 lifecycle paths in `tests/test_phase2_transcript_and_eval.py::test_t12_zero_python_network_across_success_missing_cancel_and_replay` and inside `python -m locally phase2-sim`:

| Lifecycle Path | Socket Guard Active | Network / Loopback Attempts | Result |
| --- | --- | ---: | --- |
| Skill promotion + verified publication (success) | Yes (`socket`, `getaddrinfo`, `urllib`, `http.client`) | `0` | Passed |
| Missing CSV input asset (`invalid_input`) | Yes | `0` | Passed |
| Queued task cancellation through scheduler shutdown | Yes | `0` | Passed |
| Fresh-process OS restart replay (`python -m locally replay`) | Yes (inference disabled, no model/config loaded) | `0` | Passed |
| Full `phase2-sim` suite (A/B/C/D + queue scaling + T13 stress) | Yes | `0` | Passed |

## 2. Architecture Boundaries Preserved

- In-process runtime only: no HTTP server, no localhost/loopback daemon, no telemetry, no package auto-installation, no cloud endpoints.
- `llama_cpp` remains strictly confined to `locally/inference/embedded.py` and is **never imported** during Phase 2 Condition D replay or simulated tests.
- All file paths (inputs, transcripts, staged/published outputs) are confined to approved workspace/output roots; UNC/network paths, symlinks, and NTFS junctions are rejected.

## 3. Open Trace Coverage (Honest Status)

- **Windows Kernel ETW Trace (`netsh trace` / WPR)**: Open (shell is non-elevated; required before certifying **live** native `llama.cpp` Phase 2 runs).
- **macOS (`nettop` / `tcpdump`)**: Open / Blocked (no Apple Silicon host available in this session).
