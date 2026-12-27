# Locally • Local Embedded Inference & Verified Procedures

**Akil Kanwar · Updated 26 December 2026**

Locally is an offline-first, in-process local inference and deterministic procedure replay prototype targeting Windows CUDA and Apple Silicon Metal. It already replays reviewed sales procedures across fresh OS restarts with **zero model calls**, and as of Phase 3 Slices **3B–3F** now enforces strict per-field evidence trust boundaries, immutable input snapshots, retry artifact revalidation, bounded scheduler capacity/retention, safe shutdown, and a unified controller path for live experiments.

Live Apple Silicon Metal execution (**Slice 3G**) remains pending an offline arm64 Python 3.12 `llama-cpp-python` Metal wheel bundle under `offline/mac-metal/`.

## Documentation Map

| Time | Document | Purpose |
| --- | --- | --- |
| Start | [AGENTS.md](AGENTS.md) | Hard design boundaries, safety rules, and assistant instructions. |
| 3 min | [docs/PROGRESS.md](docs/PROGRESS.md) & [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) | Current verified evidence, test counts, and project intent. |
| 10 min | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) & [docs/DECISIONS.md](docs/DECISIONS.md) | System architecture and Akil Kanwar's locked-in decisions (`D01`–`D12`). |
| 10 min | [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md) & [docs/MAC_SETUP.md](docs/MAC_SETUP.md) | Original `R1`–`R12` findings and Mac verification / offline Metal runbook. |
| History | [docs/PHASE_1.md](docs/PHASE_1.md) & [docs/PHASE_2.md](docs/PHASE_2.md) | Windows CUDA baselines, Phase 1 probe/sweep, and Phase 2 role comparison. |
| Roadmap | [docs/PHASE_3.md](docs/PHASE_3.md), [docs/PHASE_4.md](docs/PHASE_4.md), [docs/PHASE_5.md](docs/PHASE_5.md) | Phase 3 hardening status, Phase 4 swarm measurement plan, and Phase 5 demonstration roadmap. |

## Quick Verification on macOS (Model-Free)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3.13 -B -m pytest -p no:cacheprovider -q -ra --tb=short
PYTHONDONTWRITEBYTECODE=1 python3.12 -B -m unittest discover -s tests -q
python3.12 -B -m locally doctor --config configs/local.mac.toml
```

Tracked historical Windows baselines in `results/phase1/` and `results/phase2/` are preserved untouched. Run `phase2-sim` and `phase2-live` into disposable directories (`--results-dir`); `phase2-live` also isolates every run in a unique `live-<run_id>` subdirectory.
