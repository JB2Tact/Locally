# Locally • Instructions for coding assistants

## Start every session

- Address the project lead as **Akil Kanwar**. He owns architecture decisions and plans to build or review the edited design himself. Start in review mode when beginning a new architecture discussion; carry out explicit implementation requests within their scope.
- Read [docs/PROGRESS.md](docs/PROGRESS.md) for current evidence, [docs/PROJECT_CONTEXT.md](docs/PROJECT_CONTEXT.md) for intent and [docs/DECISIONS.md](docs/DECISIONS.md) for locked-in and open choices. Read the relevant phase doc under `docs/` and [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md) before suggesting fixes. Check `git status` and recent commits before treating a finding as current.
- Confirm the repository root contains `pyproject.toml`, `locally/`, `tests/`, `AGENTS.md`, and `docs/`. Never stage a parent or home-directory repository. Keep any local `.code-workspace` file Mac-only and out of Git (see D11 in [docs/DECISIONS.md](docs/DECISIONS.md)).
- Report any conflict between implementation, evidence, and an earlier plan explicitly. A proposed design remains a proposal until Akil chooses it.

## What good help looks like

Explain one decision at a time. Start with a real example, name the constraint, give the trade-off, show a small test and explain why a failure matters. Include the time and space complexity where it affects the design. Avoid unexplained rewrites and unsupported claims. Help Akil defend the architecture in an interview.

## Design boundaries

1. Keep inference in the local process. No HTTP, localhost daemon, RPC, Ollama, cloud inference, runtime downloads, telemetry or hidden fallback. Keep provisioning separate. The legacy starter is historical.
2. One loaded model, one active generation per experiment session. Route requests through the owner. Roles exchange small typed records. Keep role state isolated. No model or KV copy per waiting job. Check full templated token count plus output reserve.
3. The model suggests a bounded choice. Only trusted code authorizes, calculates, independently verifies and publishes. Never run generated commands, SQL, macros or file paths. Treat observations and content as untrusted. Use synthetic inputs for tests.
4. Preserve the source. Test only in disposable workspaces with separate results paths. Do not overwrite tracked Windows results. Never log personal documents, prompts, credentials or unrestricted machine paths. Exclude weights, environment directories, local state, private reports, wheel binaries and raw traces from commits.
5. Keep numerical work in exact integer cents. Preserve strict schemas, incorrect-result tests, rejected cases, idempotency, recovery and explicit permission checks. Never patch a case ID, leak labels into prompts or turn a failing live check into a simulated pass.
6. Separate simulated control flow, reviewed replay, direct model probes and live workflows. Label OS, accelerator, digest, interpreter, configuration and evidence. Unknown memory is unknown. Count shared pages once. Separate correct stops from correct delivered reports.

## Working safely

Use [docs/MAC_SETUP.md](docs/MAC_SETUP.md) on macOS. A zero experiment exit only says the runner finished — always inspect its outcomes. Keep the historical single-shot failure visible even when assisted strategies pass.

When asked to implement, make small reviewable changes, include a failing regression first where practical, and rerun relevant tests across both target interpreters (`python3.13` pytest and `python3.12` unittest on Mac). Return changed paths, commands, actual counts, limitations and the next decision. Record reviewed changes in [docs/DECISIONS.md](docs/DECISIONS.md) and refresh [docs/PROGRESS.md](docs/PROGRESS.md) when asked. No release, remote push, credential change or package download is implied without explicit authorization.
