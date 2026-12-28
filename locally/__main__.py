"""CLI entry point for `python -m locally {doctor|probe|bench}`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from locally.bench import (
    execute_single_profile_in_process,
    run_bench,
    run_doctor,
    run_probe,
)
from locally.config import load_bench_matrix, load_config
from locally.errors import ConfigError, LocallyError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m locally",
        description="Locally Core Phase 1 — offline inference and memory baseline CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Inspect host, offline assets, and accelerator readiness.")
    p_doc.add_argument("--config", required=True, help="Path to TOML config (e.g. configs/local.toml)")

    p_probe = sub.add_parser("probe", help="Run the A–F decision suite against the configured model.")
    p_probe.add_argument("--config", required=True, help="Path to TOML config")
    p_probe.add_argument("--suite", required=True, help="Path to JSONL decision suite (e.g. fixtures/decisions.jsonl)")
    p_probe.add_argument("--no-trace", action="store_true", help="Do not write resource trace file")

    p_bench = sub.add_parser("bench", help="Run the Phase 1 Day 3 benchmark matrix.")
    p_bench.add_argument("--config", required=True, help="Path to TOML config")
    p_bench.add_argument("--matrix", required=True, help="Path to benchmark matrix TOML (e.g. configs/phase1.toml)")
    p_bench.add_argument("--profiles", nargs="*", help="Optional subset of profile IDs (e.g. P0 P1)")
    p_bench.add_argument("--in-process", action="store_true", help="Run profiles in-process instead of fresh subprocesses")
    p_bench.add_argument("--include-occupancy", action="store_true", help="Run 512/2048/3584 token occupancy checks")
    p_bench.add_argument("--include-leak-check", action="store_true", help="Run 20-request warm residency check")

    # Phase 2 Condition D: zero-model replay of an explicitly selected verified skill revision.
    p_rep = sub.add_parser(
        "replay",
        help="Replay a verified saved skill revision on a local CSV with zero model calls.",
    )
    p_rep.add_argument("--db", required=True, help="Path to SQLite store database")
    p_rep.add_argument("--workspace", required=True, help="Workspace ID")
    p_rep.add_argument("--workspace-root", required=True, help="Approved local input directory")
    p_rep.add_argument("--output-root", required=True, help="Approved local output directory")
    p_rep.add_argument("--skill", required=True, help="Skill ID")
    p_rep.add_argument("--revision", type=int, required=True, help="Verified skill revision number")
    p_rep.add_argument("--input", required=True, help="Path to local input CSV snapshot")
    p_rep.add_argument("--request-key", required=True, help="Idempotent request key")
    p_rep.add_argument("--goal", default=None, help="Optional user goal for conflict detection")

    p_sim = sub.add_parser(
        "phase2-sim",
        help="Run the repeatable Phase 2 simulated A/B/C/D, queue-scaling, and T13 stress suite.",
    )
    p_sim.add_argument(
        "--results-dir",
        default="results/phase2",
        help="Output directory for Phase 2 simulated artifacts (default: results/phase2)",
    )

    p_live = sub.add_parser(
        "phase2-live",
        help="Run the live Phase 2 A/B/C/D comparison and P1/P0 queue scaling sweep through controller.py.",
    )
    p_live.add_argument(
        "--config",
        default=None,
        help="Optional TOML config path (defaults to platform hardware config: local.mac.toml on macOS, local.toml on Windows)",
    )
    p_live.add_argument(
        "--results-dir",
        default="results/phase2",
        help="Parent output directory; writes into a unique per-run subdirectory without clobbering existing baselines",
    )

    p_p4 = sub.add_parser(
        "phase4-eval",
        help="Run the frozen Phase 4 120-case A/B/C/C-select/D/E comparison harness through controller.py.",
    )
    p_p4.add_argument(
        "--suite",
        default="fixtures/phase4/cases_120.jsonl",
        help="Path to frozen Phase 4 JSONL suite (default: fixtures/phase4/cases_120.jsonl)",
    )
    p_p4.add_argument(
        "--mode",
        choices=("live", "fake"),
        default="live",
        help="Execution mode: live local model or simulated FakeBackend",
    )
    p_p4.add_argument(
        "--config",
        default=None,
        help="Optional TOML config path for live mode (defaults to platform hardware config)",
    )
    p_p4.add_argument(
        "--results-dir",
        default="results/phase4",
        help="Parent output directory; always writes into a unique phase4-<run_id> subdirectory",
    )
    p_p4.add_argument(
        "--arms",
        nargs="+",
        default=["A", "B", "C", "C-select", "D", "E"],
        help="Subset of arms to evaluate (default: A B C C-select D E)",
    )
    p_p4.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of suite cases (e.g. --limit 12 for a quick live smoke run)",
    )
    p_p4.add_argument(
        "--scoring-version",
        choices=("phase4_v1_frozen", "phase4_v2_untrusted_confirm"),
        default="phase4_v1_frozen",
        help="Evaluation scoring version (phase4_v1_frozen preserves frozen Phase 4 results; phase4_v2_untrusted_confirm enforces D14 confirmation)",
    )
    p_p4.add_argument(
        "--live-headroom",
        action="store_true",
        help="Phase 5 opt-in: attach live cross-platform memory headroom provider to InferenceScheduler",
    )
    p_p4.add_argument(
        "--dynamic-ctx",
        action="store_true",
        help="Phase 5 opt-in: enable weight-preserving coarse-tier dynamic context grow/shrink",
    )
    p_p4.add_argument(
        "--idle-shrink-seconds",
        type=float,
        default=None,
        help="Phase 5 opt-in: shrink expanded KV context back to min_ctx after this many idle seconds",
    )

    p_p4s = sub.add_parser(
        "phase4-sched",
        help="Run Phase 4 Section 3 scheduling, logical-role, soak, and alternating P0/P1 benchmarks.",
    )
    p_p4s.add_argument(
        "--mode",
        choices=("live", "fake"),
        default="live",
        help="Execution mode: live local model or simulated FakeBackend",
    )
    p_p4s.add_argument(
        "--config",
        default=None,
        help="Optional TOML config path for live mode (defaults to platform hardware config)",
    )
    p_p4s.add_argument(
        "--results-dir",
        default="results/phase4",
        help="Parent output directory; writes into a unique phase4-sched-<run_id> subdirectory",
    )
    p_p4s.add_argument(
        "--experiments",
        nargs="+",
        default=["idle", "queue", "roles", "soak", "scale"],
        choices=("idle", "queue", "roles", "soak", "scale"),
        help="Subset of Section 3 experiments to run (default: idle queue roles soak scale)",
    )
    p_p4s.add_argument("--idle-rounds", type=int, default=3, help="Alternating P0/P1 rounds (default: 3)")
    p_p4s.add_argument("--idle-warm-requests", type=int, default=3, help="Warm requests per idle session (default: 3)")
    p_p4s.add_argument("--queue-total-tasks", type=int, default=10, help="Tasks per queue depth (default: 10)")
    p_p4s.add_argument("--roles-total-tasks", type=int, default=10, help="Tasks per role count (default: 10)")
    p_p4s.add_argument("--soak-tasks", type=int, default=100, help="Total tasks for soak test (default: 100)")
    p_p4s.add_argument("--max-queue-wait-ms", type=float, default=60000.0, help="Stop condition for queue wait in ms")

    p_net = sub.add_parser(
        "network-audit",
        help="Run a command under macOS Darwin Seatbelt (deny network*) + lsof process-tree socket polling.",
    )
    p_net.add_argument(
        "--poll-interval-ms",
        type=int,
        default=100,
        help="lsof polling interval in ms (default: 100)",
    )
    p_net.add_argument(
        "target_cmd",
        nargs=argparse.REMAINDER,
        help="Command to audit after '--' (e.g. -- .venv/bin/python -m locally doctor --config configs/local.mac.toml)",
    )

    # Internal subcommand used by `bench` to guarantee a fresh OS process per profile.
    p_one = sub.add_parser("_bench-profile", help=argparse.SUPPRESS)
    p_one.add_argument("--config", required=True)
    p_one.add_argument("--matrix", required=True)
    p_one.add_argument("--profile", required=True)
    p_one.add_argument("--target-tokens", type=int, required=True)
    p_one.add_argument("--first-requests", type=int, required=True)
    p_one.add_argument("--warm-requests", type=int, required=True)
    p_one.add_argument("--series", default="sweep")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "replay":
            from locally.controller import replay_verified_skill
            from locally.store import LocallyStore

            out_root = Path(args.output_root).resolve()
            store = LocallyStore(Path(args.db))
            reconciled = store.reconcile_on_startup(quarantine_root=out_root / "quarantine")
            outcome = replay_verified_skill(
                store=store,
                workspace_id=args.workspace,
                skill_id=args.skill,
                revision=args.revision,
                input_path=Path(args.input),
                workspace_root=Path(args.workspace_root),
                output_root=out_root,
                request_key=args.request_key,
                goal=args.goal,
            )
            payload = {
                "run_id": outcome.run_id,
                "status": outcome.status,
                "reason": outcome.reason,
                "model_calls": outcome.model_calls,
                "rule": (
                    {"group": outcome.rule.group, "metric": outcome.rule.metric}
                    if outcome.rule is not None
                    else None
                ),
                "published_path": str(outcome.published_path) if outcome.published_path else None,
                "receipt_path": str(outcome.receipt_path) if outcome.receipt_path else None,
                "receipt": outcome.receipt,
                "reconciled_on_startup": {
                    "completed_from_published": list(reconciled.completed_from_published),
                    "completed_from_staged": list(reconciled.completed_from_staged),
                    "quarantined": list(reconciled.quarantined),
                },
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0 if outcome.status == "completed" else 1

        if args.command == "phase2-sim":
            from locally.phase2_eval import run_phase2_simulated_suite

            project_root = Path.cwd().resolve()
            summary = run_phase2_simulated_suite(
                project_root=project_root,
                results_dir=Path(args.results_dir),
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0

        if args.command == "phase2-live":
            from locally.phase2_live import run_phase2_live_experiment

            project_root = Path.cwd().resolve()
            summary = run_phase2_live_experiment(
                project_root=project_root,
                results_dir=Path(args.results_dir),
                config_path=Path(args.config) if args.config else None,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0

        if args.command == "phase4-eval":
            from locally.phase4_eval import run_phase4_evaluation

            project_root = Path.cwd().resolve()
            summary = run_phase4_evaluation(
                project_root=project_root,
                suite_path=Path(args.suite),
                results_dir=Path(args.results_dir),
                mode=args.mode,
                config_path=Path(args.config) if args.config else None,
                arms=tuple(args.arms),
                limit=args.limit,
                scoring_version=args.scoring_version,
                live_headroom=args.live_headroom,
                dynamic_ctx=args.dynamic_ctx,
                idle_shrink_seconds=args.idle_shrink_seconds,
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0

        if args.command == "phase4-sched":
            from locally.phase4_sched import StopConditions, run_phase4_scheduling_suite

            project_root = Path.cwd().resolve()
            summary = run_phase4_scheduling_suite(
                project_root=project_root,
                results_dir=Path(args.results_dir),
                mode=args.mode,
                config_path=Path(args.config) if args.config else None,
                experiments=tuple(args.experiments),
                idle_rounds=args.idle_rounds,
                idle_warm_requests=args.idle_warm_requests,
                queue_total_tasks=args.queue_total_tasks,
                roles_total_tasks=args.roles_total_tasks,
                soak_tasks=args.soak_tasks,
                stop_conditions=StopConditions(max_queue_wait_ms=args.max_queue_wait_ms),
            )
            print(json.dumps(summary, indent=2, sort_keys=True))
            return 0 if not summary.get("stopped_early") else 1

        if args.command == "network-audit":
            from locally.network_audit import run_macos_network_audit

            cmd = list(args.target_cmd)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                raise ConfigError("network-audit requires a target command after '--'.")
            report = run_macos_network_audit(
                command=cmd,
                cwd=Path.cwd().resolve(),
                poll_interval_ms=args.poll_interval_ms,
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return 0 if report.get("status") == "pass" else 1

        config = load_config(args.config)

        if args.command == "doctor":
            report, code = run_doctor(config)
            print(json.dumps(report, indent=2, sort_keys=True))
            return code

        if args.command == "probe":
            report, code = run_probe(config, args.suite, write_trace=not args.no_trace)
            print(json.dumps(report, indent=2, sort_keys=True))
            return code

        if args.command == "bench":
            profiles_filter = set(args.profiles) if args.profiles else None
            report, code = run_bench(
                config,
                args.matrix,
                spawn_fresh_process=not args.in_process,
                profiles_filter=profiles_filter,
                include_occupancy=args.include_occupancy,
                include_leak_check=args.include_leak_check,
            )
            print(json.dumps(report, indent=2, sort_keys=True))
            return code

        if args.command == "_bench-profile":
            matrix = load_bench_matrix(args.matrix, project_root=config.project_root)
            prof = next((p for p in matrix.profiles if p.id == args.profile), None)
            if prof is None:
                raise ConfigError(f"Profile {args.profile!r} not found in {args.matrix}.")
            summary = execute_single_profile_in_process(
                config,
                prof,
                target_prompt_tokens=args.target_tokens,
                first_requests=args.first_requests,
                warm_requests=args.warm_requests,
                max_swap_growth_bytes=matrix.max_swap_growth_bytes,
                series_name=args.series,
            )
            print(json.dumps(summary, sort_keys=True))
            return 0 if not summary.get("failure_mode") else 1

        raise ConfigError(f"Unknown command: {args.command}")
    except LocallyError as exc:
        err_payload = {
            "status": "error",
            "error_kind": exc.error_kind,
            "exit_code": exc.exit_code,
            "message": exc.message,
            "details": exc.details,
        }
        print(json.dumps(err_payload, indent=2, sort_keys=True), file=sys.stderr)
        return exc.exit_code
    except Exception as exc:
        err_payload = {
            "status": "error",
            "error_kind": "unexpected_exception",
            "exit_code": 1,
            "message": str(exc),
        }
        print(json.dumps(err_payload, indent=2, sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
