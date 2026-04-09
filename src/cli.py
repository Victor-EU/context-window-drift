"""CLI entry point for the context window drift experiment.

Subcommands: run, preflight, validate, calibrate, verify-problems,
             power-sim, budget, status, analyze, compare.

Run: python -m src.cli <subcommand> [options]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

log = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Context Window Drift Experiment",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    # --- run ---
    p_run = sub.add_parser("run", help="Run the experiment")
    p_run.add_argument("--preset", type=str)
    p_run.add_argument("--models", type=str,
                        help="Comma-separated provider names")
    p_run.add_argument("--levels", type=str,
                        help="Comma-separated levels")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--config", default="config/experiment.yaml")

    # --- preflight ---
    sub.add_parser("preflight", help="Test caching for both providers")

    # --- validate ---
    p_val = sub.add_parser("validate", help="Validate config and problems")
    p_val.add_argument("--config", default="config/experiment.yaml")

    # --- calibrate ---
    p_cal = sub.add_parser("calibrate", help="L0 baseline calibration")
    p_cal.add_argument("--precheck", action="store_true",
                        help="Adversarial pre-check: 5 reps")
    p_cal.add_argument("--config", default="config/experiment.yaml")

    # --- verify-problems ---
    sub.add_parser("verify-problems", help="Offline problem verification")

    # --- power-sim ---
    sub.add_parser("power-sim", help="GLMM power simulation")

    # --- budget ---
    p_bud = sub.add_parser("budget", help="Show spend and projection")
    p_bud.add_argument("--breakdown", action="store_true")
    p_bud.add_argument("--config", default="config/experiment.yaml")

    # --- status ---
    p_sta = sub.add_parser("status", help="Live progress report")
    p_sta.add_argument("--config", default="config/experiment.yaml")

    # --- analyze ---
    p_ana = sub.add_parser("analyze", help="Run analysis modules")
    p_ana.add_argument("--module", type=str)

    # --- compare ---
    p_cmp = sub.add_parser("compare", help="Compare experiment runs")
    p_cmp.add_argument("runs", nargs=2)

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    commands = {
        "run": cmd_run,
        "preflight": cmd_preflight,
        "validate": cmd_validate,
        "calibrate": cmd_calibrate,
        "verify-problems": cmd_verify_problems,
        "power-sim": cmd_power_sim,
        "budget": cmd_budget,
        "status": cmd_status,
        "analyze": cmd_analyze,
        "compare": cmd_compare,
    }
    try:
        commands[args.command](args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(130)
    except Exception as e:
        log.error(f"{e}")
        if args.verbose:
            raise
        sys.exit(1)


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------


def cmd_run(args) -> None:
    from src.budget import BudgetExceeded
    from src.config import load_config
    from src.runner import ExperimentRunner

    config = load_config(args.config, preset=args.preset,
                          overrides=_parse_overrides(args))
    runner = ExperimentRunner(config)

    if args.dry_run:
        report = runner.dry_run()
        print(json.dumps(report, indent=2))
        return

    # Budget circuit breaker with interactive confirmation (Section 10.6).
    # The BudgetTracker raises BudgetExceeded; we catch it here and
    # prompt the user before either continuing or aborting.
    while True:
        try:
            asyncio.run(runner.run())
            break
        except BudgetExceeded as e:
            if not sys.stdin.isatty():
                raise  # Non-interactive: propagate immediately
            print(
                f"\nBudget alert: ${e.spent:.2f} spent, "
                f"${e.projected:.2f} projected, ${e.limit:.2f} limit"
            )
            resp = input("Continue past budget? (y/n): ").strip().lower()
            if resp not in ("y", "yes"):
                print("Experiment paused. Resume with: python -m src.cli run")
                sys.exit(1)
            runner.budget.limit = e.projected * 1.1
            print(f"Budget limit raised to ${runner.budget.limit:.2f}")


def cmd_preflight(args) -> None:
    from src.preflight import main as preflight_main
    preflight_main()


def cmd_validate(args) -> None:
    from src.config import load_config
    from src.runner import load_problems

    config = load_config(args.config)
    problems = load_problems(config.problems.files)

    print(f"Config:   OK ({args.config})")
    print(f"Models:   {len(config.models)} "
          f"({', '.join(m.name for m in config.models)})")
    print(f"Levels:   {config.levels}")
    print(f"Problems: {len(problems)} "
          f"({len(config.problems.files)} files)")
    print(f"Budget:   ${config.experiment.budget_limit_usd:.2f}")
    print(f"Seed:     {config.experiment.seed}")
    print("Validation passed.")


def cmd_calibrate(args) -> None:
    from src.config import load_config
    from src.runner import ExperimentRunner

    overrides = _parse_overrides(args) or {}
    overrides["levels"] = [0]
    config = load_config(args.config, overrides=overrides)

    if args.precheck:
        config.experiment.repetitions = 5

    print(f"Calibrating at L0 ({config.experiment.repetitions} rep(s))...")
    runner = ExperimentRunner(config)
    asyncio.run(runner.run())


def cmd_verify_problems(args) -> None:
    from src.verification import main as verify_main
    verify_main()


def cmd_power_sim(args) -> None:
    from src.analysis.power import main as power_main
    power_main()


def cmd_budget(args) -> None:
    from src.config import load_config
    from src.results import ResultStore

    config = load_config(args.config)
    results_dir = Path(config.output.results_dir)

    # Sum costs across all runs
    total_cost = 0.0
    by_model: dict[str, float] = defaultdict(float)
    by_level: dict[int, float] = defaultdict(float)
    n_records = 0

    for raw_dir in sorted(results_dir.glob("raw/*")):
        store = ResultStore(config.output.results_dir, raw_dir.name)
        for r in store.load_all_records():
            cost = r.get("cost_usd", 0)
            total_cost += cost
            by_model[r.get("model_name", "?")] += cost
            by_level[r.get("level", 0)] += cost
            n_records += 1

    budget = config.experiment.budget_limit_usd
    pct = total_cost / budget * 100 if budget > 0 else 0
    print(f"Budget: ${total_cost:.2f} / ${budget:.2f} ({pct:.0f}%)")
    print(f"Remaining: ${budget - total_cost:.2f}")
    print(f"Records: {n_records}")

    if args.breakdown and n_records > 0:
        print("\nBy model:")
        for m, c in sorted(by_model.items()):
            print(f"  {m}: ${c:.2f}")
        print("\nBy level:")
        for l, c in sorted(by_level.items()):
            print(f"  L{l}: ${c:.2f}")


def cmd_status(args) -> None:
    from src.checkpoint import Checkpoint
    from src.config import load_config
    from src.error_log import ErrorLog
    from src.results import ResultStore
    from src.runner import load_problems

    config = load_config(args.config)
    checkpoint = Checkpoint(config.output.results_dir)
    error_log = ErrorLog(config.output.results_dir)
    problems = load_problems(config.problems.files)
    problem_ids = [p.id for p in problems]
    reps = config.experiment.repetitions
    results_dir = Path(config.output.results_dir)

    # Load all results for accuracy
    all_records: list[dict] = []
    for raw_dir in sorted(results_dir.glob("raw/*")):
        store = ResultStore(config.output.results_dir, raw_dir.name)
        all_records.extend(store.load_all_records())

    # Group accuracy by (model, level, filler_strategy)
    accuracy: dict[tuple, dict] = defaultdict(
        lambda: {"correct": 0, "total": 0, "cost": 0.0},
    )
    for r in all_records:
        key = (
            r.get("model_name", "?"),
            r.get("level", 0),
            r.get("filler_strategy", "?"),
        )
        accuracy[key]["total"] += 1
        if r.get("correct"):
            accuracy[key]["correct"] += 1
        accuracy[key]["cost"] += r.get("cost_usd", 0)

    print("Experiment Status")
    print("=" * 60)

    total_cost = 0.0
    for model_cfg in config.models:
        print(f"\n{model_cfg.name}:")
        for level in sorted(config.levels):
            for fc in config.filler.conditions:
                filler_name = fc.strategy
                done = sum(
                    1
                    for pid in problem_ids
                    for r in range(1, reps + 1)
                    if checkpoint.is_done(
                        model_cfg.name, level, filler_name, pid, r,
                    )
                )
                total = len(problem_ids) * reps
                bar_len = 8
                filled = int(bar_len * done / total) if total > 0 else 0
                bar = "\u2588" * filled + "\u2591" * (bar_len - filled)

                key = (model_cfg.name, level, filler_name)
                acc_info = accuracy.get(key)
                if acc_info and acc_info["total"] > 0:
                    acc_pct = (
                        acc_info["correct"] / acc_info["total"] * 100
                    )
                    acc_str = f"  acc={acc_pct:.0f}%"
                    total_cost += acc_info["cost"]
                else:
                    acc_str = ""

                print(
                    f"  L{level:>7} [{filler_name}] {bar} {done}/{total}{acc_str}"
                )

    # Errors
    errors = error_log.all_errors()
    if errors:
        print(f"\nErrors: {len(errors)} (see results/errors/)")

    # Budget
    budget = config.experiment.budget_limit_usd
    pct = total_cost / budget * 100 if budget > 0 else 0
    print(
        f"\nBudget: ${total_cost:.2f} / ${budget:.2f} ({pct:.0f}%)"
    )


def cmd_analyze(args) -> None:
    print("Analysis not yet implemented (Phase 9).")
    if args.module:
        print(f"Requested module: {args.module}")


def cmd_compare(args) -> None:
    print(f"Compare not yet implemented (Phase 9). Runs: {args.runs}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_overrides(args) -> dict | None:
    overrides: dict = {}
    if hasattr(args, "models") and args.models:
        overrides["models"] = args.models.split(",")
    if hasattr(args, "levels") and args.levels:
        overrides["levels"] = [int(l) for l in args.levels.split(",")]
    return overrides or None


if __name__ == "__main__":
    main()
