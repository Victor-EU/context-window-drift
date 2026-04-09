"""Experiment runner — composition root that ties all modules together.

The only module that imports from all layers: types, config, checkpoint,
error_log, budget, prompt, results, scoring, providers, fillers.

Run: python -m src.cli run
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from uuid import uuid4

from src.budget import BudgetTracker
from src.checkpoint import Checkpoint
from src.config import ExperimentConfig, FillerCondition, RateLimitConfig
from src.error_log import ErrorLog
from src.fillers import get_filler
from src.prompt import PromptBuilder
from src.providers import get_provider
from src.results import ResultStore
from src.scoring import build_scorer_map
from src.types import (
    BatchFailure,
    BatchResult,
    Problem,
    ResultRecord,
    ScoredResult,
)

log = logging.getLogger(__name__)

# Default source filenames per filler strategy
FILLER_SOURCE_FILES: dict[str, str] = {
    "wikipedia": "source_articles.txt",
    "stem_wikipedia": "source_articles.txt",
}

# Providers handle retries internally (3 retries = 4 total attempts)
PROVIDER_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# ExperimentRunner — the composition root
# ---------------------------------------------------------------------------


class ExperimentRunner:
    """Composition root — the only module that imports from all layers."""

    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.run_id = uuid4().hex[:8]
        self.checkpoint = Checkpoint(config.output.results_dir)
        self.budget = BudgetTracker(config.experiment.budget_limit_usd)
        self.results = ResultStore(config.output.results_dir, self.run_id)
        self.error_log = ErrorLog(config.output.results_dir)
        self.prompt_builder = PromptBuilder(
            config.prompt.system, config.prompt.template,
        )
        # Pre-build scorer map — scoring module never imports from config.
        self.scorers = build_scorer_map(
            default=config.problems.scoring.default,
            overrides=config.problems.scoring.overrides,
        )
        self._n_problems = 0

    async def run(self) -> None:
        """Execute the full experiment."""
        problems = load_problems(self.config.problems.files)
        self._n_problems = len(problems)
        problem_ids = [p.id for p in problems]
        reps = self.config.experiment.repetitions

        # Write run_config.json (Section 10.9)
        self._write_run_config(problems)

        for model_cfg in self.config.models:
            # Per-model temperature overrides experiment-level default
            effective_temp = (
                model_cfg.temperature
                if model_cfg.temperature is not None
                else self.config.experiment.temperature
            )
            provider = get_provider(
                model_cfg.provider,
                model_cfg,
                temperature=effective_temp,
                max_tokens=self.config.experiment.max_output_tokens,
                system=self.config.prompt.system,
            )

            for filler_cfg in self.config.filler.conditions:
                filler = _make_filler(filler_cfg, self.config.experiment.seed)

                # Randomize level order (Section 10.9)
                levels = randomize_levels(
                    self.config.levels,
                    self.config.experiment.seed,
                    model_cfg.name,
                )

                for level in levels:
                    filler_name = filler.strategy_name()

                    # Skip if already complete
                    if self.checkpoint.is_level_complete(
                        model_cfg.name, level, filler_name, problem_ids, reps,
                    ):
                        log.info(
                            f"Skipping {model_cfg.name} @ L{level} "
                            f"[{filler_name}] — complete"
                        )
                        continue

                    # Generate or load cached filler
                    filler_text = filler.generate(
                        level, provider.count_tokens,
                        provider_name=model_cfg.provider,
                    )
                    filler_tokens_actual = provider.count_tokens(filler_text)

                    # Build the cacheable filler block (with template delimiters)
                    filler_block = self.prompt_builder.build_filler_block(
                        filler_text,
                    )

                    # Prepare provider cache
                    if provider.supports_caching() and model_cfg.caching:
                        await provider.prepare_cache(filler_block)

                    # Dynamic batch sizing
                    batch_size = compute_batch_size(level, model_cfg.rate_limits)

                    try:
                        for rep in range(1, reps + 1):
                            await self._run_level_rep(
                                model_cfg, provider, filler_name, filler_text,
                                filler_tokens_actual, level, rep, problems,
                                batch_size,
                            )

                        # Non-determinism diagnostic (while cache is warm)
                        if (
                            self.config.diagnostic.enabled
                            and level == self.config.diagnostic.level
                        ):
                            await self._run_diagnostic(
                                model_cfg, provider, filler_name, filler_text,
                                filler_tokens_actual, level, problems,
                                batch_size,
                            )
                    finally:
                        # Clean up cache for this level
                        if provider.supports_caching() and model_cfg.caching:
                            await provider.clear_cache()

        # Export scored CSV
        self.results.export_scored_csv()
        log.info(f"Experiment complete. Run ID: {self.run_id}")
        log.info(f"Total cost: ${self.budget.total_spent:.2f}")
        if self.error_log.has_errors():
            log.warning(
                f"Failed calls: {self.error_log.count()} — see results/errors/"
            )
            self.error_log.print_summary()

    async def _run_level_rep(
        self, model_cfg, provider, filler_name: str, filler_text: str,
        filler_tokens_actual: int, level: int, rep: int,
        problems: list[Problem], batch_size: int,
    ) -> None:
        """Run all problems at one (model, level, filler, rep)."""
        shuffled = seeded_shuffle(
            problems, self.config.experiment.seed, level, rep,
        )

        # Enumerate BEFORE batching for position tracking (Section 10.5)
        positioned = list(enumerate(shuffled))

        for batch_items in batched(positioned, size=batch_size):
            tasks: list[tuple] = []
            for position, problem in batch_items:
                if self.checkpoint.is_done(
                    model_cfg.name, level, filler_name, problem.id, rep,
                ):
                    continue

                prompt = self.prompt_builder.build(filler_text, problem)
                tasks.append((problem, provider, prompt, position, rep))

            if not tasks:
                continue

            # Budget gate (once per batch)
            remaining = self._count_remaining_cells()
            estimated = self.budget.estimate_remaining(remaining)
            self.budget.check_or_pause(estimated)

            # Run batch concurrently
            successes, failures = await run_batch(
                tasks, model_cfg.rate_limits.concurrent_requests,
            )

            # Record failures (NOT marked in checkpoint — retried next run)
            for failure in failures:
                self.error_log.record(
                    model=model_cfg.name, level=level,
                    filler=filler_name, problem_id=failure.problem.id,
                    rep=rep, exception=failure.exception,
                    retries_attempted=failure.retries,
                )

            # Score and persist successes
            for result in successes:
                scorer = self.scorers[result.problem.category]
                scored = scorer.score(result.response.text, result.problem)

                record = build_record(
                    config=self.config, run_id=self.run_id,
                    model_cfg=model_cfg, level=level,
                    filler_name=filler_name,
                    filler_tokens_actual=filler_tokens_actual,
                    result=result, scored=scored, rep=rep,
                    raw_file_path=self.results.record_path(
                        model_cfg.name, level, filler_name,
                        result.problem.id, rep,
                    ),
                )
                self.results.save(record, provider_raw=result.response.raw)
                self.checkpoint.mark_done(
                    model_cfg.name, level, filler_name,
                    result.problem.id, rep,
                )
                self.budget.record(
                    result.response.cost_usd,
                    model=model_cfg.name, level=level,
                )

    async def _run_diagnostic(
        self, model_cfg, provider, filler_name: str, filler_text: str,
        filler_tokens_actual: int, level: int,
        problems: list[Problem], batch_size: int,
    ) -> None:
        """Non-determinism diagnostic: extra reps on a random subset."""
        diag = self.config.diagnostic
        rng = random.Random(f"{self.config.experiment.seed}_diag_{level}")
        subset = rng.sample(problems, min(diag.problem_count, len(problems)))
        base_rep = self.config.experiment.repetitions

        log.info(
            f"Running diagnostic: {len(subset)} problems × "
            f"{diag.extra_reps} extra reps at L{level}"
        )

        for extra in range(1, diag.extra_reps + 1):
            rep = base_rep + extra
            positioned = list(enumerate(subset))

            for batch_items in batched(positioned, size=batch_size):
                tasks: list[tuple] = []
                for position, problem in batch_items:
                    if self.checkpoint.is_done(
                        model_cfg.name, level, filler_name, problem.id, rep,
                    ):
                        continue
                    prompt = self.prompt_builder.build(filler_text, problem)
                    tasks.append((problem, provider, prompt, position, rep))

                if not tasks:
                    continue

                successes, failures = await run_batch(
                    tasks, model_cfg.rate_limits.concurrent_requests,
                )

                for failure in failures:
                    self.error_log.record(
                        model=model_cfg.name, level=level,
                        filler=filler_name, problem_id=failure.problem.id,
                        rep=rep, exception=failure.exception,
                        retries_attempted=failure.retries,
                    )

                for result in successes:
                    scorer = self.scorers[result.problem.category]
                    scored = scorer.score(
                        result.response.text, result.problem,
                    )
                    record = build_record(
                        config=self.config, run_id=self.run_id,
                        model_cfg=model_cfg, level=level,
                        filler_name=filler_name,
                        filler_tokens_actual=filler_tokens_actual,
                        result=result, scored=scored, rep=rep,
                        raw_file_path=self.results.record_path(
                            model_cfg.name, level, filler_name,
                            result.problem.id, rep,
                        ),
                    )
                    self.results.save(
                        record, provider_raw=result.response.raw,
                    )
                    self.checkpoint.mark_done(
                        model_cfg.name, level, filler_name,
                        result.problem.id, rep,
                    )
                    self.budget.record(
                        result.response.cost_usd,
                        model=model_cfg.name, level=level,
                    )

    def _count_remaining_cells(self) -> int:
        """Estimate remaining uncompleted cells for budget projection."""
        total = (
            len(self.config.models)
            * len(self.config.filler.conditions)
            * len(self.config.levels)
            * self._n_problems
            * self.config.experiment.repetitions
        )
        return max(0, total - self.checkpoint.completed_count())

    def _write_run_config(self, problems: list[Problem]) -> None:
        """Write run_config.json with level permutations and config snapshot."""
        run_config: dict = {
            "run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seed": self.config.experiment.seed,
            "levels": self.config.levels,
            "level_permutations": {},
            "models": [
                {
                    "name": m.name,
                    "temperature": m.temperature if m.temperature is not None
                    else self.config.experiment.temperature,
                }
                for m in self.config.models
            ],
            "problem_ids": [p.id for p in problems],
            "repetitions": self.config.experiment.repetitions,
            "filler_conditions": [
                {"strategy": c.strategy, "source_dir": c.source_dir}
                for c in self.config.filler.conditions
            ],
        }
        for model_cfg in self.config.models:
            run_config["level_permutations"][model_cfg.name] = (
                randomize_levels(
                    self.config.levels,
                    self.config.experiment.seed,
                    model_cfg.name,
                )
            )

        path = Path(self.config.output.results_dir) / "run_config.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(run_config, f, indent=2)
        log.info(f"Run config written to {path}")

    def dry_run(self) -> dict:
        """Show what would run + estimated cost, without API calls."""
        problems = load_problems(self.config.problems.files)
        problem_ids = [p.id for p in problems]
        reps = self.config.experiment.repetitions

        total_cells = 0
        breakdown: dict[str, dict] = {}

        for model_cfg in self.config.models:
            for filler_cfg in self.config.filler.conditions:
                for level in self.config.levels:
                    cells = len(problems) * reps
                    total_cells += cells

                    key = (
                        f"{model_cfg.name} @ L{level} "
                        f"[{filler_cfg.strategy}]"
                    )
                    complete = self.checkpoint.is_level_complete(
                        model_cfg.name, level, filler_cfg.strategy,
                        problem_ids, reps,
                    )
                    breakdown[key] = {
                        "cells": cells,
                        "complete": complete,
                        "batch_size": compute_batch_size(
                            level, model_cfg.rate_limits,
                        ),
                    }

        completed = self.checkpoint.completed_count()
        return {
            "run_id": self.run_id,
            "total_cells": total_cells,
            "completed_cells": completed,
            "remaining_cells": total_cells - completed,
            "budget_limit": self.config.experiment.budget_limit_usd,
            "breakdown": breakdown,
        }


# ---------------------------------------------------------------------------
# Helper functions — all module-level for testability
# ---------------------------------------------------------------------------


def compute_batch_size(level: int, rate_limits: RateLimitConfig) -> int:
    """Reduce batch size at high context levels to respect tokens_per_minute."""
    tpm = rate_limits.tokens_per_minute
    tokens_per_call = level + 2048 + 500  # filler + max_output + problem
    max_concurrent = max(1, tpm // tokens_per_call)
    return min(max_concurrent, rate_limits.concurrent_requests)


def randomize_levels(
    levels: list[int], seed: int, model_name: str,
) -> list[int]:
    """Generate a seeded permutation of levels per model.

    Uses string seed for determinism across Python versions
    (hash() is randomized by default).
    """
    rng = random.Random(f"{seed}_{model_name}")
    shuffled = levels.copy()
    rng.shuffle(shuffled)
    return shuffled


def seeded_shuffle(
    problems: list[Problem], seed: int, level: int, rep: int,
) -> list[Problem]:
    """Shuffle problems deterministically per (level, rep)."""
    rng = random.Random(f"{seed}_{level}_{rep}")
    shuffled = problems.copy()
    rng.shuffle(shuffled)
    return shuffled


def batched(iterable, *, size: int):
    """Yield successive chunks of ``size`` from iterable."""
    it = iter(iterable)
    while True:
        batch = list(islice(it, size))
        if not batch:
            break
        yield batch


async def run_batch(
    tasks: list[tuple],
    max_concurrent: int,
) -> tuple[list[BatchResult], list[BatchFailure]]:
    """Execute a batch of API calls concurrently with semaphore.

    Each task is (problem, provider, prompt, position, rep).
    The provider has already handled retries internally.
    Returns (successes, failures).
    """
    if not tasks:
        return [], []

    sem = asyncio.Semaphore(max_concurrent)

    async def send_one(
        problem: Problem, provider, prompt, position: int,
    ) -> BatchResult:
        async with sem:
            response = await provider.send(prompt)
            return BatchResult(
                problem=problem, response=response, position=position,
            )

    coros = [
        send_one(problem, provider, prompt, position)
        for problem, provider, prompt, position, _rep in tasks
    ]
    results = await asyncio.gather(*coros, return_exceptions=True)

    successes: list[BatchResult] = []
    failures: list[BatchFailure] = []

    for (problem, _prov, _prompt, _pos, _rep), result in zip(tasks, results):
        if isinstance(result, Exception):
            failures.append(BatchFailure(
                problem=problem,
                exception=result,
                retries=PROVIDER_MAX_RETRIES,
            ))
        else:
            successes.append(result)

    return successes, failures


def build_record(
    *, config: ExperimentConfig, run_id: str, model_cfg,
    level: int, filler_name: str, filler_tokens_actual: int,
    result: BatchResult, scored: ScoredResult, rep: int,
    raw_file_path: str,
) -> ResultRecord:
    """Build a flat ResultRecord from components."""
    return ResultRecord(
        experiment_name=config.experiment.name,
        run_id=run_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        model_name=model_cfg.name,
        provider=model_cfg.provider,
        model_id=model_cfg.model_id,
        level=level,
        filler_strategy=filler_name,
        filler_tokens_actual=filler_tokens_actual,
        repetition=rep,
        problem_id=result.problem.id,
        problem_category=result.problem.category,
        problem_position=result.position,
        raw_response=result.response.text,
        stop_reason=result.response.stop_reason,
        extracted_answer=scored.extracted_answer,
        correct=scored.correct,
        scorer_method=scored.method,
        scorer_notes=scored.notes,
        input_tokens=result.response.input_tokens,
        output_tokens=result.response.output_tokens,
        cached_tokens=result.response.cached_tokens,
        ttft_ms=result.response.ttft_ms,
        total_ms=result.response.total_ms,
        cost_usd=result.response.cost_usd,
        raw_file_path=raw_file_path,
    )


def load_problems(problem_files: list[str]) -> list[Problem]:
    """Load all problems from JSON files."""
    problems: list[Problem] = []
    for path_str in problem_files:
        path = Path(path_str)
        if not path.exists():
            raise FileNotFoundError(f"Problem file not found: {path}")
        with open(path) as f:
            data = json.load(f)
        for p in data:
            problems.append(Problem(
                id=p["id"],
                category=p["category"],
                problem=p["problem"],
                answer=p["answer"],
                answer_variants=p.get("answer_variants", []),
                scoring=p.get("scoring", "exact_match"),
                difficulty=p.get("difficulty", ""),
                verification=p.get("verification"),
            ))
    return problems


def _make_filler(filler_cfg: FillerCondition, seed: int):
    """Create a filler instance from config."""
    source_file = FILLER_SOURCE_FILES.get(filler_cfg.strategy, "source.txt")
    source_path = str(Path(filler_cfg.source_dir) / source_file)
    return get_filler(
        filler_cfg.strategy,
        source_path=source_path,
        seed=seed,
        cache_dir=filler_cfg.cache_dir,
    )
