"""Tests for src/runner.py — helper functions, batch execution, dry run."""

from dataclasses import dataclass
from unittest.mock import AsyncMock

import pytest

from src.config import RateLimitConfig
from src.runner import (
    ExperimentRunner,
    batched,
    build_record,
    compute_batch_size,
    load_problems,
    randomize_levels,
    run_batch,
    seeded_shuffle,
)
from src.types import (
    BatchResult,
    Problem,
    ProviderResponse,
    ScoredResult,
)


# ---------------------------------------------------------------------------
# Mock objects
# ---------------------------------------------------------------------------


def _make_problem(pid: str = "M1", category: str = "math") -> Problem:
    return Problem(
        id=pid,
        category=category,
        problem="What is 1+1?",
        answer="2",
        answer_variants=["2.0"],
        scoring="numeric",
    )


def _make_response(text: str = "ANSWER: 2", cost: float = 0.01) -> ProviderResponse:
    return ProviderResponse(
        text=text,
        input_tokens=100,
        output_tokens=50,
        cached_tokens=80,
        ttft_ms=200.0,
        total_ms=500.0,
        cost_usd=cost,
        stop_reason="stop",
        raw={"model": "test"},
    )


@dataclass
class MockModelConfig:
    name: str = "TestModel"
    provider: str = "test"
    model_id: str = "test-v1"
    caching: bool = True
    context_window: int = 1_000_000
    max_output: int = 8192
    rate_limits: RateLimitConfig = None

    def __post_init__(self):
        if self.rate_limits is None:
            self.rate_limits = RateLimitConfig()


class MockProvider:
    """Mock provider that returns predetermined responses."""

    def __init__(self, response: ProviderResponse | None = None, error: Exception | None = None):
        self._response = response or _make_response()
        self._error = error

    async def send(self, prompt):
        if self._error:
            raise self._error
        return self._response


# ---------------------------------------------------------------------------
# compute_batch_size
# ---------------------------------------------------------------------------


class TestComputeBatchSize:
    def test_low_level_concurrent_binds(self):
        rl = RateLimitConfig(tokens_per_minute=4_000_000, concurrent_requests=10)
        # At L0: tokens_per_call=2548, 4M/2548=1569 → min(1569, 10) = 10
        assert compute_batch_size(0, rl) == 10

    def test_high_level_tpm_binds(self):
        rl = RateLimitConfig(tokens_per_minute=4_000_000, concurrent_requests=10)
        # At L6: tokens_per_call=952548, 4M/952548=4 → min(4, 10) = 4
        assert compute_batch_size(950_000, rl) == 4

    def test_very_low_tpm(self):
        rl = RateLimitConfig(tokens_per_minute=2_000_000, concurrent_requests=10)
        # At L6: 2M/952548=2 → min(2, 10) = 2
        assert compute_batch_size(950_000, rl) == 2

    def test_minimum_one(self):
        rl = RateLimitConfig(tokens_per_minute=100_000, concurrent_requests=10)
        # At L6: 100K/952548=0 → max(1, 0)=1, min(1, 10)=1
        assert compute_batch_size(950_000, rl) == 1

    def test_l4_midrange(self):
        rl = RateLimitConfig(tokens_per_minute=4_000_000, concurrent_requests=10)
        # At L4: tokens_per_call=502548, 4M/502548=7 → min(7, 10) = 7
        assert compute_batch_size(500_000, rl) == 7


# ---------------------------------------------------------------------------
# randomize_levels
# ---------------------------------------------------------------------------


class TestRandomizeLevels:
    LEVELS = [0, 50_000, 100_000, 250_000, 500_000, 750_000, 950_000]

    def test_deterministic(self):
        l1 = randomize_levels(self.LEVELS, 42, "ModelA")
        l2 = randomize_levels(self.LEVELS, 42, "ModelA")
        assert l1 == l2

    def test_different_models_different_order(self):
        l1 = randomize_levels(self.LEVELS, 42, "Claude Opus 4.6")
        l2 = randomize_levels(self.LEVELS, 42, "Gemini 3.1 Pro")
        assert sorted(l1) == sorted(l2)  # same elements
        assert l1 != l2  # different permutation

    def test_all_levels_preserved(self):
        result = randomize_levels(self.LEVELS, 42, "test")
        assert sorted(result) == sorted(self.LEVELS)

    def test_different_seed_different_order(self):
        l1 = randomize_levels(self.LEVELS, 42, "model")
        l2 = randomize_levels(self.LEVELS, 99, "model")
        assert l1 != l2


# ---------------------------------------------------------------------------
# seeded_shuffle
# ---------------------------------------------------------------------------


class TestSeededShuffle:
    PROBLEMS = [_make_problem(f"M{i}") for i in range(1, 11)]

    def test_deterministic(self):
        s1 = seeded_shuffle(self.PROBLEMS, 42, 500_000, 1)
        s2 = seeded_shuffle(self.PROBLEMS, 42, 500_000, 1)
        assert [p.id for p in s1] == [p.id for p in s2]

    def test_different_level_different_order(self):
        s1 = seeded_shuffle(self.PROBLEMS, 42, 0, 1)
        s2 = seeded_shuffle(self.PROBLEMS, 42, 500_000, 1)
        ids1 = [p.id for p in s1]
        ids2 = [p.id for p in s2]
        assert sorted(ids1) == sorted(ids2)
        assert ids1 != ids2

    def test_different_rep_different_order(self):
        s1 = seeded_shuffle(self.PROBLEMS, 42, 0, 1)
        s2 = seeded_shuffle(self.PROBLEMS, 42, 0, 2)
        assert [p.id for p in s1] != [p.id for p in s2]

    def test_preserves_all_problems(self):
        result = seeded_shuffle(self.PROBLEMS, 42, 0, 1)
        assert sorted(p.id for p in result) == sorted(p.id for p in self.PROBLEMS)


# ---------------------------------------------------------------------------
# batched
# ---------------------------------------------------------------------------


class TestBatched:
    def test_exact_division(self):
        items = list(range(6))
        result = list(batched(items, size=3))
        assert result == [[0, 1, 2], [3, 4, 5]]

    def test_remainder(self):
        items = list(range(7))
        result = list(batched(items, size=3))
        assert result == [[0, 1, 2], [3, 4, 5], [6]]

    def test_single_batch(self):
        items = list(range(3))
        result = list(batched(items, size=10))
        assert result == [[0, 1, 2]]

    def test_empty(self):
        result = list(batched([], size=5))
        assert result == []

    def test_size_one(self):
        items = [1, 2, 3]
        result = list(batched(items, size=1))
        assert result == [[1], [2], [3]]


# ---------------------------------------------------------------------------
# load_problems
# ---------------------------------------------------------------------------


class TestLoadProblems:
    def test_load_all(self):
        problems = load_problems([
            "problems/math.json",
            "problems/logic.json",
            "problems/code.json",
        ])
        assert len(problems) == 30
        categories = {p.category for p in problems}
        assert categories == {"math", "logic", "code"}

    def test_load_single(self):
        problems = load_problems(["problems/math.json"])
        assert len(problems) == 10
        assert all(p.category == "math" for p in problems)
        assert all(p.id.startswith("M") for p in problems)

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError, match="not found"):
            load_problems(["problems/nonexistent.json"])

    def test_problem_fields(self):
        problems = load_problems(["problems/math.json"])
        p = problems[0]
        assert p.id == "M1"
        assert p.category == "math"
        assert len(p.answer) > 0
        assert isinstance(p.answer_variants, list)
        assert p.verification is not None


# ---------------------------------------------------------------------------
# run_batch — async
# ---------------------------------------------------------------------------


class TestRunBatch:
    async def test_all_succeed(self):
        provider = MockProvider()
        problems = [_make_problem(f"M{i}") for i in range(1, 4)]
        tasks = [
            (p, provider, None, i, 1) for i, p in enumerate(problems)
        ]

        successes, failures = await run_batch(tasks, max_concurrent=10)
        assert len(successes) == 3
        assert len(failures) == 0
        assert all(isinstance(r, BatchResult) for r in successes)

    async def test_some_fail(self):
        good_provider = MockProvider()
        bad_provider = MockProvider(error=RuntimeError("API error"))
        tasks = [
            (_make_problem("M1"), good_provider, None, 0, 1),
            (_make_problem("M2"), bad_provider, None, 1, 1),
            (_make_problem("M3"), good_provider, None, 2, 1),
        ]

        successes, failures = await run_batch(tasks, max_concurrent=10)
        assert len(successes) == 2
        assert len(failures) == 1
        assert failures[0].problem.id == "M2"

    async def test_empty_tasks(self):
        successes, failures = await run_batch([], max_concurrent=10)
        assert successes == []
        assert failures == []

    async def test_position_preserved(self):
        provider = MockProvider()
        tasks = [
            (_make_problem("M1"), provider, None, 7, 1),
            (_make_problem("M2"), provider, None, 3, 1),
        ]

        successes, _ = await run_batch(tasks, max_concurrent=10)
        positions = {s.problem.id: s.position for s in successes}
        assert positions["M1"] == 7
        assert positions["M2"] == 3


# ---------------------------------------------------------------------------
# build_record
# ---------------------------------------------------------------------------


class TestBuildRecord:
    def test_all_fields_populated(self):
        from src.config import ExperimentMeta

        config = type("Config", (), {
            "experiment": ExperimentMeta(
                name="test-exp", description="", budget_limit_usd=100,
                seed=42, temperature=0, max_output_tokens=2048,
            ),
        })()
        model_cfg = MockModelConfig()
        result = BatchResult(
            problem=_make_problem(), response=_make_response(), position=5,
        )
        scored = ScoredResult(
            correct=True, extracted_answer="2", expected_answer="2",
            method="numeric", notes=None,
        )

        record = build_record(
            config=config, run_id="abc123", model_cfg=model_cfg,
            level=500_000, filler_name="wikipedia",
            filler_tokens_actual=499_800, result=result,
            scored=scored, rep=1,
            raw_file_path="results/raw/abc123/test/500000/M1_rep1.json",
        )

        assert record.experiment_name == "test-exp"
        assert record.run_id == "abc123"
        assert record.model_name == "TestModel"
        assert record.provider == "test"
        assert record.level == 500_000
        assert record.filler_strategy == "wikipedia"
        assert record.problem_id == "M1"
        assert record.problem_category == "math"
        assert record.problem_position == 5
        assert record.correct is True
        assert record.scorer_method == "numeric"
        assert record.input_tokens == 100
        assert record.cost_usd == 0.01


# ---------------------------------------------------------------------------
# ExperimentRunner.dry_run
# ---------------------------------------------------------------------------


class TestDryRun:
    def test_dry_run_cell_count(self, tmp_path):
        """dry_run reports correct total/remaining cells."""
        from src.config import (
            DiagnosticConfig,
            ExperimentConfig,
            ExperimentMeta,
            FillerCondition,
            FillerConfig,
            OutputConfig,
            PricingConfig,
            ProblemConfig,
            PromptConfig,
            RateLimitConfig,
            ScoringConfig,
            CachingConfig,
            ModelConfig,
        )

        config = ExperimentConfig(
            experiment=ExperimentMeta(
                name="test", description="", budget_limit_usd=100,
                seed=42, temperature=0, max_output_tokens=2048,
            ),
            levels=[0, 500_000],
            models=[ModelConfig(
                name="Test", provider="test", model_id="test-v1",
                caching=True, context_window=1_000_000, max_output=8192,
                pricing=PricingConfig(input=1, output=1, cache_read=1),
                caching_config=CachingConfig(),
                rate_limits=RateLimitConfig(),
            )],
            filler=FillerConfig(conditions=[
                FillerCondition(strategy="wikipedia", source_dir="filler/wikipedia/"),
            ]),
            problems=ProblemConfig(
                files=["problems/math.json", "problems/logic.json", "problems/code.json"],
                scoring=ScoringConfig(
                    default="exact",
                    overrides={"math": "numeric", "logic": "structured"},
                ),
            ),
            prompt=PromptConfig(
                system="Test system",
                template="---BEGIN REFERENCE---\n{filler}\n---END REFERENCE---\n{problem}\nANSWER: {answer_format}",
            ),
            output=OutputConfig(results_dir=str(tmp_path / "results")),
        )

        runner = ExperimentRunner(config)
        report = runner.dry_run()

        # 1 model × 1 filler × 2 levels × 30 problems × 1 rep = 60
        assert report["total_cells"] == 60
        assert report["completed_cells"] == 0
        assert report["remaining_cells"] == 60
        assert report["budget_limit"] == 100
        assert len(report["breakdown"]) == 2  # 2 levels


class TestDryRunDualFiller:
    def test_dual_filler_cell_count(self, tmp_path):
        """dry_run with 2 filler conditions doubles the cell count."""
        from src.config import (
            CachingConfig,
            ExperimentConfig,
            ExperimentMeta,
            FillerCondition,
            FillerConfig,
            ModelConfig,
            OutputConfig,
            PricingConfig,
            ProblemConfig,
            PromptConfig,
            RateLimitConfig,
            ScoringConfig,
        )

        config = ExperimentConfig(
            experiment=ExperimentMeta(
                name="test", description="", budget_limit_usd=600,
                seed=42, temperature=0, max_output_tokens=2048,
            ),
            levels=[0, 500_000],
            models=[ModelConfig(
                name="Test", provider="test", model_id="test-v1",
                caching=True, context_window=1_000_000, max_output=8192,
                pricing=PricingConfig(input=1, output=1, cache_read=1),
                caching_config=CachingConfig(),
                rate_limits=RateLimitConfig(),
            )],
            filler=FillerConfig(conditions=[
                FillerCondition(strategy="wikipedia", source_dir="filler/wikipedia/"),
                FillerCondition(strategy="stem_wikipedia", source_dir="filler/stem_wikipedia/"),
            ]),
            problems=ProblemConfig(
                files=["problems/math.json", "problems/logic.json", "problems/code.json"],
                scoring=ScoringConfig(
                    default="exact",
                    overrides={"math": "numeric", "logic": "structured"},
                ),
            ),
            prompt=PromptConfig(
                system="Test system",
                template="---BEGIN REFERENCE---\n{filler}\n---END REFERENCE---\n{problem}\nANSWER: {answer_format}",
            ),
            output=OutputConfig(results_dir=str(tmp_path / "results")),
        )

        runner = ExperimentRunner(config)
        report = runner.dry_run()

        # 1 model × 2 fillers × 2 levels × 30 problems × 1 rep = 120
        assert report["total_cells"] == 120
        assert report["completed_cells"] == 0
        assert report["remaining_cells"] == 120
        # 2 fillers × 2 levels = 4 breakdown entries
        assert len(report["breakdown"]) == 4
        # Both filler conditions present in breakdown keys
        keys = list(report["breakdown"].keys())
        assert any("[wikipedia]" in k for k in keys)
        assert any("[stem_wikipedia]" in k for k in keys)


class TestDryRunWithCheckpoint:
    def test_completed_cells_subtracted(self, tmp_path):
        """Checkpoint progress reduces remaining count."""
        from src.checkpoint import Checkpoint
        from src.config import (
            ExperimentConfig,
            ExperimentMeta,
            FillerCondition,
            FillerConfig,
            ModelConfig,
            OutputConfig,
            PricingConfig,
            ProblemConfig,
            PromptConfig,
            RateLimitConfig,
            ScoringConfig,
            CachingConfig,
        )

        results_dir = str(tmp_path / "results")

        # Pre-populate checkpoint
        cp = Checkpoint(results_dir)
        cp.mark_done("Test", 0, "wikipedia", "M1", 1)
        cp.mark_done("Test", 0, "wikipedia", "M2", 1)

        config = ExperimentConfig(
            experiment=ExperimentMeta(
                name="test", description="", budget_limit_usd=100,
                seed=42, temperature=0, max_output_tokens=2048,
            ),
            levels=[0],
            models=[ModelConfig(
                name="Test", provider="test", model_id="test-v1",
                caching=True, context_window=1_000_000, max_output=8192,
                pricing=PricingConfig(input=1, output=1, cache_read=1),
                caching_config=CachingConfig(),
                rate_limits=RateLimitConfig(),
            )],
            filler=FillerConfig(conditions=[
                FillerCondition(strategy="wikipedia", source_dir="filler/wikipedia/"),
            ]),
            problems=ProblemConfig(
                files=["problems/math.json"],
                scoring=ScoringConfig(default="exact", overrides={"math": "numeric"}),
            ),
            prompt=PromptConfig(system="", template="{filler}\n{problem}\nANSWER: {answer_format}"),
            output=OutputConfig(results_dir=results_dir),
        )

        runner = ExperimentRunner(config)
        report = runner.dry_run()

        # 1 model × 1 filler × 1 level × 10 problems = 10, minus 2 done
        assert report["total_cells"] == 10
        assert report["completed_cells"] == 2
        assert report["remaining_cells"] == 8
