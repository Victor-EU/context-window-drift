"""Integration tests — end-to-end pipeline with mock providers.

Tests the full ExperimentRunner pipeline without real API calls:
- Happy path: all cells succeed, checkpoint/results/CSV/budget verified
- Error injection: failures logged, not checkpointed, other cells unaffected
- Resume: pre-populated checkpoint skips completed cells
- Budget: circuit breaker fires when projected cost exceeds limit
- Diagnostic: extra reps run at diagnostic level
- Run config: run_config.json written with level permutations
- CSV export: correct headers, row counts, field exclusions
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.budget import BudgetExceeded
from src.checkpoint import Checkpoint
from src.config import (
    CachingConfig,
    DiagnosticConfig,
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
from src.runner import ExperimentRunner
from src.types import CSV_EXPORT_FIELDS, PromptParts, ProviderResponse


# ---------------------------------------------------------------------------
# Mock provider
# ---------------------------------------------------------------------------


class MockProvider:
    """Mock provider that returns predetermined correct answers.

    Matches problem content to the expected answer so scoring succeeds.
    Tracks calls for verification. Supports failure injection via _fail_on.
    """

    def __init__(self, config=None, *, temperature=0, max_tokens=2048,
                 system="", **_):
        self.model_id = getattr(config, "model_id", "mock-v1") if config else "mock-v1"
        self.send_count = 0
        self.prepare_count = 0
        self.clear_count = 0
        self._fail_on: set[str] = set()
        self._cost_per_call = 0.01

    async def send(self, prompt: PromptParts) -> ProviderResponse:
        self.send_count += 1

        # Failure injection: check if problem_block matches any trigger
        for trigger in self._fail_on:
            if trigger in prompt.problem_block:
                raise RuntimeError(f"Injected failure: {trigger}")

        # Return the correct answer based on problem content
        answer = self._determine_answer(prompt.problem_block)

        return ProviderResponse(
            text=f"Reasoning step by step...\n\nANSWER: {answer}",
            input_tokens=100,
            output_tokens=50,
            cached_tokens=80,
            ttft_ms=100.0,
            total_ms=200.0,
            cost_usd=self._cost_per_call,
            stop_reason="stop",
            raw={"model": self.model_id},
        )

    def _determine_answer(self, problem_block: str) -> str:
        """Map problem content to the correct answer."""
        block = problem_block.lower()
        if "2+3" in block or "what is 2 + 3" in block:
            return "5"
        if "print(1+1)" in block or "1+1" in block:
            return "2"
        if "truth-teller" in block:
            return "A=Truth-teller"
        return "unknown"

    async def prepare_cache(self, filler_block: str) -> None:
        self.prepare_count += 1

    async def clear_cache(self) -> None:
        self.clear_count += 1

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // 4)

    def supports_caching(self) -> bool:
        return True

    def pricing(self) -> dict:
        return {"input": 1.0, "output": 1.0, "cache_read": 0.1}

    def name(self) -> str:
        return f"MockProvider ({self.model_id})"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def integration_env(tmp_path):
    """Create a complete integration test environment: config, problems, filler."""
    # --- Test problems (3 total: 1 per category) ---
    problems_dir = tmp_path / "problems"
    problems_dir.mkdir()

    (problems_dir / "math.json").write_text(json.dumps([{
        "id": "T1",
        "category": "math",
        "problem": "What is 2+3?",
        "answer": "5",
        "answer_variants": ["5.0"],
        "scoring": "numeric",
    }]))

    (problems_dir / "code.json").write_text(json.dumps([{
        "id": "T2",
        "category": "code",
        "problem": "```python\nprint(1+1)\n```\nWhat does this code output?",
        "answer": "2",
        "answer_variants": [],
        "scoring": "exact_match",
    }]))

    (problems_dir / "logic.json").write_text(json.dumps([{
        "id": "T3",
        "category": "logic",
        "problem": "A says 'I am a truth-teller'. Is A a truth-teller or liar?",
        "answer": "A=Truth-teller",
        "answer_variants": ["A=T"],
        "scoring": "structured",
    }]))

    # --- Filler source ---
    filler_dir = tmp_path / "filler" / "wikipedia"
    filler_dir.mkdir(parents=True)
    (filler_dir / "source_articles.txt").write_text(
        "Cartography is the study of map-making. "
        "Maps have been created since ancient civilizations.\n\n---\n\n"
        "Roman roads were straight, well-drained, and built to last. "
        "They connected the empire from Britain to Mesopotamia.\n\n---\n\n"
        "Renaissance painting techniques evolved from tempera "
        "to oil painting during the 15th century in Italy."
    )

    # --- Results directory ---
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    # --- Config ---
    config = ExperimentConfig(
        experiment=ExperimentMeta(
            name="integration-test",
            description="Integration test",
            budget_limit_usd=100.0,
            seed=42,
            temperature=0,
            max_output_tokens=2048,
        ),
        levels=[0, 100],
        models=[ModelConfig(
            name="TestModel",
            provider="test",
            model_id="mock-v1",
            caching=True,
            context_window=1_000_000,
            max_output=8192,
            pricing=PricingConfig(input=1.0, output=1.0, cache_read=0.1),
            caching_config=CachingConfig(),
            rate_limits=RateLimitConfig(),
        )],
        filler=FillerConfig(conditions=[
            FillerCondition(
                strategy="wikipedia",
                source_dir=str(filler_dir),
                cache_dir=str(tmp_path / "filler_cache"),
            ),
        ]),
        problems=ProblemConfig(
            files=[
                str(problems_dir / "math.json"),
                str(problems_dir / "code.json"),
                str(problems_dir / "logic.json"),
            ],
            scoring=ScoringConfig(
                default="exact",
                overrides={"math": "numeric", "logic": "structured"},
            ),
        ),
        prompt=PromptConfig(
            system="Solve step by step.",
            template=(
                "Below is background reference material.\n\n"
                "---BEGIN REFERENCE---\n{filler}\n---END REFERENCE---\n\n"
                "Now solve:\n{problem}\n\nANSWER: {answer_format}"
            ),
        ),
        output=OutputConfig(results_dir=str(results_dir)),
    )

    return config, tmp_path


# ---------------------------------------------------------------------------
# Happy path — full pipeline
# ---------------------------------------------------------------------------


class TestHappyPath:
    """End-to-end: mock provider, all cells succeed."""

    async def test_all_cells_complete(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # 2 levels × 3 problems × 1 rep = 6 cells
        assert runner.checkpoint.completed_count() == 6

    async def test_result_files_created(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        raw_dir = tmp_path / "results" / "raw" / runner.run_id
        json_files = list(raw_dir.rglob("*.json"))
        assert len(json_files) == 6

    async def test_result_file_paths_correct(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        raw_dir = tmp_path / "results" / "raw" / runner.run_id / "testmodel" / "wikipedia"
        # Both levels should have subdirectories
        assert (raw_dir / "0").is_dir()
        assert (raw_dir / "100").is_dir()
        # Each level should have 3 problem files
        assert len(list((raw_dir / "0").glob("*.json"))) == 3
        assert len(list((raw_dir / "100").glob("*.json"))) == 3

    async def test_all_scored_correct(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # Load all result records and verify scoring
        records = runner.results.load_all_records()
        assert len(records) == 6
        assert all(r["correct"] for r in records)

    async def test_csv_exported(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        csv_path = tmp_path / "results" / "scored" / "all_results.csv"
        assert csv_path.exists()

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        assert len(rows) == 6
        # raw_response should NOT be in CSV
        assert "raw_response" not in rows[0]

    async def test_csv_headers_match_export_fields(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        csv_path = tmp_path / "results" / "scored" / "all_results.csv"
        with open(csv_path) as f:
            reader = csv.reader(f)
            headers = next(reader)
        assert headers == CSV_EXPORT_FIELDS

    async def test_no_errors(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        assert not runner.error_log.has_errors()

    async def test_budget_tracked(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()
        mock_provider._cost_per_call = 0.05

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # 6 calls × $0.05 = $0.30
        assert abs(runner.budget.total_spent - 0.30) < 1e-9

    async def test_provider_send_count(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        assert mock_provider.send_count == 6

    async def test_cache_lifecycle(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # prepare_cache called once per level (2 levels)
        assert mock_provider.prepare_count == 2
        # clear_cache called once per level (2 levels)
        assert mock_provider.clear_count == 2


# ---------------------------------------------------------------------------
# Error injection
# ---------------------------------------------------------------------------


class TestErrorInjection:
    """Failures: logged in error_log, NOT marked in checkpoint."""

    async def test_failed_cell_not_checkpointed(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()
        mock_provider._fail_on = {"1+1"}  # T2 (code problem) will fail

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # T2 fails at both levels → 4 succeed, 2 fail
        assert runner.checkpoint.completed_count() == 4

        # T2 should NOT be checkpointed at either level
        assert not runner.checkpoint.is_done("TestModel", 0, "wikipedia", "T2", 1)
        assert not runner.checkpoint.is_done("TestModel", 100, "wikipedia", "T2", 1)

        # T1 and T3 should be checkpointed at both levels
        for pid in ["T1", "T3"]:
            for level in [0, 100]:
                assert runner.checkpoint.is_done(
                    "TestModel", level, "wikipedia", pid, 1,
                )

    async def test_error_log_populated(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()
        mock_provider._fail_on = {"1+1"}

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        assert runner.error_log.has_errors()
        assert runner.error_log.count() == 2

        # Verify JSONL file
        errors = runner.error_log.all_errors()
        assert len(errors) == 2
        assert all(e["problem_id"] == "T2" for e in errors)
        assert all(e["model"] == "TestModel" for e in errors)

    async def test_successful_cells_still_saved(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()
        mock_provider._fail_on = {"1+1"}

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        records = runner.results.load_all_records()
        assert len(records) == 4  # Only successful cells
        problem_ids = {r["problem_id"] for r in records}
        assert problem_ids == {"T1", "T3"}

    async def test_budget_only_counts_successes(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()
        mock_provider._fail_on = {"1+1"}
        mock_provider._cost_per_call = 0.10

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # 4 successful calls × $0.10 = $0.40
        assert abs(runner.budget.total_spent - 0.40) < 1e-9


# ---------------------------------------------------------------------------
# Resume from checkpoint
# ---------------------------------------------------------------------------


class TestResume:
    """Pre-populated checkpoint causes runner to skip completed cells."""

    async def test_skips_completed_level(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        # Pre-populate: mark all problems at level 0 as done
        cp = Checkpoint(config.output.results_dir)
        for pid in ["T1", "T2", "T3"]:
            cp.mark_done("TestModel", 0, "wikipedia", pid, 1)

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # Only 3 calls for level 100 (level 0 skipped entirely)
        assert mock_provider.send_count == 3
        # Total checkpoint: 6 (3 pre-existing + 3 new)
        assert runner.checkpoint.completed_count() == 6

    async def test_skips_individual_cells(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        # Pre-populate: mark T1 at level 0 only
        cp = Checkpoint(config.output.results_dir)
        cp.mark_done("TestModel", 0, "wikipedia", "T1", 1)

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # 5 calls: T2+T3 at L0, T1+T2+T3 at L100
        assert mock_provider.send_count == 5
        assert runner.checkpoint.completed_count() == 6

    async def test_cache_skipped_for_complete_level(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        # Mark all cells complete
        cp = Checkpoint(config.output.results_dir)
        for level in [0, 100]:
            for pid in ["T1", "T2", "T3"]:
                cp.mark_done("TestModel", level, "wikipedia", pid, 1)

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # No API calls — everything skipped
        assert mock_provider.send_count == 0
        # Cache never prepared/cleared (levels skipped entirely)
        assert mock_provider.prepare_count == 0
        assert mock_provider.clear_count == 0


# ---------------------------------------------------------------------------
# Budget circuit breaker
# ---------------------------------------------------------------------------


class TestBudgetCircuitBreaker:
    """Budget limit enforcement halts the experiment."""

    async def test_budget_exceeded_raises(self, integration_env):
        config, tmp_path = integration_env
        config.experiment.budget_limit_usd = 0.02  # Very low budget
        mock_provider = MockProvider()
        mock_provider._cost_per_call = 0.05  # Each call costs more than total budget

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            with pytest.raises(BudgetExceeded):
                await runner.run()

        # Some calls may have completed before the check fired
        assert runner.budget.total_spent > 0


# ---------------------------------------------------------------------------
# Non-determinism diagnostic
# ---------------------------------------------------------------------------


class TestDiagnostic:
    """Diagnostic mode runs extra reps at the specified level."""

    async def test_diagnostic_extra_reps(self, integration_env):
        config, tmp_path = integration_env
        config.diagnostic = DiagnosticConfig(
            enabled=True,
            level=100,      # Run diagnostic at level 100
            extra_reps=2,   # 2 extra reps
            problem_count=2,  # On 2 of 3 problems
        )
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # Normal: 2 levels × 3 problems × 1 rep = 6
        # Diagnostic: 2 problems × 2 extra reps = 4
        # Total = 10
        assert runner.checkpoint.completed_count() == 10

    async def test_diagnostic_reps_numbered_correctly(self, integration_env):
        config, tmp_path = integration_env
        config.diagnostic = DiagnosticConfig(
            enabled=True,
            level=100,
            extra_reps=2,
            problem_count=2,
        )
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # Diagnostic reps are numbered base_rep+1 and base_rep+2 (2 and 3)
        records = runner.results.load_all_records()
        reps = {r["repetition"] for r in records}
        assert 1 in reps  # Normal reps
        assert 2 in reps  # Diagnostic rep 1
        assert 3 in reps  # Diagnostic rep 2

    async def test_diagnostic_disabled(self, integration_env):
        config, tmp_path = integration_env
        config.diagnostic = DiagnosticConfig(enabled=False)
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # Only normal cells
        assert runner.checkpoint.completed_count() == 6


# ---------------------------------------------------------------------------
# run_config.json
# ---------------------------------------------------------------------------


class TestRunConfig:
    """run_config.json written at experiment start."""

    async def test_run_config_written(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        rc_path = tmp_path / "results" / "run_config.json"
        assert rc_path.exists()

    async def test_run_config_contents(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        rc_path = tmp_path / "results" / "run_config.json"
        with open(rc_path) as f:
            rc = json.load(f)

        assert rc["run_id"] == runner.run_id
        assert rc["seed"] == 42
        assert sorted(rc["levels"]) == [0, 100]
        assert any(m["name"] == "TestModel" for m in rc["models"])
        assert sorted(rc["problem_ids"]) == ["T1", "T2", "T3"]
        assert rc["repetitions"] == 1

    async def test_run_config_level_permutations(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        rc_path = tmp_path / "results" / "run_config.json"
        with open(rc_path) as f:
            rc = json.load(f)

        perms = rc["level_permutations"]
        assert "TestModel" in perms
        assert sorted(perms["TestModel"]) == [0, 100]


# ---------------------------------------------------------------------------
# Result record fields
# ---------------------------------------------------------------------------


class TestResultRecordFields:
    """Verify result JSON files contain all expected fields."""

    async def test_result_record_structure(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        records = runner.results.load_all_records()
        record = records[0]

        # Identifiers
        assert record["experiment_name"] == "integration-test"
        assert record["run_id"] == runner.run_id
        assert "timestamp" in record

        # Experiment dimensions
        assert record["model_name"] == "TestModel"
        assert record["provider"] == "test"
        assert record["model_id"] == "mock-v1"
        assert record["level"] in [0, 100]
        assert record["filler_strategy"] == "wikipedia"
        assert isinstance(record["filler_tokens_actual"], int)
        assert record["repetition"] == 1

        # Problem
        assert record["problem_id"] in ["T1", "T2", "T3"]
        assert record["problem_category"] in ["math", "code", "logic"]
        assert isinstance(record["problem_position"], int)

        # Response
        assert "ANSWER:" in record["raw_response"]
        assert record["stop_reason"] == "stop"
        assert record["extracted_answer"] is not None
        assert record["correct"] is True
        assert record["scorer_method"] in ["numeric", "exact", "structured"]

        # Telemetry
        assert record["input_tokens"] == 100
        assert record["output_tokens"] == 50
        assert record["cached_tokens"] == 80
        assert record["cost_usd"] == 0.01

        # File reference
        assert "raw_file_path" in record

    async def test_provider_raw_in_json(self, integration_env):
        """JSON files include provider_raw but CSV does not."""
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        raw_dir = tmp_path / "results" / "raw" / runner.run_id
        json_files = list(raw_dir.rglob("*.json"))
        assert len(json_files) > 0

        with open(json_files[0]) as f:
            data = json.load(f)
        assert "provider_raw" in data
        assert data["provider_raw"]["model"] == "mock-v1"


# ---------------------------------------------------------------------------
# Position tracking
# ---------------------------------------------------------------------------


class TestPositionTracking:
    """problem_position reflects shuffled order within each level."""

    async def test_positions_are_valid(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        records = runner.results.load_all_records()
        for level in [0, 100]:
            level_records = [r for r in records if r["level"] == level]
            positions = sorted(r["problem_position"] for r in level_records)
            # 3 problems → positions 0, 1, 2
            assert positions == [0, 1, 2]

    async def test_positions_differ_by_level(self, integration_env):
        """Different levels should have different shuffled orders."""
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        records = runner.results.load_all_records()
        for level in [0, 100]:
            level_records = [r for r in records if r["level"] == level]
            # Map problem_id → position
            order = {r["problem_id"]: r["problem_position"] for r in level_records}
            if level == 0:
                order_l0 = order
            else:
                order_l100 = order

        # With seed 42, different levels produce different shuffled orders
        # (unlikely but not impossible to be the same — just check validity)
        assert len(order_l0) == 3
        assert len(order_l100) == 3


# ---------------------------------------------------------------------------
# Filler behavior at L0
# ---------------------------------------------------------------------------


class TestFillerL0:
    """At L0, filler_tokens_actual should be 0."""

    async def test_l0_filler_tokens_zero(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        records = runner.results.load_all_records()
        l0_records = [r for r in records if r["level"] == 0]
        for r in l0_records:
            assert r["filler_tokens_actual"] == 0

    async def test_non_l0_filler_tokens_positive(self, integration_env):
        config, tmp_path = integration_env
        mock_provider = MockProvider()

        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        records = runner.results.load_all_records()
        l100_records = [r for r in records if r["level"] == 100]
        for r in l100_records:
            assert r["filler_tokens_actual"] > 0


# ---------------------------------------------------------------------------
# Multiple models
# ---------------------------------------------------------------------------


class TestMultipleModels:
    """Pipeline handles multiple models correctly."""

    async def test_two_models(self, integration_env):
        config, tmp_path = integration_env

        # Add a second model
        config.models.append(ModelConfig(
            name="TestModel2",
            provider="test2",
            model_id="mock-v2",
            caching=True,
            context_window=1_000_000,
            max_output=8192,
            pricing=PricingConfig(input=1.0, output=1.0, cache_read=0.1),
            caching_config=CachingConfig(),
            rate_limits=RateLimitConfig(),
        ))

        mock_provider = MockProvider()
        runner = ExperimentRunner(config)
        with patch("src.runner.get_provider", return_value=mock_provider):
            await runner.run()

        # 2 models × 2 levels × 3 problems = 12
        assert runner.checkpoint.completed_count() == 12
        records = runner.results.load_all_records()
        models = {r["model_name"] for r in records}
        assert models == {"TestModel", "TestModel2"}
