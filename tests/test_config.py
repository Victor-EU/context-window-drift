"""Tests for src/config.py — YAML loading, preset merging, CLI overrides, validation."""

from pathlib import Path

import pytest
import yaml

from src.config import (
    ConfigError,
    ExperimentConfig,
    load_config,
)


# ---------------------------------------------------------------------------
# Helpers: write temporary YAML configs
# ---------------------------------------------------------------------------


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f)
    return path


def _minimal_experiment(tmp_path: Path) -> Path:
    """Create a minimal valid experiment config + model config."""
    model_cfg = {
        "provider": "google",
        "model_id": "test-model",
        "context_window": 100000,
        "max_output": 4096,
        "pricing": {"input": 1.0, "output": 2.0, "cache_read": 0.1},
        "rate_limits": {"requests_per_minute": 10},
    }
    _write_yaml(tmp_path / "config" / "models" / "test.yaml", model_cfg)

    exp_cfg = {
        "experiment": {
            "name": "test",
            "description": "test experiment",
            "budget_limit_usd": 100,
            "seed": 42,
            "temperature": 0,
            "max_output_tokens": 2048,
        },
        "levels": [0, 50000],
        "models": [
            {
                "name": "Test Model",
                "provider": "google",
                "model_id": "test-model",
                "caching": True,
                "config_file": "config/models/test.yaml",
            }
        ],
        "filler": {"strategy": "wikipedia", "source_dir": "filler/wikipedia/"},
        "problems": {
            "files": ["problems/math.json"],
            "scoring": {"default": "exact", "overrides": {"math": "numeric"}},
        },
        "prompt": {
            "system": "You are helpful.",
            "template": "---BEGIN REFERENCE---\n{filler}\n---END REFERENCE---\n{problem}\nANSWER: {answer_format}",
        },
        "output": {"results_dir": "results/"},
    }
    return _write_yaml(tmp_path / "config" / "experiment.yaml", exp_cfg)


# ---------------------------------------------------------------------------
# Loading tests
# ---------------------------------------------------------------------------


def test_load_minimal_config(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path)
    assert isinstance(config, ExperimentConfig)
    assert config.experiment.name == "test"
    assert config.levels == [0, 50000]
    assert len(config.models) == 1
    assert config.models[0].name == "Test Model"
    assert config.models[0].provider == "google"


def test_model_pricing_loaded(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path)
    assert config.models[0].pricing.input == 1.0
    assert config.models[0].pricing.output == 2.0
    assert config.models[0].pricing.cache_read == 0.1


def test_model_rate_limits_loaded(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path)
    assert config.models[0].rate_limits.requests_per_minute == 10
    # Defaults for unspecified fields
    assert config.models[0].rate_limits.tokens_per_minute == 4_000_000


def test_scoring_config_parsed(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path)
    assert config.problems.scoring.default == "exact"
    assert config.problems.scoring.overrides == {"math": "numeric"}


def test_filler_single_strategy_normalized(tmp_path: Path):
    """Single strategy config is normalized to a one-element conditions list."""
    path = _minimal_experiment(tmp_path)
    config = load_config(path)
    assert len(config.filler.conditions) == 1
    assert config.filler.conditions[0].strategy == "wikipedia"


def test_diagnostic_defaults(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path)
    assert config.diagnostic.enabled is False  # Default when not specified
    assert config.diagnostic.level == 950_000


# ---------------------------------------------------------------------------
# Preset merging
# ---------------------------------------------------------------------------


def test_preset_replaces_levels(tmp_path: Path):
    """Preset fully replaces array fields, not merges."""
    path = _minimal_experiment(tmp_path)
    _write_yaml(
        tmp_path / "config" / "presets" / "tiny.yaml",
        {"levels": [0]},
    )
    config = load_config(path, preset="tiny")
    assert config.levels == [0]


def test_preset_replaces_models(tmp_path: Path):
    # Create a second model config
    _write_yaml(
        tmp_path / "config" / "models" / "test2.yaml",
        {
            "provider": "anthropic",
            "model_id": "test2",
            "context_window": 100000,
            "max_output": 4096,
            "pricing": {"input": 10.0, "output": 50.0, "cache_read": 1.0},
        },
    )

    path = _minimal_experiment(tmp_path)
    _write_yaml(
        tmp_path / "config" / "presets" / "alt.yaml",
        {
            "models": [
                {
                    "name": "Alt Model",
                    "provider": "anthropic",
                    "model_id": "test2",
                    "caching": True,
                    "config_file": "config/models/test2.yaml",
                }
            ]
        },
    )
    config = load_config(path, preset="alt")
    assert len(config.models) == 1
    assert config.models[0].provider == "anthropic"


def test_preset_not_found(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    with pytest.raises(ConfigError, match="Preset not found"):
        load_config(path, preset="nonexistent")


# ---------------------------------------------------------------------------
# CLI overrides
# ---------------------------------------------------------------------------


def test_cli_override_levels(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path, overrides={"levels": [0, 100000, 500000]})
    assert config.levels == [0, 100000, 500000]


def test_cli_override_models_filter(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    config = load_config(path, overrides={"models": ["google"]})
    assert len(config.models) == 1
    assert config.models[0].provider == "google"


def test_cli_override_models_no_match(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    with pytest.raises(ConfigError, match="No models match"):
        load_config(path, overrides={"models": ["openai"]})


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validation_negative_budget(tmp_path: Path):
    model_cfg = {
        "provider": "google",
        "model_id": "x",
        "context_window": 100000,
        "max_output": 4096,
        "pricing": {"input": 1.0, "output": 1.0, "cache_read": 0.1},
    }
    _write_yaml(tmp_path / "config" / "models" / "x.yaml", model_cfg)
    exp = {
        "experiment": {"name": "t", "budget_limit_usd": -10, "seed": 1, "temperature": 0, "max_output_tokens": 100},
        "levels": [0],
        "models": [{"name": "X", "provider": "google", "model_id": "x", "caching": False, "config_file": "config/models/x.yaml"}],
        "problems": {"files": ["p.json"], "scoring": {"default": "exact"}},
        "prompt": {"system": "s", "template": "t"},
        "output": {"results_dir": "r/"},
    }
    path = _write_yaml(tmp_path / "config" / "experiment.yaml", exp)
    with pytest.raises(ConfigError, match="budget_limit_usd must be positive"):
        load_config(path)


def test_validation_empty_levels(tmp_path: Path):
    model_cfg = {
        "provider": "google",
        "model_id": "x",
        "context_window": 100000,
        "max_output": 4096,
        "pricing": {"input": 1.0, "output": 1.0, "cache_read": 0.1},
    }
    _write_yaml(tmp_path / "config" / "models" / "x.yaml", model_cfg)
    exp = {
        "experiment": {"name": "t", "budget_limit_usd": 100, "seed": 1, "temperature": 0, "max_output_tokens": 100},
        "levels": [],
        "models": [{"name": "X", "provider": "google", "model_id": "x", "caching": False, "config_file": "config/models/x.yaml"}],
        "problems": {"files": ["p.json"], "scoring": {"default": "exact"}},
        "prompt": {"system": "s", "template": "t"},
        "output": {"results_dir": "r/"},
    }
    path = _write_yaml(tmp_path / "config" / "experiment.yaml", exp)
    with pytest.raises(ConfigError, match="At least one context level"):
        load_config(path)


# ---------------------------------------------------------------------------
# Multi-condition filler
# ---------------------------------------------------------------------------


def test_filler_multi_condition(tmp_path: Path):
    path = _minimal_experiment(tmp_path)
    # Re-read and modify filler to multi-condition
    with open(path) as f:
        raw = yaml.safe_load(f)
    raw["filler"] = {
        "conditions": [
            {"strategy": "wikipedia", "source_dir": "filler/wikipedia/"},
            {"strategy": "stem_wikipedia", "source_dir": "filler/stem_wikipedia/"},
        ]
    }
    with open(path, "w") as f:
        yaml.dump(raw, f)

    config = load_config(path)
    assert len(config.filler.conditions) == 2
    assert config.filler.conditions[0].strategy == "wikipedia"
    assert config.filler.conditions[1].strategy == "stem_wikipedia"
