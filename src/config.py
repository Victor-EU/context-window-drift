"""Config loading: YAML → typed dataclasses.

Merge order: experiment.yaml (base) → preset (full array replacement) → CLI overrides.
The runner never accesses raw dicts — only typed config objects.

Imports from src/: types only (for type annotations in docstrings, not runtime).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


class ConfigError(Exception):
    """Raised when config validation fails."""


# ---------------------------------------------------------------------------
# Typed config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PricingConfig:
    input: float                       # $/M tokens
    output: float                      # $/M tokens
    cache_read: float                  # $/M tokens
    cache_write: float = 0.0           # $/M tokens (Anthropic cache-write rate)
    input_long: float = 0.0            # $/M tokens for prompts > threshold (Google)
    output_long: float = 0.0           # $/M tokens for prompts > threshold (Google)
    cache_read_long: float = 0.0       # $/M tokens for cached reads > threshold (Google)
    cache_storage_per_hour: float = 0.0  # $/M tokens/hour (Google)
    long_context_threshold: int = 0    # Token count where "long" pricing applies


@dataclass
class CachingConfig:
    enabled: bool = True
    strategy: str = "none"             # 'ephemeral' (Anthropic), 'explicit' (Google), 'none'
    ttl_minutes: int = 5


@dataclass
class RateLimitConfig:
    requests_per_minute: int = 60
    tokens_per_minute: int = 4_000_000
    concurrent_requests: int = 10


@dataclass
class ModelConfig:
    name: str
    provider: str                      # Registry key: "anthropic", "google"
    model_id: str
    caching: bool
    context_window: int
    max_output: int
    pricing: PricingConfig
    caching_config: CachingConfig
    rate_limits: RateLimitConfig
    temperature: float | None = None   # Per-model override; None → use experiment-level


@dataclass
class ExperimentMeta:
    name: str
    description: str
    budget_limit_usd: float
    seed: int
    temperature: float
    max_output_tokens: int
    repetitions: int = 1


@dataclass
class ScoringConfig:
    default: str
    overrides: dict[str, str] = field(default_factory=dict)


@dataclass
class ProblemConfig:
    files: list[str]
    scoring: ScoringConfig


@dataclass
class FillerCondition:
    strategy: str
    source_dir: str
    cache_dir: str = "filler/.cache/"


@dataclass
class FillerConfig:
    conditions: list[FillerCondition]
    cache_dir: str = "filler/.cache/"


@dataclass
class PromptConfig:
    system: str
    template: str


@dataclass
class OutputConfig:
    results_dir: str
    raw_format: str = "json"
    scored_format: str = "csv"


@dataclass
class DiagnosticConfig:
    enabled: bool = False
    level: int = 950_000
    extra_reps: int = 2
    problem_count: int = 5


@dataclass
class ExperimentConfig:
    experiment: ExperimentMeta
    levels: list[int]
    models: list[ModelConfig]
    filler: FillerConfig
    problems: ProblemConfig
    prompt: PromptConfig
    output: OutputConfig
    diagnostic: DiagnosticConfig = field(default_factory=DiagnosticConfig)


# ---------------------------------------------------------------------------
# Loading + merging
# ---------------------------------------------------------------------------


def load_config(
    path: str | Path = "config/experiment.yaml",
    preset: str | None = None,
    overrides: dict | None = None,
) -> ExperimentConfig:
    """Load YAML → merge preset → apply CLI overrides → validate → typed config.

    Args:
        path: Path to the base experiment YAML.
        preset: Name of a preset in config/presets/ (e.g., "quick").
        overrides: CLI overrides — keys: "levels" (list[int]), "models" (list[str] of provider names).

    Raises:
        ConfigError: If validation fails.
    """
    path = Path(path)
    raw = _load_yaml(path)

    # Merge preset (full replacement for array/dict fields)
    if preset:
        preset_path = path.parent / "presets" / f"{preset}.yaml"
        if not preset_path.exists():
            raise ConfigError(f"Preset not found: {preset_path}")
        preset_data = _load_yaml(preset_path)
        for key, value in preset_data.items():
            raw[key] = value

    # Apply CLI overrides
    if overrides:
        if "levels" in overrides:
            raw["levels"] = overrides["levels"]
        if "models" in overrides:
            provider_filter = set(overrides["models"])
            raw["models"] = [
                m for m in raw["models"] if m["provider"] in provider_filter
            ]
            if not raw["models"]:
                raise ConfigError(
                    f"No models match provider filter: {provider_filter}"
                )

    # Parse into typed config
    config = _parse_config(raw, base_dir=path.parent.parent)
    _validate(config)
    return config


def _load_yaml(path: Path) -> dict:
    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"Expected YAML dict, got {type(data).__name__} in {path}")
    return data


def _parse_config(raw: dict, base_dir: Path) -> ExperimentConfig:
    exp = raw.get("experiment", {})
    experiment = ExperimentMeta(
        name=exp.get("name", "unnamed"),
        description=exp.get("description", ""),
        budget_limit_usd=float(exp.get("budget_limit_usd", 0)),
        seed=int(exp.get("seed", 42)),
        temperature=float(exp.get("temperature", 0)),
        max_output_tokens=int(exp.get("max_output_tokens", 2048)),
        repetitions=int(exp.get("repetitions", 1)),
    )

    levels = [int(l) for l in raw.get("levels", [0])]

    models = [
        _parse_model(m, base_dir) for m in raw.get("models", [])
    ]

    filler = _parse_filler(raw.get("filler", {}))

    scoring_raw = raw.get("problems", {}).get("scoring", {})
    scoring = ScoringConfig(
        default=scoring_raw.get("default", "exact"),
        overrides=dict(scoring_raw.get("overrides", {})),
    )
    problems = ProblemConfig(
        files=raw.get("problems", {}).get("files", []),
        scoring=scoring,
    )

    prompt_raw = raw.get("prompt", {})
    prompt = PromptConfig(
        system=prompt_raw.get("system", ""),
        template=prompt_raw.get("template", ""),
    )

    output_raw = raw.get("output", {})
    output = OutputConfig(
        results_dir=output_raw.get("results_dir", "results/"),
        raw_format=output_raw.get("raw_format", "json"),
        scored_format=output_raw.get("scored_format", "csv"),
    )

    diag_raw = raw.get("diagnostic", {})
    diagnostic = DiagnosticConfig(
        enabled=diag_raw.get("enabled", False),
        level=int(diag_raw.get("level", 950_000)),
        extra_reps=int(diag_raw.get("extra_reps", 2)),
        problem_count=int(diag_raw.get("problem_count", 5)),
    )

    return ExperimentConfig(
        experiment=experiment,
        levels=levels,
        models=models,
        filler=filler,
        problems=problems,
        prompt=prompt,
        output=output,
        diagnostic=diagnostic,
    )


def _parse_model(raw: dict, base_dir: Path) -> ModelConfig:
    """Parse a model entry — loads detailed config from the referenced YAML file."""
    config_file = raw.get("config_file", "")
    if config_file:
        detail_path = base_dir / config_file
        if detail_path.exists():
            detail = _load_yaml(detail_path)
        else:
            detail = {}
    else:
        detail = {}

    pricing_raw = detail.get("pricing", {})
    pricing = PricingConfig(
        input=float(pricing_raw.get("input", 0)),
        output=float(pricing_raw.get("output", 0)),
        cache_read=float(pricing_raw.get("cache_read", 0)),
        cache_write=float(pricing_raw.get("cache_write", 0)),
        input_long=float(pricing_raw.get("input_long", 0)),
        output_long=float(pricing_raw.get("output_long", 0)),
        cache_read_long=float(pricing_raw.get("cache_read_long", 0)),
        cache_storage_per_hour=float(pricing_raw.get("cache_storage_per_hour", 0)),
        long_context_threshold=int(pricing_raw.get("long_context_threshold", 0)),
    )

    caching_raw = detail.get("caching", {})
    caching_config = CachingConfig(
        enabled=caching_raw.get("enabled", True),
        strategy=caching_raw.get("strategy", "none"),
        ttl_minutes=int(caching_raw.get("ttl_minutes", 5)),
    )

    rl_raw = detail.get("rate_limits", {})
    rate_limits = RateLimitConfig(
        requests_per_minute=int(rl_raw.get("requests_per_minute", 60)),
        tokens_per_minute=int(rl_raw.get("tokens_per_minute", 4_000_000)),
        concurrent_requests=int(rl_raw.get("concurrent_requests", 10)),
    )

    # Per-model temperature: model YAML > experiment YAML > None
    temp_raw = detail.get("temperature", raw.get("temperature"))
    temperature = float(temp_raw) if temp_raw is not None else None

    return ModelConfig(
        name=raw.get("name", raw.get("model_id", "unknown")),
        provider=raw["provider"],
        model_id=raw.get("model_id", detail.get("model_id", "")),
        caching=raw.get("caching", caching_config.enabled),
        context_window=int(detail.get("context_window", 1_000_000)),
        max_output=int(detail.get("max_output", 8192)),
        pricing=pricing,
        caching_config=caching_config,
        rate_limits=rate_limits,
        temperature=temperature,
    )


def _parse_filler(raw: dict) -> FillerConfig:
    """Parse filler config — handles both single-strategy and multi-condition."""
    cache_dir = raw.get("cache_dir", "filler/.cache/")

    if "conditions" in raw:
        conditions = [
            FillerCondition(
                strategy=c["strategy"],
                source_dir=c.get("source_dir", ""),
                cache_dir=c.get("cache_dir", cache_dir),
            )
            for c in raw["conditions"]
        ]
    elif "strategy" in raw:
        conditions = [
            FillerCondition(
                strategy=raw["strategy"],
                source_dir=raw.get("source_dir", ""),
                cache_dir=cache_dir,
            )
        ]
    else:
        conditions = [FillerCondition(strategy="wikipedia", source_dir="filler/wikipedia/")]

    return FillerConfig(conditions=conditions, cache_dir=cache_dir)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _validate(config: ExperimentConfig) -> None:
    errors: list[str] = []

    if config.experiment.budget_limit_usd <= 0:
        errors.append("budget_limit_usd must be positive")
    if not config.levels:
        errors.append("At least one context level is required")
    if any(l < 0 for l in config.levels):
        errors.append("All levels must be non-negative")
    if not config.models:
        errors.append("At least one model is required")
    if not config.problems.files:
        errors.append("At least one problem file is required")
    if config.experiment.temperature < 0 or config.experiment.temperature > 2:
        errors.append("temperature must be in [0, 2]")
    if config.experiment.max_output_tokens <= 0:
        errors.append("max_output_tokens must be positive")

    if errors:
        raise ConfigError("Config validation failed:\n  " + "\n  ".join(errors))
