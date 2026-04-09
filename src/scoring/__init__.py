"""Scoring system — registry and scorer map builder.

Dependency rule: scoring imports from types only, never from config/providers/fillers/runner.
The runner extracts config values and passes simple args:
    build_scorer_map(config.problems.scoring.default, config.problems.scoring.overrides)
"""

from __future__ import annotations

from collections import defaultdict

SCORER_REGISTRY: dict[str, type] = {}


def register_scorer(name: str):
    """Decorator to register a scorer class by name."""

    def decorator(cls):
        SCORER_REGISTRY[name] = cls
        return cls

    return decorator


def build_scorer_map(default: str, overrides: dict[str, str]) -> defaultdict:
    """Build a category -> scorer mapping.

    Returns a defaultdict: known categories get their override scorer,
    unknown categories fall back to the default scorer.
    """
    # Trigger registration of all scorer implementations
    import src.scoring.exact  # noqa: F401
    import src.scoring.numeric  # noqa: F401
    import src.scoring.structured  # noqa: F401

    if default not in SCORER_REGISTRY:
        raise KeyError(
            f"Default scorer '{default}' not registered. "
            f"Available: {list(SCORER_REGISTRY)}"
        )

    default_scorer = SCORER_REGISTRY[default]()
    override_scorers = {}
    for category, scorer_name in overrides.items():
        if scorer_name not in SCORER_REGISTRY:
            raise KeyError(
                f"Scorer '{scorer_name}' not registered for category '{category}'. "
                f"Available: {list(SCORER_REGISTRY)}"
            )
        override_scorers[category] = SCORER_REGISTRY[scorer_name]()

    return defaultdict(lambda: default_scorer, override_scorers)
