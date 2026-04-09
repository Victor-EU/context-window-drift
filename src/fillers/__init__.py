"""Filler system — registry and factory.

Dependency rule: fillers import from stdlib only, never from providers/scorers/runner/config.
"""

from __future__ import annotations

FILLER_REGISTRY: dict[str, type] = {}


def register_filler(name: str):
    """Decorator to register a filler class by name."""

    def decorator(cls):
        FILLER_REGISTRY[name] = cls
        return cls

    return decorator


def get_filler(name: str, **kwargs):
    """Instantiate a filler by registry name.

    The runner calls this as:
        get_filler("wikipedia", source_path="...", seed=42)

    The registry name is passed as strategy_name so the instance knows
    its identity (used in checkpoint keys, cache paths, result records).
    """
    import src.fillers.wikipedia  # noqa: F401

    if name not in FILLER_REGISTRY:
        available = ", ".join(FILLER_REGISTRY.keys())
        raise ValueError(f"Unknown filler '{name}'. Available: {available}")
    return FILLER_REGISTRY[name](strategy_name=name, **kwargs)
