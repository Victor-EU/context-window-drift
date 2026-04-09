"""Provider system — registry and factory.

Dependency rule: providers import from types only, never from config/scorers/fillers/runner.
"""

from __future__ import annotations

PROVIDER_REGISTRY: dict[str, type] = {}


def register_provider(name: str):
    """Decorator to register a provider class by name."""

    def decorator(cls):
        PROVIDER_REGISTRY[name] = cls
        return cls

    return decorator


def get_provider(name: str, config, **kwargs):
    """Instantiate a provider by registry name.

    The runner calls this as:
        get_provider(model_cfg.provider, model_cfg,
                     temperature=..., max_tokens=..., system=...)
    """
    # Trigger registration of all provider implementations
    import src.providers.anthropic  # noqa: F401
    import src.providers.google  # noqa: F401

    if name not in PROVIDER_REGISTRY:
        available = ", ".join(PROVIDER_REGISTRY.keys())
        raise ValueError(f"Unknown provider '{name}'. Available: {available}")
    return PROVIDER_REGISTRY[name](config, **kwargs)
