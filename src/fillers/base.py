"""Base filler ABC — generate text to fill context window to target token count.

Zero imports from src/. stdlib only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseFiller(ABC):
    """Generate filler text that consumes a target number of tokens.

    Subclasses must accept ``strategy_name`` as a keyword argument in
    ``__init__``.  It is injected by ``get_filler()`` from the registry
    key and used for checkpoint keys, cache paths, and result records.
    """

    @abstractmethod
    def generate(
        self, target_tokens: int, tokenizer: callable, provider_name: str = "default"
    ) -> str:
        """Return text that consumes approximately target_tokens.

        Args:
            target_tokens: Desired token count. 0 means no filler (L0).
            tokenizer: Callable that counts tokens in a string.
            provider_name: Provider name for cache keying (different tokenizers
                produce different truncation points).
        """

    @abstractmethod
    def strategy_name(self) -> str:
        """Name for result labeling (e.g., 'wikipedia')."""

    def validate(
        self, text: str, target_tokens: int, tokenizer: callable
    ) -> bool:
        """Check that generated filler is within 1% of target."""
        if target_tokens == 0:
            return text == ""
        actual = tokenizer(text)
        return abs(actual - target_tokens) / target_tokens < 0.01
