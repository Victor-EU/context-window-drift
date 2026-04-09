"""Base provider ABC — async API interface for model providers.

All API-calling methods are async. The runner executes them within an asyncio
event loop. Each provider implements internal retry with exponential backoff
for transient errors (429 rate limits, 500/503 server errors).

Imports from src/: types only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.types import PromptParts, ProviderResponse


class BaseProvider(ABC):
    """One implementation per model provider (Anthropic, Google, ...)."""

    @abstractmethod
    async def send(self, prompt: PromptParts) -> ProviderResponse:
        """Send a structured prompt and return the response.

        The provider assembles PromptParts into the API-specific format,
        including caching directives.
        """

    @abstractmethod
    async def prepare_cache(self, filler_block: str) -> None:
        """Pre-warm the cache with the filler block (including delimiters).

        Must match exactly what appears as PromptParts.filler_block in
        subsequent send() calls.
        """

    @abstractmethod
    async def clear_cache(self) -> None:
        """Clean up any cached content."""

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens using this provider's tokenizer."""

    @abstractmethod
    def supports_caching(self) -> bool:
        """Whether this provider supports prefix/context caching."""

    @abstractmethod
    def pricing(self) -> dict:
        """Return pricing info: input, output, cache_read, cache_write per M tokens."""

    def name(self) -> str:
        """Human-readable model name for result labeling."""
        return self.__class__.__name__
