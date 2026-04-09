"""Anthropic provider — Claude models with ephemeral prompt caching.

send(): two content blocks (filler with cache_control ephemeral, problem separate).
prepare_cache(): store filler_block internally (ephemeral caching is automatic).
clear_cache(): no-op (ephemeral caches expire after 5 min TTL).
Retry: 3x exponential backoff on 429/500/503. Non-retriable: immediate raise.

Imports from src/: providers.base, types only.
"""

from __future__ import annotations

import asyncio
import logging
import time

import anthropic

from src.providers import register_provider
from src.providers.base import BaseProvider
from src.types import PromptParts, ProviderResponse

log = logging.getLogger(__name__)

RETRIABLE_STATUS_CODES = {429, 500, 503}
MAX_RETRIES = 3
BASE_DELAY = 2.0  # seconds


@register_provider("anthropic")
class AnthropicProvider(BaseProvider):
    """Claude provider with ephemeral prompt caching."""

    def __init__(self, config, *, temperature: float = 0, max_tokens: int = 2048, **_):
        self.model_id = config.model_id
        self.pricing_config = config.pricing
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = anthropic.AsyncAnthropic(max_retries=0)
        self._cached_filler: str | None = None

    async def send(self, prompt: PromptParts) -> ProviderResponse:
        content = []

        # Filler block: cached with cache_control, or uncached fallback
        if self._cached_filler:
            content.append({
                "type": "text",
                "text": self._cached_filler,
                "cache_control": {"type": "ephemeral"},
            })
        elif prompt.filler_block:
            # Uncached fallback — include filler without cache directive
            content.append({
                "type": "text",
                "text": prompt.filler_block,
            })

        # Problem block (varies per call)
        content.append({
            "type": "text",
            "text": prompt.problem_block,
        })

        start = time.monotonic()
        response = await self._send_with_retry(
            model=self.model_id,
            max_tokens=self.max_tokens,
            system=prompt.system,
            messages=[{"role": "user", "content": content}],
            temperature=self.temperature,
        )
        total_ms = (time.monotonic() - start) * 1000

        usage = response.usage
        cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cost = self._compute_cost(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_write_tokens=cache_write,
            cache_read_tokens=cache_read,
        )

        return ProviderResponse(
            text=response.content[0].text,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cached_tokens=cache_read,
            ttft_ms=total_ms,
            total_ms=total_ms,
            cost_usd=cost,
            stop_reason=response.stop_reason or "unknown",
            raw={"model": response.model, "id": response.id},
        )

    async def _send_with_retry(self, **kwargs):
        """Retry on transient errors (429/500/503). Raise immediately on others."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                return await self.client.messages.create(**kwargs)
            except anthropic.APIStatusError as e:
                if e.status_code in RETRIABLE_STATUS_CODES and attempt < MAX_RETRIES:
                    delay = BASE_DELAY * (2 ** attempt)
                    log.warning(
                        f"Anthropic {e.status_code}, retry {attempt + 1}/{MAX_RETRIES} "
                        f"in {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

    def _compute_cost(
        self,
        input_tokens: int,
        output_tokens: int,
        cache_write_tokens: int,
        cache_read_tokens: int,
    ) -> float:
        """Compute cost from usage metadata.

        Anthropic reports input_tokens as the non-cached portion:
            total_input = input_tokens + cache_write + cache_read
        Each category is billed at its own rate.
        """
        p = self.pricing_config
        return (
            input_tokens * p.input / 1_000_000
            + cache_write_tokens * p.cache_write / 1_000_000
            + cache_read_tokens * p.cache_read / 1_000_000
            + output_tokens * p.output / 1_000_000
        )

    async def prepare_cache(self, filler_block: str) -> None:
        """Store filler internally. Ephemeral caching is automatic on send()."""
        self._cached_filler = filler_block

    async def clear_cache(self) -> None:
        """No-op — ephemeral caches expire naturally after 5 min TTL."""
        self._cached_filler = None

    def count_tokens(self, text: str) -> int:
        """Approximate token count (~4 chars/token for English text)."""
        if not text:
            return 0
        return max(1, len(text) // 4)

    def supports_caching(self) -> bool:
        return True

    def pricing(self) -> dict:
        p = self.pricing_config
        return {
            "input": p.input,
            "output": p.output,
            "cache_read": p.cache_read,
            "cache_write": p.cache_write,
        }

    def name(self) -> str:
        return f"Anthropic ({self.model_id})"
