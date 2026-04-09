"""Google provider — Gemini models with explicit CachedContent caching.

send(): if cache exists, use from_cached_content(); else concatenate.
prepare_cache(): create CachedContent object via API (min 32,768 tokens).
clear_cache(): delete CachedContent object.
Tiered pricing: <=200K vs >200K (controlled by long_context_threshold).
Retry: 3x exponential backoff on ResourceExhausted/InternalServerError/ServiceUnavailable.

Imports from src/: providers.base, types only.
"""

from __future__ import annotations

import asyncio
import logging
import time

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from src.providers import register_provider
from src.providers.base import BaseProvider
from src.types import PromptParts, ProviderResponse

log = logging.getLogger(__name__)

MAX_RETRIES = 3
BASE_DELAY = 2.0

RETRIABLE_ERRORS = (
    google_exceptions.ResourceExhausted,
    google_exceptions.InternalServerError,
    google_exceptions.ServiceUnavailable,
)

MIN_CACHE_TOKENS = 32_768


@register_provider("google")
class GoogleProvider(BaseProvider):
    """Gemini provider with explicit CachedContent caching."""

    def __init__(self, config, *, temperature: float = 0, max_tokens: int = 2048,
                 system: str = "", **_):
        self.model_id = config.model_id
        self.pricing_config = config.pricing
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._system = system
        self._cache = None
        self._caching_config = getattr(config, "caching_config", None)

    async def send(self, prompt: PromptParts) -> ProviderResponse:
        gen_config = genai.GenerationConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )

        start = time.monotonic()

        if self._cache:
            # Filler already cached — send only the problem
            model = genai.GenerativeModel.from_cached_content(self._cache)
            response = await self._send_with_retry(
                model, prompt.problem_block, gen_config
            )
        else:
            # No cache — concatenate and send everything
            model = genai.GenerativeModel(
                model_name=self.model_id,
                system_instruction=self._system or None,
            )
            full_content = prompt.filler_block + "\n" + prompt.problem_block
            response = await self._send_with_retry(model, full_content, gen_config)

        total_ms = (time.monotonic() - start) * 1000

        usage = response.usage_metadata
        prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
        output_tokens = getattr(usage, "candidates_token_count", 0) or 0
        cached_tokens = getattr(usage, "cached_content_token_count", 0) or 0

        cost = self._compute_cost(prompt_tokens, output_tokens, cached_tokens)
        stop_reason = self._map_finish_reason(response)

        return ProviderResponse(
            text=response.text,
            input_tokens=prompt_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            ttft_ms=total_ms,
            total_ms=total_ms,
            cost_usd=cost,
            stop_reason=stop_reason,
            raw={"model": self.model_id},
        )

    async def _send_with_retry(self, model, content, gen_config):
        """Retry on transient Google errors. Raise immediately on others."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                return await model.generate_content_async(
                    content, generation_config=gen_config,
                )
            except RETRIABLE_ERRORS as e:
                if attempt < MAX_RETRIES:
                    delay = BASE_DELAY * (2 ** attempt)
                    log.warning(
                        f"Google {type(e).__name__}, retry {attempt + 1}/{MAX_RETRIES} "
                        f"in {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)
                    continue
                raise

    def _compute_cost(
        self, prompt_tokens: int, output_tokens: int, cached_tokens: int
    ) -> float:
        """Compute cost with tiered pricing (short vs long context)."""
        p = self.pricing_config
        threshold = getattr(p, "long_context_threshold", 0) or 0
        is_long = threshold > 0 and prompt_tokens > threshold

        input_rate = getattr(p, "input_long", p.input) if is_long else p.input
        output_rate = getattr(p, "output_long", p.output) if is_long else p.output
        cache_rate = (
            getattr(p, "cache_read_long", p.cache_read) if is_long else p.cache_read
        )

        uncached = max(0, prompt_tokens - cached_tokens)
        return (
            uncached * input_rate / 1_000_000
            + cached_tokens * cache_rate / 1_000_000
            + output_tokens * output_rate / 1_000_000
        )

    async def prepare_cache(self, filler_block: str) -> None:
        """Create an explicit CachedContent for the filler block.

        Skips cache creation if filler is below Google's 32,768-token minimum.
        """
        if self.count_tokens(filler_block) < MIN_CACHE_TOKENS:
            log.info("Filler below 32,768 token minimum — skipping cache creation")
            return

        ttl_minutes = 60
        if self._caching_config:
            ttl_minutes = self._caching_config.ttl_minutes

        kwargs: dict = {
            "model": f"models/{self.model_id}",
            "contents": [{"role": "user", "parts": [{"text": filler_block}]}],
            "ttl": ttl_minutes * 60,
        }
        if self._system:
            kwargs["system_instruction"] = self._system

        self._cache = await asyncio.to_thread(
            genai.caching.CachedContent.create, **kwargs
        )
        log.info(f"Google cache created: {self._cache.name}")

    async def clear_cache(self) -> None:
        """Delete the CachedContent object to avoid storage charges."""
        if self._cache:
            name = self._cache.name
            await asyncio.to_thread(self._cache.delete)
            self._cache = None
            log.info(f"Google cache deleted: {name}")

    @staticmethod
    def _map_finish_reason(response) -> str:
        """Map Google finish_reason enum/int to a string."""
        if not response.candidates:
            return "unknown"
        fr = response.candidates[0].finish_reason
        fr_val = int(fr) if not isinstance(fr, int) else fr
        return {1: "stop", 2: "max_tokens", 3: "safety"}.get(fr_val, f"other_{fr_val}")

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
            "input_long": getattr(p, "input_long", 0),
            "output_long": getattr(p, "output_long", 0),
            "cache_read_long": getattr(p, "cache_read_long", 0),
        }

    def name(self) -> str:
        return f"Google ({self.model_id})"
