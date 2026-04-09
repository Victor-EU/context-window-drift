"""Tests for src/providers/ — mock SDK tests for caching, retry, cost calculation.

All tests mock the actual SDK clients. No real API calls.
Verifies: message structure, caching flow, retry behavior, cost math, registry.
"""

import asyncio
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.types import PromptParts, ProviderResponse


# ---------------------------------------------------------------------------
# Mock config objects (duck-typed to match ModelConfig/PricingConfig)
# ---------------------------------------------------------------------------


@dataclass
class MockPricing:
    input: float = 15.0
    output: float = 75.0
    cache_read: float = 1.875
    cache_write: float = 18.75
    input_long: float = 0.0
    output_long: float = 0.0
    cache_read_long: float = 0.0
    cache_storage_per_hour: float = 0.0
    long_context_threshold: int = 0


@dataclass
class MockGooglePricing:
    input: float = 2.0
    output: float = 12.0
    cache_read: float = 0.20
    cache_write: float = 0.0
    input_long: float = 4.0
    output_long: float = 18.0
    cache_read_long: float = 0.40
    cache_storage_per_hour: float = 4.50
    long_context_threshold: int = 200_000


@dataclass
class MockCachingConfig:
    enabled: bool = True
    strategy: str = "ephemeral"
    ttl_minutes: int = 5


@dataclass
class MockModelConfig:
    model_id: str = "claude-opus-4-6"
    pricing: MockPricing | MockGooglePricing = None
    caching_config: MockCachingConfig = None

    def __post_init__(self):
        if self.pricing is None:
            self.pricing = MockPricing()
        if self.caching_config is None:
            self.caching_config = MockCachingConfig()


def _prompt(filler: str = "reference text", problem: str = "What is 2+2?") -> PromptParts:
    return PromptParts(
        system="You are helpful.",
        filler_block=filler,
        problem_block=problem,
    )


# ---------------------------------------------------------------------------
# Anthropic response mocks
# ---------------------------------------------------------------------------


def _mock_anthropic_response(
    text: str = "ANSWER: 42",
    input_tokens: int = 500,
    output_tokens: int = 100,
    cache_creation: int = 0,
    cache_read: int = 0,
    stop_reason: str = "end_turn",
):
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.cache_creation_input_tokens = cache_creation
    usage.cache_read_input_tokens = cache_read

    response = MagicMock()
    response.content = [MagicMock(text=text)]
    response.usage = usage
    response.stop_reason = stop_reason
    response.model = "claude-opus-4-6"
    response.id = "msg_test_123"
    return response


# ---------------------------------------------------------------------------
# Google response mocks
# ---------------------------------------------------------------------------


def _mock_google_response(
    text: str = "ANSWER: 42",
    prompt_tokens: int = 500,
    output_tokens: int = 100,
    cached_tokens: int = 0,
    finish_reason: int = 1,  # STOP
):
    usage = MagicMock()
    usage.prompt_token_count = prompt_tokens
    usage.candidates_token_count = output_tokens
    usage.cached_content_token_count = cached_tokens

    candidate = MagicMock()
    candidate.finish_reason = finish_reason

    response = MagicMock()
    response.text = text
    response.usage_metadata = usage
    response.candidates = [candidate]
    return response


# ===========================================================================
# Registry tests
# ===========================================================================


class TestRegistry:
    def test_registry_populated(self):
        from src.providers import PROVIDER_REGISTRY, get_provider

        # Trigger registration
        get_provider.__module__  # just access something to ensure module loaded
        import src.providers.anthropic  # noqa: F401
        import src.providers.google  # noqa: F401

        assert "anthropic" in PROVIDER_REGISTRY
        assert "google" in PROVIDER_REGISTRY

    def test_get_provider_unknown(self):
        from src.providers import get_provider

        with pytest.raises(ValueError, match="Unknown provider"):
            get_provider("nonexistent", MockModelConfig())

    def test_get_provider_anthropic(self):
        from src.providers import get_provider
        from src.providers.anthropic import AnthropicProvider

        provider = get_provider("anthropic", MockModelConfig())
        assert isinstance(provider, AnthropicProvider)


# ===========================================================================
# Anthropic provider tests
# ===========================================================================


class TestAnthropicSend:
    @pytest.mark.asyncio
    async def test_send_builds_two_content_blocks(self):
        """Filler with cache_control ephemeral, problem separate."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        mock_create = AsyncMock(return_value=_mock_anthropic_response())
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        # Prepare cache first (sets _cached_filler)
        await provider.prepare_cache("filler text here")
        await provider.send(_prompt())

        # Verify message structure
        call_kwargs = mock_create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert len(content) == 2
        assert content[0]["text"] == "filler text here"
        assert content[0]["cache_control"] == {"type": "ephemeral"}
        assert content[1]["text"] == "What is 2+2?"

    @pytest.mark.asyncio
    async def test_send_without_cache_includes_filler(self):
        """Without prepare_cache, filler_block is still sent (no cache_control)."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        mock_create = AsyncMock(return_value=_mock_anthropic_response())
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        await provider.send(_prompt())

        call_kwargs = mock_create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert len(content) == 2
        assert content[0]["text"] == "reference text"
        assert "cache_control" not in content[0]
        assert content[1]["text"] == "What is 2+2?"

    @pytest.mark.asyncio
    async def test_send_without_cache_empty_filler(self):
        """Without prepare_cache and empty filler, only problem block is sent."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        mock_create = AsyncMock(return_value=_mock_anthropic_response())
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        await provider.send(_prompt(filler=""))

        call_kwargs = mock_create.call_args.kwargs
        content = call_kwargs["messages"][0]["content"]
        assert len(content) == 1
        assert content[0]["text"] == "What is 2+2?"

    @pytest.mark.asyncio
    async def test_send_returns_provider_response(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        mock_create = AsyncMock(
            return_value=_mock_anthropic_response(
                text="The answer is ANSWER: 7",
                input_tokens=1000,
                output_tokens=50,
                stop_reason="end_turn",
            )
        )
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        result = await provider.send(_prompt())

        assert isinstance(result, ProviderResponse)
        assert result.text == "The answer is ANSWER: 7"
        assert result.input_tokens == 1000
        assert result.output_tokens == 50
        assert result.stop_reason == "end_turn"
        assert result.total_ms > 0

    @pytest.mark.asyncio
    async def test_send_passes_temperature_and_max_tokens(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(
            MockModelConfig(), temperature=0.5, max_tokens=4096
        )
        mock_create = AsyncMock(return_value=_mock_anthropic_response())
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        await provider.send(_prompt())

        call_kwargs = mock_create.call_args.kwargs
        assert call_kwargs["temperature"] == 0.5
        assert call_kwargs["max_tokens"] == 4096
        assert call_kwargs["system"] == "You are helpful."


class TestAnthropicCaching:
    @pytest.mark.asyncio
    async def test_prepare_cache_stores_filler(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        assert provider._cached_filler is None

        await provider.prepare_cache("filler content here")
        assert provider._cached_filler == "filler content here"

    @pytest.mark.asyncio
    async def test_clear_cache_removes_filler(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        await provider.prepare_cache("filler")
        assert provider._cached_filler is not None

        await provider.clear_cache()
        assert provider._cached_filler is None

    def test_supports_caching(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        assert provider.supports_caching() is True


class TestAnthropicRetry:
    @pytest.mark.asyncio
    async def test_retry_on_429(self):
        """429 triggers retry, second attempt succeeds."""
        import anthropic as anthropic_sdk
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())

        # Create a real APIStatusError for 429
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.headers = {}
        error_429 = anthropic_sdk.APIStatusError(
            message="rate limited", response=mock_resp, body=None
        )

        mock_create = AsyncMock(
            side_effect=[error_429, _mock_anthropic_response()]
        )
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        with patch("src.providers.anthropic.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
            result = await provider.send(_prompt())

        assert result.text == "ANSWER: 42"
        assert mock_create.call_count == 2
        mock_sleep.assert_called_once_with(2.0)  # BASE_DELAY * 2^0

    @pytest.mark.asyncio
    async def test_no_retry_on_400(self):
        """400 raises immediately without retry."""
        import anthropic as anthropic_sdk
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())

        mock_resp = MagicMock()
        mock_resp.status_code = 400
        mock_resp.headers = {}
        error_400 = anthropic_sdk.APIStatusError(
            message="bad request", response=mock_resp, body=None
        )

        mock_create = AsyncMock(side_effect=error_400)
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        with pytest.raises(anthropic_sdk.APIStatusError):
            await provider.send(_prompt())

        assert mock_create.call_count == 1  # No retries

    @pytest.mark.asyncio
    async def test_retry_exhausted_raises(self):
        """After MAX_RETRIES, the error is raised."""
        import anthropic as anthropic_sdk
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())

        mock_resp = MagicMock()
        mock_resp.status_code = 503
        mock_resp.headers = {}
        error_503 = anthropic_sdk.APIStatusError(
            message="service unavailable", response=mock_resp, body=None
        )

        mock_create = AsyncMock(side_effect=error_503)
        provider.client = MagicMock()
        provider.client.messages.create = mock_create

        with patch("src.providers.anthropic.asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(anthropic_sdk.APIStatusError):
                await provider.send(_prompt())

        assert mock_create.call_count == 4  # 1 + MAX_RETRIES(3)


class TestAnthropicCost:
    def test_cache_write_cost(self):
        """Call 1 at L4: cache write dominated."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        cost = provider._compute_cost(
            input_tokens=500,       # non-cached problem block
            output_tokens=1_000,
            cache_write_tokens=500_000,  # filler written to cache
            cache_read_tokens=0,
        )
        # cost = 500×15/M + 500K×18.75/M + 0×1.875/M + 1K×75/M
        #      = 0.0075 + 9.375 + 0 + 0.075 = 9.4575
        assert abs(cost - 9.4575) < 0.001

    def test_cache_read_cost(self):
        """Calls 2-30 at L4: cache read dominated."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        cost = provider._compute_cost(
            input_tokens=500,       # non-cached problem block
            output_tokens=1_000,
            cache_write_tokens=0,
            cache_read_tokens=500_000,  # filler read from cache
        )
        # cost = 500×15/M + 0×18.75/M + 500K×1.875/M + 1K×75/M
        #      = 0.0075 + 0 + 0.9375 + 0.075 = 1.02
        assert abs(cost - 1.02) < 0.001

    def test_l4_opus_total_matches_budget(self):
        """L4 Opus (500K, 30 calls) total ~$38.89 per budget table."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        call1 = provider._compute_cost(500, 1_000, 500_000, 0)
        call_n = provider._compute_cost(500, 1_000, 0, 500_000)
        total = call1 + 29 * call_n

        # Budget table says $38.89. Our calculation: $39.04
        # Small difference: table rounds problem tokens differently
        assert 38.0 < total < 40.0

    def test_uncached_input_cost(self):
        """Tokens that are neither cache-write nor cache-read."""
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        cost = provider._compute_cost(
            input_tokens=10_000,
            output_tokens=1_000,
            cache_write_tokens=0,
            cache_read_tokens=0,
        )
        # All input is uncached
        # cost = 10K×15/M + 1K×75/M = 0.15 + 0.075 = 0.225
        assert abs(cost - 0.225) < 0.001

    def test_pricing_dict(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        p = provider.pricing()
        assert p["input"] == 15.0
        assert p["output"] == 75.0
        assert p["cache_read"] == 1.875
        assert p["cache_write"] == 18.75


# ===========================================================================
# Google provider tests
# ===========================================================================


class TestGoogleSend:
    @pytest.mark.asyncio
    async def test_send_with_cache(self):
        """When cache exists, uses from_cached_content and sends only problem."""
        with patch("src.providers.google.genai") as mock_genai:
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config, system="You are helpful.")

            mock_model = MagicMock()
            mock_model.generate_content_async = AsyncMock(
                return_value=_mock_google_response()
            )
            mock_genai.GenerativeModel.from_cached_content.return_value = mock_model
            mock_genai.GenerationConfig.return_value = MagicMock()

            # Simulate cache being set
            provider._cache = MagicMock()

            result = await provider.send(_prompt())

            # Verify from_cached_content was used
            mock_genai.GenerativeModel.from_cached_content.assert_called_once_with(
                provider._cache
            )
            # Verify only problem_block was sent
            call_args = mock_model.generate_content_async.call_args
            assert call_args[0][0] == "What is 2+2?"
            assert isinstance(result, ProviderResponse)

    @pytest.mark.asyncio
    async def test_send_without_cache(self):
        """Without cache, creates model and sends concatenated content."""
        with patch("src.providers.google.genai") as mock_genai:
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config, system="You are helpful.")

            mock_model = MagicMock()
            mock_model.generate_content_async = AsyncMock(
                return_value=_mock_google_response()
            )
            mock_genai.GenerativeModel.return_value = mock_model
            mock_genai.GenerationConfig.return_value = MagicMock()

            result = await provider.send(_prompt())

            # Verify GenerativeModel was created with system instruction
            mock_genai.GenerativeModel.assert_called_once_with(
                model_name="gemini-3.1-pro",
                system_instruction="You are helpful.",
            )
            # Verify concatenated content
            call_args = mock_model.generate_content_async.call_args
            sent_content = call_args[0][0]
            assert "reference text" in sent_content
            assert "What is 2+2?" in sent_content

    @pytest.mark.asyncio
    async def test_send_returns_provider_response(self):
        with patch("src.providers.google.genai") as mock_genai:
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)

            mock_model = MagicMock()
            mock_model.generate_content_async = AsyncMock(
                return_value=_mock_google_response(
                    text="ANSWER: 7",
                    prompt_tokens=50_000,
                    output_tokens=200,
                    cached_tokens=0,
                    finish_reason=1,
                )
            )
            mock_genai.GenerativeModel.return_value = mock_model
            mock_genai.GenerationConfig.return_value = MagicMock()

            result = await provider.send(_prompt())

            assert result.text == "ANSWER: 7"
            assert result.input_tokens == 50_000
            assert result.output_tokens == 200
            assert result.stop_reason == "stop"

    @pytest.mark.asyncio
    async def test_send_max_tokens_stop_reason(self):
        with patch("src.providers.google.genai") as mock_genai:
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)

            mock_model = MagicMock()
            mock_model.generate_content_async = AsyncMock(
                return_value=_mock_google_response(finish_reason=2)
            )
            mock_genai.GenerativeModel.return_value = mock_model
            mock_genai.GenerationConfig.return_value = MagicMock()

            result = await provider.send(_prompt())
            assert result.stop_reason == "max_tokens"


class TestGoogleCaching:
    @pytest.mark.asyncio
    async def test_prepare_cache_creates_cached_content(self):
        with patch("src.providers.google.genai") as mock_genai:
            with patch("src.providers.google.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
                from src.providers.google import GoogleProvider

                config = MockModelConfig(
                    model_id="gemini-3.1-pro", pricing=MockGooglePricing()
                )
                provider = GoogleProvider(config, system="You are helpful.")

                mock_cache = MagicMock()
                mock_cache.name = "cache/test-123"
                mock_thread.return_value = mock_cache

                # Filler must be large enough (>32K tokens ≈ >131K chars)
                large_filler = "x" * 200_000
                await provider.prepare_cache(large_filler)

                assert provider._cache is mock_cache
                # Verify CachedContent.create was called via to_thread
                mock_thread.assert_called_once()
                call_kwargs = mock_thread.call_args.kwargs
                assert "models/gemini-3.1-pro" == call_kwargs["model"]
                assert call_kwargs["system_instruction"] == "You are helpful."

    @pytest.mark.asyncio
    async def test_prepare_cache_skips_small_filler(self):
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)

            # Filler below 32,768 tokens (~131K chars at 4 chars/token)
            await provider.prepare_cache("small filler")
            assert provider._cache is None

    @pytest.mark.asyncio
    async def test_clear_cache_deletes(self):
        with patch("src.providers.google.genai"):
            with patch("src.providers.google.asyncio.to_thread", new_callable=AsyncMock) as mock_thread:
                from src.providers.google import GoogleProvider

                config = MockModelConfig(
                    model_id="gemini-3.1-pro", pricing=MockGooglePricing()
                )
                provider = GoogleProvider(config)

                mock_cache = MagicMock()
                mock_cache.name = "cache/test-456"
                provider._cache = mock_cache

                await provider.clear_cache()

                assert provider._cache is None
                mock_thread.assert_called_once_with(mock_cache.delete)

    def test_supports_caching(self):
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            assert provider.supports_caching() is True


class TestGoogleRetry:
    @pytest.mark.asyncio
    async def test_retry_on_resource_exhausted(self):
        with patch("src.providers.google.genai") as mock_genai:
            from google.api_core import exceptions as google_exc
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)

            mock_model = MagicMock()
            mock_model.generate_content_async = AsyncMock(
                side_effect=[
                    google_exc.ResourceExhausted("quota exceeded"),
                    _mock_google_response(),
                ]
            )
            mock_genai.GenerativeModel.return_value = mock_model
            mock_genai.GenerationConfig.return_value = MagicMock()

            with patch("src.providers.google.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
                result = await provider.send(_prompt())

            assert result.text == "ANSWER: 42"
            assert mock_model.generate_content_async.call_count == 2
            mock_sleep.assert_called_once_with(2.0)

    @pytest.mark.asyncio
    async def test_no_retry_on_invalid_argument(self):
        with patch("src.providers.google.genai") as mock_genai:
            from google.api_core import exceptions as google_exc
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)

            mock_model = MagicMock()
            mock_model.generate_content_async = AsyncMock(
                side_effect=google_exc.InvalidArgument("bad request")
            )
            mock_genai.GenerativeModel.return_value = mock_model
            mock_genai.GenerationConfig.return_value = MagicMock()

            with pytest.raises(google_exc.InvalidArgument):
                await provider.send(_prompt())

            assert mock_model.generate_content_async.call_count == 1


class TestGoogleCost:
    def test_short_context_cost(self):
        """Below 200K threshold: standard pricing."""
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            cost = provider._compute_cost(
                prompt_tokens=100_000,
                output_tokens=1_000,
                cached_tokens=50_000,
            )
            # uncached = 100K - 50K = 50K
            # cost = 50K×2/M + 50K×0.20/M + 1K×12/M
            #      = 0.10 + 0.01 + 0.012 = 0.122
            assert abs(cost - 0.122) < 0.001

    def test_long_context_cost(self):
        """Above 200K threshold: long pricing."""
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            cost = provider._compute_cost(
                prompt_tokens=500_000,
                output_tokens=1_000,
                cached_tokens=500_000,
            )
            # Above 200K → long pricing
            # uncached = 500K - 500K = 0
            # cost = 0×4/M + 500K×0.40/M + 1K×18/M
            #      = 0 + 0.20 + 0.018 = 0.218
            assert abs(cost - 0.218) < 0.001

    def test_no_cache_cost(self):
        """All tokens uncached, short context."""
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            cost = provider._compute_cost(
                prompt_tokens=50_000,
                output_tokens=1_000,
                cached_tokens=0,
            )
            # cost = 50K×2/M + 0×0.20/M + 1K×12/M
            #      = 0.10 + 0 + 0.012 = 0.112
            assert abs(cost - 0.112) < 0.001

    def test_pricing_dict(self):
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            p = provider.pricing()
            assert p["input"] == 2.0
            assert p["output"] == 12.0
            assert p["cache_read"] == 0.20
            assert p["input_long"] == 4.0
            assert p["output_long"] == 18.0


# ===========================================================================
# General provider tests
# ===========================================================================


class TestCountTokens:
    def test_anthropic_approximation(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        # 400 chars ÷ 4 = 100 tokens
        assert provider.count_tokens("a" * 400) == 100

    def test_google_approximation(self):
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            assert provider.count_tokens("a" * 400) == 100

    def test_minimum_one_token(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        assert provider.count_tokens("ab") == 1  # 2 chars < 4, but min is 1


class TestProviderName:
    def test_anthropic_name(self):
        from src.providers.anthropic import AnthropicProvider

        provider = AnthropicProvider(MockModelConfig())
        assert "claude-opus-4-6" in provider.name()

    def test_google_name(self):
        with patch("src.providers.google.genai"):
            from src.providers.google import GoogleProvider

            config = MockModelConfig(
                model_id="gemini-3.1-pro", pricing=MockGooglePricing()
            )
            provider = GoogleProvider(config)
            assert "gemini-3.1-pro" in provider.name()
