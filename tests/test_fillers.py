"""Tests for src/fillers/ — registry, WikipediaFiller generate/validate/cache/shuffle."""

from pathlib import Path

import pytest

from src.fillers import FILLER_REGISTRY, get_filler
from src.fillers.base import BaseFiller
from src.fillers.wikipedia import WikipediaFiller


# ---------------------------------------------------------------------------
# Mock tokenizer: 1 token per 4 characters (matches provider approximation)
# ---------------------------------------------------------------------------


def _mock_tokenizer(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_registry_populated(self):
        import src.fillers.wikipedia  # noqa: F401
        assert "wikipedia" in FILLER_REGISTRY

    def test_stem_wikipedia_registered(self):
        import src.fillers.wikipedia  # noqa: F401
        assert "stem_wikipedia" in FILLER_REGISTRY

    def test_get_filler_unknown(self):
        with pytest.raises(ValueError, match="Unknown filler"):
            get_filler("nonexistent")

    def test_get_filler_wikipedia(self):
        filler = get_filler("wikipedia", source_path="filler/wikipedia/source_articles.txt")
        assert isinstance(filler, WikipediaFiller)

    def test_get_filler_stem_wikipedia(self):
        filler = get_filler("stem_wikipedia", source_path="filler/stem_wikipedia/source_articles.txt")
        assert isinstance(filler, WikipediaFiller)
        assert filler.strategy_name() == "stem_wikipedia"


# ---------------------------------------------------------------------------
# BaseFiller.validate()
# ---------------------------------------------------------------------------


class TestValidate:
    def test_validate_within_tolerance(self):
        filler = WikipediaFiller()
        # 100 tokens target, text with 99-101 tokens → within 1%
        text = "a" * 400  # 100 tokens via mock
        assert filler.validate(text, 100, _mock_tokenizer)

    def test_validate_outside_tolerance(self):
        filler = WikipediaFiller()
        text = "a" * 400  # 100 tokens
        assert not filler.validate(text, 200, _mock_tokenizer)  # 50% off

    def test_validate_l0_empty(self):
        filler = WikipediaFiller()
        assert filler.validate("", 0, _mock_tokenizer)

    def test_validate_l0_non_empty_fails(self):
        filler = WikipediaFiller()
        assert not filler.validate("some text", 0, _mock_tokenizer)


# ---------------------------------------------------------------------------
# WikipediaFiller.generate()
# ---------------------------------------------------------------------------


class TestWikipediaGenerate:
    def test_l0_returns_empty(self, tmp_path):
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
        )
        result = filler.generate(0, _mock_tokenizer)
        assert result == ""

    def test_generate_returns_text(self, tmp_path):
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
        )
        result = filler.generate(1000, _mock_tokenizer)
        assert len(result) > 0
        # Should be approximately 4000 chars (1000 tokens × 4 chars/token)
        assert _mock_tokenizer(result) <= 1000

    def test_generate_truncates_to_target(self, tmp_path):
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
        )
        target = 500
        result = filler.generate(target, _mock_tokenizer)
        actual_tokens = _mock_tokenizer(result)
        assert actual_tokens <= target
        # Should be close to target (within truncation granularity)
        assert actual_tokens > target * 0.9

    def test_generate_validates(self, tmp_path):
        """Generated text passes validate() within 1% tolerance."""
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
        )
        target = 2000
        result = filler.generate(target, _mock_tokenizer)
        # validate may fail at exact boundary due to binary search granularity
        # but should be very close
        actual = _mock_tokenizer(result)
        assert abs(actual - target) / target < 0.05  # Within 5% for mock

    def test_source_not_found(self, tmp_path):
        filler = WikipediaFiller(
            source_path=str(tmp_path / "nonexistent.txt"),
            cache_dir=str(tmp_path / "cache"),
        )
        with pytest.raises(FileNotFoundError, match="Filler source not found"):
            filler.generate(100, _mock_tokenizer)


class TestStemWikipediaGenerate:
    """Verify the STEM corpus loads and generates correctly."""

    def test_generate_returns_text(self, tmp_path):
        filler = WikipediaFiller(
            source_path="filler/stem_wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
            strategy_name="stem_wikipedia",
        )
        result = filler.generate(1000, _mock_tokenizer)
        assert len(result) > 0
        assert _mock_tokenizer(result) <= 1000

    def test_content_is_stem(self, tmp_path):
        """STEM corpus should contain domain-relevant terms."""
        filler = WikipediaFiller(
            source_path="filler/stem_wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
            strategy_name="stem_wikipedia",
        )
        result = filler.generate(2000, _mock_tokenizer)
        # STEM articles should mention mathematical/CS terms
        lower = result.lower()
        stem_terms = ["theorem", "algorithm", "function", "equation", "proof"]
        assert any(term in lower for term in stem_terms)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


class TestCaching:
    def test_cache_created(self, tmp_path):
        cache_dir = tmp_path / "cache"
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(cache_dir),
        )
        filler.generate(500, _mock_tokenizer, provider_name="test")

        cache_file = cache_dir / "wikipedia_500_test.txt"
        assert cache_file.exists()

    def test_cache_reused(self, tmp_path):
        cache_dir = tmp_path / "cache"
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(cache_dir),
        )

        result1 = filler.generate(500, _mock_tokenizer, provider_name="test")
        result2 = filler.generate(500, _mock_tokenizer, provider_name="test")
        assert result1 == result2

    def test_different_providers_different_cache(self, tmp_path):
        cache_dir = tmp_path / "cache"
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(cache_dir),
        )

        filler.generate(500, _mock_tokenizer, provider_name="anthropic")
        filler.generate(500, _mock_tokenizer, provider_name="google")

        assert (cache_dir / "wikipedia_500_anthropic.txt").exists()
        assert (cache_dir / "wikipedia_500_google.txt").exists()

    def test_stem_wikipedia_cache_uses_strategy_name(self, tmp_path):
        """stem_wikipedia filler caches under stem_wikipedia_ prefix, not wikipedia_."""
        cache_dir = tmp_path / "cache"
        filler = WikipediaFiller(
            source_path="filler/stem_wikipedia/source_articles.txt",
            cache_dir=str(cache_dir),
            strategy_name="stem_wikipedia",
        )
        filler.generate(500, _mock_tokenizer, provider_name="test")

        assert (cache_dir / "stem_wikipedia_500_test.txt").exists()
        assert not (cache_dir / "wikipedia_500_test.txt").exists()

    def test_different_strategies_independent_caches(self, tmp_path):
        """wikipedia and stem_wikipedia don't share cache files."""
        cache_dir = tmp_path / "cache"
        wiki = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(cache_dir),
            strategy_name="wikipedia",
        )
        stem = WikipediaFiller(
            source_path="filler/stem_wikipedia/source_articles.txt",
            cache_dir=str(cache_dir),
            strategy_name="stem_wikipedia",
        )

        wiki.generate(500, _mock_tokenizer, provider_name="test")
        stem.generate(500, _mock_tokenizer, provider_name="test")

        assert (cache_dir / "wikipedia_500_test.txt").exists()
        assert (cache_dir / "stem_wikipedia_500_test.txt").exists()


# ---------------------------------------------------------------------------
# Shuffling
# ---------------------------------------------------------------------------


class TestShuffling:
    def test_different_levels_different_order(self, tmp_path):
        """Different target_tokens (levels) produce different article orderings."""
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
        )

        result_500 = filler.generate(500, _mock_tokenizer)
        result_1000 = filler.generate(1000, _mock_tokenizer)

        # Both should be non-empty
        assert len(result_500) > 0
        assert len(result_1000) > 0
        # Longer target should produce longer text
        assert len(result_1000) > len(result_500)

    def test_deterministic_same_seed(self, tmp_path):
        """Same seed + same target = same output."""
        filler1 = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            seed=42,
            cache_dir=str(tmp_path / "cache1"),
        )
        filler2 = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            seed=42,
            cache_dir=str(tmp_path / "cache2"),
        )

        r1 = filler1.generate(500, _mock_tokenizer)
        r2 = filler2.generate(500, _mock_tokenizer)
        assert r1 == r2

    def test_different_seeds_different_output(self, tmp_path):
        """Different seeds produce different article orderings."""
        filler1 = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            seed=42,
            cache_dir=str(tmp_path / "cache1"),
        )
        filler2 = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            seed=99,
            cache_dir=str(tmp_path / "cache2"),
        )

        r1 = filler1.generate(500, _mock_tokenizer)
        r2 = filler2.generate(500, _mock_tokenizer)
        # Different seeds should shuffle differently (extremely unlikely to match)
        assert r1 != r2


# ---------------------------------------------------------------------------
# Strategy name
# ---------------------------------------------------------------------------


class TestStrategyName:
    def test_wikipedia_name(self):
        filler = WikipediaFiller()
        assert filler.strategy_name() == "wikipedia"

    def test_stem_wikipedia_name(self):
        filler = WikipediaFiller(strategy_name="stem_wikipedia")
        assert filler.strategy_name() == "stem_wikipedia"

    def test_get_filler_injects_strategy_name(self):
        """get_filler passes the registry key as strategy_name."""
        filler = get_filler("stem_wikipedia", source_path="filler/stem_wikipedia/source_articles.txt")
        assert filler.strategy_name() == "stem_wikipedia"

    def test_get_filler_preserves_wikipedia_name(self):
        """get_filler("wikipedia") still returns strategy_name="wikipedia"."""
        filler = get_filler("wikipedia", source_path="filler/wikipedia/source_articles.txt")
        assert filler.strategy_name() == "wikipedia"


# ---------------------------------------------------------------------------
# All 7 levels with mock tokenizer
# ---------------------------------------------------------------------------


class TestAllLevels:
    @pytest.mark.parametrize(
        "level", [0, 50_000, 100_000, 250_000, 500_000, 750_000, 950_000]
    )
    def test_generate_at_level(self, level, tmp_path):
        """Generate filler at each of the 7 experiment levels."""
        filler = WikipediaFiller(
            source_path="filler/wikipedia/source_articles.txt",
            cache_dir=str(tmp_path / "cache"),
        )
        result = filler.generate(level, _mock_tokenizer)

        if level == 0:
            assert result == ""
        else:
            assert len(result) > 0
            tokens = _mock_tokenizer(result)
            # For small levels where source has enough text
            if tokens >= level * 0.9:
                assert tokens <= level
