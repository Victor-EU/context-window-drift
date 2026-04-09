"""Wikipedia filler — articles shuffled per level, truncated to target.

Load source_articles.txt, shuffle with seed=experiment_seed+level,
concatenate with article separators, truncate via binary search,
cache in filler/.cache/ keyed by (strategy, target_tokens, provider).

Registered under two names:
  - "wikipedia": non-STEM articles (history, geography, arts, sports)
  - "stem_wikipedia": STEM articles (math, CS, logic, philosophy, statistics)

Same class, different source corpus. The strategy_name is set by get_filler()
from the registry key, so checkpoint keys and cache paths distinguish the two.

Imports from src/: fillers.base only. No providers, scorers, runner.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path

from src.fillers import register_filler
from src.fillers.base import BaseFiller

log = logging.getLogger(__name__)

ARTICLE_SEPARATOR = "\n\n---\n\n"


@register_filler("stem_wikipedia")
@register_filler("wikipedia")
class WikipediaFiller(BaseFiller):
    """Generate filler from shuffled Wikipedia articles.

    Registered under both "wikipedia" (non-STEM) and "stem_wikipedia" (STEM).
    The strategy_name kwarg (injected by get_filler) determines the identity
    used in checkpoint keys, cache file names, and result records.
    """

    def __init__(
        self,
        source_path: str = "filler/wikipedia/source_articles.txt",
        seed: int = 42,
        cache_dir: str = "filler/.cache",
        strategy_name: str = "wikipedia",
    ):
        self._source_path = Path(source_path)
        self._seed = seed
        self._cache_dir = Path(cache_dir)
        self._strategy = strategy_name
        self._articles: list[str] | None = None

    def generate(
        self, target_tokens: int, tokenizer: callable, provider_name: str = "default"
    ) -> str:
        """Generate filler text of approximately target_tokens.

        At L0 (target_tokens=0), returns empty string.
        """
        if target_tokens == 0:
            return ""

        # Check cache
        cache_path = self._cache_path(target_tokens, provider_name)
        if cache_path.exists():
            log.info(f"Loading cached filler: {cache_path}")
            return cache_path.read_text()

        # Load and shuffle articles with deterministic seed per level
        articles = self._load_articles()
        rng = random.Random(self._seed + target_tokens)
        shuffled = articles.copy()
        rng.shuffle(shuffled)

        # Concatenate with separators
        full_text = ARTICLE_SEPARATOR.join(shuffled)

        # Truncate to target token count
        text = self._truncate(full_text, target_tokens, tokenizer)

        # Cache result
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(text)
        log.info(
            f"Generated {tokenizer(text)} tokens of filler "
            f"(target={target_tokens}), cached to {cache_path}"
        )

        return text

    def _load_articles(self) -> list[str]:
        """Load and split source articles. Cached after first load."""
        if self._articles is None:
            if not self._source_path.exists():
                raise FileNotFoundError(
                    f"Filler source not found: {self._source_path}. "
                    f"See filler/wikipedia/README.md for setup instructions."
                )
            text = self._source_path.read_text()
            self._articles = [
                a.strip() for a in text.split(ARTICLE_SEPARATOR) if a.strip()
            ]
            log.info(f"Loaded {len(self._articles)} articles from {self._source_path}")
        return self._articles

    @staticmethod
    def _truncate(text: str, target_tokens: int, tokenizer: callable) -> str:
        """Binary search for the character position that yields target_tokens."""
        total = tokenizer(text)
        if total <= target_tokens:
            return text

        lo, hi = 0, len(text)
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if tokenizer(text[:mid]) <= target_tokens:
                lo = mid
            else:
                hi = mid
        return text[:lo]

    def _cache_path(self, target_tokens: int, provider_name: str) -> Path:
        """Cache file path keyed by (strategy, target_tokens, provider)."""
        return self._cache_dir / f"{self._strategy}_{target_tokens}_{provider_name}.txt"

    def strategy_name(self) -> str:
        return self._strategy
