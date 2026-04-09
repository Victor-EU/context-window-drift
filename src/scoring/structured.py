"""Structured scorer — key-value assignment matching for logic problems.

Handles varied formats:
  W=Truth-teller,X=Liar     -> set of (w, truth-teller), (x, liar)
  W=T, X=L                  -> abbreviations expanded
  W: T; X: L                -> colon separator, semicolon delimiter
  W is T, X is L            -> "is" pattern
  W(T)                      -> parenthetical pattern
  Floor 3=Ben(fish)         -> compound values preserved

Order-independent: compares as frozensets of (key, value) tuples.

Imports from src/: scoring.base, types only.
"""

from __future__ import annotations

import re

from src.scoring import register_scorer
from src.scoring.base import BaseScorer
from src.types import Problem, ScoredResult

# Abbreviation expansion map (all keys are lowercase)
ABBREVIATIONS: dict[str, str] = {
    "t": "truth-teller",
    "l": "liar",
    "truth-teller": "truth-teller",
    "truthteller": "truth-teller",
    "truth teller": "truth-teller",
    "liar": "liar",
}


@register_scorer("structured")
class StructuredScorer(BaseScorer):
    """Score structured answers (logic): parse assignments, normalize, compare sets."""

    def score(self, response_text: str, problem: Problem) -> ScoredResult:
        extracted = self.extract(response_text)
        if extracted is None:
            return ScoredResult(
                correct=False,
                extracted_answer=None,
                expected_answer=problem.answer,
                method="structured",
                notes="no ANSWER: line found",
            )

        actual_pairs = self._parse_assignments(extracted)
        if not actual_pairs:
            return ScoredResult(
                correct=False,
                extracted_answer=extracted,
                expected_answer=problem.answer,
                method="structured",
                notes="could not parse any assignments",
            )

        for candidate in [problem.answer] + problem.answer_variants:
            expected_pairs = self._parse_assignments(candidate)
            if expected_pairs and actual_pairs == expected_pairs:
                return ScoredResult(
                    correct=True,
                    extracted_answer=extracted,
                    expected_answer=problem.answer,
                    method="structured",
                    notes=None,
                )

        return ScoredResult(
            correct=False,
            extracted_answer=extracted,
            expected_answer=problem.answer,
            method="structured",
            notes=f"structured mismatch: parsed {len(actual_pairs)} assignments",
        )

    def _parse_assignments(self, text: str) -> frozenset[tuple[str, str]]:
        """Parse a structured answer into a frozenset of (key, value) pairs."""
        parts = re.split(r"[,;]", text)
        pairs = []
        for part in parts:
            part = part.strip()
            if not part:
                continue
            pair = self._extract_pair(part)
            if pair:
                key, value = pair
                pairs.append((self._normalize_key(key), self._normalize_value(value)))
        return frozenset(pairs)

    @staticmethod
    def _extract_pair(part: str) -> tuple[str, str] | None:
        """Extract a (key, value) pair from a single assignment string.

        Tries patterns in order: =, :, "is", parenthetical.
        """
        # Pattern 1: key=value
        if "=" in part:
            key, _, value = part.partition("=")
            return key.strip(), value.strip()

        # Pattern 2: key:value
        if ":" in part:
            key, _, value = part.partition(":")
            return key.strip(), value.strip()

        # Pattern 3: key is value
        m = re.match(r"(.+?)\s+is\s+(.+)", part, re.IGNORECASE)
        if m:
            return m.group(1).strip(), m.group(2).strip()

        # Pattern 4: key(value)
        m = re.match(r"(.+?)\((.+?)\)\s*$", part)
        if m:
            return m.group(1).strip(), m.group(2).strip()

        return None

    @staticmethod
    def _normalize_key(key: str) -> str:
        """Normalize a key: lowercase, strip, collapse whitespace."""
        k = key.lower().strip()
        k = re.sub(r"\s+", " ", k)
        return k

    @staticmethod
    def _normalize_value(value: str) -> str:
        """Normalize a value: lowercase, strip, normalize parens, expand abbreviations."""
        v = value.lower().strip()
        # Normalize whitespace around parentheses
        v = re.sub(r"\s*\(\s*", "(", v)
        v = re.sub(r"\s*\)\s*", ")", v)
        # Collapse internal whitespace
        v = re.sub(r"\s+", " ", v)
        # Strip leading articles (a, an, the) for tolerance
        v = re.sub(r"^(?:a|an|the)\s+", "", v)
        # Expand known abbreviations
        return ABBREVIATIONS.get(v, v)
