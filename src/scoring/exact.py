"""Exact scorer — whitespace normalization, quote stripping, structural comparison.

For code category: "[[1, 2, 3], [7, 8]]" matches "[[1,2,3],[7,8]]".
Falls back to ast.literal_eval() for structural comparison.

Imports from src/: scoring.base, types only.
"""

from __future__ import annotations

import ast
import re

from src.scoring import register_scorer
from src.scoring.base import BaseScorer
from src.types import Problem, ScoredResult


@register_scorer("exact")
class ExactScorer(BaseScorer):
    """Score exact answers: normalize whitespace, strip quotes, ast.literal_eval fallback."""

    def score(self, response_text: str, problem: Problem) -> ScoredResult:
        extracted = self.extract(response_text)
        if extracted is None:
            return ScoredResult(
                correct=False,
                extracted_answer=None,
                expected_answer=problem.answer,
                method="exact",
                notes="no ANSWER: line found",
            )

        for candidate in [problem.answer] + problem.answer_variants:
            if self._compare(extracted, candidate):
                return ScoredResult(
                    correct=True,
                    extracted_answer=extracted,
                    expected_answer=problem.answer,
                    method="exact",
                    notes=None,
                )

        return ScoredResult(
            correct=False,
            extracted_answer=extracted,
            expected_answer=problem.answer,
            method="exact",
            notes="exact mismatch after normalization",
        )

    def _compare(self, actual: str, expected: str) -> bool:
        """Compare with normalization and fallback to structural comparison."""
        # 1. Normalize whitespace and compare
        a = self._normalize(actual)
        e = self._normalize(expected)
        if a == e:
            return True

        # 2. Strip quotes and compare
        a_unquoted = self._strip_quotes(actual)
        e_unquoted = self._strip_quotes(expected)
        if self._normalize(a_unquoted) == self._normalize(e_unquoted):
            return True

        # 3. Structural comparison via ast.literal_eval
        try:
            a_parsed = ast.literal_eval(a_unquoted)
            e_parsed = ast.literal_eval(e_unquoted)
            return a_parsed == e_parsed
        except (ValueError, SyntaxError):
            return False

    @staticmethod
    def _normalize(s: str) -> str:
        """Normalize whitespace: strip, collapse spaces, remove spaces around brackets."""
        s = s.strip()
        s = re.sub(r"\s+", " ", s)
        s = re.sub(r"\[\s+", "[", s)
        s = re.sub(r"\s+\]", "]", s)
        s = re.sub(r"\(\s+", "(", s)
        s = re.sub(r"\s+\)", ")", s)
        s = re.sub(r",\s+", ",", s)
        return s

    @staticmethod
    def _strip_quotes(s: str) -> str:
        """Strip surrounding single or double quotes."""
        s = s.strip()
        if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
            return s[1:-1]
        return s
