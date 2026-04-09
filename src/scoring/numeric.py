"""Numeric scorer — parse int/float/Fraction, compare with tolerance 1e-9.

Handles: "2", "2.0", "2/1", "-3/2", "1.5"

Imports from src/: scoring.base, types only.
"""

from __future__ import annotations

from fractions import Fraction

from src.scoring import register_scorer
from src.scoring.base import BaseScorer
from src.types import Problem, ScoredResult

TOLERANCE = 1e-9


@register_scorer("numeric")
class NumericScorer(BaseScorer):
    """Score numeric answers: int, float, fraction. Tolerance 1e-9."""

    def score(self, response_text: str, problem: Problem) -> ScoredResult:
        extracted = self.extract(response_text)
        if extracted is None:
            return ScoredResult(
                correct=False,
                extracted_answer=None,
                expected_answer=problem.answer,
                method="numeric",
                notes="no ANSWER: line found",
            )

        try:
            actual = self._parse(extracted)
        except (ValueError, ZeroDivisionError):
            return ScoredResult(
                correct=False,
                extracted_answer=extracted,
                expected_answer=problem.answer,
                method="numeric",
                notes=f"could not parse '{extracted}' as number",
            )

        for candidate in [problem.answer] + problem.answer_variants:
            try:
                expected = self._parse(candidate)
                if abs(float(actual - expected)) < TOLERANCE:
                    return ScoredResult(
                        correct=True,
                        extracted_answer=extracted,
                        expected_answer=problem.answer,
                        method="numeric",
                        notes=None,
                    )
            except (ValueError, ZeroDivisionError):
                continue

        return ScoredResult(
            correct=False,
            extracted_answer=extracted,
            expected_answer=problem.answer,
            method="numeric",
            notes=f"numeric mismatch: {extracted} != {problem.answer}",
        )

    @staticmethod
    def _parse(s: str) -> Fraction:
        """Parse a string as Fraction (handles int, float, fraction notation)."""
        s = s.strip()
        if "/" in s:
            return Fraction(s)
        try:
            return Fraction(int(s))
        except ValueError:
            return Fraction(s)
