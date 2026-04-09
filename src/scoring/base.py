"""Base scorer ABC — extract answer from response, compare to ground truth.

Imports from src/: types only.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod

from src.types import Problem, ScoredResult


class BaseScorer(ABC):
    """Evaluates a model response against ground truth."""

    @abstractmethod
    def score(self, response_text: str, problem: Problem) -> ScoredResult:
        """Extract the answer from response_text and compare to problem ground truth."""

    def extract(self, response_text: str) -> str | None:
        """Default extraction: look for ANSWER: line."""
        match = re.search(r"ANSWER:\s*(.+?)(?:\n|$)", response_text)
        return match.group(1).strip() if match else None
