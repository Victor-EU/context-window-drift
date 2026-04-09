"""Budget tracker: real-time cost tracking with circuit breaker.

Depends on: stdlib only. Does NOT import from providers, config, or checkpoint.
The runner estimates remaining cost and passes it to check_or_pause().
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


class BudgetExceeded(Exception):
    """Raised when projected cost exceeds budget limit."""

    def __init__(self, spent: float, projected: float, limit: float):
        self.spent = spent
        self.projected = projected
        self.limit = limit
        super().__init__(
            f"Budget exceeded: ${spent:.2f} spent, "
            f"${projected:.2f} projected, ${limit:.2f} limit"
        )


@dataclass
class CallRecord:
    model: str
    level: int
    cost_usd: float


class BudgetTracker:
    """Tracks experiment spending and enforces a budget limit."""

    def __init__(self, limit_usd: float):
        self.limit = limit_usd
        self.spent = 0.0
        self._calls: list[CallRecord] = []

    def record(self, cost_usd: float, model: str = "", level: int = 0) -> None:
        """Record the cost of a completed API call."""
        self.spent += cost_usd
        self._calls.append(CallRecord(model=model, level=level, cost_usd=cost_usd))

    @property
    def total_spent(self) -> float:
        return self.spent

    @property
    def remaining(self) -> float:
        return max(0.0, self.limit - self.spent)

    def check_or_pause(self, estimated_remaining_cost: float) -> None:
        """Check if projected total exceeds budget.

        The caller (runner) estimates remaining cost based on:
        - Average cost per call so far
        - Number of uncompleted cells from checkpoint

        Raises BudgetExceeded if projected total > limit.
        """
        projected = self.spent + estimated_remaining_cost
        if projected > self.limit:
            log.warning(
                f"Budget alert: ${self.spent:.2f} spent, "
                f"${projected:.2f} projected, ${self.limit:.2f} limit"
            )
            raise BudgetExceeded(self.spent, projected, self.limit)

    def estimate_remaining(self, remaining_cells: int) -> float:
        """Estimate cost of remaining cells based on average cost per call so far."""
        if not self._calls:
            return 0.0
        avg_cost = self.spent / len(self._calls)
        return avg_cost * remaining_cells

    def summary(self) -> dict:
        """Per-model, per-level cost breakdown."""
        by_model: dict[str, float] = defaultdict(float)
        by_level: dict[int, float] = defaultdict(float)
        by_model_level: dict[tuple[str, int], float] = defaultdict(float)

        for call in self._calls:
            by_model[call.model] += call.cost_usd
            by_level[call.level] += call.cost_usd
            by_model_level[(call.model, call.level)] += call.cost_usd

        return {
            "spent": self.spent,
            "limit": self.limit,
            "remaining": self.remaining,
            "calls": len(self._calls),
            "by_model": dict(by_model),
            "by_level": dict(by_level),
            "by_model_level": {
                f"{m} @ L{l}": c for (m, l), c in sorted(by_model_level.items())
            },
        }
