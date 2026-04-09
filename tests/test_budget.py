"""Tests for src/budget.py — circuit breaker, cost tracking, summary."""

import pytest

from src.budget import BudgetExceeded, BudgetTracker


def test_empty_tracker():
    bt = BudgetTracker(limit_usd=100.0)
    assert bt.spent == 0.0
    assert bt.remaining == 100.0
    assert bt.total_spent == 0.0


def test_record_accumulates():
    bt = BudgetTracker(limit_usd=100.0)
    bt.record(10.0, model="Opus", level=0)
    bt.record(25.0, model="Opus", level=500000)
    assert bt.spent == 35.0
    assert bt.remaining == 65.0


def test_check_or_pause_under_budget():
    bt = BudgetTracker(limit_usd=100.0)
    bt.record(20.0)
    # 20 spent + 50 estimated remaining = 70 projected < 100 limit
    bt.check_or_pause(estimated_remaining_cost=50.0)  # Should not raise


def test_check_or_pause_over_budget():
    bt = BudgetTracker(limit_usd=100.0)
    bt.record(60.0)
    # 60 spent + 50 estimated remaining = 110 projected > 100 limit
    with pytest.raises(BudgetExceeded) as exc_info:
        bt.check_or_pause(estimated_remaining_cost=50.0)
    assert exc_info.value.spent == 60.0
    assert exc_info.value.projected == 110.0
    assert exc_info.value.limit == 100.0


def test_check_or_pause_exact_budget():
    bt = BudgetTracker(limit_usd=100.0)
    bt.record(50.0)
    # 50 + 50 = 100, exactly at limit — should not raise
    bt.check_or_pause(estimated_remaining_cost=50.0)


def test_check_or_pause_just_over():
    bt = BudgetTracker(limit_usd=100.0)
    bt.record(50.0)
    # 50 + 50.01 = 100.01, just over — should raise
    with pytest.raises(BudgetExceeded):
        bt.check_or_pause(estimated_remaining_cost=50.01)


def test_estimate_remaining_no_calls():
    bt = BudgetTracker(limit_usd=100.0)
    assert bt.estimate_remaining(remaining_cells=10) == 0.0


def test_estimate_remaining_with_calls():
    bt = BudgetTracker(limit_usd=100.0)
    bt.record(10.0)
    bt.record(20.0)
    # Average: 15/call, 5 remaining → 75 estimated
    assert bt.estimate_remaining(remaining_cells=5) == 75.0


def test_summary_breakdown():
    bt = BudgetTracker(limit_usd=430.0)
    bt.record(10.0, model="Opus", level=0)
    bt.record(20.0, model="Opus", level=500000)
    bt.record(5.0, model="Gemini", level=0)

    s = bt.summary()
    assert s["spent"] == 35.0
    assert s["limit"] == 430.0
    assert s["remaining"] == 395.0
    assert s["calls"] == 3
    assert s["by_model"]["Opus"] == 30.0
    assert s["by_model"]["Gemini"] == 5.0
    assert s["by_level"][0] == 15.0
    assert s["by_level"][500000] == 20.0


def test_summary_empty():
    bt = BudgetTracker(limit_usd=100.0)
    s = bt.summary()
    assert s["spent"] == 0.0
    assert s["calls"] == 0
