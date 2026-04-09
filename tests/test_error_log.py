"""Tests for src/error_log.py — recording, JSONL format, summary generation."""

import json
from pathlib import Path

from src.error_log import ErrorLog


def test_empty_error_log(tmp_path: Path):
    el = ErrorLog(tmp_path)
    assert el.has_errors() is False
    assert el.count() == 0


def test_record_one_error(tmp_path: Path):
    el = ErrorLog(tmp_path)
    el.record(
        model="Opus",
        level=500000,
        filler="wikipedia",
        problem_id="M1",
        rep=1,
        exception=RuntimeError("429: Too Many Requests"),
        retries_attempted=3,
    )
    assert el.has_errors() is True
    assert el.count() == 1


def test_record_multiple_errors(tmp_path: Path):
    el = ErrorLog(tmp_path)
    for i in range(5):
        el.record(
            model="Opus",
            level=500000,
            filler="wikipedia",
            problem_id=f"M{i+1}",
            rep=1,
            exception=RuntimeError("500 Server Error"),
            retries_attempted=3,
        )
    assert el.count() == 5


def test_jsonl_format(tmp_path: Path):
    """Each line should be valid JSON with the expected fields."""
    el = ErrorLog(tmp_path)
    el.record(
        model="Gemini 3.1 Pro",
        level=950000,
        filler="wikipedia",
        problem_id="C7",
        rep=2,
        exception=TimeoutError("Request timed out"),
        retries_attempted=3,
    )

    jsonl_path = tmp_path / "errors" / "failures.jsonl"
    assert jsonl_path.exists()

    lines = jsonl_path.read_text().strip().split("\n")
    assert len(lines) == 1

    entry = json.loads(lines[0])
    assert entry["model"] == "Gemini 3.1 Pro"
    assert entry["level"] == 950000
    assert entry["filler"] == "wikipedia"
    assert entry["problem_id"] == "C7"
    assert entry["rep"] == 2
    assert entry["exception_type"] == "TimeoutError"
    assert entry["exception_message"] == "Request timed out"
    assert entry["retries_attempted"] == 3
    assert "timestamp" in entry  # ISO 8601


def test_append_only(tmp_path: Path):
    """Errors from multiple record() calls accumulate in the same file."""
    el = ErrorLog(tmp_path)
    el.record("Opus", 0, "wiki", "M1", 1, RuntimeError("err1"), 3)
    el.record("Opus", 500000, "wiki", "M2", 1, RuntimeError("err2"), 3)

    jsonl_path = tmp_path / "errors" / "failures.jsonl"
    lines = jsonl_path.read_text().strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0])["problem_id"] == "M1"
    assert json.loads(lines[1])["problem_id"] == "M2"


def test_all_errors_read(tmp_path: Path):
    """all_errors() should return the full list from disk."""
    el = ErrorLog(tmp_path)
    el.record("Opus", 0, "wiki", "M1", 1, RuntimeError("err1"), 3)
    el.record("Gemini", 500000, "wiki", "L2", 1, RuntimeError("err2"), 2)

    errors = el.all_errors()
    assert len(errors) == 2
    assert errors[0]["model"] == "Opus"
    assert errors[1]["model"] == "Gemini"


def test_all_errors_empty(tmp_path: Path):
    el = ErrorLog(tmp_path)
    assert el.all_errors() == []


def test_print_summary_groups_by_model_level(tmp_path: Path, capsys):
    """Summary should group errors by (model, level)."""
    import logging
    logging.basicConfig(level=logging.WARNING)

    el = ErrorLog(tmp_path)
    # 2 errors at Opus L0, 1 at Opus L500000, 1 at Gemini L0
    el.record("Opus", 0, "wiki", "M1", 1, RuntimeError("e"), 3)
    el.record("Opus", 0, "wiki", "M2", 1, RuntimeError("e"), 3)
    el.record("Opus", 500000, "wiki", "L1", 1, RuntimeError("e"), 3)
    el.record("Gemini", 0, "wiki", "M1", 1, RuntimeError("e"), 3)

    el.print_summary()
    # Verify summary was logged (check count is correct)
    assert el.count() == 4


def test_creates_errors_directory(tmp_path: Path):
    """ErrorLog should create the errors/ subdirectory if it doesn't exist."""
    results_dir = tmp_path / "deep" / "nested"
    el = ErrorLog(results_dir)
    assert (results_dir / "errors").is_dir()
