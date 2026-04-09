"""Tests for src/checkpoint.py — 5-tuple key, atomic save, resume correctness."""

import json
from pathlib import Path

from src.checkpoint import Checkpoint


def test_empty_checkpoint_is_done_false(tmp_path: Path):
    cp = Checkpoint(tmp_path)
    assert cp.is_done("Opus", 500000, "wikipedia", "M1") is False


def test_mark_done_then_is_done(tmp_path: Path):
    cp = Checkpoint(tmp_path)
    cp.mark_done("Opus", 500000, "wikipedia", "M1", rep=1)
    assert cp.is_done("Opus", 500000, "wikipedia", "M1", rep=1) is True
    # Different problem — still not done
    assert cp.is_done("Opus", 500000, "wikipedia", "M2", rep=1) is False


def test_five_tuple_uniqueness(tmp_path: Path):
    """Each dimension of the 5-tuple is independently significant."""
    cp = Checkpoint(tmp_path)
    cp.mark_done("Opus", 500000, "wikipedia", "M1", rep=1)

    # Change model → not done
    assert cp.is_done("Gemini", 500000, "wikipedia", "M1", rep=1) is False
    # Change level → not done
    assert cp.is_done("Opus", 0, "wikipedia", "M1", rep=1) is False
    # Change filler → not done
    assert cp.is_done("Opus", 500000, "conversation", "M1", rep=1) is False
    # Change problem → not done
    assert cp.is_done("Opus", 500000, "wikipedia", "L1", rep=1) is False
    # Change rep → not done
    assert cp.is_done("Opus", 500000, "wikipedia", "M1", rep=2) is False


def test_is_level_complete_all_done(tmp_path: Path):
    cp = Checkpoint(tmp_path)
    problem_ids = ["M1", "M2", "M3"]
    for pid in problem_ids:
        cp.mark_done("Opus", 0, "wikipedia", pid, rep=1)
    assert cp.is_level_complete("Opus", 0, "wikipedia", problem_ids, reps=1) is True


def test_is_level_complete_one_missing(tmp_path: Path):
    cp = Checkpoint(tmp_path)
    problem_ids = ["M1", "M2", "M3"]
    cp.mark_done("Opus", 0, "wikipedia", "M1", rep=1)
    cp.mark_done("Opus", 0, "wikipedia", "M2", rep=1)
    # M3 not done
    assert cp.is_level_complete("Opus", 0, "wikipedia", problem_ids, reps=1) is False


def test_is_level_complete_multi_rep(tmp_path: Path):
    cp = Checkpoint(tmp_path)
    problem_ids = ["M1", "M2"]
    # Mark all reps for all problems
    for pid in problem_ids:
        for r in range(1, 4):
            cp.mark_done("Opus", 0, "wikipedia", pid, rep=r)
    assert cp.is_level_complete("Opus", 0, "wikipedia", problem_ids, reps=3) is True

    # Missing one rep
    cp2 = Checkpoint(tmp_path / "sub")
    for pid in problem_ids:
        cp2.mark_done("Opus", 0, "wikipedia", pid, rep=1)
        cp2.mark_done("Opus", 0, "wikipedia", pid, rep=2)
    cp2.mark_done("Opus", 0, "wikipedia", "M1", rep=3)
    # M2 rep3 missing
    assert cp2.is_level_complete("Opus", 0, "wikipedia", problem_ids, reps=3) is False


def test_atomic_save_creates_file(tmp_path: Path):
    cp = Checkpoint(tmp_path)
    cp.mark_done("Opus", 0, "wiki", "M1")
    assert (tmp_path / ".checkpoint.json").exists()

    # No temp file left behind
    assert not (tmp_path / ".checkpoint.tmp").exists()


def test_resume_from_existing(tmp_path: Path):
    """Simulate crash and resume: create checkpoint, reload, verify."""
    cp1 = Checkpoint(tmp_path)
    cp1.mark_done("Opus", 0, "wikipedia", "M1", rep=1)
    cp1.mark_done("Opus", 500000, "wikipedia", "L3", rep=1)

    # "Crash" — create new instance from same directory
    cp2 = Checkpoint(tmp_path)
    assert cp2.is_done("Opus", 0, "wikipedia", "M1", rep=1) is True
    assert cp2.is_done("Opus", 500000, "wikipedia", "L3", rep=1) is True
    assert cp2.is_done("Opus", 0, "wikipedia", "M2", rep=1) is False
    assert cp2.completed_count() == 2


def test_checkpoint_json_format(tmp_path: Path):
    """Verify the on-disk format is valid JSON with sorted keys."""
    cp = Checkpoint(tmp_path)
    cp.mark_done("Opus", 500000, "wikipedia", "M2", rep=1)
    cp.mark_done("Opus", 0, "wikipedia", "M1", rep=1)

    data = json.loads((tmp_path / ".checkpoint.json").read_text())
    assert "completed" in data
    assert len(data["completed"]) == 2
    # Sorted: (Opus, 0, ...) before (Opus, 500000, ...)
    assert data["completed"][0][1] < data["completed"][1][1]


def test_corrupt_checkpoint_starts_fresh(tmp_path: Path):
    """If checkpoint file is corrupt, start fresh without crashing."""
    (tmp_path / ".checkpoint.json").write_text("not valid json{{{")
    cp = Checkpoint(tmp_path)
    assert cp.completed_count() == 0
    # Can still mark done
    cp.mark_done("Opus", 0, "wiki", "M1")
    assert cp.is_done("Opus", 0, "wiki", "M1") is True


def test_idempotent_mark_done(tmp_path: Path):
    """Marking the same cell twice doesn't duplicate."""
    cp = Checkpoint(tmp_path)
    cp.mark_done("Opus", 0, "wiki", "M1")
    cp.mark_done("Opus", 0, "wiki", "M1")
    assert cp.completed_count() == 1
