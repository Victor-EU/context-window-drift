"""Checkpoint: tracks completed experimental cells for resume-after-crash.

Depends on: stdlib only (json, os, pathlib, logging).
Does NOT import from src/.

The checkpoint key is a 5-tuple: (model, level, filler_strategy, problem_id, repetition).
Using a 5-tuple from day one so that adding filler conditions or repetitions
doesn't require checkpoint migration.

Failed cells are NOT marked — the next run retries them automatically.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

# (model_name, level_tokens, filler_strategy, problem_id, repetition)
CellKey = tuple[str, int, str, str, int]


class Checkpoint:
    """Tracks completed cells in a JSON file. Atomic write after each mark."""

    def __init__(self, results_dir: str | Path):
        self.path = Path(results_dir) / ".checkpoint.json"
        self.completed: set[CellKey] = self._load()

    def is_done(
        self,
        model: str,
        level: int,
        filler: str,
        problem_id: str,
        rep: int = 1,
    ) -> bool:
        return (model, level, filler, problem_id, rep) in self.completed

    def is_level_complete(
        self,
        model: str,
        level: int,
        filler: str,
        problem_ids: list[str],
        reps: int = 1,
    ) -> bool:
        """Check if all problems at this level are complete for all reps.

        Takes problem_ids explicitly (rather than deriving from checkpoint data)
        so this works correctly on the first run when the checkpoint is empty.
        """
        return all(
            (model, level, filler, pid, r) in self.completed
            for pid in problem_ids
            for r in range(1, reps + 1)
        )

    def mark_done(
        self,
        model: str,
        level: int,
        filler: str,
        problem_id: str,
        rep: int = 1,
    ) -> None:
        key: CellKey = (model, level, filler, problem_id, rep)
        self.completed.add(key)
        self._save()

    def completed_count(self) -> int:
        return len(self.completed)

    # --- Persistence ---

    def _load(self) -> set[CellKey]:
        if not self.path.exists():
            return set()
        try:
            with open(self.path) as f:
                data = json.load(f)
            return {tuple(k) for k in data.get("completed", [])}
        except (json.JSONDecodeError, TypeError):
            log.warning(f"Corrupt checkpoint at {self.path}, starting fresh")
            return set()

    def _save(self) -> None:
        """Atomic write: write to .tmp, then os.replace()."""
        data = {"completed": sorted(list(k) for k in self.completed)}
        tmp = self.path.with_suffix(".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w") as f:
            json.dump(data, f)
        os.replace(tmp, self.path)
