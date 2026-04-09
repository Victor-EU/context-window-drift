"""Error log: records permanently failed API calls as append-only JSONL.

Depends on: stdlib only (json, datetime, pathlib, logging, collections, dataclasses).
Does NOT import from src/.

Failed cells are NOT marked in the checkpoint — the next run retries them.
The error log is append-only, so errors from multiple runs accumulate.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)


@dataclass
class ErrorRecord:
    timestamp: str                     # ISO 8601
    model: str                         # "Claude Opus 4.6"
    level: int                         # 500000
    filler: str                        # "wikipedia"
    problem_id: str                    # "M1"
    rep: int                           # 1
    exception_type: str                # "RateLimitError"
    exception_message: str             # "429: Too Many Requests"
    retries_attempted: int             # 3


class ErrorLog:
    """Records permanently failed API calls. One JSONL file, append-only."""

    def __init__(self, results_dir: str | Path):
        self.path = Path(results_dir) / "errors" / "failures.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._count = 0

    def record(
        self,
        model: str,
        level: int,
        filler: str,
        problem_id: str,
        rep: int,
        exception: Exception,
        retries_attempted: int,
    ) -> None:
        entry = ErrorRecord(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model=model,
            level=level,
            filler=filler,
            problem_id=problem_id,
            rep=rep,
            exception_type=type(exception).__name__,
            exception_message=str(exception),
            retries_attempted=retries_attempted,
        )
        with open(self.path, "a") as f:
            f.write(json.dumps(asdict(entry)) + "\n")
        self._count += 1
        log.error(
            f"FAILED: {model} @ L{level} {problem_id} rep{rep}: {exception}"
        )

    def has_errors(self) -> bool:
        return self._count > 0

    def count(self) -> int:
        return self._count

    def print_summary(self) -> None:
        """Group errors by (model, level) and print counts."""
        if not self.path.exists():
            return
        errors = [json.loads(line) for line in open(self.path)]
        by_model_level = Counter(
            (e["model"], e["level"]) for e in errors
        )
        for (model, level), cnt in sorted(by_model_level.items()):
            log.warning(f"  {model} @ L{level}: {cnt} failed calls")

    def all_errors(self) -> list[dict]:
        """Read all error records from disk (for external consumers like status)."""
        if not self.path.exists():
            return []
        return [json.loads(line) for line in open(self.path)]
