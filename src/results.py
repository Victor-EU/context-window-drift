"""Result store: save JSON per cell, export scored CSV.

Each JSON file contains the ResultRecord fields + provider_raw dict.
CSV includes all fields except raw_response (too large) — uses CSV_EXPORT_FIELDS.

Imports from src/: types only.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path

from src.types import CSV_EXPORT_FIELDS, ResultRecord

log = logging.getLogger(__name__)


class ResultStore:
    """Persist experiment results as JSON files and export scored CSV."""

    def __init__(self, results_dir: str | Path, run_id: str):
        self.results_dir = Path(results_dir)
        self.run_id = run_id
        self._raw_dir = self.results_dir / "raw" / run_id

    def record_path(
        self, model: str, level: int, filler_strategy: str,
        problem_id: str, rep: int,
    ) -> str:
        """Compute the file path for a result record.

        Format: results/raw/{run_id}/{model_slug}/{filler}/{level}/{problem_id}_rep{n}.json
        """
        model_slug = model.replace(" ", "-").lower()
        return str(
            self._raw_dir / model_slug / filler_strategy / str(level)
            / f"{problem_id}_rep{rep}.json"
        )

    def save(
        self, record: ResultRecord, provider_raw: dict | None = None
    ) -> None:
        """Save a result record as a JSON file. Atomic write."""
        path = Path(record.raw_file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = asdict(record)
        if provider_raw is not None:
            data["provider_raw"] = provider_raw

        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2, default=str)
        os.replace(tmp, path)

    def export_scored_csv(self) -> Path | None:
        """Read all JSON result files and export a single scored CSV.

        Excludes raw_response (too large) and provider_raw (dict).
        Returns the CSV path, or None if no results found.
        """
        records: list[dict] = []

        if not self._raw_dir.exists():
            log.warning(f"No results directory: {self._raw_dir}")
            return None

        for json_path in sorted(self._raw_dir.rglob("*.json")):
            try:
                with open(json_path) as f:
                    data = json.load(f)
                row = {k: data.get(k) for k in CSV_EXPORT_FIELDS}
                records.append(row)
            except (json.JSONDecodeError, KeyError) as e:
                log.warning(f"Skipping corrupt result file {json_path}: {e}")

        if not records:
            log.warning("No result records found for CSV export")
            return None

        csv_dir = self.results_dir / "scored"
        csv_dir.mkdir(parents=True, exist_ok=True)
        csv_path = csv_dir / "all_results.csv"

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_EXPORT_FIELDS)
            writer.writeheader()
            writer.writerows(records)

        log.info(f"Exported {len(records)} results to {csv_path}")
        return csv_path

    def load_all_records(self) -> list[dict]:
        """Load all result records from disk (for status command)."""
        records = []
        if not self._raw_dir.exists():
            return records
        for json_path in sorted(self._raw_dir.rglob("*.json")):
            try:
                with open(json_path) as f:
                    records.append(json.load(f))
            except (json.JSONDecodeError, KeyError):
                continue
        return records
