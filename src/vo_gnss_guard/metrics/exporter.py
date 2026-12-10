from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict
from pathlib import Path

from vo_gnss_guard.types import FrameTelemetry, RunSummary

logger = logging.getLogger(__name__)


class MetricsExporter:
    """Exports per-frame telemetry to CSV and aggregated benchmark summary to JSON."""

    def __init__(self, output_dir: Path) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def export_csv(self, records: list[FrameTelemetry], filename: str = "telemetry.csv") -> Path:
        csv_path = self._output_dir / filename
        if not records:
            csv_path.write_text("", encoding="utf-8")
            return csv_path

        fieldnames = list(asdict(records[0]).keys())
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for rec in records:
                row = asdict(rec)
                row["status"] = str(rec.status)
                row["calibration_mode"] = str(rec.calibration_mode)
                writer.writerow(row)

        logger.info("Exported %d telemetry rows to %s", len(records), csv_path)
        return csv_path

    def export_json(self, summary: RunSummary, filename: str = "summary.json") -> Path:
        json_path = self._output_dir / filename
        json_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        logger.info("Exported run summary to %s", json_path)
        return json_path