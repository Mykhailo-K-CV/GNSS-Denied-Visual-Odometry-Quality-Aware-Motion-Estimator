from __future__ import annotations

import time
from types import TracebackType
from typing import Self

import numpy as np

from vo_gnss_guard.types import StageTimingsMs


class StageTimer:
    """Context manager measuring wall-clock elapsed time in milliseconds."""

    def __init__(self) -> None:
        self._start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


class LatencyProfiler:
    """Aggregates per-stage latency distributions (mean, p50, p95, max) and FPS."""

    def __init__(self) -> None:
        self._stages: dict[str, list[float]] = {
            "capture_preprocess": [],
            "optical_flow": [],
            "ransac_pose": [],
            "render_export": [],
            "total": [],
        }

    def record(self, timings: StageTimingsMs) -> None:
        self._stages["capture_preprocess"].append(timings.capture_preprocess_ms)
        self._stages["optical_flow"].append(timings.optical_flow_ms)
        self._stages["ransac_pose"].append(timings.ransac_pose_ms)
        self._stages["render_export"].append(timings.render_export_ms)
        self._stages["total"].append(timings.total_ms)

    def summarize(self) -> tuple[float, dict[str, dict[str, float]]]:
        stats: dict[str, dict[str, float]] = {}
        for name, values in self._stages.items():
            if not values:
                stats[name] = {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
                continue
            arr = np.asarray(values, dtype=np.float64)
            stats[name] = {
                "mean": round(float(np.mean(arr)), 3),
                "p50": round(float(np.percentile(arr, 50)), 3),
                "p95": round(float(np.percentile(arr, 95)), 3),
                "max": round(float(np.max(arr)), 3),
            }

        mean_total = stats["total"]["mean"]
        fps_mean = round(1000.0 / mean_total, 2) if mean_total > 0.0 else 0.0
        return fps_mean, stats