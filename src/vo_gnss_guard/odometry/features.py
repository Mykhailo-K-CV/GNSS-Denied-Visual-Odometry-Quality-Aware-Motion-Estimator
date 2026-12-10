from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.config import OdometryConfig


class GridFeatureExtractor:
    """Detects Shi-Tomasi corners uniformly across a spatial grid to avoid corner clustering."""

    def __init__(self, config: OdometryConfig) -> None:
        self._config = config

    def extract(
        self,
        gray: NDArray[np.uint8],
        existing_points: NDArray[np.float32] | None = None,
    ) -> NDArray[np.float32]:
        h, w = gray.shape[:2]
        rows = self._config.grid_rows
        cols = self._config.grid_cols
        quota_per_cell = max(1, self._config.max_features // (rows * cols))

        # Build exclusion mask around already tracked points
        mask = np.full((h, w), 255, dtype=np.uint8)
        cell_counts = np.zeros((rows, cols), dtype=np.int32)
        cell_h = h / rows
        cell_w = w / cols

        valid_existing: list[NDArray[np.float32]] = []
        if existing_points is not None and len(existing_points) > 0:
            pts_2d = existing_points.reshape(-1, 2)
            for x, y in pts_2d:
                ix, iy = round(float(x)), round(float(y))
                if 0 <= ix < w and 0 <= iy < h:
                    cv2.circle(mask, (ix, iy), self._config.min_feature_distance, 0, -1)
                    r = min(rows - 1, int(iy / cell_h))
                    c = min(cols - 1, int(ix / cell_w))
                    cell_counts[r, c] += 1
                    valid_existing.append(np.array([x, y], dtype=np.float32))

        new_points: list[NDArray[np.float32]] = []
        for r in range(rows):
            y0 = round(r * cell_h)
            y1 = round((r + 1) * cell_h)
            for c in range(cols):
                needed = quota_per_cell - int(cell_counts[r, c])
                if needed <= 0:
                    continue
                x0 = round(c * cell_w)
                x1 = round((c + 1) * cell_w)

                roi = gray[y0:y1, x0:x1]
                roi_mask = mask[y0:y1, x0:x1]
                if roi.size == 0 or not np.any(roi_mask):
                    continue

                corners = cv2.goodFeaturesToTrack(
                    roi,
                    maxCorners=needed,
                    qualityLevel=self._config.shi_tomasi_quality,
                    minDistance=self._config.min_feature_distance,
                    mask=roi_mask,
                    blockSize=5,
                )
                if corners is not None:
                    pts = corners.reshape(-1, 2).astype(np.float32)
                    pts[:, 0] += float(x0)
                    pts[:, 1] += float(y0)
                    new_points.append(pts)

        chunks: list[NDArray[np.float32]] = []
        if valid_existing:
            chunks.append(np.vstack(valid_existing).astype(np.float32))
        chunks.extend(new_points)

        if not chunks:
            return np.empty((0, 1, 2), dtype=np.float32)

        merged = np.vstack(chunks)
        return merged.reshape(-1, 1, 2).astype(np.float32)