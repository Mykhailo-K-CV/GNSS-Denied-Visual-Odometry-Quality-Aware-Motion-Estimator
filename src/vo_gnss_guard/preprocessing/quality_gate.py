from __future__ import annotations

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.config import QualityGateConfig
from vo_gnss_guard.types import QualityReport


class QualityGate:
    """Evaluates frame sharpness/exposure and applies adaptive CLAHE under degraded visibility."""

    def __init__(self, config: QualityGateConfig) -> None:
        self._config = config
        self._clahe = cv2.createCLAHE(
            clipLimit=config.clahe_clip_limit,
            tileGridSize=config.clahe_tile_grid_size,
        )

    def evaluate_and_enhance(
        self, frame_bgr_or_gray: NDArray[np.uint8]
    ) -> tuple[NDArray[np.uint8], QualityReport]:
        if frame_bgr_or_gray.ndim == 3:
            gray = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame_bgr_or_gray

        blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_val, std_val = cv2.meanStdDev(gray)
        brightness_mean = float(mean_val[0, 0])
        contrast_std = float(std_val[0, 0])

        is_critically_blurred = blur_score < self._config.blur_threshold
        is_low_contrast = contrast_std < self._config.low_contrast_std
        is_low_light = brightness_mean < self._config.low_brightness_mean
        is_overexposed = brightness_mean > self._config.high_brightness_mean

        should_apply_clahe = (
            self._config.force_clahe or is_low_contrast or is_low_light or is_overexposed
        )

        processed = self._clahe.apply(gray) if should_apply_clahe else gray

        report = QualityReport(
            blur_score=blur_score,
            brightness_mean=brightness_mean,
            contrast_std=contrast_std,
            clahe_applied=should_apply_clahe,
            is_critically_blurred=is_critically_blurred,
            is_low_contrast=is_low_contrast,
            is_low_light=is_low_light,
        )
        return processed, report