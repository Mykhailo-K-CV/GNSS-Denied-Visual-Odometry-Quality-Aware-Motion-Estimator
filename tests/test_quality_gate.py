from __future__ import annotations

import cv2
import numpy as np

from vo_gnss_guard.config import QualityGateConfig
from vo_gnss_guard.preprocessing.quality_gate import QualityGate


def test_quality_gate_flags_critical_blur() -> None:
    gate = QualityGate(QualityGateConfig(blur_threshold=50.0))
    rng = np.random.default_rng(42)
    sharp = rng.integers(0, 255, size=(240, 320), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (25, 25), 9.0)

    _, sharp_rep = gate.evaluate_and_enhance(sharp)
    _, blur_rep = gate.evaluate_and_enhance(blurred)

    assert not sharp_rep.is_critically_blurred
    assert blur_rep.is_critically_blurred
    assert blur_rep.blur_score < sharp_rep.blur_score


def test_quality_gate_triggers_clahe_in_low_contrast() -> None:
    gate = QualityGate(QualityGateConfig(low_contrast_std=30.0, low_brightness_mean=70.0))
    rng = np.random.default_rng(7)
    dark_low_contrast = rng.integers(25, 50, size=(240, 320), dtype=np.uint8)

    enhanced, report = gate.evaluate_and_enhance(dark_low_contrast)

    assert report.clahe_applied is True
    assert report.is_low_contrast is True
    assert report.is_low_light is True
    assert float(np.std(enhanced)) > float(np.std(dark_low_contrast))