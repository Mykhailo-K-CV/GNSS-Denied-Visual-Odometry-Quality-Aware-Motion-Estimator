from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from vo_gnss_guard.calibration.calibrator import CameraCalibration
from vo_gnss_guard.calibration.undistorter import FrameUndistorter
from vo_gnss_guard.config import CalibrationConfig
from vo_gnss_guard.types import CalibrationMode


def test_raw_uncalibrated_passthrough() -> None:
    undistorter = FrameUndistorter(CalibrationConfig(calibration_file=None, allow_uncalibrated=True))
    assert undistorter.mode == CalibrationMode.RAW_UNCALIBRATED

    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    out = undistorter.undistort(img)
    assert np.array_equal(img, out)


def test_remap_matches_cv2_undistort(tmp_path: Path) -> None:
    w, h = 320, 240
    k_mat = np.array([[260.0, 0.0, 160.0], [0.0, 260.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([[-0.22, 0.06, 0.0, 0.0, 0.0]], dtype=np.float64)

    calib_path = tmp_path / "calib.yaml"
    CameraCalibration(camera_matrix=k_mat, dist_coeffs=dist, image_size=(w, h)).save(calib_path)

    undistorter = FrameUndistorter(CalibrationConfig(calibration_file=calib_path, alpha=0.0))
    assert undistorter.mode == CalibrationMode.CALIBRATED_REMAP

    rng = np.random.default_rng(12)
    img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)

    remapped = undistorter.undistort(img)
    new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, dist, (w, h), 0.0, (w, h))
    direct = cv2.undistort(img, k_mat, dist, None, new_k)

    # CV_16SC2 fixed-point LUT stays within tiny interpolation delta of float undistort
    mean_abs_diff = float(np.mean(np.abs(remapped.astype(np.float32) - direct.astype(np.float32))))
    assert mean_abs_diff < 2.5