from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.config import CalibrationConfig
from vo_gnss_guard.types import CalibrationMode

from .calibrator import CameraCalibration

logger = logging.getLogger(__name__)


class FrameUndistorter:
    """Precomputes fixed-point remap LUTs (CV_16SC2) for fast frame undistortion."""

    def __init__(self, config: CalibrationConfig) -> None:
        self._config = config
        self._calibration: CameraCalibration | None = None
        self._map1: NDArray[np.int16] | None = None
        self._map2: NDArray[np.uint16] | None = None
        self._new_camera_matrix: NDArray[np.float64] | None = None
        self._initialized_size: tuple[int, int] | None = None

        if config.calibration_file is not None:
            calib_path = Path(config.calibration_file)
            if not calib_path.exists():
                raise FileNotFoundError(f"Calibration file not found: {calib_path}")
            self._calibration = CameraCalibration.load(calib_path)
            self._mode = CalibrationMode.CALIBRATED_REMAP
            logger.info("Loaded calibration parameters from %s", calib_path)
        else:
            if not config.allow_uncalibrated:
                raise ValueError("Calibration file is required when allow_uncalibrated=False.")
            self._mode = CalibrationMode.RAW_UNCALIBRATED
            logger.warning(
                "Running in RAW_UNCALIBRATED mode (no lens distortion correction applied)."
            )

    @property
    def mode(self) -> CalibrationMode:
        return self._mode

    @property
    def calibration(self) -> CameraCalibration | None:
        return self._calibration

    @property
    def focal_length_px(self) -> float | None:
        if self._new_camera_matrix is not None:
            return 0.5 * (
                float(self._new_camera_matrix[0, 0]) + float(self._new_camera_matrix[1, 1])
            )
        if self._calibration is not None:
            return self._calibration.focal_length_px
        return None

    def _prepare_maps(self, width: int, height: int) -> None:
        assert self._calibration is not None
        k_mat = self._calibration.camera_matrix.copy()
        cal_w, cal_h = self._calibration.image_size

        # Scale intrinsics proportionally if runtime resolution differs from calibration resolution
        if (width, height) != (cal_w, cal_h):
            sx = width / cal_w
            sy = height / cal_h
            k_mat[0, 0] *= sx
            k_mat[0, 2] *= sx
            k_mat[1, 1] *= sy
            k_mat[1, 2] *= sy
            logger.warning(
                "Frame resolution %s differs from calibration %s; scaled camera matrix K.",
                (width, height),
                (cal_w, cal_h),
            )

        new_k, _ = cv2.getOptimalNewCameraMatrix(
            k_mat,
            self._calibration.dist_coeffs,
            (width, height),
            self._config.alpha,
            (width, height),
        )
        # CV_16SC2 fixed-point maps execute significantly faster in cv2.remap than CV_32FC1
        map1, map2 = cv2.initUndistortRectifyMap(
            k_mat,
            self._calibration.dist_coeffs,
            None,
            new_k,
            (width, height),
            cv2.CV_16SC2,
        )
        self._new_camera_matrix = new_k
        self._map1 = map1
        self._map2 = map2
        self._initialized_size = (width, height)
        logger.info("Precomputed undistortion remap LUTs for %dx%d", width, height)

    def undistort(self, frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
        if self._mode == CalibrationMode.RAW_UNCALIBRATED or self._calibration is None:
            return frame

        h, w = frame.shape[:2]
        if self._initialized_size != (w, h):
            self._prepare_maps(w, h)

        assert self._map1 is not None and self._map2 is not None
        return cv2.remap(frame, self._map1, self._map2, interpolation=cv2.INTER_LINEAR)