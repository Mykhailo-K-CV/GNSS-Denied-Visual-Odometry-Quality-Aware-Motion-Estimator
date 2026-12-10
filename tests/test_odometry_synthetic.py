from __future__ import annotations

import math

import cv2
import numpy as np

from vo_gnss_guard.benchmark.experiments import generate_textured_world
from vo_gnss_guard.config import OdometryConfig
from vo_gnss_guard.odometry.estimator import VisualOdometryEstimator
from vo_gnss_guard.types import FrameStatus


def _warp_centered(
    gray: np.ndarray, tx_px: float, ty_px: float, rot_cw_image_deg: float
) -> np.ndarray:
    """Applies known feature translation (tx, ty) and rotation around image center."""
    h, w = gray.shape[:2]
    cx, cy = w * 0.5, h * 0.5
    # OpenCV getRotationMatrix2D uses CCW positive in math coords => negative for CW in Y-down image
    mat = cv2.getRotationMatrix2D((cx, cy), -rot_cw_image_deg, 1.0)
    mat[0, 2] += tx_px
    mat[1, 2] += ty_px
    return cv2.warpAffine(gray, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_ransac_recovers_shift_and_rotation_with_30pct_outliers() -> None:
    world = generate_textured_world(800, 600, seed=99)
    gray1 = cv2.cvtColor(world[60:540, 80:720], cv2.COLOR_BGR2GRAY)

    true_tx_px = -10.5   # Features move left -> camera moves right (+10.5 px)
    true_ty_px = 7.2     # Features move down -> camera moves forward (+7.2 px)
    true_dyaw_deg = 3.5  # Features rotate CW in Y-down -> camera yaws CCW (+3.5 deg)

    gray2 = _warp_centered(gray1, tx_px=true_tx_px, ty_px=true_ty_px, rot_cw_image_deg=true_dyaw_deg)

    # Inject a large moving outlier block (~30% of image area) with coherent opposing motion
    # within PyrLK capture range so outlier tracks reach RANSAC instead of failing FB check
    outlier_patch = cv2.cvtColor(generate_textured_world(380, 240, seed=123), cv2.COLOR_BGR2GRAY)

    gray1_out = gray1.copy()
    gray2_out = gray2.copy()
    gray1_out[20:260, 20:400] = outlier_patch
    # Move outlier block strongly in the opposite direction (+18 px right, -12 px up)
    gray2_out[8:248, 38:418] = outlier_patch

    mpp = 0.1
    estimator = VisualOdometryEstimator(
        OdometryConfig(motion_model="affine_partial", meters_per_pixel=mpp, min_inlier_ratio=0.25)
    )
    estimator.reset_reference(gray1_out)
    flow = estimator.track_optical_flow(gray2_out)
    result = estimator.estimate_pose_from_flow(gray2_out, flow)

    assert result.valid is True
    assert result.status == FrameStatus.OK
    # Verify RANSAC actually rejected outlier tracks
    assert result.inlier_ratio < 0.85

    expected_dx_m = -true_tx_px * mpp
    expected_dy_m = true_ty_px * mpp
    assert math.isclose(result.dx_body_m, expected_dx_m, abs_tol=0.06)
    assert math.isclose(result.dy_body_m, expected_dy_m, abs_tol=0.06)
    assert math.isclose(math.degrees(result.dyaw_rad), true_dyaw_deg, abs_tol=0.35)


def test_homography_model_recovers_pure_translation() -> None:
    world = generate_textured_world(800, 600, seed=11)
    gray1 = cv2.cvtColor(world[60:540, 80:720], cv2.COLOR_BGR2GRAY)
    gray2 = _warp_centered(gray1, tx_px=6.0, ty_px=-4.0, rot_cw_image_deg=0.0)

    estimator = VisualOdometryEstimator(
        OdometryConfig(motion_model="homography", meters_per_pixel=1.0)
    )
    estimator.reset_reference(gray1)
    flow = estimator.track_optical_flow(gray2)
    res = estimator.estimate_pose_from_flow(gray2, flow)

    assert res.valid is True
    assert math.isclose(res.dx_body_m, -6.0, abs_tol=0.4)
    assert math.isclose(res.dy_body_m, -4.0, abs_tol=0.4)