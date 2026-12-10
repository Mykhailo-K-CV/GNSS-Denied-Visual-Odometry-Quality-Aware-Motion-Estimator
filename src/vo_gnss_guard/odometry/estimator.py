from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.config import OdometryConfig
from vo_gnss_guard.types import FrameStatus, MotionEstimate, Pose2D

from .features import GridFeatureExtractor


@dataclass(slots=True)
class FlowTrackingResult:
    prev_pts: NDArray[np.float32]   # (N, 2)
    curr_pts: NDArray[np.float32]   # (N, 2)


@dataclass(slots=True)
class TrackingDebugData:
    prev_pts: NDArray[np.float32]
    curr_pts: NDArray[np.float32]
    inlier_mask: NDArray[np.bool_]


class VisualOdometryEstimator:
    """
    2D Visual Odometry using Grid Shi-Tomasi + PyrLK (with FB check) + RANSAC.

    Coordinate conventions:
      - Image frame: +u right, +v down, centered at (cx, cy).
      - Body 2D frame: +x_body right (-tx_px), +y_body forward (+ty_px).
      - World 2D frame (ENU): +X East, +Y North, +yaw counter-clockwise (0 = facing North).
    """

    def __init__(
        self,
        config: OdometryConfig,
        meters_per_pixel: float | None = None,
    ) -> None:
        self._config = config
        self._extractor = GridFeatureExtractor(config)
        self._meters_per_pixel = meters_per_pixel or config.meters_per_pixel

        self._prev_gray: NDArray[np.uint8] | None = None
        self._prev_pts: NDArray[np.float32] = np.empty((0, 1, 2), dtype=np.float32)
        self._pose = Pose2D()
        self._last_debug: TrackingDebugData | None = None

        self._lk_params = {
            "winSize": config.lk_win_size,
            "maxLevel": config.lk_max_level,
            "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        }

    @property
    def pose(self) -> Pose2D:
        return self._pose

    @property
    def meters_per_pixel(self) -> float:
        return self._meters_per_pixel

    @property
    def last_debug(self) -> TrackingDebugData | None:
        return self._last_debug

    def reset_reference(self, gray: NDArray[np.uint8]) -> None:
        """Initialize or reset keypoint tracking reference without altering current pose."""
        self._prev_gray = gray.copy()
        self._prev_pts = self._extractor.extract(gray)
        self._last_debug = None

    def track_optical_flow(self, curr_gray: NDArray[np.uint8]) -> FlowTrackingResult | None:
        """Stage 1: PyrLK optical flow with forward-backward consistency check."""
        if self._prev_gray is None:
            self.reset_reference(curr_gray)
            return None

        min_replenish = int(self._config.max_features * self._config.replenish_threshold_ratio)
        if len(self._prev_pts) < min_replenish:
            self._prev_pts = self._extractor.extract(self._prev_gray, self._prev_pts)

        if len(self._prev_pts) < self._config.min_inliers:
            self.reset_reference(curr_gray)
            return FlowTrackingResult(
                prev_pts=np.empty((0, 2), dtype=np.float32),
                curr_pts=np.empty((0, 2), dtype=np.float32),
            )

        curr_pts, status_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_gray, self._prev_pts, None, **self._lk_params
        )
        if curr_pts is None or status_fwd is None:
            return FlowTrackingResult(
                prev_pts=np.empty((0, 2), dtype=np.float32),
                curr_pts=np.empty((0, 2), dtype=np.float32),
            )

        # Forward-backward check removes drifting/occluded tracks before RANSAC
        back_pts, status_bwd, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, self._prev_gray, curr_pts, None, **self._lk_params
        )

        h, w = curr_gray.shape[:2]
        fwd_ok = status_fwd.reshape(-1) == 1
        bwd_ok = (status_bwd.reshape(-1) == 1) if status_bwd is not None else np.ones_like(fwd_ok)

        p0 = self._prev_pts.reshape(-1, 2)
        p1 = curr_pts.reshape(-1, 2)
        in_bounds = (
            (p1[:, 0] >= 0.0) & (p1[:, 0] < float(w)) & (p1[:, 1] >= 0.0) & (p1[:, 1] < float(h))
        )

        if back_pts is not None:
            fb_err = np.linalg.norm(p0 - back_pts.reshape(-1, 2), axis=1)
            fb_ok = fb_err <= self._config.fb_error_threshold_px
        else:
            fb_ok = np.ones_like(fwd_ok)

        valid_mask = fwd_ok & bwd_ok & in_bounds & fb_ok
        return FlowTrackingResult(
            prev_pts=p0[valid_mask].astype(np.float32),
            curr_pts=p1[valid_mask].astype(np.float32),
        )

    def estimate_pose_from_flow(
        self,
        curr_gray: NDArray[np.uint8],
        flow: FlowTrackingResult | None,
    ) -> MotionEstimate:
        """Stage 2: Robust RANSAC geometric estimation and 2D pose integration."""
        if flow is None:
            return MotionEstimate(
                valid=False,
                status=FrameStatus.INITIALIZED,
                tracked_count=len(self._prev_pts),
            )

        tracked_count = len(flow.prev_pts)
        if tracked_count < self._config.min_inliers:
            self.reset_reference(curr_gray)
            return MotionEstimate(
                valid=False,
                status=FrameStatus.LOW_FEATURES,
                tracked_count=tracked_count,
            )

        h, w = curr_gray.shape[:2]
        center = np.array([w * 0.5, h * 0.5], dtype=np.float32)

        # Center coordinates so rotation around optical axis does not induce spurious translation
        p0_c = flow.prev_pts - center
        p1_c = flow.curr_pts - center

        tx_px, ty_px, dyaw_rad, scale, inlier_mask = self._solve_ransac(p0_c, p1_c)
        if inlier_mask is None:
            self.reset_reference(curr_gray)
            return MotionEstimate(
                valid=False,
                status=FrameStatus.RANSAC_FAILED,
                tracked_count=tracked_count,
            )

        inlier_count = int(np.sum(inlier_mask))
        inlier_ratio = inlier_count / float(tracked_count)

        self._last_debug = TrackingDebugData(
            prev_pts=flow.prev_pts,
            curr_pts=flow.curr_pts,
            inlier_mask=inlier_mask,
        )

        if inlier_count < self._config.min_inliers or inlier_ratio < self._config.min_inlier_ratio:
            self.reset_reference(curr_gray)
            return MotionEstimate(
                valid=False,
                status=FrameStatus.RANSAC_FAILED,
                tracked_count=tracked_count,
                inlier_count=inlier_count,
                inlier_ratio=inlier_ratio,
            )

        # Convert optical-center feature displacement to camera body displacement
        dx_body_m = -tx_px * self._meters_per_pixel
        dy_body_m = ty_px * self._meters_per_pixel

        # Integrate into ENU world coordinates using midpoint yaw for reduced discretization drift
        mid_yaw = self._pose.yaw_rad + 0.5 * dyaw_rad
        cos_y = math.cos(mid_yaw)
        sin_y = math.sin(mid_yaw)

        dx_world = cos_y * dx_body_m - sin_y * dy_body_m
        dy_world = sin_y * dx_body_m + cos_y * dy_body_m

        self._pose.x_m += dx_world
        self._pose.y_m += dy_world
        self._pose.yaw_rad = _wrap_angle(self._pose.yaw_rad + dyaw_rad)
        self._pose.total_distance_m += math.hypot(dx_world, dy_world)

        # Keep only RANSAC inliers as active tracks for the next frame
        self._prev_gray = curr_gray.copy()
        self._prev_pts = flow.curr_pts[inlier_mask].reshape(-1, 1, 2).astype(np.float32)

        return MotionEstimate(
            valid=True,
            status=FrameStatus.OK,
            dx_body_m=dx_body_m,
            dy_body_m=dy_body_m,
            dyaw_rad=dyaw_rad,
            scale=scale,
            tracked_count=tracked_count,
            inlier_count=inlier_count,
            inlier_ratio=inlier_ratio,
            tx_px=tx_px,
            ty_px=ty_px,
        )

    def _solve_ransac(
        self,
        p0_c: NDArray[np.float32],
        p1_c: NDArray[np.float32],
    ) -> tuple[float, float, float, float, NDArray[np.bool_] | None]:
        if self._config.motion_model == "affine_partial":
            mat, inliers = cv2.estimateAffinePartial2D(
                p0_c,
                p1_c,
                method=cv2.RANSAC,
                ransacReprojThreshold=self._config.ransac_reproj_threshold,
                maxIters=self._config.ransac_max_iters,
                confidence=self._config.ransac_confidence,
            )
            if mat is None or inliers is None:
                return 0.0, 0.0, 0.0, 1.0, None

            tx_px = float(mat[0, 2])
            ty_px = float(mat[1, 2])
            dyaw_rad = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
            scale = math.hypot(float(mat[0, 0]), float(mat[1, 0]))
            return tx_px, ty_px, dyaw_rad, scale, inliers.reshape(-1).astype(bool)

        # Homography (8 DoF) for planar scenes with perspective tilt
        h_mat, inliers = cv2.findHomography(
            p0_c,
            p1_c,
            method=cv2.RANSAC,
            ransacReprojThreshold=self._config.ransac_reproj_threshold,
            maxIters=self._config.ransac_max_iters,
            confidence=self._config.ransac_confidence,
        )
        if h_mat is None or inliers is None or abs(float(h_mat[2, 2])) < 1e-9:
            return 0.0, 0.0, 0.0, 1.0, None

        h_norm = h_mat / h_mat[2, 2]
        tx_px = float(h_norm[0, 2])
        ty_px = float(h_norm[1, 2])

        # Polar decomposition of upper-left 2x2 Jacobian at image center
        u_mat, singular_vals, vt_mat = np.linalg.svd(h_norm[:2, :2])
        rot = u_mat @ vt_mat
        if np.linalg.det(rot) < 0:
            u_mat[:, -1] *= -1.0
            rot = u_mat @ vt_mat

        dyaw_rad = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        scale = float(np.mean(singular_vals))
        return tx_px, ty_px, dyaw_rad, scale, inliers.reshape(-1).astype(bool)


def _wrap_angle(angle_rad: float) -> float:
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi