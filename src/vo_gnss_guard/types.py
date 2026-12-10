from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class FrameStatus(StrEnum):
    OK = "OK"
    INITIALIZED = "INITIALIZED"
    DEGRADED_BLUR = "DEGRADED_BLUR"
    LOW_FEATURES = "LOW_FEATURES"
    RANSAC_FAILED = "RANSAC_FAILED"


class CalibrationMode(StrEnum):
    CALIBRATED_REMAP = "CALIBRATED_REMAP"
    RAW_UNCALIBRATED = "RAW_UNCALIBRATED"


@dataclass(slots=True)
class QualityReport:
    blur_score: float
    brightness_mean: float
    contrast_std: float
    clahe_applied: bool
    is_critically_blurred: bool
    is_low_contrast: bool
    is_low_light: bool


@dataclass(slots=True)
class MotionEstimate:
    valid: bool
    status: FrameStatus
    dx_body_m: float = 0.0
    dy_body_m: float = 0.0
    dyaw_rad: float = 0.0
    scale: float = 1.0
    tracked_count: int = 0
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    tx_px: float = 0.0
    ty_px: float = 0.0


@dataclass(slots=True)
class Pose2D:
    x_m: float = 0.0          # East (Right at yaw=0)
    y_m: float = 0.0          # North (Forward at yaw=0)
    yaw_rad: float = 0.0      # Counter-clockwise heading in radians
    total_distance_m: float = 0.0


@dataclass(slots=True)
class StageTimingsMs:
    capture_preprocess_ms: float = 0.0
    optical_flow_ms: float = 0.0
    ransac_pose_ms: float = 0.0
    render_export_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return (
            self.capture_preprocess_ms
            + self.optical_flow_ms
            + self.ransac_pose_ms
            + self.render_export_ms
        )


@dataclass(slots=True)
class FrameTelemetry:
    frame_idx: int
    timestamp_s: float
    status: FrameStatus
    calibration_mode: CalibrationMode
    pose_x_m: float
    pose_y_m: float
    pose_yaw_deg: float
    total_distance_m: float
    dx_body_m: float
    dy_body_m: float
    dyaw_deg: float
    blur_score: float
    brightness_mean: float
    contrast_std: float
    clahe_applied: bool
    tracked_count: int
    inlier_count: int
    inlier_ratio: float
    capture_preprocess_ms: float
    optical_flow_ms: float
    ransac_pose_ms: float
    render_export_ms: float
    total_ms: float


@dataclass(slots=True)
class RunSummary:
    total_frames: int
    valid_motion_frames: int
    degraded_blur_frames: int
    failed_tracking_frames: int
    calibration_mode: str
    motion_model: str
    effective_meters_per_pixel: float
    fps_mean: float
    latency_stats_ms: dict[str, dict[str, float]] = field(default_factory=dict)
    mean_inlier_ratio: float = 0.0
    clahe_activation_rate: float = 0.0
    final_pose_x_m: float = 0.0
    final_pose_y_m: float = 0.0
    final_yaw_deg: float = 0.0
    total_distance_m: float = 0.0
    closure_drift_m: float | None = None
    closure_drift_pct: float | None = None