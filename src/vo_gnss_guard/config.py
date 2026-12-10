from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class CalibrationConfig(BaseModel):
    calibration_file: Path | None = None
    alpha: float = Field(default=0.0, ge=0.0, le=1.0)
    allow_uncalibrated: bool = True


class QualityGateConfig(BaseModel):
    blur_threshold: float = Field(default=45.0, ge=0.0)
    low_contrast_std: float = Field(default=32.0, ge=0.0)
    low_brightness_mean: float = Field(default=65.0, ge=0.0, le=255.0)
    high_brightness_mean: float = Field(default=205.0, ge=0.0, le=255.0)
    clahe_clip_limit: float = Field(default=2.5, gt=0.0)
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    force_clahe: bool = False
    skip_critically_blurred: bool = True


class OdometryConfig(BaseModel):
    motion_model: Literal["affine_partial", "homography"] = "affine_partial"
    max_features: int = Field(default=240, ge=16)
    grid_rows: int = Field(default=4, ge=1)
    grid_cols: int = Field(default=4, ge=1)
    min_feature_distance: int = Field(default=15, ge=3)
    shi_tomasi_quality: float = Field(default=0.01, gt=0.0, lt=1.0)
    replenish_threshold_ratio: float = Field(default=0.65, gt=0.1, le=1.0)
    lk_win_size: tuple[int, int] = (21, 21)
    lk_max_level: int = Field(default=3, ge=0)
    fb_error_threshold_px: float = Field(default=1.5, gt=0.0)
    ransac_reproj_threshold: float = Field(default=2.5, gt=0.0)
    ransac_confidence: float = Field(default=0.99, gt=0.5, lt=1.0)
    ransac_max_iters: int = Field(default=2000, ge=100)
    min_inliers: int = Field(default=12, ge=4)
    min_inlier_ratio: float = Field(default=0.30, ge=0.0, le=1.0)
    meters_per_pixel: float = Field(default=0.05, gt=0.0)
    altitude_m: float | None = Field(default=None, gt=0.0)


class OutputConfig(BaseModel):
    save_video: bool = True
    render_hud: bool = True
    show_live: bool = False
    window_name: str = "VO-GNSS-Guard Live HUD"
    max_display_width: int = Field(default=1440, ge=320)
    max_display_height: int = Field(default=860, ge=240)
    snapshot_interval: int | None = Field(default=None, ge=1)
    snapshot_on_events: bool = False
    snapshot_format: Literal["png", "jpg"] = "png"
    output_dir: Path = Path("outputs/run_default")
    export_csv: bool = True
    export_json: bool = True


class PipelineConfig(BaseModel):
    calibration: CalibrationConfig = Field(default_factory=CalibrationConfig)
    quality_gate: QualityGateConfig = Field(default_factory=QualityGateConfig)
    odometry: OdometryConfig = Field(default_factory=OdometryConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: Path) -> PipelineConfig:
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.model_validate(raw)