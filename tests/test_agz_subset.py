from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from vo_gnss_guard.calibration.calibrator import CameraCalibration, calibrate_from_chessboard
from vo_gnss_guard.calibration.undistorter import FrameUndistorter
from vo_gnss_guard.config import CalibrationConfig, PipelineConfig
from vo_gnss_guard.pipeline import VisualOdometryPipeline
from vo_gnss_guard.types import CalibrationMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGZ_DIR = PROJECT_ROOT / "data" / "ex_1" / "AGZ_subset"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

pytestmark = pytest.mark.skipif(
    not AGZ_DIR.exists(),
    reason=f"Local AGZ_subset dataset not found at {AGZ_DIR}",
)


def _assemble_frames_to_video(
    images_dir: Path,
    out_video: Path,
    fps: float = 30.0,
    max_frames: int = 60,
) -> tuple[int, tuple[int, int]]:
    frame_paths = sorted(images_dir.glob("*.jpg"))[:max_frames]
    if not frame_paths:
        raise FileNotFoundError(f"No JPEG frames found in {images_dir}")

    first = cv2.imread(str(frame_paths[0]))
    if first is None:
        raise RuntimeError(f"Failed to read first frame: {frame_paths[0]}")
    h, w = first.shape[:2]

    out_video.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter for {out_video}")

    written = 0
    try:
        for path in frame_paths:
            img = cv2.imread(str(path))
            if img is None:
                continue
            writer.write(img)
            written += 1
    finally:
        writer.release()

    return written, (w, h)


def test_agz_npz_calibration_conversion_and_undistort(tmp_path: Path) -> None:
    sample_img = cv2.imread(str(AGZ_DIR / "MAV Images" / "00001.jpg"))
    assert sample_img is not None
    h, w = sample_img.shape[:2]
    assert (w, h) == (1920, 1080)

    calib = CameraCalibration.from_npz(AGZ_DIR / "calibration_data.npz", image_size=(w, h))
    calib_yaml = tmp_path / "agz_calib.yaml"
    calib.save(calib_yaml)

    reloaded = CameraCalibration.load(calib_yaml)
    assert reloaded.image_size == (1920, 1080)
    assert np.allclose(reloaded.camera_matrix, calib.camera_matrix)
    assert np.allclose(reloaded.dist_coeffs, calib.dist_coeffs)
    assert 850.0 < reloaded.focal_length_px < 950.0

    undistorter = FrameUndistorter(CalibrationConfig(calibration_file=calib_yaml, alpha=0.0))
    assert undistorter.mode == CalibrationMode.CALIBRATED_REMAP

    undistorted = undistorter.undistort(sample_img)
    assert undistorted.shape == sample_img.shape
    black_ratio = float(np.mean(np.all(undistorted == 0, axis=2)))
    assert black_ratio < 0.01


def test_agz_chessboard_calibration_consistency(tmp_path: Path) -> None:
    calib_cb = calibrate_from_chessboard(
        AGZ_DIR / "MAV Images Calib",
        pattern_size=(8, 6),
        square_size_m=0.025,
    )
    assert calib_cb.image_size == (1920, 1080)
    assert calib_cb.reprojection_error is not None
    assert calib_cb.reprojection_error < 1.0

    out_yaml = tmp_path / "chessboard_calib.yaml"
    calib_cb.save(out_yaml)
    reloaded = CameraCalibration.load(out_yaml)
    assert reloaded.image_size == (1920, 1080)

    calib_npz = CameraCalibration.from_npz(
        AGZ_DIR / "calibration_data.npz", image_size=(1920, 1080)
    )
    # Recomputed chessboard calibration should closely agree with bundled calibration_data.npz
    assert abs(calib_cb.focal_length_px - calib_npz.focal_length_px) / calib_npz.focal_length_px < 0.08
    assert abs(float(calib_cb.camera_matrix[0, 2] - calib_npz.camera_matrix[0, 2])) < 15.0
    assert abs(float(calib_cb.camera_matrix[1, 2] - calib_npz.camera_matrix[1, 2])) < 15.0
    assert float(calib_cb.dist_coeffs[0, 0]) < -0.1


def test_agz_subset_pipeline_end_to_end(tmp_path: Path) -> None:
    video_path = tmp_path / "agz_mav_60.mp4"
    written, img_size = _assemble_frames_to_video(
        AGZ_DIR / "MAV Images",
        video_path,
        fps=30.0,
        max_frames=60,
    )
    assert written == 60
    assert video_path.exists() and video_path.stat().st_size > 0

    calib = CameraCalibration.from_npz(AGZ_DIR / "calibration_data.npz", image_size=img_size)
    calib_yaml = tmp_path / "agz_calib.yaml"
    calib.save(calib_yaml)

    cfg = PipelineConfig.from_yaml(DEFAULT_CONFIG_PATH)
    cfg.calibration.calibration_file = calib_yaml
    cfg.output.output_dir = tmp_path / "run_agz"
    cfg.output.save_video = True
    cfg.output.render_hud = True

    pipeline = VisualOdometryPipeline(cfg)
    summary = pipeline.run_video(video_path)

    assert summary.total_frames == 60
    assert summary.calibration_mode == str(CalibrationMode.CALIBRATED_REMAP)
    assert summary.valid_motion_frames >= 55
    assert summary.degraded_blur_frames == 0
    assert summary.failed_tracking_frames <= 3
    assert summary.mean_inlier_ratio >= 0.70
    assert summary.total_distance_m > 0.0
    assert math.isfinite(summary.final_pose_x_m)
    assert math.isfinite(summary.final_pose_y_m)
    assert math.isfinite(summary.final_yaw_deg)

    out_dir = cfg.output.output_dir
    summary_json = out_dir / "summary.json"
    telemetry_csv = out_dir / "telemetry.csv"
    hud_video = out_dir / "vo_hud.mp4"

    assert summary_json.exists() and summary_json.stat().st_size > 0
    assert telemetry_csv.exists() and telemetry_csv.stat().st_size > 0
    assert hud_video.exists() and hud_video.stat().st_size > 0

    parsed_summary = json.loads(summary_json.read_text(encoding="utf-8"))
    assert parsed_summary["total_frames"] == 60

    with telemetry_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 60
    assert rows[0]["status"] == "INITIALIZED"
