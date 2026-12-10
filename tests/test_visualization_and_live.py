from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from vo_gnss_guard.benchmark.experiments import generate_textured_world
from vo_gnss_guard.cli import app
from vo_gnss_guard.config import PipelineConfig
from vo_gnss_guard.odometry.estimator import TrackingDebugData
from vo_gnss_guard.pipeline import VisualOdometryPipeline
from vo_gnss_guard.types import CalibrationMode, FrameStatus, FrameTelemetry
from vo_gnss_guard.visualization.hud import TrajectoryHUD
from vo_gnss_guard.visualization.viewer import (
    LiveDisplayViewer,
    SnapshotExporter,
    ViewerAction,
    map_key_to_action,
    scale_frame_for_display,
)


def _make_telemetry(
    frame_idx: int = 1,
    status: FrameStatus = FrameStatus.OK,
    pose_x_m: float = 1.5,
    pose_y_m: float = 2.5,
    pose_yaw_deg: float = 12.0,
    total_distance_m: float = 3.0,
    tracked_count: int = 20,
    inlier_count: int = 16,
) -> FrameTelemetry:
    return FrameTelemetry(
        frame_idx=frame_idx,
        timestamp_s=frame_idx / 30.0,
        status=status,
        calibration_mode=CalibrationMode.RAW_UNCALIBRATED,
        pose_x_m=pose_x_m,
        pose_y_m=pose_y_m,
        pose_yaw_deg=pose_yaw_deg,
        total_distance_m=total_distance_m,
        dx_body_m=0.1,
        dy_body_m=0.2,
        dyaw_deg=0.5,
        blur_score=180.0 if status != FrameStatus.DEGRADED_BLUR else 8.0,
        brightness_mean=120.0,
        contrast_std=48.0,
        clahe_applied=False,
        tracked_count=tracked_count,
        inlier_count=inlier_count,
        inlier_ratio=inlier_count / float(tracked_count) if tracked_count else 0.0,
        capture_preprocess_ms=1.2,
        optical_flow_ms=2.3,
        ransac_pose_ms=0.5,
        render_export_ms=0.8,
        total_ms=4.8,
    )


def _make_synthetic_video(
    out_path: Path,
    num_frames: int = 15,
    blur_frame_indices: set[int] | None = None,
) -> Path:
    world = generate_textured_world(900, 700, seed=77)
    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, 30.0, (w, h))
    assert writer.isOpened()

    blur_set = blur_frame_indices or set()
    try:
        for i in range(num_frames):
            x0 = 60 + i * 4
            y0 = 140 - i * 3
            frame = world[y0 : y0 + h, x0 : x0 + w].copy()
            if i in blur_set:
                frame = cv2.GaussianBlur(frame, (41, 41), 15.0)
            writer.write(frame)
    finally:
        writer.release()

    return out_path


def test_hud_render_and_degraded_blur_suppresses_stale_vectors(tmp_path: Path) -> None:
    hud = TrajectoryHUD(map_width=360)
    blank = np.full((480, 640, 3), 30, dtype=np.uint8)

    debug = TrackingDebugData(
        prev_pts=np.array([[300.0, 260.0], [340.0, 260.0]], dtype=np.float32),
        curr_pts=np.array([[320.0, 280.0], [360.0, 280.0]], dtype=np.float32),
        inlier_mask=np.array([True, False], dtype=bool),
    )

    ok_img = hud.render(blank, _make_telemetry(1, FrameStatus.OK), debug)
    assert ok_img.shape == (480, 640 + 360, 3)

    # On OK frame, inlier endpoint (320, 280) should be vividly green (G > R and G > B)
    _b_in, g_in, r_in = [int(v) for v in ok_img[280, 320]]
    assert g_in > 180 and g_in > r_in + 80

    # On OK frame, outlier endpoint (360, 280) should be vividly red (R > G and R > B)
    _b_out, g_out, r_out = [int(v) for v in ok_img[280, 360]]
    assert r_out > 180 and r_out > g_out + 80

    # On DEGRADED_BLUR frame, stale debug vectors MUST NOT be drawn as fresh motion vectors
    blur_img = hud.render(blank, _make_telemetry(2, FrameStatus.DEGRADED_BLUR), debug)
    b_stale, g_stale, r_stale = [int(v) for v in blur_img[280, 320]]
    assert (b_stale, g_stale, r_stale) == (30, 30, 30)

    # Verify convenience save_frame helper
    saved = TrajectoryHUD.save_frame(ok_img, tmp_path / "hud_preview.png")
    assert saved.exists() and saved.stat().st_size > 0


def test_hud_ground_truth_overlay_and_trail_reset() -> None:
    gt = [(0.0, 0.0), (2.0, 0.0), (2.0, 3.0)]
    hud = TrajectoryHUD(map_width=360, ground_truth_trail=gt)
    frame = np.full((480, 640, 3), 25, dtype=np.uint8)

    hud.render(frame, _make_telemetry(0, FrameStatus.INITIALIZED, 0.0, 0.0), None)
    rendered = hud.render(frame, _make_telemetry(1, FrameStatus.OK, 1.5, 2.5), None)
    assert len(hud.trail) == 3

    # Ground-truth overlay draws magenta/purple pixels (B>150, R>150, G<150) inside right panel
    map_panel = rendered[:, 640:]
    gt_mask = (map_panel[:, :, 0] > 150) & (map_panel[:, :, 2] > 150) & (map_panel[:, :, 1] < 150)
    assert int(np.sum(gt_mask)) > 20

    # Reset HUD visual trail without touching external odometry
    hud.reset_trail(origin=(1.5, 2.5))
    assert hud.trail == [(1.5, 2.5)]
    assert hud.trail_reset_count == 1


def test_scale_frame_for_display_preserves_aspect_ratio() -> None:
    large = np.zeros((1080, 2300, 3), dtype=np.uint8)
    scaled = scale_frame_for_display(large, max_width=1440, max_height=860)
    sh, sw = scaled.shape[:2]
    assert sw <= 1440 and sh <= 860
    assert abs((sw / sh) - (2300 / 1080)) < 0.01

    small = np.zeros((480, 640, 3), dtype=np.uint8)
    untouched = scale_frame_for_display(small, max_width=1440, max_height=860)
    assert untouched.shape == small.shape


def test_key_mapping_and_snapshot_exporter(tmp_path: Path) -> None:
    assert map_key_to_action(ord("q")) == ViewerAction.QUIT
    assert map_key_to_action(27) == ViewerAction.QUIT
    assert map_key_to_action(32) == ViewerAction.TOGGLE_PAUSE
    assert map_key_to_action(ord("s")) == ViewerAction.SAVE_SNAPSHOT
    assert map_key_to_action(ord("p")) == ViewerAction.SAVE_SNAPSHOT
    assert map_key_to_action(ord("r")) == ViewerAction.RESET_TRAIL
    assert map_key_to_action(-1) == ViewerAction.CONTINUE

    exporter = SnapshotExporter(
        output_dir=tmp_path,
        fmt="png",
        interval=5,
        on_events=True,
    )
    img = np.full((120, 160, 3), 100, dtype=np.uint8)

    # Manual snapshot collision-free naming
    p1 = exporter.save_snapshot(img, frame_idx=3, tag="manual")
    p2 = exporter.save_snapshot(img, frame_idx=3, tag="manual")
    assert p1 != p2
    assert p1.exists() and p2.exists()
    assert p1.parent == tmp_path / "snapshots"

    # JPG export support
    p_jpg = exporter.save_snapshot(img, frame_idx=4, tag="custom", fmt="jpg")
    assert p_jpg.suffix == ".jpg" and p_jpg.exists()

    # Auto-export on interval and critical events
    assert exporter.maybe_export(img, _make_telemetry(1, FrameStatus.OK)) is None
    p_kf = exporter.maybe_export(img, _make_telemetry(5, FrameStatus.OK))
    assert p_kf is not None and "keyframe" in p_kf.name

    p_blur = exporter.maybe_export(img, _make_telemetry(6, FrameStatus.DEGRADED_BLUR))
    assert p_blur is not None and "degraded_blur" in p_blur.name

    p_ransac = exporter.maybe_export(img, _make_telemetry(7, FrameStatus.RANSAC_FAILED))
    assert p_ransac is not None and "ransac_failed" in p_ransac.name


def test_live_viewer_headless_fallback_does_not_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    video_path = _make_synthetic_video(tmp_path / "synth.mp4", num_frames=10)

    def _broken_imshow(*_args: Any, **_kwargs: Any) -> None:
        raise cv2.error("The function is not implemented / cannot connect to X server")

    monkeypatch.setattr(cv2, "imshow", _broken_imshow)

    cfg = PipelineConfig()
    cfg.output.output_dir = tmp_path / "out_headless"
    cfg.output.show_live = True
    cfg.output.save_video = True
    cfg.output.render_hud = True

    with caplog.at_level(logging.WARNING):
        pipeline = VisualOdometryPipeline(cfg)
        summary = pipeline.run_video(video_path)

    assert summary.total_frames == 10
    assert any("headless" in rec.message.lower() for rec in caplog.records)
    assert (cfg.output.output_dir / "summary.json").exists()
    assert (cfg.output.output_dir / "telemetry.csv").exists()
    assert (cfg.output.output_dir / "vo_hud.mp4").exists()


def test_live_viewer_keyboard_controls_pause_snapshot_reset_and_early_quit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_path = _make_synthetic_video(tmp_path / "interactive.mp4", num_frames=18)

    shown_shapes: list[tuple[int, int]] = []
    wait_delays: list[int] = []
    destroy_calls: list[int] = []

    # Scripted key sequence:
    # frame 0: continue
    # frame 1: 's' (manual snapshot)
    # frame 2: 'r' (reset HUD trail)
    # frame 3: SPACE (pause) -> -1 (idle poll) -> 'p' (snapshot while paused) -> SPACE (resume)
    # frame 4: 'q' (early clean quit)
    key_script = iter([-1, ord("s"), ord("r"), 32, -1, ord("p"), 32, ord("q")])

    def _mock_imshow(_win: str, img: np.ndarray) -> None:
        shown_shapes.append((img.shape[1], img.shape[0]))

    def _mock_wait_key(delay: int = 0) -> int:
        wait_delays.append(delay)
        return next(key_script, -1)

    def _mock_destroy() -> None:
        destroy_calls.append(1)

    monkeypatch.setattr(cv2, "imshow", _mock_imshow)
    monkeypatch.setattr(cv2, "waitKey", _mock_wait_key)
    monkeypatch.setattr(cv2, "destroyAllWindows", _mock_destroy)

    cfg = PipelineConfig()
    cfg.output.output_dir = tmp_path / "out_interactive"
    cfg.output.show_live = True
    cfg.output.max_display_width = 720
    cfg.output.max_display_height = 500
    cfg.output.save_video = True
    cfg.output.render_hud = True

    pipeline = VisualOdometryPipeline(cfg)
    summary = pipeline.run_video(video_path)

    # Stopped cleanly at frame 4 (5 frames total, well before 18)
    assert summary.total_frames == 5
    assert len(destroy_calls) == 1

    # Display scaling enforced on every shown frame
    assert shown_shapes
    assert all(w <= 720 and h <= 500 for w, h in shown_shapes)

    # Pause polling used gentle waitKey (>= 20ms) so CPU is not burned
    assert any(d >= 20 for d in wait_delays)

    # Manual snapshots saved by 's' and 'p'
    snaps = pipeline.snapshot_exporter.saved_paths
    assert len(snaps) == 2
    assert all(p.exists() and p.suffix == ".png" for p in snaps)

    # HUD trail reset recorded without resetting odometry distance
    assert pipeline.hud.trail_reset_count == 1
    assert summary.total_distance_m > 0.0

    # Telemetry and summary exported even after early quit
    summary_json = cfg.output.output_dir / "summary.json"
    telemetry_csv = cfg.output.output_dir / "telemetry.csv"
    assert summary_json.exists() and telemetry_csv.exists()
    parsed = json.loads(summary_json.read_text(encoding="utf-8"))
    assert parsed["total_frames"] == 5
    with telemetry_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5


def test_cli_run_show_headless_no_video_and_auto_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_path = _make_synthetic_video(
        tmp_path / "cli_events.mp4",
        num_frames=8,
        blur_frame_indices={4},
    )

    def _broken_imshow(*_args: Any, **_kwargs: Any) -> None:
        raise cv2.error("No display available")

    monkeypatch.setattr(cv2, "imshow", _broken_imshow)

    out_dir = tmp_path / "cli_out"
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "run",
            "--video",
            str(video_path),
            "--output-dir",
            str(out_dir),
            "--show",
            "--no-video",
            "--snapshot-interval",
            "5",
            "--snapshot-on-events",
        ],
    )

    assert result.exit_code == 0, result.output
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "telemetry.csv").exists()
    # --no-video disables vo_hud.mp4 writing while --show keeps HUD rendering active
    assert not (out_dir / "vo_hud.mp4").exists()

    snap_files = sorted((out_dir / "snapshots").glob("*.png"))
    # Frame 0 (interval), frame 4 (DEGRADED_BLUR event), frame 5 (interval)
    assert len(snap_files) >= 3
    assert any("degraded_blur" in p.name for p in snap_files)


def test_live_display_viewer_context_manager_closes_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destroyed = False

    def _mock_imshow(_win: str, _img: np.ndarray) -> None:
        return None

    def _mock_wait(_delay: int = 0) -> int:
        return 27  # ESC

    def _mock_destroy() -> None:
        nonlocal destroyed
        destroyed = True

    monkeypatch.setattr(cv2, "imshow", _mock_imshow)
    monkeypatch.setattr(cv2, "waitKey", _mock_wait)
    monkeypatch.setattr(cv2, "destroyAllWindows", _mock_destroy)

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    with LiveDisplayViewer(enabled=True) as viewer:
        action = viewer.display_frame(frame)
        assert action == ViewerAction.QUIT

    assert destroyed is True
