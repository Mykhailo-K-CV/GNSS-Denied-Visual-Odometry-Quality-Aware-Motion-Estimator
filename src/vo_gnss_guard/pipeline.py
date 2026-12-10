from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.calibration.undistorter import FrameUndistorter
from vo_gnss_guard.config import PipelineConfig
from vo_gnss_guard.metrics.exporter import MetricsExporter
from vo_gnss_guard.metrics.profiler import LatencyProfiler, StageTimer
from vo_gnss_guard.odometry.estimator import TrackingDebugData, VisualOdometryEstimator
from vo_gnss_guard.preprocessing.quality_gate import QualityGate
from vo_gnss_guard.types import (
    FrameStatus,
    FrameTelemetry,
    MotionEstimate,
    RunSummary,
    StageTimingsMs,
)
from vo_gnss_guard.visualization.hud import TrajectoryHUD
from vo_gnss_guard.visualization.viewer import LiveDisplayViewer, SnapshotExporter, ViewerAction

logger = logging.getLogger(__name__)


class VisualOdometryPipeline:
    """End-to-end GNSS-denied visual odometry pipeline with profiling, live HUD, and export."""

    def __init__(
        self,
        config: PipelineConfig,
        ground_truth_trail: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        self._config = config
        self._undistorter = FrameUndistorter(config.calibration)
        self._quality_gate = QualityGate(config.quality_gate)

        effective_mpp = self._resolve_meters_per_pixel()
        self._estimator = VisualOdometryEstimator(config.odometry, meters_per_pixel=effective_mpp)
        self._profiler = LatencyProfiler()
        self._hud = TrajectoryHUD(ground_truth_trail=ground_truth_trail)
        self._snapshot_exporter = SnapshotExporter(
            output_dir=config.output.output_dir,
            fmt=config.output.snapshot_format,
            interval=config.output.snapshot_interval,
            on_events=config.output.snapshot_on_events,
        )
        self._telemetry: list[FrameTelemetry] = []
        self._last_undistorted: NDArray[np.uint8] | None = None
        self._last_debug_for_hud: TrackingDebugData | None = None

    @property
    def hud(self) -> TrajectoryHUD:
        return self._hud

    @property
    def snapshot_exporter(self) -> SnapshotExporter:
        return self._snapshot_exporter

    @property
    def telemetry(self) -> list[FrameTelemetry]:
        return list(self._telemetry)

    def _resolve_meters_per_pixel(self) -> float:
        alt = self._config.odometry.altitude_m
        focal = self._undistorter.focal_length_px
        if alt is not None and focal is not None and focal > 0.0:
            gsd = alt / focal
            logger.info(
                "Computed GSD scale from altitude=%.2fm, f=%.1fpx -> %.5f m/px", alt, focal, gsd
            )
            return gsd
        return self._config.odometry.meters_per_pixel

    def process_frame(
        self,
        frame_bgr: NDArray[np.uint8],
        frame_idx: int,
        timestamp_s: float,
        *,
        show_controls: bool = False,
        force_render_hud: bool = False,
    ) -> tuple[FrameTelemetry, NDArray[np.uint8] | None]:
        timings = StageTimingsMs()

        # Stage 1: Undistort + Quality Gate + Adaptive CLAHE
        with StageTimer() as t_pre:
            undistorted = self._undistorter.undistort(frame_bgr)
            gray_proc, quality = self._quality_gate.evaluate_and_enhance(undistorted)
        timings.capture_preprocess_ms = t_pre.elapsed_ms

        # Stage 2 & 3: Optical Flow + RANSAC Pose Estimation
        if quality.is_critically_blurred and self._config.quality_gate.skip_critically_blurred:
            estimate = MotionEstimate(valid=False, status=FrameStatus.DEGRADED_BLUR)
            debug_for_hud: TrackingDebugData | None = None
        else:
            with StageTimer() as t_flow:
                flow = self._estimator.track_optical_flow(gray_proc)
            timings.optical_flow_ms = t_flow.elapsed_ms

            with StageTimer() as t_ransac:
                estimate = self._estimator.estimate_pose_from_flow(gray_proc, flow)
            timings.ransac_pose_ms = t_ransac.elapsed_ms
            debug_for_hud = (
                self._estimator.last_debug
                if estimate.status in (FrameStatus.OK, FrameStatus.RANSAC_FAILED)
                else None
            )

        pose = self._estimator.pose
        telemetry = FrameTelemetry(
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            status=estimate.status,
            calibration_mode=self._undistorter.mode,
            pose_x_m=pose.x_m,
            pose_y_m=pose.y_m,
            pose_yaw_deg=math.degrees(pose.yaw_rad),
            total_distance_m=pose.total_distance_m,
            dx_body_m=estimate.dx_body_m,
            dy_body_m=estimate.dy_body_m,
            dyaw_deg=math.degrees(estimate.dyaw_rad),
            blur_score=quality.blur_score,
            brightness_mean=quality.brightness_mean,
            contrast_std=quality.contrast_std,
            clahe_applied=quality.clahe_applied,
            tracked_count=estimate.tracked_count,
            inlier_count=estimate.inlier_count,
            inlier_ratio=estimate.inlier_ratio,
            capture_preprocess_ms=timings.capture_preprocess_ms,
            optical_flow_ms=timings.optical_flow_ms,
            ransac_pose_ms=timings.ransac_pose_ms,
            render_export_ms=0.0,
            total_ms=timings.total_ms,
        )

        self._last_undistorted = undistorted
        self._last_debug_for_hud = debug_for_hud

        # Stage 4: Optional HUD Visualization + Automatic Event/Interval Snapshot Export
        vis_frame: NDArray[np.uint8] | None = None
        needs_snapshot = (
            self._config.output.snapshot_interval is not None
            or self._config.output.snapshot_on_events
        )
        should_render = (
            self._config.output.render_hud
            or self._config.output.show_live
            or needs_snapshot
            or force_render_hud
        )
        if should_render:
            with StageTimer() as t_render:
                vis_frame = self._hud.render(
                    undistorted,
                    telemetry,
                    debug_for_hud,
                    show_controls=show_controls,
                )
                self._snapshot_exporter.maybe_export(vis_frame, telemetry)
            timings.render_export_ms = t_render.elapsed_ms
            telemetry.render_export_ms = timings.render_export_ms
            telemetry.total_ms = timings.total_ms

        self._profiler.record(timings)
        self._telemetry.append(telemetry)
        return telemetry, vis_frame

    def _rerender_current_hud(
        self,
        telemetry: FrameTelemetry,
        *,
        paused: bool,
        show_controls: bool,
        fallback_frame: NDArray[np.uint8],
    ) -> NDArray[np.uint8]:
        if self._last_undistorted is None:
            return fallback_frame
        return self._hud.render(
            self._last_undistorted,
            telemetry,
            self._last_debug_for_hud,
            paused=paused,
            show_controls=show_controls,
            append_trail=False,
        )

    def _handle_live_interaction(
        self,
        viewer: LiveDisplayViewer,
        vis_frame: NDArray[np.uint8],
        telemetry: FrameTelemetry,
    ) -> bool:
        """Handles live frame display and keyboard shortcuts. Returns True if user quit."""
        if not viewer.is_active:
            return False

        action = viewer.display_frame(vis_frame, wait_ms=1)
        if action == ViewerAction.QUIT:
            logger.info("Live playback stopped by user at frame %d.", telemetry.frame_idx)
            return True

        if action == ViewerAction.SAVE_SNAPSHOT:
            self._snapshot_exporter.save_snapshot(vis_frame, telemetry.frame_idx, tag="manual")
            self._hud.notify("SNAPSHOT SAVED", duration_frames=30)
            return False

        if action == ViewerAction.RESET_TRAIL:
            self._hud.reset_trail(origin=(telemetry.pose_x_m, telemetry.pose_y_m))
            return False

        if action == ViewerAction.TOGGLE_PAUSE:
            logger.info("Live playback paused at frame %d.", telemetry.frame_idx)
            paused_frame = self._rerender_current_hud(
                telemetry, paused=True, show_controls=True, fallback_frame=vis_frame
            )
            while viewer.is_active:
                pause_action = viewer.poll_paused(paused_frame, pause_wait_ms=50)
                if not viewer.is_active:
                    break
                if pause_action == ViewerAction.TOGGLE_PAUSE:
                    logger.info("Live playback resumed at frame %d.", telemetry.frame_idx)
                    break
                if pause_action == ViewerAction.QUIT:
                    logger.info(
                        "Live playback stopped by user while paused at frame %d.",
                        telemetry.frame_idx,
                    )
                    return True
                if pause_action == ViewerAction.SAVE_SNAPSHOT:
                    clean_frame = self._rerender_current_hud(
                        telemetry, paused=False, show_controls=True, fallback_frame=vis_frame
                    )
                    self._snapshot_exporter.save_snapshot(
                        clean_frame, telemetry.frame_idx, tag="manual"
                    )
                    self._hud.notify("SNAPSHOT SAVED", duration_frames=30)
                    paused_frame = self._rerender_current_hud(
                        telemetry, paused=True, show_controls=True, fallback_frame=vis_frame
                    )
                elif pause_action == ViewerAction.RESET_TRAIL:
                    self._hud.reset_trail(origin=(telemetry.pose_x_m, telemetry.pose_y_m))
                    paused_frame = self._rerender_current_hud(
                        telemetry, paused=True, show_controls=True, fallback_frame=vis_frame
                    )

        return False

    def run_video(
        self,
        source: Path | int,
        max_frames: int | None = None,
        closed_loop: bool = False,
        show_live: bool | None = None,
    ) -> RunSummary:
        cap = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        fps_src = cap.get(cv2.CAP_PROP_FPS)
        fps_src = fps_src if fps_src and fps_src > 1.0 else 30.0

        out_dir = self._config.output.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        writer: cv2.VideoWriter | None = None

        effective_show = self._config.output.show_live if show_live is None else show_live
        viewer = LiveDisplayViewer(
            window_name=self._config.output.window_name,
            max_width=self._config.output.max_display_width,
            max_height=self._config.output.max_display_height,
            enabled=effective_show,
        )

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                frame_arr = np.asarray(frame, dtype=np.uint8)
                telemetry, vis_frame = self.process_frame(
                    frame_arr,
                    frame_idx,
                    frame_idx / fps_src,
                    show_controls=viewer.is_active,
                    force_render_hud=viewer.is_active,
                )

                if self._config.output.save_video and vis_frame is not None:
                    if writer is None:
                        vh, vw = vis_frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(
                            str(out_dir / "vo_hud.mp4"), fourcc, fps_src, (vw, vh)
                        )
                    writer.write(vis_frame)

                frame_idx += 1

                if vis_frame is not None and self._handle_live_interaction(
                    viewer, vis_frame, telemetry
                ):
                    break

                if max_frames is not None and frame_idx >= max_frames:
                    break
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            viewer.close()

        summary = self.build_summary(closed_loop=closed_loop)
        exporter = MetricsExporter(out_dir)
        if self._config.output.export_csv:
            exporter.export_csv(self._telemetry)
        if self._config.output.export_json:
            exporter.export_json(summary)
        return summary

    def build_summary(self, closed_loop: bool = False) -> RunSummary:
        fps_mean, latency_stats = self._profiler.summarize()
        total_frames = len(self._telemetry)
        valid_frames = [t for t in self._telemetry if t.status == FrameStatus.OK]
        blur_frames = sum(1 for t in self._telemetry if t.status == FrameStatus.DEGRADED_BLUR)
        failed_frames = sum(
            1
            for t in self._telemetry
            if t.status in (FrameStatus.LOW_FEATURES, FrameStatus.RANSAC_FAILED)
        )

        mean_inlier_ratio = (
            float(np.mean([t.inlier_ratio for t in valid_frames])) if valid_frames else 0.0
        )
        clahe_rate = (
            sum(1 for t in self._telemetry if t.clahe_applied) / float(total_frames)
            if total_frames > 0
            else 0.0
        )

        pose = self._estimator.pose
        drift_m: float | None = None
        drift_pct: float | None = None
        if closed_loop and pose.total_distance_m > 0.0:
            drift_m = round(math.hypot(pose.x_m, pose.y_m), 4)
            drift_pct = round((drift_m / pose.total_distance_m) * 100.0, 2)

        return RunSummary(
            total_frames=total_frames,
            valid_motion_frames=len(valid_frames),
            degraded_blur_frames=blur_frames,
            failed_tracking_frames=failed_frames,
            calibration_mode=str(self._undistorter.mode),
            motion_model=self._config.odometry.motion_model,
            effective_meters_per_pixel=self._estimator.meters_per_pixel,
            fps_mean=fps_mean,
            latency_stats_ms=latency_stats,
            mean_inlier_ratio=round(mean_inlier_ratio, 4),
            clahe_activation_rate=round(clahe_rate, 4),
            final_pose_x_m=round(pose.x_m, 4),
            final_pose_y_m=round(pose.y_m, 4),
            final_yaw_deg=round(math.degrees(pose.yaw_rad), 3),
            total_distance_m=round(pose.total_distance_m, 4),
            closure_drift_m=drift_m,
            closure_drift_pct=drift_pct,
        )