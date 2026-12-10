from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.odometry.estimator import TrackingDebugData
from vo_gnss_guard.types import FrameStatus, FrameTelemetry

logger = logging.getLogger(__name__)

_STATUS_COLORS: dict[FrameStatus, tuple[int, int, int]] = {
    FrameStatus.OK: (60, 230, 100),
    FrameStatus.INITIALIZED: (240, 200, 60),
    FrameStatus.LOW_FEATURES: (40, 165, 255),
    FrameStatus.DEGRADED_BLUR: (55, 65, 245),
    FrameStatus.RANSAC_FAILED: (55, 65, 245),
}

_INLIER_COLOR = (50, 225, 90)
_OUTLIER_COLOR = (50, 70, 240)
_VO_TRAIL_COLOR = (255, 210, 60)
_GT_TRAIL_COLOR = (210, 110, 255)


class TrajectoryHUD:
    """
    Renders optical flow vectors (inliers/outliers), status & quality telemetry,
    live 2D ENU trajectory with optional ground-truth overlay, and interactive notices.
    """

    def __init__(
        self,
        map_width: int = 380,
        ground_truth_trail: Sequence[tuple[float, float]] | None = None,
    ) -> None:
        self._map_width = map_width
        self._trail: list[tuple[float, float]] = [(0.0, 0.0)]
        self._trail_reset_count = 0
        self._ground_truth_trail: list[tuple[float, float]] = (
            [(float(x), float(y)) for x, y in ground_truth_trail] if ground_truth_trail else []
        )
        self._notice_text: str | None = None
        self._notice_frames_left: int = 0

    @property
    def trail(self) -> list[tuple[float, float]]:
        return list(self._trail)

    @property
    def ground_truth_trail(self) -> list[tuple[float, float]]:
        return list(self._ground_truth_trail)

    @property
    def trail_reset_count(self) -> int:
        return self._trail_reset_count

    def set_ground_truth(self, points: Sequence[tuple[float, float]] | None) -> None:
        """Sets or clears a 2D ENU ground-truth trajectory [(x_m, y_m), ...] for map overlay."""
        self._ground_truth_trail = [(float(x), float(y)) for x, y in points] if points else []

    def reset_trail(self, origin: tuple[float, float] | None = None) -> None:
        """Resets accumulated visual 2D trail in the HUD without altering odometry state."""
        start_pt = (float(origin[0]), float(origin[1])) if origin is not None else self._trail[-1]
        self._trail = [start_pt]
        self._trail_reset_count += 1
        self.notify("HUD TRAIL RESET", duration_frames=35)
        logger.info(
            "Reset HUD 2D trajectory trail (count=%d, new visual origin=(%.2f, %.2f)m).",
            self._trail_reset_count,
            start_pt[0],
            start_pt[1],
        )

    def notify(self, message: str, duration_frames: int = 35) -> None:
        """Displays a short non-blocking status toast on the HUD."""
        self._notice_text = message
        self._notice_frames_left = max(1, duration_frames)

    @staticmethod
    def save_frame(frame_bgr: NDArray[np.uint8], path: Path) -> Path:
        """Convenience helper to write a rendered HUD frame (.png/.jpg) to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        ok = cv2.imwrite(str(path), frame_bgr)
        if not ok:
            raise OSError(f"Failed to save HUD frame to {path}")
        logger.info("Saved HUD frame to %s", path)
        return path

    def render(
        self,
        frame_bgr: NDArray[np.uint8],
        telemetry: FrameTelemetry,
        debug: TrackingDebugData | None,
        *,
        paused: bool = False,
        show_controls: bool = False,
        append_trail: bool = True,
    ) -> NDArray[np.uint8]:
        canvas = frame_bgr.copy()
        if append_trail:
            self._trail.append((telemetry.pose_x_m, telemetry.pose_y_m))

        h, w = canvas.shape[:2]

        # 1. Optical flow vectors (strictly suppressed on degraded/skipped/re-init frames)
        vectors_valid = (
            telemetry.status in (FrameStatus.OK, FrameStatus.RANSAC_FAILED)
            and debug is not None
            and len(debug.prev_pts) > 0
        )
        inlier_drawn = 0
        outlier_drawn = 0
        if vectors_valid and debug is not None:
            # Draw rejected outliers first, then inliers on top for clear visibility
            for p0, p1, is_inlier in zip(debug.prev_pts, debug.curr_pts, debug.inlier_mask):
                if is_inlier:
                    continue
                pt0 = (round(float(p0[0])), round(float(p0[1])))
                pt1 = (round(float(p1[0])), round(float(p1[1])))
                cv2.line(canvas, pt0, pt1, _OUTLIER_COLOR, 1, cv2.LINE_AA)
                cv2.circle(canvas, pt1, 2, _OUTLIER_COLOR, -1, cv2.LINE_AA)
                outlier_drawn += 1

            for p0, p1, is_inlier in zip(debug.prev_pts, debug.curr_pts, debug.inlier_mask):
                if not is_inlier:
                    continue
                pt0 = (round(float(p0[0])), round(float(p0[1])))
                pt1 = (round(float(p1[0])), round(float(p1[1])))
                cv2.line(canvas, pt0, pt1, _INLIER_COLOR, 1, cv2.LINE_AA)
                cv2.circle(canvas, pt1, 2, _INLIER_COLOR, -1, cv2.LINE_AA)
                inlier_drawn += 1
        elif telemetry.status in (
            FrameStatus.DEGRADED_BLUR,
            FrameStatus.LOW_FEATURES,
            FrameStatus.INITIALIZED,
        ):
            self._draw_frame_alert_banner(canvas, telemetry.status)

        # 2. Telemetry card (top-left)
        self._draw_telemetry_card(
            canvas,
            telemetry,
            inlier_count=inlier_drawn if vectors_valid else telemetry.inlier_count,
            outlier_count=outlier_drawn
            if vectors_valid
            else max(0, telemetry.tracked_count - telemetry.inlier_count),
            vectors_valid=vectors_valid,
        )

        # 3. Optional pause / transient notification / keybinding footer
        if paused:
            self._draw_badge(canvas, "PAUSED  [SPACE] RESUME", (w - 255, 16), (40, 175, 255))
        elif self._notice_text is not None and self._notice_frames_left > 0:
            self._draw_badge(canvas, self._notice_text, (w - 255, 16), (60, 215, 160))
            if append_trail:
                self._notice_frames_left -= 1
                if self._notice_frames_left <= 0:
                    self._notice_text = None

        if show_controls:
            self._draw_controls_bar(canvas)

        # 4. Side panel with dynamically scaled 2D ENU trajectory (+ optional GT overlay)
        map_panel = self._render_trajectory_panel(h, self._map_width, telemetry.pose_yaw_deg)
        return np.asarray(np.hstack([canvas, map_panel]), dtype=np.uint8)

    def _draw_telemetry_card(
        self,
        canvas: NDArray[np.uint8],
        telemetry: FrameTelemetry,
        inlier_count: int,
        outlier_count: int,
        vectors_valid: bool,
    ) -> None:
        h, w = canvas.shape[:2]
        box_w = min(500, max(320, w - 20))
        box_h = min(182, max(140, h - 20))

        overlay = canvas.copy()
        cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.74, canvas, 0.26, 0.0, canvas)
        cv2.rectangle(canvas, (10, 10), (10 + box_w, 10 + box_h), (62, 74, 88), 1)

        status_color = _STATUS_COLORS.get(telemetry.status, (220, 220, 220))
        cv2.rectangle(canvas, (10, 10), (16, 10 + box_h), status_color, -1)

        lines: list[tuple[str, tuple[int, int, int]]] = [
            (
                f"#{telemetry.frame_idx:05d} | {telemetry.status} | {telemetry.calibration_mode}",
                status_color,
            ),
            (
                (
                    f"POS: X={telemetry.pose_x_m:+.2f}m  Y={telemetry.pose_y_m:+.2f}m  "
                    f"YAW={telemetry.pose_yaw_deg:+.1f}deg  DIST={telemetry.total_distance_m:.2f}m"
                ),
                (235, 240, 245),
            ),
            (
                (
                    f"RANSAC: {telemetry.inlier_count}/{telemetry.tracked_count} "
                    f"({telemetry.inlier_ratio * 100:.0f}%) | CLAHE={'ON' if telemetry.clahe_applied else 'OFF'}"
                ),
                (220, 230, 240),
            ),
            (
                (
                    f"QUALITY: blur={telemetry.blur_score:.1f} | bright={telemetry.brightness_mean:.0f} "
                    f"| std={telemetry.contrast_std:.0f}"
                ),
                (200, 215, 230),
            ),
            (
                (
                    f"LATENCY: {telemetry.total_ms:.1f}ms (pre={telemetry.capture_preprocess_ms:.1f} "
                    f"lk={telemetry.optical_flow_ms:.1f} ransac={telemetry.ransac_pose_ms:.1f})"
                ),
                (170, 225, 255),
            ),
        ]

        y = 33
        for text, color in lines:
            cv2.putText(
                canvas, text, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA
            )
            y += 25

        # Optical-flow legend row
        legend_y = min(10 + box_h - 14, y + 3)
        if vectors_valid:
            cv2.circle(canvas, (29, legend_y - 4), 4, _INLIER_COLOR, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"Inliers: {inlier_count}",
                (39, legend_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                _INLIER_COLOR,
                1,
                cv2.LINE_AA,
            )
            cv2.circle(canvas, (152, legend_y - 4), 4, _OUTLIER_COLOR, -1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"Outliers: {outlier_count}",
                (162, legend_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                _OUTLIER_COLOR,
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                canvas,
                f"FLOW VECTORS SUPPRESSED ({telemetry.status})",
                (24, legend_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                status_color,
                1,
                cv2.LINE_AA,
            )

    def _draw_frame_alert_banner(self, canvas: NDArray[np.uint8], status: FrameStatus) -> None:
        h, w = canvas.shape[:2]
        messages = {
            FrameStatus.DEGRADED_BLUR: "FRAME SKIPPED: CRITICAL BLUR (NO MOTION UPDATE)",
            FrameStatus.LOW_FEATURES: "LOW FEATURES: RE-INITIALIZING TRACKS",
            FrameStatus.INITIALIZED: "INITIALIZING REFERENCE TRACKS",
        }
        msg = messages.get(status, str(status))
        color = _STATUS_COLORS.get(status, (40, 165, 255))

        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cx = w // 2
        y0 = max(202, h - 78)
        x0 = max(12, cx - tw // 2 - 14)
        x1 = min(w - 12, cx + tw // 2 + 14)
        y1 = min(h - 36, y0 + th + 18)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (20, 20, 24), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)
        cv2.putText(
            canvas,
            msg,
            (x0 + 12, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            color,
            2,
            cv2.LINE_AA,
        )

    def _draw_badge(
        self,
        canvas: NDArray[np.uint8],
        text: str,
        top_left: tuple[int, int],
        accent_color: tuple[int, int, int],
    ) -> None:
        h, w = canvas.shape[:2]
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        x0 = max(12, min(top_left[0], w - tw - 28))
        y0 = max(10, min(top_left[1], h - th - 24))
        x1 = min(w - 10, x0 + tw + 18)
        y1 = min(h - 10, y0 + th + 14)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 22, 28), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0.0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), accent_color, 1)
        cv2.putText(
            canvas,
            text,
            (x0 + 9, y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            accent_color,
            1,
            cv2.LINE_AA,
        )

    def _draw_controls_bar(self, canvas: NDArray[np.uint8]) -> None:
        h, w = canvas.shape[:2]
        bar_h = 28
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (16, 20, 26), -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)
        controls = "[SPACE] Pause/Resume   [S/P] Snapshot   [R] Reset Trail   [Q/ESC] Quit"
        cv2.putText(
            canvas,
            controls,
            (14, h - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (195, 210, 225),
            1,
            cv2.LINE_AA,
        )

    def _render_trajectory_panel(
        self, height: int, width: int, yaw_deg: float
    ) -> NDArray[np.uint8]:
        panel = np.full((height, width, 3), (20, 24, 30), dtype=np.uint8)
        cv2.putText(
            panel,
            "2D TRAJECTORY (ENU, m)",
            (16, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 230, 240),
            1,
            cv2.LINE_AA,
        )

        margin = 44
        plot_w = max(40, width - 2 * margin)
        plot_h = max(40, height - 2 * margin)

        all_pts_list = list(self._trail)
        if self._ground_truth_trail:
            all_pts_list.extend(self._ground_truth_trail)
        pts = np.asarray(all_pts_list, dtype=np.float64)

        min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
        min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))

        span = max(max_x - min_x, max_y - min_y, 2.0)
        scale = min(plot_w, plot_h) / (span * 1.1)
        cx_world = 0.5 * (min_x + max_x)
        cy_world = 0.5 * (min_y + max_y)

        def to_px(wx: float, wy: float) -> tuple[int, int]:
            px = round(width * 0.5 + (wx - cx_world) * scale)
            py = round(height * 0.5 - (wy - cy_world) * scale)
            return px, py

        # Subtle reference grid inside plot frame
        cv2.rectangle(panel, (margin, margin), (width - margin, height - margin), (52, 60, 72), 1)
        mid_x = width // 2
        mid_y = height // 2
        cv2.line(panel, (mid_x, margin), (mid_x, height - margin), (32, 38, 46), 1)
        cv2.line(panel, (margin, mid_y), (width - margin, mid_y), (32, 38, 46), 1)

        # World origin marker (0, 0)
        ox, oy = to_px(0.0, 0.0)
        if margin <= ox <= width - margin and margin <= oy <= height - margin:
            cv2.drawMarker(panel, (ox, oy), (110, 125, 145), cv2.MARKER_CROSS, 10, 1)

        # Optional Ground-Truth trajectory overlay
        if len(self._ground_truth_trail) >= 2:
            gt_px = [to_px(x, y) for x, y in self._ground_truth_trail]
            for i in range(1, len(gt_px)):
                cv2.line(panel, gt_px[i - 1], gt_px[i], _GT_TRAIL_COLOR, 2, cv2.LINE_AA)
            cv2.circle(panel, gt_px[0], 4, _GT_TRAIL_COLOR, 1, cv2.LINE_AA)

        # VO trajectory polyline
        pixel_pts = [to_px(x, y) for x, y in self._trail]
        for i in range(1, len(pixel_pts)):
            cv2.line(panel, pixel_pts[i - 1], pixel_pts[i], _VO_TRAIL_COLOR, 2, cv2.LINE_AA)

        # Trail start marker
        start_px = pixel_pts[0]
        cv2.circle(panel, start_px, 4, (235, 240, 245), 1, cv2.LINE_AA)
        cv2.putText(
            panel,
            "START",
            (min(width - margin - 42, start_px[0] + 6), max(margin + 12, start_px[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (185, 200, 215),
            1,
            cv2.LINE_AA,
        )

        # Current position & heading arrow
        curr_px = pixel_pts[-1]
        cv2.circle(panel, curr_px, 5, (40, 235, 110), -1, cv2.LINE_AA)
        yaw_rad = math.radians(yaw_deg)
        # Yaw=0 faces North (up = -py), yaw=+90 faces West (-px)
        hx = round(curr_px[0] - 20.0 * math.sin(yaw_rad))
        hy = round(curr_px[1] - 20.0 * math.cos(yaw_rad))
        cv2.arrowedLine(panel, curr_px, (hx, hy), (80, 255, 160), 2, cv2.LINE_AA, tipLength=0.35)

        # Map legend (VO / optional GT)
        ly = margin + 16
        cv2.line(panel, (margin + 8, ly - 4), (margin + 24, ly - 4), _VO_TRAIL_COLOR, 2)
        cv2.putText(
            panel,
            "VO",
            (margin + 30, ly),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            _VO_TRAIL_COLOR,
            1,
            cv2.LINE_AA,
        )
        if self._ground_truth_trail:
            cv2.line(panel, (margin + 64, ly - 4), (margin + 80, ly - 4), _GT_TRAIL_COLOR, 2)
            cv2.putText(
                panel,
                "GT",
                (margin + 86, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                _GT_TRAIL_COLOR,
                1,
                cv2.LINE_AA,
            )

        # Dynamic metric scale bar + footer
        bar_m = _nice_scale_bar_meters(span * 0.25)
        bar_px = max(16, round(bar_m * scale))
        bx0 = width - margin - bar_px - 8
        by = height - margin - 12
        if bx0 > margin + 8:
            cv2.line(panel, (bx0, by), (bx0 + bar_px, by), (200, 215, 230), 2)
            cv2.line(panel, (bx0, by - 4), (bx0, by + 4), (200, 215, 230), 1)
            cv2.line(panel, (bx0 + bar_px, by - 4), (bx0 + bar_px, by + 4), (200, 215, 230), 1)
            cv2.putText(
                panel,
                f"{bar_m:g} m",
                (bx0, by - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (200, 215, 230),
                1,
                cv2.LINE_AA,
            )

        footer = f"Span: {span:.1f} m | Pts: {len(self._trail)}"
        if self._trail_reset_count > 0:
            footer += f" | Resets: {self._trail_reset_count}"
        cv2.putText(
            panel,
            footer,
            (16, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (150, 165, 180),
            1,
            cv2.LINE_AA,
        )
        return panel


def _nice_scale_bar_meters(target_m: float) -> float:
    """Rounds a target scale bar length to a clean 1/2/5 * 10^n step."""
    if target_m <= 0.0:
        return 1.0
    exp = math.floor(math.log10(target_m))
    base = 10.0**exp
    norm = target_m / base
    if norm < 1.5:
        step = 1.0
    elif norm < 3.5:
        step = 2.0
    elif norm < 7.5:
        step = 5.0
    else:
        step = 10.0
    return step * base