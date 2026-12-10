from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.config import OdometryConfig, PipelineConfig, QualityGateConfig
from vo_gnss_guard.odometry.estimator import VisualOdometryEstimator
from vo_gnss_guard.pipeline import VisualOdometryPipeline
from vo_gnss_guard.preprocessing.quality_gate import QualityGate


def generate_textured_world(width: int = 1600, height: int = 1600, seed: int = 42) -> NDArray[np.uint8]:
    """Generates a multi-scale textured ground map simulating aerial terrain."""
    rng = np.random.default_rng(seed)
    canvas = rng.integers(85, 165, size=(height, width), dtype=np.uint8)
    canvas = cv2.GaussianBlur(canvas, (7, 7), 1.5)

    for _ in range(900):
        cx = int(rng.integers(20, width - 20))
        cy = int(rng.integers(20, height - 20))
        rad = int(rng.integers(4, 28))
        val = int(rng.integers(20, 235))
        cv2.circle(canvas, (cx, cy), rad, val, -1)

    for _ in range(350):
        x1 = int(rng.integers(0, width - 60))
        y1 = int(rng.integers(0, height - 60))
        x2 = x1 + int(rng.integers(15, 70))
        y2 = y1 + int(rng.integers(15, 70))
        val = int(rng.integers(30, 225))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), val, 2)

    return cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)


def run_undistort_vs_remap_benchmark(
    resolution: tuple[int, int] = (1280, 720),
    iterations: int = 200,
) -> dict[str, Any]:
    """Experiment 1: Compares per-frame cv2.undistort against precomputed cv2.remap (CV_16SC2)."""
    w, h = resolution
    frame = generate_textured_world(w, h, seed=7)

    k_mat = np.array([[w * 0.8, 0.0, w * 0.5], [0.0, w * 0.8, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([[-0.28, 0.09, 0.001, -0.002, -0.015]], dtype=np.float64)
    new_k, _ = cv2.getOptimalNewCameraMatrix(k_mat, dist, (w, h), 0.0, (w, h))

    t_init_start = time.perf_counter()
    map1, map2 = cv2.initUndistortRectifyMap(k_mat, dist, None, new_k, (w, h), cv2.CV_16SC2)
    init_ms = (time.perf_counter() - t_init_start) * 1000.0

    # Warmup
    _ = cv2.undistort(frame, k_mat, dist, None, new_k)
    _ = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)

    undistort_times: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = cv2.undistort(frame, k_mat, dist, None, new_k)
        undistort_times.append((time.perf_counter() - t0) * 1000.0)

    remap_times: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = cv2.remap(frame, map1, map2, cv2.INTER_LINEAR)
        remap_times.append((time.perf_counter() - t0) * 1000.0)

    u_mean = float(np.mean(undistort_times))
    r_mean = float(np.mean(remap_times))

    return {
        "resolution": f"{w}x{h}",
        "iterations": iterations,
        "init_map_one_time_ms": round(init_ms, 3),
        "cv2_undistort_mean_ms": round(u_mean, 3),
        "cv2_undistort_p95_ms": round(float(np.percentile(undistort_times, 95)), 3),
        "cv2_remap_mean_ms": round(r_mean, 3),
        "cv2_remap_p95_ms": round(float(np.percentile(remap_times, 95)), 3),
        "speedup_x": round(u_mean / r_mean, 2) if r_mean > 0 else 0.0,
    }


def _degrade_low_contrast_haze(frame: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Simulates twilight + smoke/fog compression of dynamic range."""
    degraded = frame.astype(np.float32) * 0.14 + 35.0
    return np.clip(degraded, 0, 255).astype(np.uint8)


def _inject_moving_outliers(
    frame: NDArray[np.uint8], shift_x: int, seed: int
) -> NDArray[np.uint8]:
    """Pastes high-contrast moving vehicles/distractors covering ~28% of frame area."""
    out = frame.copy()
    h, w = out.shape[:2]
    rng = np.random.default_rng(seed)
    patch_w, patch_h = int(w * 0.52), int(h * 0.52)
    patch = rng.integers(30, 220, size=(patch_h, patch_w, 3), dtype=np.uint8)
    for _ in range(45):
        px = int(rng.integers(5, patch_w - 15))
        py = int(rng.integers(5, patch_h - 15))
        cv2.circle(patch, (px, py), 6, (240, 240, 240), -1)
    x0 = max(0, min(w - patch_w, 60 + shift_x))
    y0 = 40
    out[y0 : y0 + patch_h, x0 : x0 + patch_w] = patch
    return out


def run_clahe_ransac_ablation() -> dict[str, Any]:
    """
    Experiment 2: Compares raw least-squares optical flow vs CLAHE + RANSAC
    under low-contrast twilight/smoke + 28% moving-object outliers.
    """
    world = generate_textured_world(1200, 900, seed=101)
    w, h = 640, 480
    true_shift_x_px = 8.0
    true_shift_y_px = 5.0

    f1_clean = world[150 : 150 + h, 150 : 150 + w]
    f2_clean = world[150 - int(true_shift_y_px) : 150 - int(true_shift_y_px) + h, 150 - int(true_shift_x_px) : 150 - int(true_shift_x_px) + w]

    # Degrade visibility and inject moving object moving opposite to background
    f1 = _inject_moving_outliers(_degrade_low_contrast_haze(f1_clean), shift_x=0, seed=5)
    f2 = _inject_moving_outliers(_degrade_low_contrast_haze(f2_clean), shift_x=-35, seed=5)

    # Mode A: Baseline (No CLAHE, LMEDS/mean shift without RANSAC)
    g1_raw = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY)
    g2_raw = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
    pts_raw = cv2.goodFeaturesToTrack(g1_raw, maxCorners=200, qualityLevel=0.01, minDistance=12)
    baseline_err_px = float("nan")
    baseline_tracked = 0
    if pts_raw is not None:
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(g1_raw, g2_raw, pts_raw, None)
        if nxt is not None and st is not None:
            ok = st.reshape(-1) == 1
            p0 = pts_raw.reshape(-1, 2)[ok]
            p1 = nxt.reshape(-1, 2)[ok]
            baseline_tracked = len(p0)
            if baseline_tracked > 0:
                mean_delta = np.mean(p1 - p0, axis=0)
                baseline_err_px = float(
                    math.hypot(mean_delta[0] - true_shift_x_px, mean_delta[1] - true_shift_y_px)
                )

    # Mode B: QualityGate (Adaptive CLAHE) + Grid Features + PyrLK + RANSAC
    qgate = QualityGate(QualityGateConfig(blur_threshold=1.0, low_contrast_std=35.0))
    g1_enh, q1 = qgate.evaluate_and_enhance(f1)
    g2_enh, _ = qgate.evaluate_and_enhance(f2)

    est = VisualOdometryEstimator(OdometryConfig(meters_per_pixel=1.0))
    est.reset_reference(g1_enh)
    flow = est.track_optical_flow(g2_enh)
    res = est.estimate_pose_from_flow(g2_enh, flow)

    ransac_err_px = float(math.hypot(res.tx_px - true_shift_x_px, res.ty_px - true_shift_y_px))

    return {
        "ground_truth_shift_px": [true_shift_x_px, true_shift_y_px],
        "input_contrast_std": round(q1.contrast_std, 2),
        "clahe_triggered": q1.clahe_applied,
        "baseline_no_clahe_no_ransac": {
            "tracked_points": baseline_tracked,
            "translation_error_px": round(baseline_err_px, 3),
        },
        "vo_guard_clahe_plus_ransac": {
            "tracked_points": res.tracked_count,
            "inliers": res.inlier_count,
            "inlier_ratio": round(res.inlier_ratio, 3),
            "translation_error_px": round(ransac_err_px, 3),
        },
    }


def run_closed_loop_drift_experiment(
    steps_per_side: int = 35,
    step_px: float = 6.0,
) -> dict[str, Any]:
    """
    Experiment 3: Simulates a closed square flight path (4 sides returning to origin)
    to honestly measure real visual odometry drift accumulation and per-stage latency.
    """
    world = generate_textured_world(1400, 1400, seed=2026)
    view_w, view_h = 640, 480
    cfg = PipelineConfig()
    cfg.output.render_hud = False
    cfg.output.save_video = False
    cfg.odometry.meters_per_pixel = 0.05  # 5 cm/px

    pipeline = VisualOdometryPipeline(cfg)

    # Camera center coordinates on the world map (square loop returning to start)
    cx, cy = 500.0, 750.0
    headings_deg = [0.0] * steps_per_side + [90.0] * steps_per_side + [180.0] * steps_per_side + [270.0] * steps_per_side
    moves = (
        [(0.0, -step_px)] * steps_per_side      # Move North (up in map)
        + [(-step_px, 0.0)] * steps_per_side    # Move West (left in map)
        + [(0.0, step_px)] * steps_per_side     # Move South (down in map)
        + [(step_px, 0.0)] * steps_per_side     # Move East (right in map)
    )

    for frame_idx, ((dx_map, dy_map), heading) in enumerate(zip(moves, headings_deg)):
        cx += dx_map
        cy += dy_map
        rot_mat = cv2.getRotationMatrix2D((cx, cy), heading, 1.0)
        rot_mat[0, 2] += view_w * 0.5 - cx
        rot_mat[1, 2] += view_h * 0.5 - cy
        frame = cv2.warpAffine(world, rot_mat, (view_w, view_h), flags=cv2.INTER_LINEAR)

        # Add slight sensor noise to reflect realistic camera drift
        rng = np.random.default_rng(frame_idx)
        noise = rng.normal(0.0, 2.0, size=frame.shape)
        noisy_frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        pipeline.process_frame(noisy_frame, frame_idx, frame_idx / 30.0)

    summary = pipeline.build_summary(closed_loop=True)
    true_perimeter_m = 4.0 * steps_per_side * step_px * cfg.odometry.meters_per_pixel
    return {
        "true_loop_length_m": round(true_perimeter_m, 2),
        "estimated_distance_m": summary.total_distance_m,
        "closure_drift_m": summary.closure_drift_m,
        "closure_drift_pct": summary.closure_drift_pct,
        "fps_mean": summary.fps_mean,
        "latency_stats_ms": summary.latency_stats_ms,
        "mean_inlier_ratio": summary.mean_inlier_ratio,
    }


def run_all_benchmarks(output_path: Path | None = None) -> dict[str, Any]:
    results = {
        "exp1_undistort_vs_remap": run_undistort_vs_remap_benchmark(),
        "exp2_clahe_ransac_ablation": run_clahe_ransac_ablation(),
        "exp3_closed_loop_drift_and_latency": run_closed_loop_drift_experiment(),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results