# vo-gnss-guard

**GNSS-Denied Visual Odometry & Quality-Aware Motion Estimator** for Unmanned Aerial and Ground Vehicles (UAV / UGV).

A modular Python and OpenCV pipeline that estimates 2D relative displacement, heading (`yaw`), and trajectory from a monocular video stream without GNSS reliance—combining precomputed lens undistortion (`remap`), adaptive image quality gating (**Quality Gate + CLAHE**), **RANSAC** outlier rejection, and real-time per-stage latency profiling.

---

## Table of Contents

- [Key Capabilities](#key-capabilities)
- [System Architecture](#system-architecture)
- [Coordinate Conventions](#coordinate-conventions)
- [Quick Start](#quick-start)
- [CLI Reference & Usage](#cli-reference--usage)
- [Configuration Presets](#configuration-presets)
- [Engineering Benchmarks](#engineering-benchmarks)
- [Testing](#testing)
- [Recommended Evaluation Datasets](#recommended-evaluation-datasets)

---

## Key Capabilities

* **Lens Calibration & Fast Undistortion (`calibration/`)**
  * Loads camera intrinsics ($K$) and distortion coefficients from YAML/JSON or calibrates directly from a chessboard image set (`cv2.calibrateCamera` + sub-pixel corner refinement).
  * Precomputes fixed-point lookup tables (`cv2.initUndistortRectifyMap` with `CV_16SC2`) once at startup for fast per-frame `cv2.remap`.
  * Supports an explicit `RAW_UNCALIBRATED` fallback mode when calibration parameters are not yet available, logging the state in telemetry and HUD.
* **Frame Quality Gate & Adaptive CLAHE (`preprocessing/`)**
  * Evaluates per-frame sharpness (Laplacian variance), mean brightness, and RMS contrast (`std`).
  * Automatically triggers **CLAHE** under low-light (twilight), smoke/haze, or overexposed conditions.
  * Flags severely blurred frames (`DEGRADED_BLUR`) to prevent corrupted optical flow vectors from being integrated into the trajectory.
* **Grid Feature Tracking & Robust Motion Estimation (`odometry/`)**
  * Maintains spatially uniform Shi-Tomasi keypoints across a configurable `grid_rows × grid_cols` layout to prevent corner clustering.
  * Tracks points via pyramidal Lucas-Kanade optical flow (`calcOpticalFlowPyrLK`) filtered by a **forward-backward consistency check**.
  * Estimates frame-to-frame motion around the optical center via **RANSAC** (`affine_partial` 4-DoF or `homography` 8-DoF), rejecting moving vehicles/distractors and converting pixel shifts into metric 2D poses via Ground Sample Distance ($\text{GSD} = \text{altitude} / f$) or a fixed `meters_per_pixel` scale.
* **Per-Stage Profiling, Telemetry & HUD (`metrics/`, `visualization/`)**
  * Measures wall-clock latency (`mean`, `p50`, `p95`, `max` ms) and FPS across `capture_preprocess`, `optical_flow`, `ransac_pose`, and `render_export`.
  * Renders an engineering HUD overlay showing inlier/outlier flow vectors, quality metrics, stage timings, and a dynamically scaled 2D ENU trajectory plot (`vo_hud.mp4`).
  * Exports per-frame telemetry to `telemetry.csv` and aggregated run summaries (including closed-loop closure drift) to `summary.json`.

---

## System Architecture

```text
vo-gnss-guard/
├── pyproject.toml
├── README.md
├── configs/
│   ├── default.yaml               # General-purpose baseline configuration
│   ├── uav_nadir.yaml             # Downward-looking UAV preset with GSD scaling
│   └── ugv_low_light.yaml         # Ground vehicle preset (homography + aggressive CLAHE)
├── src/vo_gnss_guard/
│   ├── config.py                  # Pydantic v2 schema validation & YAML loader
│   ├── types.py                   # Strict dataclass & Enum data contracts
│   ├── calibration/
│   │   ├── calibrator.py          # Chessboard calibration & parameter serialization
│   │   └── undistorter.py         # CV_16SC2 remap LUT precomputation & raw fallback
│   ├── preprocessing/
│   │   └── quality_gate.py        # Blur detection, exposure checks & adaptive CLAHE
│   ├── odometry/
│   │   ├── features.py            # Grid-based Shi-Tomasi keypoint extraction & replenishment
│   │   └── estimator.py           # PyrLK (FB-check), RANSAC solver & midpoint ENU integration
│   ├── metrics/
│   │   ├── profiler.py            # StageTimer context manager & percentile latency aggregator
│   │   └── exporter.py            # CSV frame log & JSON run summary exporter
│   ├── visualization/
│   │   └── hud.py                 # Optical flow vector overlay & live 2D trajectory panel
│   ├── benchmark/
│   │   └── experiments.py         # Reproducible benchmarks & synthetic demo video generator
│   ├── pipeline.py                # End-to-end orchestrator
│   └── cli.py                     # Typer CLI entrypoint (`vo-guard`)
└── tests/
    ├── test_calibration.py        # Raw passthrough & remap vs undistort equivalence
    ├── test_quality_gate.py       # Blur threshold & low-contrast CLAHE activation
    ├── test_odometry_synthetic.py # Shift/yaw recovery under ~30% moving-object outliers
    └── test_pipeline_e2e.py       # Full video pipeline, blur guard & artifact export checks
