from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml
from numpy.typing import NDArray

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CameraCalibration:
    camera_matrix: NDArray[np.float64]     # 3x3 K matrix
    dist_coeffs: NDArray[np.float64]       # (1, N) distortion coefficients
    image_size: tuple[int, int]            # (width, height)
    reprojection_error: float | None = None

    @property
    def focal_length_px(self) -> float:
        fx = float(self.camera_matrix[0, 0])
        fy = float(self.camera_matrix[1, 1])
        return 0.5 * (fx + fy)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "image_width": int(self.image_size[0]),
            "image_height": int(self.image_size[1]),
            "camera_matrix": self.camera_matrix.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "reprojection_error": self.reprojection_error,
        }
        if path.suffix.lower() == ".json":
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        else:
            path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        logger.info("Saved camera calibration to %s", path)

    @classmethod
    def load(cls, path: Path) -> CameraCalibration:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text) if path.suffix.lower() == ".json" else yaml.safe_load(raw_text)

        k_mat = np.asarray(data["camera_matrix"], dtype=np.float64).reshape(3, 3)
        dist = np.asarray(data["dist_coeffs"], dtype=np.float64).reshape(1, -1)
        size = (int(data["image_width"]), int(data["image_height"]))
        reproj = data.get("reprojection_error")
        return cls(
            camera_matrix=k_mat,
            dist_coeffs=dist,
            image_size=size,
            reprojection_error=float(reproj) if reproj is not None else None,
        )


    @classmethod
    def from_npz(
        cls,
        path: Path,
        image_size: tuple[int, int] | None = None,
    ) -> CameraCalibration:
        """Load camera calibration from a NumPy .npz archive (e.g. AGZ calibration_data.npz)."""
        with np.load(path) as data:
            k_key = next(
                (k for k in ("camera_matrix", "intrinsic_matrix", "K") if k in data.files),
                None,
            )
            d_key = next(
                (k for k in ("dist_coeffs", "distCoeff", "dist", "D") if k in data.files),
                None,
            )
            if k_key is None or d_key is None:
                raise KeyError(
                    f"Missing camera matrix or distortion keys in {path} (found keys: {data.files})"
                )

            k_mat = np.asarray(data[k_key], dtype=np.float64).reshape(3, 3)
            dist = np.asarray(data[d_key], dtype=np.float64).reshape(1, -1)

            resolved_size = image_size
            if resolved_size is None:
                if "image_size" in data.files:
                    raw_size = np.asarray(data["image_size"]).reshape(-1)
                    resolved_size = (int(raw_size[0]), int(raw_size[1]))
                elif "image_width" in data.files and "image_height" in data.files:
                    resolved_size = (int(data["image_width"]), int(data["image_height"]))
                else:
                    raise ValueError(
                        f"image_size must be provided because {path} does not store image dimensions."
                    )

            reproj: float | None = None
            if "reprojection_error" in data.files:
                reproj = float(np.asarray(data["reprojection_error"]).item())

        return cls(
            camera_matrix=k_mat,
            dist_coeffs=dist,
            image_size=resolved_size,
            reprojection_error=reproj,
        )


def calibrate_from_chessboard(
    images_dir: Path,
    pattern_size: tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
    extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp"),
) -> CameraCalibration:
    """Calibrate camera intrinsics K and distortion coefficients from chessboard images."""
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )
    if not image_paths:
        raise FileNotFoundError(f"No calibration images found in {images_dir}")

    cols, rows = pattern_size
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m

    obj_points: list[NDArray[np.float32]] = []
    img_points: list[NDArray[np.float32]] = []
    img_size: tuple[int, int] | None = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    for img_path in image_paths:
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            logger.warning("Skipping unreadable image: %s", img_path)
            continue

        h, w = img.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            logger.warning("Skipping %s due to mismatched resolution %s != %s", img_path, (w, h), img_size)
            continue

        found, corners = cv2.findChessboardCorners(img, pattern_size, None)
        if not found or corners is None:
            logger.debug("Chessboard not found in %s", img_path.name)
            continue

        refined = cv2.cornerSubPix(img, corners, (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(refined)

    if len(obj_points) < 5 or img_size is None:
        raise RuntimeError(
            f"Calibration failed: detected valid chessboard in only {len(obj_points)} images (need at least 5)."
        )

    rms, k_mat, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_size, None, None
    )

    total_err = 0.0
    for i in range(len(obj_points)):
        projected, _ = cv2.projectPoints(obj_points[i], rvecs[i], tvecs[i], k_mat, dist_coeffs)
        diff = img_points[i].reshape(-1, 2) - projected.reshape(-1, 2)
        err = float(np.mean(np.linalg.norm(diff, axis=1)))
        total_err += err
    mean_reproj_err = float(total_err / len(obj_points))

    logger.info(
        "Calibration succeeded on %d/%d images | RMS=%.4f | Mean Reproj Error=%.4f px",
        len(obj_points),
        len(image_paths),
        rms,
        mean_reproj_err,
    )
    return CameraCalibration(
        camera_matrix=np.asarray(k_mat, dtype=np.float64),
        dist_coeffs=np.asarray(dist_coeffs, dtype=np.float64),
        image_size=img_size,
        reprojection_error=mean_reproj_err,
    )