from __future__ import annotations

import logging
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

import cv2
import numpy as np
from numpy.typing import NDArray

from vo_gnss_guard.types import FrameStatus, FrameTelemetry

logger = logging.getLogger(__name__)

CRITICAL_EVENT_STATUSES: tuple[FrameStatus, ...] = (
    FrameStatus.DEGRADED_BLUR,
    FrameStatus.RANSAC_FAILED,
    FrameStatus.LOW_FEATURES,
)


class ViewerAction(StrEnum):
    CONTINUE = "CONTINUE"
    QUIT = "QUIT"
    TOGGLE_PAUSE = "TOGGLE_PAUSE"
    SAVE_SNAPSHOT = "SAVE_SNAPSHOT"
    RESET_TRAIL = "RESET_TRAIL"


def scale_frame_for_display(
    frame: NDArray[np.uint8],
    max_width: int,
    max_height: int,
) -> NDArray[np.uint8]:
    """Proportionally downscales frame to fit inside (max_width, max_height) without distortion."""
    h, w = frame.shape[:2]
    if w <= max_width and h <= max_height:
        return frame

    scale = min(max_width / float(w), max_height / float(h))
    new_w = max(1, round(w * scale))
    new_h = max(1, round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def map_key_to_action(raw_key: int) -> ViewerAction:
    """Maps an OpenCV waitKey code to a typed ViewerAction."""
    if raw_key < 0:
        return ViewerAction.CONTINUE

    key = raw_key & 0xFF
    if key in (27, ord("q"), ord("Q")):
        return ViewerAction.QUIT
    if key == 32:  # SPACE
        return ViewerAction.TOGGLE_PAUSE
    if key in (ord("s"), ord("S"), ord("p"), ord("P")):
        return ViewerAction.SAVE_SNAPSHOT
    if key in (ord("r"), ord("R")):
        return ViewerAction.RESET_TRAIL
    return ViewerAction.CONTINUE


class LiveDisplayViewer:
    """
    Safe interactive OpenCV live HUD viewer with adaptive scaling and headless fallback.

    Controls:
      - q / ESC : stop playback cleanly
      - SPACE   : pause / resume playback
      - s / p   : save current HUD frame snapshot
      - r       : reset accumulated 2D HUD trajectory trail
    """

    def __init__(
        self,
        window_name: str = "VO-GNSS-Guard Live HUD",
        max_width: int = 1440,
        max_height: int = 860,
        enabled: bool = True,
    ) -> None:
        self._window_name = window_name
        self._max_width = max(1, max_width)
        self._max_height = max(1, max_height)
        self._available = enabled
        self._window_created = False
        self._closed = False

    @property
    def is_active(self) -> bool:
        return self._available and not self._closed

    @property
    def window_name(self) -> str:
        return self._window_name

    def display_frame(self, frame_bgr: NDArray[np.uint8], wait_ms: int = 1) -> ViewerAction:
        """Displays a scaled HUD frame and polls keyboard controls. Falls back safely if headless."""
        if not self.is_active:
            return ViewerAction.CONTINUE

        display_img = scale_frame_for_display(frame_bgr, self._max_width, self._max_height)
        try:
            cv2.imshow(self._window_name, display_img)
            self._window_created = True
            raw_key = cv2.waitKey(max(1, wait_ms))
            return map_key_to_action(raw_key)
        except (cv2.error, RuntimeError, OSError) as exc:
            logger.warning(
                "Live display unavailable (headless environment or GUI error): %s. "
                "Continuing pipeline without live window.",
                exc,
            )
            self._available = False
            return ViewerAction.CONTINUE

    def poll_paused(self, frame_bgr: NDArray[np.uint8], pause_wait_ms: int = 50) -> ViewerAction:
        """Polls keyboard input while paused using a gentle waitKey interval to save CPU/GPU."""
        return self.display_frame(frame_bgr, wait_ms=max(20, pause_wait_ms))

    def close(self) -> None:
        """Releases any created OpenCV GUI windows safely."""
        if self._closed:
            return
        self._closed = True
        if self._window_created:
            try:
                cv2.destroyAllWindows()
            except (cv2.error, RuntimeError, OSError) as exc:
                logger.debug("Ignored error during cv2.destroyAllWindows(): %s", exc)
            self._window_created = False

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class SnapshotExporter:
    """Exports HUD snapshots/keyframes on manual request, critical events, or frame intervals."""

    def __init__(
        self,
        output_dir: Path,
        fmt: Literal["png", "jpg"] = "png",
        interval: int | None = None,
        on_events: bool = False,
        event_statuses: Sequence[FrameStatus] = CRITICAL_EVENT_STATUSES,
    ) -> None:
        self._snapshots_dir = output_dir / "snapshots"
        self._fmt: Literal["png", "jpg"] = fmt
        self._interval = interval
        self._on_events = on_events
        self._event_statuses = frozenset(event_statuses)
        self._saved_paths: list[Path] = []

    @property
    def snapshots_dir(self) -> Path:
        return self._snapshots_dir

    @property
    def saved_paths(self) -> list[Path]:
        return list(self._saved_paths)

    def save_snapshot(
        self,
        frame_bgr: NDArray[np.uint8],
        frame_idx: int,
        tag: str = "manual",
        fmt: Literal["png", "jpg"] | None = None,
    ) -> Path:
        """Saves a single HUD frame to snapshots/ with collision-free naming."""
        ext = fmt or self._fmt
        self._snapshots_dir.mkdir(parents=True, exist_ok=True)
        safe_tag = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tag).strip("_")
        safe_tag = safe_tag or "snapshot"

        base_name = f"frame_{frame_idx:06d}_{safe_tag}"
        target = self._snapshots_dir / f"{base_name}.{ext}"
        counter = 1
        while target.exists():
            target = self._snapshots_dir / f"{base_name}_{counter:02d}.{ext}"
            counter += 1

        ok = cv2.imwrite(str(target), frame_bgr)
        if not ok:
            raise OSError(f"Failed to write snapshot image to {target}")

        self._saved_paths.append(target)
        logger.info("Saved HUD snapshot: %s", target)
        return target

    def maybe_export(
        self,
        frame_bgr: NDArray[np.uint8],
        telemetry: FrameTelemetry,
    ) -> Path | None:
        """Automatically exports a snapshot if event or interval rules match."""
        if self._on_events and telemetry.status in self._event_statuses:
            return self.save_snapshot(
                frame_bgr,
                telemetry.frame_idx,
                tag=f"event_{str(telemetry.status).lower()}",
            )

        if (
            self._interval is not None
            and self._interval > 0
            and telemetry.frame_idx % self._interval == 0
        ):
            return self.save_snapshot(frame_bgr, telemetry.frame_idx, tag="keyframe")

        return None
