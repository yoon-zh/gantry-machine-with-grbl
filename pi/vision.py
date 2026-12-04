"""Fixed-camera OpenCV vision module for detecting RED objects in the gantry workspace."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - allows non-OpenCV unit tests to run
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

from config import BoundingBox3D, GantryConfig, Point3D, VisionConfig


def _require_opencv() -> None:
    if cv2 is None or np is None:
        raise ImportError(
            "OpenCV and NumPy are required for vision processing. "
            "Install them with: pip install -r pi/requirements.txt"
        )


@dataclass(frozen=True)
class DetectedObject:
    """A single red object detected by the fixed overhead camera."""

    position: Point3D
    pixel_center: Tuple[float, float]
    area_px: float
    bbox_px: Tuple[int, int, int, int]  # (x, y, width, height)


class CoordinateMapper:
    """Maps 2D camera pixel coordinates (u, v) to gantry workspace (X, Y) in mm.

    Supports:
      1. 4-corner perspective homography loaded from ``calibration.json`` (recommended
         for fixed overhead cameras to remove tilt/perspective distortion).
      2. Linear fallback mapping the full frame onto the 200 x 300 mm workspace.
    """

    def __init__(
        self,
        workspace: BoundingBox3D,
        vision_config: VisionConfig,
        homography_matrix=None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.workspace = workspace
        self.vision_config = vision_config
        self.logger = logger or logging.getLogger("gantry.vision")
        self._homography = homography_matrix
        self._inv_homography = (
            np.linalg.inv(homography_matrix)
            if (homography_matrix is not None and np is not None)
            else None
        )

    @property
    def is_calibrated(self) -> bool:
        """Return True if a 4-corner homography calibration is active."""
        return self._homography is not None

    @classmethod
    def from_calibration_file(
        cls,
        workspace: BoundingBox3D,
        vision_config: VisionConfig,
        calibration_path: Optional[Path] = None,
        logger: Optional[logging.Logger] = None,
    ) -> "CoordinateMapper":
        log = logger or logging.getLogger("gantry.vision")
        path = calibration_path or vision_config.calibration_file
        if path and path.exists():
            _require_opencv()
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            image_pts = np.array(data["image_points"], dtype=np.float32)
            world_pts = np.array(data["world_points"], dtype=np.float32)
            if image_pts.shape != (4, 2) or world_pts.shape != (4, 2):
                raise ValueError(
                    f"Calibration file {path} must define four [x, y] image_points and world_points."
                )
            homography = cv2.getPerspectiveTransform(image_pts, world_pts)
            log.info("Loaded fixed-camera homography calibration from %s", path)
            return cls(workspace, vision_config, homography_matrix=homography, logger=log)

        log.warning(
            "No calibration file found at %s; using fallback linear pixel-to-mm mapping "
            "(run pi/calibrate_camera.py for accurate fixed-camera coordinates).",
            path,
        )
        return cls(workspace, vision_config, homography_matrix=None, logger=log)

    def pixel_to_world(
        self,
        u: float,
        v: float,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[float, float]:
        """Convert image pixel coordinates (u, v) to workspace (x_mm, y_mm)."""
        if self._homography is not None:
            _require_opencv()
            pt = np.array([[[u, v]]], dtype=np.float32)
            mapped = cv2.perspectiveTransform(pt, self._homography)[0][0]
            return float(mapped[0]), float(mapped[1])

        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")

        nx = u / float(frame_width)
        ny = v / float(frame_height)
        if self.vision_config.flip_x:
            nx = 1.0 - nx
        if self.vision_config.flip_y:
            ny = 1.0 - ny

        x_mm = self.workspace.x_min + nx * (self.workspace.x_max - self.workspace.x_min)
        y_mm = self.workspace.y_min + ny * (self.workspace.y_max - self.workspace.y_min)
        return x_mm, y_mm

    def world_to_pixel(
        self,
        x_mm: float,
        y_mm: float,
        frame_width: int,
        frame_height: int,
    ) -> Tuple[float, float]:
        """Convert workspace (x_mm, y_mm) to image pixel coordinates (u, v)."""
        if self._inv_homography is not None:
            _require_opencv()
            pt = np.array([[[x_mm, y_mm]]], dtype=np.float32)
            mapped = cv2.perspectiveTransform(pt, self._inv_homography)[0][0]
            return float(mapped[0]), float(mapped[1])

        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame dimensions must be positive.")

        nx = (x_mm - self.workspace.x_min) / (self.workspace.x_max - self.workspace.x_min)
        ny = (y_mm - self.workspace.y_min) / (self.workspace.y_max - self.workspace.y_min)
        if self.vision_config.flip_x:
            nx = 1.0 - nx
        if self.vision_config.flip_y:
            ny = 1.0 - ny

        return nx * float(frame_width), ny * float(frame_height)


class RedObjectDetector:
    """Detects RED objects in BGR frames from a fixed overhead camera."""

    def __init__(
        self,
        config: GantryConfig,
        mapper: Optional[CoordinateMapper] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self.logger = logger or logging.getLogger("gantry.vision")
        self.mapper = mapper or CoordinateMapper.from_calibration_file(
            workspace=config.workspace,
            vision_config=config.vision,
            logger=self.logger,
        )

    def build_red_mask(self, frame_bgr):
        """Return a binary mask highlighting RED regions in HSV color space."""
        _require_opencv()
        vcfg = self.config.vision
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        mask_low = cv2.inRange(
            hsv,
            np.array(vcfg.red_lower_1, dtype=np.uint8),
            np.array(vcfg.red_upper_1, dtype=np.uint8),
        )
        mask_high = cv2.inRange(
            hsv,
            np.array(vcfg.red_lower_2, dtype=np.uint8),
            np.array(vcfg.red_upper_2, dtype=np.uint8),
        )
        mask = cv2.bitwise_or(mask_low, mask_high)

        k = max(1, vcfg.morph_kernel_size)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def detect_in_frame(self, frame_bgr) -> List[DetectedObject]:
        """Detect all RED objects inside the 200 x 300 x 100 mm workspace."""
        _require_opencv()
        frame_h, frame_w = frame_bgr.shape[:2]
        mask = self.build_red_mask(frame_bgr)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        vcfg = self.config.vision
        detected: List[DetectedObject] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < vcfg.min_contour_area or area > vcfg.max_contour_area:
                continue

            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]

            x_mm, y_mm = self.mapper.pixel_to_world(cx, cy, frame_w, frame_h)
            pos = Point3D(round(x_mm, 2), round(y_mm, 2), round(self.config.pick_z, 2))
            if not self.config.workspace.contains(pos):
                self.logger.debug("Ignoring red contour outside workspace: %s", pos)
                continue

            bx, by, bw, bh = cv2.boundingRect(contour)
            detected.append(
                DetectedObject(
                    position=pos,
                    pixel_center=(cx, cy),
                    area_px=area,
                    bbox_px=(bx, by, bw, bh),
                )
            )

        self.logger.info("Detected %d RED object(s) within workspace.", len(detected))
        return detected

    def capture_frame(self, warmup_frames: int = 5):
        """Capture a fresh BGR frame from the configured fixed USB/Pi camera."""
        _require_opencv()
        vcfg = self.config.vision
        cap = cv2.VideoCapture(vcfg.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera index {vcfg.camera_index}.")
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, vcfg.frame_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, vcfg.frame_height)
            frame = None
            for _ in range(max(1, warmup_frames)):
                ok, frame = cap.read()
                if not ok:
                    frame = None
            if frame is None:
                raise RuntimeError(f"Failed to read frame from camera index {vcfg.camera_index}.")
            return frame
        finally:
            cap.release()

    def annotate_frame(
        self,
        frame_bgr,
        all_objects: Sequence[DetectedObject],
        disorganized_positions: Sequence[Point3D],
        selected_position: Optional[Point3D] = None,
    ):
        """Draw bounding boxes and millimeter coordinates on a copy of the frame."""
        _require_opencv()
        vis = frame_bgr.copy()
        disorg_set = {p.as_tuple() for p in disorganized_positions}
        sel_tuple = selected_position.as_tuple() if selected_position else None

        for obj in all_objects:
            bx, by, bw, bh = obj.bbox_px
            cx, cy = int(round(obj.pixel_center[0])), int(round(obj.pixel_center[1]))
            pos_tuple = obj.position.as_tuple()
            if pos_tuple == sel_tuple:
                color = (0, 255, 255)  # Yellow: next target
                tag = "NEXT"
            elif pos_tuple in disorg_set:
                color = (0, 255, 0)  # Green: disorganized red object
                tag = "DISORG"
            else:
                color = (255, 160, 0)  # Blue-ish: red object already outside disorganized zone
                tag = "IGNORE"

            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), color, 2)
            cv2.circle(vis, (cx, cy), 4, color, -1)
            label = f"{tag} ({obj.position.x:.1f}, {obj.position.y:.1f})mm"
            cv2.putText(
                vis,
                label,
                (bx, max(16, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        return vis


def generate_synthetic_workspace_frame(
    config: GantryConfig,
    pixels_per_mm: int = 2,
):
    """Create a synthetic top-down BGR workspace image for hardware-free OpenCV testing.

    Places:
      - 4 RED objects inside the disorganized zone (0..100, 0..150) mm
      - 1 RED object outside the disorganized zone at (160, 240) mm (must be ignored)
      - 2 non-RED objects (blue and green) inside the disorganized zone (must be ignored)
    """
    _require_opencv()
    width = int(config.workspace.x_max * pixels_per_mm)
    height = int(config.workspace.y_max * pixels_per_mm)
    frame = np.full((height, width, 3), 235, dtype=np.uint8)

    def mm_to_px(x_mm: float, y_mm: float) -> Tuple[int, int]:
        nx = (x_mm - config.workspace.x_min) / (config.workspace.x_max - config.workspace.x_min)
        ny = (y_mm - config.workspace.y_min) / (config.workspace.y_max - config.workspace.y_min)
        if config.vision.flip_x:
            nx = 1.0 - nx
        if config.vision.flip_y:
            ny = 1.0 - ny
        return int(round(nx * width)), int(round(ny * height))

    # Draw disorganized zone boundary outline (gray, non-red)
    p1 = mm_to_px(config.disorganized_zone.x_min, config.disorganized_zone.y_min)
    p2 = mm_to_px(config.disorganized_zone.x_max, config.disorganized_zone.y_max)
    cv2.rectangle(frame, p1, p2, (160, 160, 160), 1)

    # Synthetic objects: (x_mm, y_mm, bgr_color, radius_px)
    synthetic_items = [
        (75.0, 120.0, (20, 20, 220), 16),   # Red, disorganized
        (25.0, 30.0, (15, 25, 235), 16),    # Red, disorganized (nearest to origin!)
        (85.0, 40.0, (10, 15, 225), 16),    # Red, disorganized
        (40.0, 110.0, (25, 10, 230), 16),   # Red, disorganized
        (160.0, 240.0, (15, 20, 230), 16),  # Red, OUTSIDE disorganized zone
        (35.0, 60.0, (220, 40, 20), 16),    # Blue, inside disorganized zone (ignored)
        (60.0, 80.0, (40, 200, 30), 16),    # Green, inside disorganized zone (ignored)
    ]
    for x_mm, y_mm, bgr, radius in synthetic_items:
        cv2.circle(frame, mm_to_px(x_mm, y_mm), radius, bgr, -1)

    return frame
