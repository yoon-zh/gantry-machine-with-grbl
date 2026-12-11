"""Configuration constants and dataclasses for the gantry main controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class Point3D:
    """3D coordinate in millimeters within the gantry workspace."""

    x: float
    y: float
    z: float

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def __str__(self) -> str:
        return f"({self.x:.2f}, {self.y:.2f}, {self.z:.2f})"


@dataclass(frozen=True)
class BoundingBox3D:
    """Axis-aligned 3D bounding box in millimeters (inclusive)."""

    x_min: float
    y_min: float
    z_min: float
    x_max: float
    y_max: float
    z_max: float

    def contains(self, point: Point3D, eps: float = 1e-6) -> bool:
        return (
            self.x_min - eps <= point.x <= self.x_max + eps
            and self.y_min - eps <= point.y <= self.y_max + eps
            and self.z_min - eps <= point.z <= self.z_max + eps
        )


@dataclass(frozen=True)
class DropGridConfig:
    """Drop-off grid configuration.

    Starts at (180, 280, 10), reduces X by 30 mm until X = 30 mm,
    then steps Y down by 30 mm (280 -> 250 -> ...) and repeats.
    """

    start_x: float = 180.0
    min_x: float = 30.0
    step_x: float = 30.0
    start_y: float = 280.0
    # Default min_y=160 keeps all 30 slots cleanly outside the disorganized zone (Y <= 150).
    min_y: float = 160.0
    step_y: float = 30.0
    drop_z: float = 10.0


@dataclass(frozen=True)
class VisionConfig:
    """OpenCV fixed-camera detection settings for red objects."""

    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    # OpenCV HSV ranges for RED (wraps around H=0 and H=180)
    red_lower_1: Tuple[int, int, int] = (0, 100, 80)
    red_upper_1: Tuple[int, int, int] = (10, 255, 255)
    red_lower_2: Tuple[int, int, int] = (170, 100, 80)
    red_upper_2: Tuple[int, int, int] = (180, 255, 255)
    min_contour_area: float = 250.0
    max_contour_area: float = 150000.0
    morph_kernel_size: int = 5
    # Fallback linear mapping orientation when no calibration.json is provided
    flip_x: bool = False
    flip_y: bool = True
    calibration_file: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "calibration.json"
    )


@dataclass(frozen=True)
class GrblConfig:
    """Serial and motion settings for GRBL 1.1f on Arduino Mega."""

    port: str = "COM3"
    baud_rate: int = 115200
    serial_timeout_s: float = 2.0
    boot_delay_s: float = 2.0
    idle_poll_interval_s: float = 0.1
    idle_timeout_s: float = 120.0
    # Max speed per axis is 10 mm/s = 600 mm/min
    max_axis_speed_mm_s: float = 10.0
    # Operating feed rate (mm/min); must not exceed max_axis_speed_mm_s * 60
    feed_rate_mm_min: float = 600.0

    @property
    def max_feed_rate_mm_min(self) -> float:
        return self.max_axis_speed_mm_s * 60.0


@dataclass(frozen=True)
class GantryConfig:
    """Top-level configuration aggregating all subsystems."""

    # Workspace: 200 x 300 x 100 mm
    workspace: BoundingBox3D = field(
        default_factory=lambda: BoundingBox3D(0.0, 0.0, 0.0, 200.0, 300.0, 100.0)
    )
    # Disorganized zone: (0, 0, 0) to (100, 150, 100) mm
    disorganized_zone: BoundingBox3D = field(
        default_factory=lambda: BoundingBox3D(0.0, 0.0, 0.0, 100.0, 150.0, 100.0)
    )
    # Heights in mm (Z=0 is bed surface, Z=100 is top clearance)
    pick_z: float = 10.0
    safe_z: float = 60.0
    # Park position outside the disorganized zone so fixed camera has clear sightline
    scan_park_position: Point3D = field(default_factory=lambda: Point3D(180.0, 280.0, 60.0))
    # Pneumatic gripper actuation dwell & $21=0 guard wait time in seconds (>= 250 ms)
    gripper_dwell_s: float = 0.25
    gripper_invert: bool = False
    drop_grid: DropGridConfig = field(default_factory=DropGridConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    grbl: GrblConfig = field(default_factory=GrblConfig)
