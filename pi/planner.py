"""Planning utilities: disorganized zone filtering, nearest-to-origin selection, and drop grid."""

from __future__ import annotations

import math
from typing import Iterable, List, Optional

from config import BoundingBox3D, DropGridConfig, Point3D


class DropGridExhaustedError(RuntimeError):
    """Raised when no more drop-off slots remain in the configured grid."""


def distance_from_origin(point: Point3D) -> float:
    """Return Euclidean distance from (0, 0, 0) to ``point`` in mm."""
    return math.sqrt(point.x ** 2 + point.y ** 2 + point.z ** 2)


def filter_disorganized_objects(
    objects: Iterable[Point3D],
    disorganized_zone: BoundingBox3D,
) -> List[Point3D]:
    """Return only objects located inside the disorganized zone."""
    return [obj for obj in objects if disorganized_zone.contains(obj)]


def select_nearest_to_origin(objects: Iterable[Point3D]) -> Optional[Point3D]:
    """Return the object nearest to (0, 0, 0), or None if empty."""
    candidates = list(objects)
    if not candidates:
        return None
    return min(candidates, key=lambda p: (distance_from_origin(p), p.x, p.y, p.z))


def sort_nearest_to_origin(objects: Iterable[Point3D]) -> List[Point3D]:
    """Sort objects in ascending order of Euclidean distance from (0, 0, 0)."""
    return sorted(objects, key=lambda p: (distance_from_origin(p), p.x, p.y, p.z))


class DropGridPlanner:
    """Generates drop-off coordinates according to the prototype placement rule.

    Starts at (180, 280, 10), reduces X by 30 mm down to X = 30 mm,
    then reduces Y by 30 mm (280 -> 250 -> ...) and resets X back to 180 mm.
    """

    def __init__(
        self,
        grid_config: DropGridConfig,
        workspace: BoundingBox3D,
    ) -> None:
        self._config = grid_config
        self._workspace = workspace
        self._slots: List[Point3D] = self._build_slots()
        self._index: int = 0

    def _build_slots(self) -> List[Point3D]:
        cfg = self._config
        if cfg.step_x <= 0 or cfg.step_y <= 0:
            raise ValueError("DropGridConfig step_x and step_y must be positive.")

        slots: List[Point3D] = []
        eps = 1e-6
        y = cfg.start_y
        while y >= cfg.min_y - eps:
            x = cfg.start_x
            while x >= cfg.min_x - eps:
                pt = Point3D(round(x, 3), round(y, 3), round(cfg.drop_z, 3))
                if not self._workspace.contains(pt):
                    raise ValueError(
                        f"Configured drop slot {pt} lies outside workspace {self._workspace}."
                    )
                slots.append(pt)
                x -= cfg.step_x
            y -= cfg.step_y
        return slots

    @property
    def total_slots(self) -> int:
        return len(self._slots)

    @property
    def remaining_slots(self) -> int:
        return len(self._slots) - self._index

    @property
    def all_slots(self) -> List[Point3D]:
        return list(self._slots)

    def next_slot(self) -> Point3D:
        """Return the next available drop-off coordinate and advance the cursor."""
        if self._index >= len(self._slots):
            raise DropGridExhaustedError(
                f"All {len(self._slots)} drop-off grid slots have been filled."
            )
        slot = self._slots[self._index]
        self._index += 1
        return slot

    def reset(self) -> None:
        """Reset slot allocation back to the first slot (180, 280, 10)."""
        self._index = 0
