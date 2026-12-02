"""Placeholder gripper controller.

The physical gripper is not installed yet, so this module intentionally does NOT
send any GRBL commands and instead logs 'GRIPPER CLOSE' and 'GRIPPER OPEN'.
"""

from __future__ import annotations

import logging
import time
from typing import List


class GripperController:
    """Placeholder gripper implementation that logs open/close events."""

    def __init__(self, dwell_s: float = 0.25, logger: logging.Logger | None = None) -> None:
        self._dwell_s = max(0.0, dwell_s)
        self._logger = logger or logging.getLogger("gantry.gripper")
        self._is_closed: bool = False
        self.event_log: List[str] = []

    @property
    def is_closed(self) -> bool:
        return self._is_closed

    def close(self) -> None:
        """Placeholder close action: logs 'GRIPPER CLOSE' without sending GRBL commands."""
        self._logger.info("GRIPPER CLOSE")
        self.event_log.append("GRIPPER CLOSE")
        self._is_closed = True
        if self._dwell_s > 0:
            time.sleep(self._dwell_s)

    def open(self) -> None:
        """Placeholder open action: logs 'GRIPPER OPEN' without sending GRBL commands."""
        self._logger.info("GRIPPER OPEN")
        self.event_log.append("GRIPPER OPEN")
        self._is_closed = False
        if self._dwell_s > 0:
            time.sleep(self._dwell_s)
