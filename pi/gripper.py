"""Pneumatic gripper controller with GRBL hard-limit ($21) switching guard.

Drives Arduino Mega Digital Pin 8 (D8 / COOLANT_FLOOD via M8 and M9) while
isolating relay/solenoid switching transients from GRBL hard limits:
  1. Wait for GRBL motion to reach Idle (wait_for_idle).
  2. Block any gantry motion and disarm hard limits ($21=0).
  3. Send M8 or M9 and wait >= 250 ms for relay + solenoid settling.
  4. Re-arm hard limits ($21=1) before unblocking gantry motion.

When ``grbl=None`` (e.g. --placeholder-gripper or unit tests without GRBL),
falls back to log-only placeholder behavior.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, List, Optional, Sequence

from grbl_controller import BaseGrblController, GrblAlarmError, MockGrblController


GRIPPER_PIN_HIGH_CMD = "M8"
GRIPPER_PIN_LOW_CMD = "M9"
MIN_HARD_LIMIT_GUARD_DELAY_S = 0.25


def resolve_guard_delay_s(
    grbl: Optional[BaseGrblController],
    *,
    manage_hard_limits: bool,
    guard_delay_s: Optional[float] = None,
) -> float:
    """Return the minimum settle delay (s) required while $21=0 is disarmed."""
    if guard_delay_s is not None:
        return max(0.0, float(guard_delay_s))
    if (
        grbl is not None
        and manage_hard_limits
        and not isinstance(grbl, MockGrblController)
    ):
        return MIN_HARD_LIMIT_GUARD_DELAY_S
    return 0.0


def execute_guarded_coolant_command(
    grbl: BaseGrblController,
    cmd: str,
    *,
    wait_s: float,
    guard_s: float,
    manage_hard_limits: bool = True,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_command_sent: Optional[Callable[[], None]] = None,
) -> None:
    """Send M8/M9 while stationary with $21=0 -> toggle -> wait -> $21=1 guarding."""
    grbl.wait_for_idle()
    grbl._motion_blocked_by_gripper = True

    disarmed = False
    cmd_sent_at: Optional[float] = None
    try:
        if manage_hard_limits:
            grbl.send_command("$21=0")
            disarmed = True
        grbl.send_command(cmd)
        cmd_sent_at = time.monotonic()
        if on_command_sent is not None:
            on_command_sent()
        if wait_s > 0:
            sleep_fn(wait_s)
    finally:
        try:
            if disarmed:
                if cmd_sent_at is not None and guard_s > 0 and sleep_fn is time.sleep:
                    remaining = guard_s - (time.monotonic() - cmd_sent_at)
                    if remaining > 0:
                        time.sleep(remaining)
                grbl.send_command("$21=1")
        finally:
            grbl._motion_blocked_by_gripper = False


class GripperController:
    """Controls the pneumatic gripper via GRBL M8/M9 (or placeholder logging when grbl=None)."""

    def __init__(
        self,
        dwell_s: float = MIN_HARD_LIMIT_GUARD_DELAY_S,
        logger: Optional[logging.Logger] = None,
        *,
        grbl: Optional[BaseGrblController] = None,
        invert_logic: bool = False,
        manage_hard_limits: bool = True,
        guard_delay_s: Optional[float] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._dwell_s = max(0.0, float(dwell_s))
        self._logger = logger or logging.getLogger("gantry.gripper")
        self._grbl = grbl
        self._invert_logic = bool(invert_logic)
        self._manage_hard_limits = bool(manage_hard_limits)
        self._guard_delay_s = None if guard_delay_s is None else max(0.0, float(guard_delay_s))
        self._sleep_fn = sleep_fn
        self._pin_high: bool = False
        self._is_closed: bool = False
        self.event_log: List[str] = []

    @property
    def is_closed(self) -> bool:
        return self._is_closed

    @property
    def pin_high(self) -> bool:
        return self._pin_high

    @property
    def close_cmd(self) -> str:
        return GRIPPER_PIN_LOW_CMD if self._invert_logic else GRIPPER_PIN_HIGH_CMD

    @property
    def open_cmd(self) -> str:
        return GRIPPER_PIN_HIGH_CMD if self._invert_logic else GRIPPER_PIN_LOW_CMD

    def _resolve_guard_delay_s(self) -> float:
        return resolve_guard_delay_s(
            self._grbl,
            manage_hard_limits=self._manage_hard_limits,
            guard_delay_s=self._guard_delay_s,
        )

    def _record_command_state(self, cmd: str, event_label: str) -> None:
        self._pin_high = cmd == GRIPPER_PIN_HIGH_CMD
        self._is_closed = (not self._pin_high) if self._invert_logic else self._pin_high
        if self._grbl is None:
            self._logger.info("%s", event_label)
        else:
            self._logger.info("%s (%s)", event_label, cmd)
        self.event_log.append(event_label)

    def actuate_command(
        self,
        cmd: str,
        event_label: str,
        *,
        wait_dwell: bool = True,
    ) -> None:
        """Execute a gripper command (M8/M9) with $21=0 -> toggle -> wait -> $21=1 guard."""
        if self._grbl is None:
            self._record_command_state(cmd, event_label)
            if wait_dwell and self._dwell_s > 0:
                self._sleep_fn(self._dwell_s)
            return

        guard_s = self._resolve_guard_delay_s()
        wait_s = max(self._dwell_s if wait_dwell else 0.0, guard_s)
        execute_guarded_coolant_command(
            self._grbl,
            cmd,
            wait_s=wait_s,
            guard_s=guard_s,
            manage_hard_limits=self._manage_hard_limits,
            sleep_fn=self._sleep_fn,
            on_command_sent=lambda: self._record_command_state(cmd, event_label),
        )

    def close(self) -> None:
        """Close the gripper (M8, or M9 when inverted) under hard-limit guard."""
        self.actuate_command(self.close_cmd, "GRIPPER CLOSE")

    def open(self) -> None:
        """Open the gripper (M9, or M8 when inverted) under hard-limit guard."""
        self.actuate_command(self.open_cmd, "GRIPPER OPEN")

    def toggle(self) -> None:
        """Toggle between open and closed."""
        if self._is_closed:
            self.open()
        else:
            self.close()

    def safe_release(self) -> bool:
        """Safely de-energize D8 (M9) under hard-limit guard if currently energized."""
        if self._grbl is None or not self._pin_high:
            return False
        try:
            self.actuate_command(GRIPPER_PIN_LOW_CMD, "GRIPPER RELEASE (M9)")
        except GrblAlarmError:
            self._grbl.soft_reset()
            self._pin_high = False
            self._is_closed = bool(self._invert_logic)
        return True


def format_gripper_state(gripper: GripperController) -> str:
    """Format a concise status summary for REPL grip commands."""
    state = "CLOSED" if gripper.is_closed else "OPEN"
    pin = "HIGH (5V)" if gripper.pin_high else "LOW (0V)"
    return (
        f"Gripper={state} | D8={pin} | "
        f"Mapping(close={gripper.close_cmd}, open={gripper.open_cmd})"
    )


def run_gripper_subcommand(gripper: GripperController, args: Sequence[str]) -> str:
    """Execute ``grip [close|open|toggle|status]`` and return a formatted status string."""
    if not args:
        return format_gripper_state(gripper)
    if len(args) != 1:
        return "Usage: grip <close|open|toggle|status>"
    sub = args[0].lower()
    if sub in ("status", "s", "?"):
        return format_gripper_state(gripper)
    if sub in ("close", "c", "1"):
        gripper.close()
        return f"GRIPPER CLOSE -> {format_gripper_state(gripper)}"
    if sub in ("open", "o", "0"):
        gripper.open()
        return f"GRIPPER OPEN -> {format_gripper_state(gripper)}"
    if sub in ("toggle", "t"):
        gripper.toggle()
        action = "GRIPPER CLOSE" if gripper.is_closed else "GRIPPER OPEN"
        return f"{action} -> {format_gripper_state(gripper)}"
    return "Usage: grip <close|open|toggle|status>"
