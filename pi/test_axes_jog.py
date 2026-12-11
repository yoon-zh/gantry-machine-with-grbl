"""Interactive axis jog and position check script for the 3-axis GRBL gantry.

Allows adding or subtracting 1 mm (configurable) on X, Y, or Z and reading the
live GRBL position and limit-switch states (Arduino Mega pins D10=X, D11=Y, D12=Z
per ``grbl-Mega-1.1f.20170802/grbl/cpu_map.h`` ``CPU_MAP_2560_INITIAL``) to verify:
  1. Each axis starts at the expected origin/position and sensors trigger cleanly.
  2. Moving in the positive direction (+X, +Y, +Z) goes toward the expected side.
  3. The gantry does not drive past triggered hard-limit switches.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from axis_calibration import (
    AxisCalibrationData,
    DEFAULT_AXIS_CALIBRATION_FILE,
    DEFAULT_POSITION_FILE,
    load_gantry_position,
    save_gantry_position,
)
from config import GantryConfig, Point3D
from grbl_controller import (
    BaseGrblController,
    GrblAlarmError,
    GrblController,
    GrblError,
    GrblStatus,
    MockGrblController,
)
from gripper import GripperController, run_gripper_subcommand


LIMIT_SWITCH_PINS: Dict[str, str] = {"x": "D10", "y": "D11", "z": "D12"}
STEPPER_ENABLE_PIN: str = "D13"
DEFAULT_IDLE_LOCK_TIME_MS: int = 25
ALWAYS_ENABLED_IDLE_LOCK_TIME: int = 255
MAX_BACKOFF_STEP_MM: float = 10.0

HELP_TEXT = """\
Axis jog & position commands (default step = 1.0 mm, max speed = 10 mm/s):
  +x | x+ | x +1     Add 1 mm (or current step) to X
  -x | x- | x -1     Subtract 1 mm (or current step) from X
  +y | y+ | y +1     Add 1 mm (or current step) to Y
  -y | y- | y -1     Subtract 1 mm (or current step) from Y
  +z | z+ | z +1     Add 1 mm (or current step) to Z
  -z | z- | z -1     Subtract 1 mm (or current step) from Z
  <axis> <delta>     Move axis ('x', 'y', or 'z') by custom mm (e.g. 'x -1', 'z 2.5')
  pos | p | ?        Read current GRBL state, (X, Y, Z) position, and limit pins
  limits | lim       Show live X (D10), Y (D11), Z (D12) limit-switch states
  watch              Poll and print limit-switch transitions live until Ctrl-C
  en | enable-status Show D13 enable state ($1, $4), expected voltage, and Mega 'L' LED
  enable             Hold steppers ENABLED at idle ($1=255 + soft reset)
  disable [ms]       Disable steppers at idle ($1=<ms>, default 25 ms + soft reset)
  toggle-enable      Toggle steppers between always-enabled ($1=255) and idle-disabled
  invert-enable [0|1] Flip or set GRBL $4 enable polarity (+ soft reset to update D13)
  backoff <ax> <mm>  Carefully jog off a triggered switch when side is unknown (<= 10 mm)
  grip <cmd>         Control gripper (close|open|toggle|status) under $21=0 guard
  step <mm>          Change default step size for +x/-x/+y/-y/+z/-z (default: 1.0 mm)
  zero               Set current physical position as work origin (G92 X0 Y0 Z0)
  home               Run GRBL homing cycle ($H)
  unlock             Unlock GRBL alarm lock ($X) and restore modal state
  reset              Send GRBL soft reset (Ctrl-X) without losing Alarm safety lock
  settings | $$      Print current GRBL EEPROM settings ($$)
  help               Show this help message
  quit | exit | q    Close GRBL connection and exit

Limit switches (CPU_MAP_2560_INITIAL):
  X -> D10, Y -> D11, Z -> D12 (SN04-N NPN-NO active-LOW: $5=0, hard limits $21=1).
Enable pin (CPU_MAP_2560_INITIAL):
  Shared stepper EN -> D13 (Mega onboard 'L' LED; $4=0 active-LOW, $1=255 always on).
Tip: If an axis moves in the opposite direction of +1 mm, invert its direction in GRBL
     using the $3 direction-invert bitmask (bit 0 = X [+1], bit 1 = Y [+2], bit 2 = Z [+4]).
"""


def parse_limit_sides(spec: Optional[str]) -> Dict[str, int]:
    """Parse ``'x:-,y:-,z:+'`` into ``{'x': -1, 'y': -1, 'z': 1}``."""
    if spec is None or not spec.strip():
        return {}
    sides: Dict[str, int] = {}
    for entry in spec.split(","):
        cleaned = entry.strip().lower()
        if not cleaned:
            continue
        if ":" not in cleaned:
            raise ValueError(
                f"Invalid --limit-side entry {entry!r}; expected format like 'x:-,y:-,z:+'."
            )
        axis, sign = cleaned.split(":", 1)
        axis = axis.strip()
        sign = sign.strip()
        if axis not in LIMIT_SWITCH_PINS:
            raise ValueError(
                f"Invalid axis {axis!r} in --limit-side; expected one of x, y, z."
            )
        if sign not in ("+", "-"):
            raise ValueError(
                f"Invalid sign {sign!r} for axis {axis!r} in --limit-side; expected '+' or '-'."
            )
        sides[axis] = 1 if sign == "+" else -1
    return sides


class AxisJogSession:
    """Interactive command processor for +/-1 mm axis jogging, limit checks, and position reads."""

    def __init__(
        self,
        config: GantryConfig,
        grbl: BaseGrblController,
        step_mm: float = 1.0,
        feed_rate_mm_min: Optional[float] = None,
        enforce_bounds: bool = False,
        limit_sides: Optional[Dict[str, int]] = None,
        invert_limits: bool = False,
        manage_hard_limits: bool = True,
        axis_calibration: Optional[AxisCalibrationData] = None,
        invert_gripper: bool = False,
    ) -> None:
        if step_mm <= 0:
            raise ValueError("step_mm must be positive.")
        self.config = config
        self.grbl = grbl
        self.step_mm = float(step_mm)
        self.feed_rate_mm_min = (
            config.grbl.feed_rate_mm_min
            if feed_rate_mm_min is None
            else float(feed_rate_mm_min)
        )
        self.enforce_bounds = enforce_bounds
        self.invert_limits = bool(invert_limits)
        self.manage_hard_limits = bool(manage_hard_limits)
        self.axis_calibration = axis_calibration
        self._configured_limit_sides: Dict[str, int] = dict(limit_sides or {})
        self._blocked_dir: Dict[str, int] = {}
        self._saved_idle_delay_ms: int = DEFAULT_IDLE_LOCK_TIME_MS
        self._cached_invert_enable: bool = False
        self.gripper = GripperController(
            dwell_s=config.gripper_dwell_s,
            grbl=grbl,
            invert_logic=bool(invert_gripper or config.gripper_invert),
            manage_hard_limits=self.manage_hard_limits,
        )

    def _effective_blocked_dir(self, axis: str) -> Optional[int]:
        if axis in self._blocked_dir:
            return self._blocked_dir[axis]
        return self._configured_limit_sides.get(axis)

    def _sync_blocked_dirs(self, status: GrblStatus) -> None:
        active = set(status.limit_pins)
        for axis in list(self._blocked_dir):
            if axis.upper() not in active:
                del self._blocked_dir[axis]

    def _format_limit_summary(self, status: GrblStatus) -> str:
        active = status.limit_pins
        if not active:
            return "Limits: CLEAR"
        labels = [f"{ax} ({LIMIT_SWITCH_PINS[ax.lower()]})" for ax in active]
        return f"Limits: TRIGGERED [{', '.join(labels)}]"

    def format_position(self, status: Optional[GrblStatus] = None) -> str:
        current = status or self.grbl.get_detailed_status()
        assert current.position is not None
        pos = current.position
        ws = self.config.workspace
        bound_note = ""
        if not ws.contains(pos):
            bound_note = (
                f" [WARNING: outside workspace {ws.x_min:.0f}..{ws.x_max:.0f} x "
                f"{ws.y_min:.0f}..{ws.y_max:.0f} x {ws.z_min:.0f}..{ws.z_max:.0f} mm]"
            )
        return (
            f"State={current.state} | {current.coord_label}: "
            f"X={pos.x:.3f} mm, Y={pos.y:.3f} mm, Z={pos.z:.3f} mm{bound_note} | "
            f"{self._format_limit_summary(current)}"
        )

    def format_limits(self, status: Optional[GrblStatus] = None) -> str:
        current = status or self.grbl.get_detailed_status()
        triggered_level = "HIGH" if self.invert_limits else "LOW"
        clear_level = "LOW" if self.invert_limits else "HIGH"
        active = set(current.limit_pins)
        lines = [f"State={current.state} | Limit switches ($5={int(self.invert_limits)}):"]
        for axis, pin in LIMIT_SWITCH_PINS.items():
            is_triggered = axis.upper() in active
            state_label = (
                f"TRIGGERED ({triggered_level})"
                if is_triggered
                else f"CLEAR ({clear_level})"
            )
            side = self._effective_blocked_dir(axis)
            side_note = (
                f" [limit on {'+' if side > 0 else '-'} side]"
                if side is not None
                else ""
            )
            lines.append(f"  {axis.upper()} ({pin}): {state_label}{side_note}")
        return "\n".join(lines)

    def watch_limits(
        self, poll_interval_s: float = 0.15, max_polls: Optional[int] = None
    ) -> str:
        print("Watching limit switches (X=D10, Y=D11, Z=D12). Press Ctrl-C to stop...")
        last_key: Optional[Tuple[str, Tuple[str, ...]]] = None
        polls = 0
        try:
            while max_polls is None or polls < max_polls:
                status = self.grbl.get_detailed_status()
                key = (status.state, status.limit_pins)
                if key != last_key:
                    print(self.format_limits(status))
                    last_key = key
                polls += 1
                if max_polls is not None and polls >= max_polls:
                    break
                time.sleep(poll_interval_s)
        except KeyboardInterrupt:
            print()
        return "Stopped watching limit switches."

    @staticmethod
    def _parse_grbl_int(settings: Dict[int, str], key: int, default: int) -> int:
        raw = settings.get(key)
        if raw is None:
            return default
        return int(float(raw))

    def _refresh_after_enable_change(self) -> GrblStatus:
        """Soft-reset GRBL so $1/$4 changes take effect on D13 and restore modal state if Idle."""
        self.grbl.soft_reset()
        status = self.grbl.get_detailed_status()
        if status.state == "Idle":
            self.grbl.ensure_modal_state()
        return status

    def _wake_if_sleep(self) -> GrblStatus:
        status = self.grbl.get_detailed_status()
        if status.state == "Sleep":
            self.grbl.soft_reset()
            status = self.grbl.get_detailed_status()
        return status

    def format_enable_status(
        self,
        status: Optional[GrblStatus] = None,
        settings: Optional[Dict[int, str]] = None,
    ) -> str:
        current = status or self.grbl.get_detailed_status()
        if current.state == "Sleep" and settings is None:
            d13_high = True ^ self._cached_invert_enable
            d13_level = "HIGH (5V)" if d13_high else "LOW (0V)"
            led_state = "ON" if d13_high else "OFF"
            polarity_desc = (
                "active-HIGH enable"
                if self._cached_invert_enable
                else "active-LOW enable (default)"
            )
            return "\n".join(
                [
                    f"Enable Pin ({STEPPER_ENABLE_PIN} / PORTB7, CPU_MAP_2560_INITIAL):",
                    f"  GRBL State   : {current.state}",
                    f"  Polarity ($4): {int(self._cached_invert_enable)} ({polarity_desc}, cached)",
                    "  Steppers     : DISABLED (Sleep mode — run 'reset' or 'enable' to wake)",
                    f"  Expected {STEPPER_ENABLE_PIN} : {d13_level} | Mega 'L' LED: {led_state}",
                ]
            )

        cfg_map = settings if settings is not None else self.grbl.read_settings()
        idle_ms = self._parse_grbl_int(cfg_map, 1, DEFAULT_IDLE_LOCK_TIME_MS)
        invert_enable = self._parse_grbl_int(cfg_map, 4, 0) != 0

        self._cached_invert_enable = invert_enable
        if 0 <= idle_ms < ALWAYS_ENABLED_IDLE_LOCK_TIME:
            self._saved_idle_delay_ms = idle_ms

        if current.state == "Sleep":
            steppers_enabled = False
            stepper_desc = "DISABLED (Sleep mode)"
        elif current.state in ("Run", "Jog", "Home"):
            steppers_enabled = True
            stepper_desc = "ENABLED (in motion)"
        elif idle_ms == ALWAYS_ENABLED_IDLE_LOCK_TIME:
            steppers_enabled = True
            stepper_desc = (
                "ENABLED (holding torque ON; Alarm lock active)"
                if current.state == "Alarm"
                else "ENABLED (holding torque ON at idle)"
            )
        else:
            steppers_enabled = False
            stepper_desc = (
                f"DISABLED at idle (shafts free; auto-enables during motion + {idle_ms} ms)"
            )

        d13_high = (not steppers_enabled) ^ invert_enable
        d13_level = "HIGH (5V)" if d13_high else "LOW (0V)"
        led_state = "ON" if d13_high else "OFF"
        polarity_desc = (
            "active-HIGH enable" if invert_enable else "active-LOW enable (default)"
        )
        idle_desc = (
            "always enabled at idle"
            if idle_ms == ALWAYS_ENABLED_IDLE_LOCK_TIME
            else f"{idle_ms} ms idle delay"
        )

        return "\n".join(
            [
                f"Enable Pin ({STEPPER_ENABLE_PIN} / PORTB7, CPU_MAP_2560_INITIAL):",
                f"  GRBL State   : {current.state}",
                f"  Idle Lock ($1): {idle_ms} ({idle_desc})",
                f"  Polarity ($4): {int(invert_enable)} ({polarity_desc})",
                f"  Steppers     : {stepper_desc}",
                f"  Expected {STEPPER_ENABLE_PIN} : {d13_level} | Mega 'L' LED: {led_state}",
            ]
        )

    def _set_stepper_enable(
        self, enable: bool, idle_delay_ms: Optional[int] = None
    ) -> str:
        status = self._wake_if_sleep()
        settings = self.grbl.read_settings()
        idle_ms = self._parse_grbl_int(settings, 1, DEFAULT_IDLE_LOCK_TIME_MS)
        if 0 <= idle_ms < ALWAYS_ENABLED_IDLE_LOCK_TIME:
            self._saved_idle_delay_ms = idle_ms

        if enable:
            target_idle = ALWAYS_ENABLED_IDLE_LOCK_TIME
        elif idle_delay_ms is not None:
            if not (0 <= idle_delay_ms < ALWAYS_ENABLED_IDLE_LOCK_TIME):
                raise ValueError(
                    f"Idle delay must be between 0 and {ALWAYS_ENABLED_IDLE_LOCK_TIME - 1} ms (got {idle_delay_ms})."
                )
            target_idle = idle_delay_ms
        else:
            target_idle = self._saved_idle_delay_ms

        if idle_ms == target_idle and status.state == "Idle":
            state_word = "ENABLED" if enable else "DISABLED"
            return (
                f"Steppers are already {state_word} at idle ($1={target_idle}).\n"
                f"{self.format_enable_status(status=status, settings=settings)}"
            )

        if idle_ms != target_idle:
            self.grbl.send_command(f"$1={target_idle}")

        post_status = self._refresh_after_enable_change()
        updated_settings = dict(settings)
        updated_settings[1] = str(target_idle)
        action_msg = (
            f"Steppers set to ENABLED at idle ($1={target_idle}, soft-reset applied)."
            if enable
            else f"Steppers set to DISABLED at idle ($1={target_idle} ms, soft-reset applied)."
        )
        return (
            f"{action_msg}\n"
            f"{self.format_enable_status(status=post_status, settings=updated_settings)}"
        )

    def _toggle_stepper_enable(self) -> str:
        self._wake_if_sleep()
        settings = self.grbl.read_settings()
        idle_ms = self._parse_grbl_int(settings, 1, DEFAULT_IDLE_LOCK_TIME_MS)
        return self._set_stepper_enable(enable=(idle_ms != ALWAYS_ENABLED_IDLE_LOCK_TIME))

    def _set_invert_enable(self, target: Optional[bool] = None) -> str:
        status = self._wake_if_sleep()
        settings = self.grbl.read_settings()
        cur_inv = self._parse_grbl_int(settings, 4, 0) != 0
        new_inv = (not cur_inv) if target is None else bool(target)

        if new_inv == cur_inv and status.state == "Idle":
            return (
                f"Enable polarity is already $4={int(cur_inv)}.\n"
                f"{self.format_enable_status(status=status, settings=settings)}"
            )

        self.grbl.send_command(f"$4={int(new_inv)}")
        post_status = self._refresh_after_enable_change()
        updated_settings = dict(settings)
        updated_settings[4] = str(int(new_inv))
        return (
            f"Updated enable polarity to $4={int(new_inv)} (soft-reset applied).\n"
            f"{self.format_enable_status(status=post_status, settings=updated_settings)}"
        )

    def _jog_axis(
        self,
        axis: str,
        delta: float,
        *,
        allow_unknown_backoff: bool = False,
    ) -> str:
        status = self.grbl.get_detailed_status()
        self._sync_blocked_dirs(status)

        if status.state == "Alarm":
            return (
                f"BLOCKED: GRBL is in Alarm state ({self._format_limit_summary(status)}). "
                "Use 'backoff <x|y|z> <+/-mm>' to move off a triggered switch, or run "
                "'unlock' (or 'home') / 'reset' first."
            )

        was_triggered = axis.upper() in status.limit_pins
        if was_triggered:
            move_dir = 1 if delta > 0 else -1
            blocked = self._effective_blocked_dir(axis)
            pin = LIMIT_SWITCH_PINS[axis]
            if blocked is not None:
                if move_dir == blocked:
                    safe_sign = "-" if blocked > 0 else "+"
                    return (
                        f"BLOCKED: {axis.upper()} limit switch ({pin}) is TRIGGERED on the "
                        f"{'+' if blocked > 0 else '-'} side. Refusing to move further in that "
                        f"direction; jog '{safe_sign}{axis}' (or '{axis} {safe_sign}1') to back off."
                    )
            elif not allow_unknown_backoff:
                return (
                    f"BLOCKED: {axis.upper()} limit switch ({pin}) is TRIGGERED and the "
                    "switch side is unknown, so GRBL cannot tell which direction moves away. "
                    f"Physically clear the switch or use 'backoff {axis} <+/-mm>' "
                    f"(max {MAX_BACKOFF_STEP_MM:.0f} mm) in the away direction."
                )

        soft_limit_warning = ""
        if self.axis_calibration is not None and not self.enforce_bounds and status.position is not None:
            ax_cal = self.axis_calibration.axes[axis]
            predicted = getattr(status.position, axis) + float(delta)
            if predicted < ax_cal.min_mm - 1e-6 or predicted > ax_cal.max_mm + 1e-6:
                soft_limit_warning = (
                    f"WARNING: Target {axis.upper()}={predicted:.3f} mm is beyond calibrated limits "
                    f"[{ax_cal.min_mm:.1f}, {ax_cal.max_mm:.1f}] mm "
                    f"(switches at {ax_cal.switch_min_mm:.1f} / {ax_cal.switch_max_mm:.1f} mm). "
                    "Allowing move.\n"
                )

        dx = delta if axis == "x" else 0.0
        dy = delta if axis == "y" else 0.0
        dz = delta if axis == "z" else 0.0
        try:
            cmd = self.grbl.move_relative(
                dx=dx,
                dy=dy,
                dz=dz,
                feed_rate=self.feed_rate_mm_min,
                wait=True,
                enforce_bounds=self.enforce_bounds,
            )
        except GrblAlarmError as exc:
            if exc.alarm_code != 1:
                raise
            # ALARM:1 halts GRBL until Ctrl-X soft reset; reset keeps Alarm lock active.
            self.grbl.soft_reset()
            post_status = self.grbl.get_detailed_status()
            self._sync_blocked_dirs(post_status)
            pin = LIMIT_SWITCH_PINS[axis]
            if was_triggered and axis.upper() not in post_status.limit_pins:
                self._blocked_dir.pop(axis, None)
                return (
                    f"{soft_limit_warning}"
                    f"Limit switch {axis.upper()} ({pin}) disengaged (release ALARM:1 cleared "
                    f"via soft reset). Switch is now CLEAR; run 'unlock' to resume normal jogging.\n"
                    f"{self.format_position(post_status)}"
                )

            tripped_dir = 1 if delta > 0 else -1
            self._blocked_dir[axis] = tripped_dir
            safe_sign = "-" if tripped_dir > 0 else "+"
            return (
                f"{soft_limit_warning}"
                f"HARD LIMIT TRIGGERED (ALARM:1) while moving {axis.upper()} by {delta:+.3f} mm "
                f"({pin})! Motors halted and GRBL soft-reset to Alarm lock. Further "
                f"{'+' if tripped_dir > 0 else '-'}{axis.upper()} moves are blocked until cleared.\n"
                f"Next: run 'backoff {axis} {safe_sign}5' (or 'unlock' then '{safe_sign}{axis}') to move off the switch.\n"
                f"{self.format_position(post_status)}"
            )

        post_status = self.grbl.get_detailed_status()
        self._sync_blocked_dirs(post_status)
        return (
            f"{soft_limit_warning}"
            f"Moved {axis.upper()} by {delta:+.3f} mm ({cmd})\n"
            f"{self.format_position(post_status)}"
        )

    def _execute_backoff(self, axis: str, delta: float) -> str:
        """Perform a bounded backoff move off a triggered limit switch, even from Alarm."""
        try:
            status = self.grbl.get_detailed_status()
        except GrblAlarmError:
            self.grbl.soft_reset()
            status = self.grbl.get_detailed_status()
        self._sync_blocked_dirs(status)

        move_dir = 1 if delta > 0 else -1
        blocked = self._effective_blocked_dir(axis)
        pin = LIMIT_SWITCH_PINS[axis]
        if blocked is not None and move_dir == blocked:
            safe_sign = "-" if blocked > 0 else "+"
            return (
                f"BLOCKED: {axis.upper()} limit switch ({pin}) is on the "
                f"{'+' if blocked > 0 else '-'} side. Refusing to move further in that "
                f"direction; run 'backoff {axis} {safe_sign}{abs(delta):g}' instead."
            )

        dx = delta if axis == "x" else 0.0
        dy = delta if axis == "y" else 0.0
        dz = delta if axis == "z" else 0.0

        # Temporarily disarm $21 during bounded backoff so switch chatter or the
        # LOW->HIGH disengage edge does not re-trip ALARM:1 mid-move.
        if self.manage_hard_limits:
            self.grbl.send_command("$21=0")
        try:
            if status.state == "Alarm":
                self.grbl.send_command("$X")
            self.grbl.ensure_modal_state()
            cmd = self.grbl.move_relative(
                dx=dx,
                dy=dy,
                dz=dz,
                feed_rate=self.feed_rate_mm_min,
                wait=True,
                enforce_bounds=self.enforce_bounds,
            )
        finally:
            if self.manage_hard_limits:
                try:
                    self.grbl.send_command("$21=1")
                except GrblAlarmError:
                    self.grbl.soft_reset()

        post_status = self.grbl.get_detailed_status()
        self._sync_blocked_dirs(post_status)
        if axis.upper() not in post_status.limit_pins:
            armed_note = ", $21=1 armed" if self.manage_hard_limits else ""
            return (
                f"Moved {axis.upper()} by {delta:+.3f} mm ({cmd}) "
                f"[backoff complete: {axis.upper()} ({pin}) CLEAR{armed_note}]\n"
                f"{self.format_position(post_status)}"
            )
        return (
            f"Moved {axis.upper()} by {delta:+.3f} mm ({cmd}) "
            f"[WARNING: {axis.upper()} ({pin}) is STILL TRIGGERED — verify direction before backing off further]\n"
            f"{self.format_position(post_status)}"
        )

    def process_line(self, raw_line: str) -> Tuple[bool, str]:
        """Execute one jog command. Returns ``(keep_running, output_message)``."""
        cleaned = raw_line.strip()
        if not cleaned:
            return True, ""

        tokens = cleaned.split()
        cmd = tokens[0].lower()

        if cmd in ("quit", "exit", "q"):
            return False, "Exiting axis jog test."

        if cmd in ("help", "h"):
            return True, HELP_TEXT

        if cmd in ("pos", "p", "?"):
            return True, self.format_position()

        if cmd in ("limits", "lim", "switches"):
            return True, self.format_limits()

        if cmd == "watch":
            return True, self.watch_limits()

        if cmd in ("en", "enable-status", "en-status"):
            return True, self.format_enable_status()

        if cmd == "enable":
            return True, self._set_stepper_enable(enable=True)

        if cmd == "disable":
            if len(tokens) > 2:
                return True, "Usage: disable [ms]  (0..254, default: previous or 25 ms)"
            delay_ms = int(tokens[1]) if len(tokens) == 2 else None
            return True, self._set_stepper_enable(enable=False, idle_delay_ms=delay_ms)

        if cmd in ("toggle-enable", "toggle-en"):
            return True, self._toggle_stepper_enable()

        if cmd in ("invert-enable", "invert-en"):
            if len(tokens) == 1:
                return True, self._set_invert_enable(target=None)
            if len(tokens) == 2 and tokens[1] in ("0", "1"):
                return True, self._set_invert_enable(target=(tokens[1] == "1"))
            return True, "Usage: invert-enable [0|1]"

        if cmd == "reset":
            self.grbl.soft_reset()
            return True, f"Sent GRBL soft reset (Ctrl-X).\n{self.format_position()}"

        if cmd == "zero":
            if self.axis_calibration is not None and tokens[1:] != ["--force"]:
                return True, (
                    "Refusing 'zero' while calibrated (would reset calibrated position memory). "
                    "Run 'zero --force' to override."
                )
            self.grbl.set_work_origin_here()
            return True, f"Work origin set to (0, 0, 0) via G92.\n{self.format_position()}"

        if cmd == "home":
            self.grbl.send_command("$H", timeout_s=self.config.grbl.idle_timeout_s)
            self.grbl.wait_for_idle()
            self.grbl.ensure_modal_state()
            self._blocked_dir.clear()
            return True, f"Homing complete.\n{self.format_position()}"

        if cmd == "unlock":
            try:
                self.grbl.send_command("$X")
                self.grbl.ensure_modal_state()
            except GrblAlarmError as exc:
                self.grbl.soft_reset()
                return True, (
                    f"GRBL re-triggered alarm during unlock ({exc}). "
                    "Use 'backoff <x|y|z> <+/-mm>' directly from Alarm state to move off the switch.\n"
                    f"{self.format_position()}"
                )
            return True, f"GRBL unlocked ($X) and modal state restored.\n{self.format_position()}"

        if cmd in ("settings", "$$"):
            self.grbl.send_command("$$")
            return True, "Printed GRBL settings ($$)."

        if cmd in ("grip", "gripper"):
            return True, run_gripper_subcommand(self.gripper, tokens[1:])

        if cmd == "step":
            if len(tokens) != 2:
                return True, f"Current default step is {self.step_mm:.3f} mm. Usage: step <mm>"
            new_step = float(tokens[1])
            if new_step <= 0:
                raise ValueError("Step size must be greater than 0 mm.")
            self.step_mm = new_step
            return True, f"Default jog step set to {self.step_mm:.3f} mm."

        if cmd == "backoff":
            if len(tokens) != 3 or tokens[1].lower() not in ("x", "y", "z"):
                return True, f"Usage: backoff <x|y|z> <delta_mm> (max +/-{MAX_BACKOFF_STEP_MM:.0f} mm)"
            axis = tokens[1].lower()
            delta = float(tokens[2])
            if delta == 0.0:
                return True, "Delta is 0 mm; no move sent."
            if abs(delta) > MAX_BACKOFF_STEP_MM:
                raise ValueError(
                    f"Backoff step {delta:+.3f} mm exceeds max safe backoff ({MAX_BACKOFF_STEP_MM:.1f} mm)."
                )
            return True, self._execute_backoff(axis, delta)

        # Shorthand +/-1 mm (or current step_mm): +x, x+, -x, x-, +y, y+, -y, y-, +z, z+, -z, z-
        shorthand_map = {
            "+x": ("x", +self.step_mm),
            "x+": ("x", +self.step_mm),
            "-x": ("x", -self.step_mm),
            "x-": ("x", -self.step_mm),
            "+y": ("y", +self.step_mm),
            "y+": ("y", +self.step_mm),
            "-y": ("y", -self.step_mm),
            "y-": ("y", -self.step_mm),
            "+z": ("z", +self.step_mm),
            "z+": ("z", +self.step_mm),
            "-z": ("z", -self.step_mm),
            "z-": ("z", -self.step_mm),
        }
        if len(tokens) == 1 and cmd in shorthand_map:
            axis, delta = shorthand_map[cmd]
            return True, self._jog_axis(axis, delta)

        # Two-token form: "x +1", "x -1", "y 1", "z -1"
        if len(tokens) == 2 and cmd in ("x", "y", "z"):
            delta = float(tokens[1])
            if delta == 0.0:
                return True, "Delta is 0 mm; no move sent."
            return True, self._jog_axis(cmd, delta)

        return True, f"Unknown command {raw_line!r}. Type 'help' for usage."


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive +/-1 mm axis jog and GRBL position verification tool."
    )
    parser.add_argument("--port", default="COM3", help="Serial port for Arduino Mega (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="GRBL serial baud rate (default: 115200)")
    parser.add_argument("--step", type=float, default=1.0, help="Default jog increment in mm (default: 1.0)")
    parser.add_argument(
        "--feed",
        type=float,
        default=600.0,
        help="Jog feed rate in mm/min, capped at 600.0 (10 mm/s) (default: 600.0)",
    )
    parser.add_argument(
        "--enforce-bounds",
        action="store_true",
        help="Block relative moves that would leave the 200 x 300 x 100 mm workspace",
    )
    parser.add_argument(
        "--no-hard-limits",
        action="store_true",
        help="Skip auto-enabling GRBL hard limits ($21=1) and pin polarity ($5=0) on startup",
    )
    parser.add_argument(
        "--invert-limits",
        action="store_true",
        help="Set GRBL $5=1 for NC/active-HIGH limit switches (default: $5=0 for SN04-N NPN-NO active-LOW)",
    )
    parser.add_argument(
        "--limit-side",
        default=None,
        help="Optional switch side per axis, e.g. 'x:-,y:-,z:+' (blocks moving into a triggered switch)",
    )
    parser.add_argument(
        "--axis-calibration",
        default=str(DEFAULT_AXIS_CALIBRATION_FILE),
        help="Path to axis_calibration.json (default: pi/axis_calibration.json)",
    )
    parser.add_argument(
        "--position-file",
        default=str(DEFAULT_POSITION_FILE),
        help="Path to persisted gantry_position.json (default: pi/gantry_position.json)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Simulate jogs without opening serial hardware")
    parser.add_argument(
        "--invert-gripper",
        action="store_true",
        help="Swap gripper M8/M9 mapping (use M9 to close and M8 to open, e.g. for active-LOW relays)",
    )
    parser.add_argument("--home", action="store_true", help="Run GRBL homing cycle ($H) on startup")
    parser.add_argument("--unlock", action="store_true", help="Send GRBL alarm unlock ($X) on startup")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def load_jog_runtime(
    base_config: GantryConfig,
    axis_cal_path: Path,
    position_path: Path,
) -> Tuple[
    GantryConfig,
    Optional[AxisCalibrationData],
    Tuple[int, int, int],
    Point3D,
    Optional[Callable[[Point3D], None]],
    Optional[str],
]:
    """Load calibration + initial position if available; otherwise warn and use origin defaults."""
    if axis_cal_path.exists() and position_path.exists():
        axis_cal = AxisCalibrationData.load(axis_cal_path)
        init_pos = load_gantry_position(position_path)
        updated_cfg = replace(base_config, workspace=axis_cal.workspace)
        return (
            updated_cfg,
            axis_cal,
            axis_cal.axis_directions,
            init_pos,
            lambda pos: save_gantry_position(pos, position_path),
            None,
        )

    missing_parts = []
    if not axis_cal_path.exists():
        missing_parts.append(str(axis_cal_path))
    if not position_path.exists():
        missing_parts.append(str(position_path))
    warning = (
        f"WARNING: Machine is NOT calibrated (missing: {', '.join(missing_parts)}). "
        "Starting uncalibrated at origin (0, 0, 0) with default directions (+1, +1, +1). "
        "Run 'python pi/axis_calibration.py' to calibrate axes."
    )
    return (
        base_config,
        None,
        (1, 1, 1),
        Point3D(0.0, 0.0, 0.0),
        None,
        warning,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    limit_sides = parse_limit_sides(args.limit_side)

    base = GantryConfig()
    base = replace(
        base,
        grbl=replace(base.grbl, port=args.port, baud_rate=args.baud),
    )
    config, axis_cal, axis_directions, initial_position, pos_cb, cal_warning = load_jog_runtime(
        base,
        Path(args.axis_calibration),
        Path(args.position_file),
    )

    grbl: BaseGrblController = (
        MockGrblController(
            config.grbl,
            config.workspace,
            axis_directions=axis_directions,
            initial_position=initial_position,
            position_callback=pos_cb,
        )
        if args.dry_run
        else GrblController(
            config.grbl,
            config.workspace,
            axis_directions=axis_directions,
            initial_position=initial_position,
            position_callback=pos_cb,
        )
    )

    with grbl:
        try:
            grbl.initialize(home=args.home, unlock=args.unlock, allow_alarm=True)
        except (GrblAlarmError, GrblError):
            grbl.soft_reset()
            grbl.initialize(home=args.home, unlock=args.unlock, allow_alarm=True)

        limit_cfg: Optional[Dict[int, str]] = None
        if not args.no_hard_limits:
            try:
                limit_cfg = grbl.configure_hard_limits(
                    enable=True,
                    invert_pins=args.invert_limits,
                )
            except (GrblAlarmError, GrblError):
                grbl.soft_reset()
                limit_cfg = grbl.configure_hard_limits(
                    enable=True,
                    invert_pins=args.invert_limits,
                )

        session = AxisJogSession(
            config=config,
            grbl=grbl,
            step_mm=args.step,
            feed_rate_mm_min=args.feed,
            enforce_bounds=args.enforce_bounds,
            limit_sides=limit_sides,
            invert_limits=args.invert_limits,
            manage_hard_limits=not args.no_hard_limits,
            axis_calibration=axis_cal,
            invert_gripper=args.invert_gripper,
        )

        print("\n=== Gantry Axis Jog & Direction Test (+/-1 mm) ===")
        if cal_warning:
            print(cal_warning)
        elif axis_cal is not None:
            print(
                f"Calibrated  : X=[{axis_cal.axes['x'].min_mm:.1f}..{axis_cal.axes['x'].max_mm:.1f}] (dir {axis_cal.axes['x'].direction:+d}), "
                f"Y=[{axis_cal.axes['y'].min_mm:.1f}..{axis_cal.axes['y'].max_mm:.1f}] (dir {axis_cal.axes['y'].direction:+d}), "
                f"Z=[{axis_cal.axes['z'].min_mm:.1f}..{axis_cal.axes['z'].max_mm:.1f}] (dir {axis_cal.axes['z'].direction:+d}) | "
                f"Initial={initial_position}"
            )
        print("Limit Pins  : X=D10, Y=D11, Z=D12 (CPU_MAP_2560_INITIAL)")
        print("Enable Pin  : D13 (CPU_MAP_2560_INITIAL, Mega 'L' LED)")
        if limit_cfg is not None:
            print(f"GRBL Limits : $5={limit_cfg[5]} (invert), $21={limit_cfg[21]} (hard limits)")
        else:
            print("GRBL Limits : unchanged (--no-hard-limits)")
        print(HELP_TEXT)
        print(session.format_limits())
        print(session.format_enable_status())
        print(f"Initial -> {session.format_position()}\n")

        try:
            while True:
                try:
                    line = input("jog> ")
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting axis jog test.")
                    break

                try:
                    keep_running, message = session.process_line(line)
                except GrblAlarmError as exc:
                    print(f"Alarm: {exc}")
                    try:
                        grbl.soft_reset()
                        print(
                            "Auto-reset GRBL out of alarm halt into Alarm lock. "
                            "Run 'backoff <x|y|z> <+/-mm>' or 'unlock' to continue."
                        )
                        print(session.format_position())
                    except GrblError as reset_exc:
                        print(f"Warning: soft reset failed ({reset_exc}). Try 'reset'.")
                    continue
                except (ValueError, GrblError) as exc:
                    print(f"Error: {exc}")
                    continue

                if message:
                    print(message)
                if not keep_running:
                    break
        finally:
            try:
                session.gripper.safe_release()
            except GrblError as exc:
                print(f"Warning: failed to release gripper on exit: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
