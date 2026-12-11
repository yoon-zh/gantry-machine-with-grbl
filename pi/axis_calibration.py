"""Interactive manual axis calibration and persistent position memory for the 3-axis GRBL gantry.

Determines per-axis positive/negative directions and physical switch-to-switch travel
by manually jogging and seeking limit switches on X (D10), Y (D11), and Z (D12), backing
off 10.0 mm from each switch as a safety tolerance, and saving:
  - ``pi/axis_calibration.json`` : per-axis directions, calibrated [0..max] limits, and switch positions
  - ``pi/gantry_position.json``  : current logical (X, Y, Z) position persisted across power cycles
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple
import json

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from config import BoundingBox3D, DropGridConfig, GantryConfig, Point3D
from grbl_controller import (
    BaseGrblController,
    GrblAlarmError,
    GrblController,
    GrblError,
    GrblStatus,
    MockGrblController,
)


DEFAULT_AXIS_CALIBRATION_FILE: Path = _PI_DIR / "axis_calibration.json"
DEFAULT_POSITION_FILE: Path = _PI_DIR / "gantry_position.json"
DEFAULT_TOLERANCE_MM: float = 10.0
DEFAULT_MAX_SEEK_MM: float = 600.0
MAX_MANUAL_BACKOFF_MM: float = 15.0
LIMIT_SWITCH_PINS: Dict[str, str] = {"x": "D10", "y": "D11", "z": "D12"}
AXIS_ORDER: Tuple[str, str, str] = ("x", "y", "z")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}_",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class SingleAxisCalibration:
    """Calibration parameters for one gantry axis in millimeters."""

    direction: int
    min_mm: float
    max_mm: float
    switch_min_mm: float
    switch_max_mm: float
    raw_travel_mm: float

    def __post_init__(self) -> None:
        if isinstance(self.direction, bool) or self.direction not in (1, -1):
            raise ValueError(f"Axis direction must be +1 or -1, got {self.direction!r}.")
        if self.max_mm <= self.min_mm:
            raise ValueError(
                f"Calibrated max_mm ({self.max_mm}) must be greater than min_mm ({self.min_mm})."
            )

    def to_dict(self) -> dict:
        return {
            "direction": int(self.direction),
            "min_mm": float(self.min_mm),
            "max_mm": float(self.max_mm),
            "switch_min_mm": float(self.switch_min_mm),
            "switch_max_mm": float(self.switch_max_mm),
            "raw_travel_mm": float(self.raw_travel_mm),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SingleAxisCalibration":
        return cls(
            direction=int(data["direction"]),
            min_mm=float(data["min_mm"]),
            max_mm=float(data["max_mm"]),
            switch_min_mm=float(data["switch_min_mm"]),
            switch_max_mm=float(data["switch_max_mm"]),
            raw_travel_mm=float(data["raw_travel_mm"]),
        )


@dataclass(frozen=True)
class AxisCalibrationData:
    """Full 3-axis calibration loaded from or saved to ``pi/axis_calibration.json``."""

    axes: Dict[str, SingleAxisCalibration]
    tolerance_mm: float = DEFAULT_TOLERANCE_MM
    calibrated_at: str = ""
    version: int = 1

    def __post_init__(self) -> None:
        missing = [ax for ax in AXIS_ORDER if ax not in self.axes]
        if missing:
            raise ValueError(f"AxisCalibrationData missing axes: {', '.join(missing)}")

    @property
    def workspace(self) -> BoundingBox3D:
        x_cal = self.axes["x"]
        y_cal = self.axes["y"]
        z_cal = self.axes["z"]
        return BoundingBox3D(
            x_min=x_cal.min_mm,
            y_min=y_cal.min_mm,
            z_min=z_cal.min_mm,
            x_max=x_cal.max_mm,
            y_max=y_cal.max_mm,
            z_max=z_cal.max_mm,
        )

    @property
    def axis_directions(self) -> Tuple[int, int, int]:
        return (
            self.axes["x"].direction,
            self.axes["y"].direction,
            self.axes["z"].direction,
        )

    def to_dict(self) -> dict:
        return {
            "version": int(self.version),
            "tolerance_mm": float(self.tolerance_mm),
            "calibrated_at": self.calibrated_at or _utc_now_iso(),
            "axes": {ax: self.axes[ax].to_dict() for ax in AXIS_ORDER},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "AxisCalibrationData":
        raw_axes = data["axes"]
        axes = {ax: SingleAxisCalibration.from_dict(raw_axes[ax]) for ax in AXIS_ORDER}
        return cls(
            axes=axes,
            tolerance_mm=float(data.get("tolerance_mm", DEFAULT_TOLERANCE_MM)),
            calibrated_at=str(data.get("calibrated_at", "")),
            version=int(data.get("version", 1)),
        )

    def save(self, path: Path = DEFAULT_AXIS_CALIBRATION_FILE) -> None:
        _atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path = DEFAULT_AXIS_CALIBRATION_FILE) -> "AxisCalibrationData":
        if not path.exists():
            raise FileNotFoundError(f"Axis calibration file not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def compute_single_axis_calibration(
    raw_switch_min: float,
    raw_switch_max: float,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
) -> SingleAxisCalibration:
    """Compute calibrated [0..max] bounds and direction from raw min/max switch MPos values."""
    if tolerance_mm < 0:
        raise ValueError("tolerance_mm must be non-negative.")
    raw_travel = abs(float(raw_switch_max) - float(raw_switch_min))
    if raw_travel <= 2.0 * tolerance_mm + 1e-6:
        raise ValueError(
            f"Measured switch-to-switch travel ({raw_travel:.3f} mm) must exceed "
            f"2 x tolerance ({2.0 * tolerance_mm:.1f} mm)."
        )
    direction = 1 if float(raw_switch_max) > float(raw_switch_min) else -1
    min_mm = 0.0
    max_mm = round(raw_travel - 2.0 * tolerance_mm, 3)
    switch_min_mm = round(-tolerance_mm, 3)
    switch_max_mm = round(max_mm + tolerance_mm, 3)
    return SingleAxisCalibration(
        direction=direction,
        min_mm=min_mm,
        max_mm=max_mm,
        switch_min_mm=switch_min_mm,
        switch_max_mm=switch_max_mm,
        raw_travel_mm=round(raw_travel, 3),
    )


def save_gantry_position(
    position: Point3D,
    path: Path = DEFAULT_POSITION_FILE,
) -> None:
    """Atomically persist the current logical gantry (X, Y, Z) position to JSON."""
    payload = {
        "x": round(float(position.x), 3),
        "y": round(float(position.y), 3),
        "z": round(float(position.z), 3),
        "updated_at": _utc_now_iso(),
    }
    _atomic_write_json(path, payload)


def load_gantry_position(path: Path = DEFAULT_POSITION_FILE) -> Point3D:
    """Load persisted logical gantry (X, Y, Z) position from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Gantry position file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    return Point3D(float(data["x"]), float(data["y"]), float(data["z"]))


def apply_calibration_to_config(
    base: GantryConfig,
    cal: AxisCalibrationData,
) -> GantryConfig:
    """Return a GantryConfig whose workspace, zones, heights, and drop grid fit ``cal``."""
    ws = cal.workspace
    lx = ws.x_max - ws.x_min
    ly = ws.y_max - ws.y_min
    lz = ws.z_max - ws.z_min

    disorg = BoundingBox3D(
        x_min=ws.x_min,
        y_min=ws.y_min,
        z_min=ws.z_min,
        x_max=round(ws.x_min + 0.5 * lx, 3),
        y_max=round(ws.y_min + 0.5 * ly, 3),
        z_max=ws.z_max,
    )
    pick_z = round(min(ws.z_min + 10.0, ws.z_min + 0.2 * lz), 3)
    safe_z = round(max(pick_z, min(ws.z_max, ws.z_min + 0.6 * lz)), 3)

    margin_xy = min(20.0, 0.1 * min(lx, ly))
    start_x = round(ws.x_max - margin_xy, 3)
    min_x = round(
        min(start_x, max(ws.x_min + margin_xy, ws.x_min + min(30.0, 0.15 * lx))),
        3,
    )
    start_y = round(ws.y_max - margin_xy, 3)
    gap_y = min(10.0, 0.05 * ly)
    min_y = round(min(start_y, disorg.y_max + gap_y), 3)

    span_x = start_x - min_x
    step_x = 30.0 if (span_x >= 60.0 or span_x <= 0.0) else round(max(10.0, span_x / 2.0), 3)
    span_y = start_y - min_y
    step_y = 30.0 if (span_y >= 60.0 or span_y <= 0.0) else round(max(10.0, span_y / 2.0), 3)

    drop_grid = DropGridConfig(
        start_x=start_x,
        min_x=min_x,
        step_x=step_x,
        start_y=start_y,
        min_y=min_y,
        step_y=step_y,
        drop_z=pick_z,
    )
    scan_park = Point3D(start_x, start_y, safe_z)

    return replace(
        base,
        workspace=ws,
        disorganized_zone=disorg,
        pick_z=pick_z,
        safe_z=safe_z,
        scan_park_position=scan_park,
        drop_grid=drop_grid,
    )


REPL_HELP_TEXT = """\
Manual axis calibration commands:
  +x / -x / +y / -y / +z / -z   Test-jog one step in tentative logical direction
  <axis> <delta_mm>             Test-jog by signed mm in tentative logical direction
  step <mm>                     Set test-jog step size (default: 5.0 mm)
  dir <axis> <+|->              Set raw GRBL polarity for logical +axis
  invert <axis>                 Flip raw GRBL polarity for logical +axis
  seek <axis> <min|max>         Move axis toward selected switch and auto-backoff 10 mm
  calibrate <x|y|z>             Run guided calibration for a single axis
  backoff <axis> <raw_delta>    Bounded raw backoff off a triggered switch (<= 15 mm)
  pos | status                  Show raw MPos, tentative directions, and switch states
  limits | lim                  Show live X (D10), Y (D11), Z (D12) limit-switch states
  save                          Save calibration (when all 3 axes are calibrated)
  help                          Show this help message
  quit | exit | q               Exit without saving unless already saved
"""


class AxisCalibrationSession:
    """Manual & guided axis calibration session measuring direction and switch limits."""

    def __init__(
        self,
        config: GantryConfig,
        grbl: BaseGrblController,
        *,
        tolerance_mm: float = DEFAULT_TOLERANCE_MM,
        max_seek_mm: float = DEFAULT_MAX_SEEK_MM,
        feed_rate_mm_min: Optional[float] = None,
        step_mm: float = 5.0,
        manage_hard_limits: bool = True,
        invert_limits: bool = False,
        poll_interval_s: float = 0.05,
        output_path: Path = DEFAULT_AXIS_CALIBRATION_FILE,
        position_path: Path = DEFAULT_POSITION_FILE,
    ) -> None:
        if tolerance_mm <= 0:
            raise ValueError("tolerance_mm must be positive.")
        if max_seek_mm <= 2.0 * tolerance_mm:
            raise ValueError("max_seek_mm must be greater than 2 x tolerance_mm.")
        if step_mm <= 0:
            raise ValueError("step_mm must be positive.")

        self.config = config
        self.grbl = grbl
        self.tolerance_mm = float(tolerance_mm)
        self.max_seek_mm = float(max_seek_mm)
        self.feed_rate_mm_min = (
            config.grbl.feed_rate_mm_min
            if feed_rate_mm_min is None
            else float(feed_rate_mm_min)
        )
        max_feed = config.grbl.max_feed_rate_mm_min
        if self.feed_rate_mm_min <= 0 or self.feed_rate_mm_min > max_feed + 1e-6:
            raise ValueError(
                f"Feed rate {self.feed_rate_mm_min:.2f} mm/min violates speed limit "
                f"(0 < F <= {max_feed:.2f} mm/min)."
            )
        self.step_mm = float(step_mm)
        self.manage_hard_limits = bool(manage_hard_limits)
        self.invert_limits = bool(invert_limits)
        self.poll_interval_s = float(poll_interval_s)
        self.output_path = Path(output_path)
        self.position_path = Path(position_path)

        self.tentative_directions: Dict[str, int] = {"x": 1, "y": 1, "z": 1}
        self.axis_results: Dict[str, SingleAxisCalibration] = {}
        self.resting_logical: Dict[str, float] = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._recorded_switches: Dict[str, Dict[str, float]] = {"x": {}, "y": {}, "z": {}}

    @staticmethod
    def _axis_value(pt: Point3D, axis: str) -> float:
        return float(getattr(pt, axis))

    def _raw_pos_from_status(self, status: GrblStatus) -> Point3D:
        mpos = self.grbl._extract_raw_mpos(status)
        if mpos is not None:
            return mpos
        return Point3D(0.0, 0.0, 0.0)

    def format_limits(self, status: Optional[GrblStatus] = None) -> str:
        current = status or self.grbl.get_raw_detailed_status()
        active = set(current.limit_pins)
        triggered_level = "HIGH" if self.invert_limits else "LOW"
        clear_level = "LOW" if self.invert_limits else "HIGH"
        lines = [f"State={current.state} | Limit switches ($5={int(self.invert_limits)}):"]
        for ax in AXIS_ORDER:
            pin = LIMIT_SWITCH_PINS[ax]
            state_label = (
                f"TRIGGERED ({triggered_level})"
                if ax.upper() in active
                else f"CLEAR ({clear_level})"
            )
            lines.append(f"  {ax.upper()} ({pin}): {state_label}")
        return "\n".join(lines)

    def format_status(self, status: Optional[GrblStatus] = None) -> str:
        current = status or self.grbl.get_raw_detailed_status()
        pos = self._raw_pos_from_status(current)
        dirs = ", ".join(
            f"{ax.upper()}:{'+' if self.tentative_directions[ax] > 0 else '-'}"
            for ax in AXIS_ORDER
        )
        pins = ", ".join(current.limit_pins) if current.limit_pins else "CLEAR"
        return (
            f"State={current.state} | Raw {current.coord_label or 'MPos'}: "
            f"X={pos.x:.3f}, Y={pos.y:.3f}, Z={pos.z:.3f} mm | "
            f"Dirs=[{dirs}] | Limits={pins}"
        )

    def _backoff_raw(self, axis: str, raw_delta: float) -> GrblStatus:
        """Execute a bounded raw G91 backoff move and verify hard limits are re-armed."""
        if raw_delta == 0.0:
            raise ValueError("Backoff delta must be non-zero.")
        try:
            status = self.grbl.get_raw_detailed_status()
        except GrblAlarmError:
            self.grbl.soft_reset()
            status = self.grbl.get_raw_detailed_status()

        cmd = f"G1 {axis.upper()}{raw_delta:.3f} F{self.feed_rate_mm_min:.1f}"
        if self.manage_hard_limits:
            self.grbl.send_command("$21=0")
        try:
            if status.state == "Alarm":
                self.grbl.send_command("$X")
            self.grbl.ensure_modal_state()
            self.grbl.send_command("G91")
            try:
                self.grbl.send_command(cmd)
            finally:
                try:
                    self.grbl.send_command("G90")
                except GrblError:
                    pass
            self.grbl.wait_for_idle()
        finally:
            if self.manage_hard_limits:
                try:
                    self.grbl.send_command("$21=1")
                except GrblAlarmError:
                    self.grbl.soft_reset()

        return self.grbl.get_raw_detailed_status()

    def _test_jog_raw(self, axis: str, raw_delta: float) -> str:
        status = self.grbl.get_raw_detailed_status()
        if status.state == "Alarm":
            return (
                "BLOCKED: GRBL is in Alarm state. Run 'backoff <axis> <raw_delta>' "
                "to clear any triggered switch first."
            )
        if axis.upper() in status.limit_pins:
            return (
                f"BLOCKED: {axis.upper()} limit switch ({LIMIT_SWITCH_PINS[axis]}) is TRIGGERED. "
                f"Run 'backoff {axis} <raw_delta>' to move off the switch."
            )

        cmd = f"G1 {axis.upper()}{raw_delta:.3f} F{self.feed_rate_mm_min:.1f}"
        try:
            self.grbl.ensure_modal_state()
            self.grbl.send_command("G91")
            try:
                self.grbl.send_command(cmd)
            except GrblAlarmError:
                raise
            except Exception:
                try:
                    self.grbl.send_command("G90")
                except GrblError:
                    pass
                raise
            self.grbl.send_command("G90")
            self.grbl.wait_for_idle()
        except GrblAlarmError as exc:
            if exc.alarm_code not in (None, 1):
                raise
            self.grbl.soft_reset()
            post = self.grbl.get_raw_detailed_status()
            return (
                f"HARD LIMIT TRIGGERED during test jog on {axis.upper()} ({LIMIT_SWITCH_PINS[axis]}). "
                f"GRBL halted and soft-reset.\n{self.format_status(post)}"
            )

        post = self.grbl.get_raw_detailed_status()
        return f"Test-jogged {axis.upper()} (raw {raw_delta:+.3f} mm).\n{self.format_status(post)}"

    def seek_switch_and_backoff(self, axis: str, raw_dir: int) -> Tuple[float, float]:
        """Seek a limit switch on ``axis`` in ``raw_dir`` (+1/-1), then back off ``tolerance_mm``.

        Returns ``(raw_switch_mpos, raw_backed_off_mpos)``.
        """
        if axis not in AXIS_ORDER:
            raise ValueError(f"Invalid axis {axis!r}; expected one of x, y, z.")
        if raw_dir not in (1, -1):
            raise ValueError(f"raw_dir must be +1 or -1, got {raw_dir!r}.")

        start_status = self.grbl.get_raw_detailed_status()
        if start_status.state == "Alarm":
            raise GrblError(
                "GRBL is currently in Alarm state. Clear and unlock any active limit switch first."
            )
        if axis.upper() in start_status.limit_pins:
            raise GrblError(
                f"{axis.upper()} limit switch ({LIMIT_SWITCH_PINS[axis]}) is already TRIGGERED "
                "before starting seek; back off first."
            )
        start_raw = self._axis_value(self._raw_pos_from_status(start_status), axis)

        self.grbl.ensure_modal_state()
        seek_delta = raw_dir * self.max_seek_mm
        cmd = f"G1 {axis.upper()}{seek_delta:.3f} F{self.feed_rate_mm_min:.1f}"

        timeout_s = max(
            self.config.grbl.idle_timeout_s,
            (self.max_seek_mm / (self.feed_rate_mm_min / 60.0)) + 15.0,
        )
        deadline = time.monotonic() + timeout_s
        t0 = time.monotonic()
        seen_run = False
        tripped = False

        try:
            self.grbl.send_command("G91")
            try:
                self.grbl.send_command(cmd)
            except GrblAlarmError as exc:
                if exc.alarm_code not in (None, 1):
                    raise
                tripped = True

            while not tripped:
                try:
                    status = self.grbl.get_raw_detailed_status()
                except GrblAlarmError as exc:
                    if exc.alarm_code not in (None, 1):
                        raise
                    tripped = True
                    break

                if status.state in ("Run", "Jog"):
                    seen_run = True
                if status.state == "Alarm" or axis.upper() in status.limit_pins:
                    tripped = True
                    break
                if status.state == "Idle":
                    cur_raw = self._axis_value(self._raw_pos_from_status(status), axis)
                    if (
                        abs(cur_raw - start_raw) >= self.max_seek_mm - 0.5
                        or seen_run
                        or (time.monotonic() - t0) >= 0.35
                    ):
                        try:
                            self.grbl.send_command("G90")
                        except GrblError:
                            pass
                        raise GrblError(
                            f"Moved {self.max_seek_mm:.1f} mm on {axis.upper()} without "
                            f"triggering limit switch ({LIMIT_SWITCH_PINS[axis]})."
                        )

                if time.monotonic() >= deadline:
                    self.grbl.feed_hold()
                    self.grbl.soft_reset()
                    raise GrblError(
                        f"Timed out seeking {axis.upper()} limit switch after {timeout_s:.1f} s."
                    )
                if self.poll_interval_s > 0:
                    time.sleep(self.poll_interval_s)
        except KeyboardInterrupt:
            self.grbl.feed_hold()
            self.grbl.soft_reset()
            raise

        self.grbl.soft_reset()
        tripped_status = self.grbl.get_raw_detailed_status()
        if tripped_status.limit_pins and axis.upper() not in tripped_status.limit_pins:
            raise GrblError(
                f"Unexpected limit switch triggered ({','.join(tripped_status.limit_pins)}) "
                f"while seeking {axis.upper()} ({LIMIT_SWITCH_PINS[axis]})."
            )
        raw_switch_pos = self._axis_value(self._raw_pos_from_status(tripped_status), axis)

        backoff_delta = -raw_dir * self.tolerance_mm
        post_status = self._backoff_raw(axis, backoff_delta)
        if axis.upper() in post_status.limit_pins:
            raise GrblError(
                f"{axis.upper()} limit switch ({LIMIT_SWITCH_PINS[axis]}) is STILL TRIGGERED "
                f"after {self.tolerance_mm:.1f} mm backoff! Verify switch wiring and direction."
            )
        raw_backed_off_pos = self._axis_value(self._raw_pos_from_status(post_status), axis)
        return raw_switch_pos, raw_backed_off_pos

    def save_results(
        self,
        resting_position: Optional[Point3D] = None,
    ) -> Tuple[AxisCalibrationData, Point3D]:
        """Validate all 3 axes are calibrated, save ``axis_calibration.json`` and ``gantry_position.json``."""
        missing = [ax for ax in AXIS_ORDER if ax not in self.axis_results]
        if missing:
            raise ValueError(
                f"Cannot save calibration; missing axes: {', '.join(ax.upper() for ax in missing)}."
            )
        cal_data = AxisCalibrationData(
            axes={ax: self.axis_results[ax] for ax in AXIS_ORDER},
            tolerance_mm=self.tolerance_mm,
            calibrated_at=_utc_now_iso(),
        )
        pos = resting_position or Point3D(
            round(self.resting_logical["x"], 3),
            round(self.resting_logical["y"], 3),
            round(self.resting_logical["z"], 3),
        )
        cal_data.save(self.output_path)
        save_gantry_position(pos, self.position_path)
        return cal_data, pos

    def _clear_initial_switches_wizard(
        self,
        input_fn: Callable[[str], str],
        print_fn: Callable[[str], None],
    ) -> bool:
        while True:
            try:
                status = self.grbl.get_raw_detailed_status()
            except GrblAlarmError:
                self.grbl.soft_reset()
                status = self.grbl.get_raw_detailed_status()

            if status.state != "Alarm" and not status.limit_pins:
                return True

            print_fn("\nGRBL is halted or a limit switch is currently TRIGGERED:")
            print_fn(self.format_limits(status))
            if not status.limit_pins and status.state == "Alarm":
                ans = input_fn("No switches are triggered. Unlock GRBL ($X) now? [Y/n]: ").strip().lower()
                if ans in ("", "y", "yes"):
                    self.grbl.send_command("$X")
                    self.grbl.ensure_modal_state()
                    continue
                return False

            raw_cmd = input_fn(
                "Enter 'backoff <x|y|z> <+/-mm>' (<= 15 mm) to clear, 'limits', or 'quit': "
            ).strip()
            if not raw_cmd:
                continue
            low = raw_cmd.lower()
            if low in ("q", "quit", "exit", "abort"):
                return False
            if low in ("limits", "lim", "pos", "?"):
                continue
            tokens = raw_cmd.split()
            if len(tokens) == 3 and tokens[0].lower() == "backoff" and tokens[1].lower() in AXIS_ORDER:
                ax = tokens[1].lower()
                delta = float(tokens[2])
                if abs(delta) > MAX_MANUAL_BACKOFF_MM:
                    print_fn(f"Refused: manual backoff must be <= {MAX_MANUAL_BACKOFF_MM:.0f} mm.")
                    continue
                post = self._backoff_raw(ax, delta)
                print_fn(self.format_status(post))
            else:
                print_fn("Expected: backoff <x|y|z> <+/-mm>, limits, or quit.")

    def _calibrate_single_axis_wizard(
        self,
        ax: str,
        input_fn: Callable[[str], str],
        print_fn: Callable[[str], None],
    ) -> bool:
        ax_up = ax.upper()
        pin = LIMIT_SWITCH_PINS[ax]
        print_fn(f"\n--- Calibrating {ax_up} Axis (Limit Pin {pin}) ---")
        print_fn(
            f"Step 1 ({ax_up} Direction): Test-jog with '+', '-', or signed mm (e.g. '+5', '-5').\n"
            f"Type 'invert' if +{ax_up} moves opposite to your desired positive direction,\n"
            f"or press Enter ('done') once +{ax_up} and -{ax_up} directions are verified."
        )

        tentative_dir = self.tentative_directions[ax]
        while True:
            dir_label = "raw +" if tentative_dir > 0 else "raw -"
            cmd = input_fn(
                f"[{ax_up} dir: +{ax_up}={dir_label}, step={self.step_mm:g}mm] "
                "jog (+/-/mm/invert/dir +|-/done/quit)> "
            ).strip()
            low = cmd.lower()
            if low in ("", "done", "ok", "next"):
                break
            if low in ("q", "quit", "exit", "abort"):
                return False
            if low in ("invert", "flip"):
                tentative_dir = -tentative_dir
                self.tentative_directions[ax] = tentative_dir
                print_fn(
                    f"Flipped {ax_up} polarity: +{ax_up} is now {'raw +' if tentative_dir > 0 else 'raw -'}."
                )
                continue
            if low in ("dir +", "dir +1", "+dir"):
                tentative_dir = 1
                self.tentative_directions[ax] = 1
                print_fn(f"Set +{ax_up} = raw +.")
                continue
            if low in ("dir -", "dir -1", "-dir"):
                tentative_dir = -1
                self.tentative_directions[ax] = -1
                print_fn(f"Set +{ax_up} = raw -.")
                continue
            if low in ("pos", "limits", "lim", "?"):
                print_fn(self.format_status())
                continue
            if low.startswith("step "):
                new_step = float(low.split(None, 1)[1])
                if new_step <= 0:
                    print_fn("Step size must be > 0 mm.")
                else:
                    self.step_mm = new_step
                continue
            if low.startswith("backoff "):
                parts = low.split()
                if len(parts) == 2:
                    delta = float(parts[1])
                elif len(parts) == 3 and parts[1] == ax:
                    delta = float(parts[2])
                else:
                    print_fn(f"Usage: backoff <+/-mm> (or backoff {ax} <+/-mm>)")
                    continue
                if abs(delta) > MAX_MANUAL_BACKOFF_MM:
                    print_fn(f"Refused: backoff must be <= {MAX_MANUAL_BACKOFF_MM:.0f} mm.")
                    continue
                post = self._backoff_raw(ax, delta)
                print_fn(self.format_status(post))
                continue

            if low in ("+", f"+{ax}", f"{ax}+"):
                logical_delta = self.step_mm
            elif low in ("-", f"-{ax}", f"{ax}-"):
                logical_delta = -self.step_mm
            else:
                try:
                    logical_delta = float(low)
                except ValueError:
                    print_fn(
                        "Unrecognized input. Use '+', '-', '<mm>', 'invert', 'backoff <mm>', or Enter to continue."
                    )
                    continue

            if logical_delta == 0.0:
                continue
            print_fn(self._test_jog_raw(ax, tentative_dir * logical_delta))

        self.tentative_directions[ax] = tentative_dir

        while True:
            choice = input_fn(
                f"Step 2 ({ax_up} First Switch): Seek 'min' (-{ax_up}) or 'max' (+{ax_up}) first? [min/max] (default: min): "
            ).strip().lower()
            if choice in ("", "min", "-"):
                first_target = "min"
                break
            if choice in ("max", "+"):
                first_target = "max"
                break
            if choice in ("q", "quit", "exit", "abort"):
                return False
            print_fn("Please enter 'min' or 'max'.")

        first_logical_dir = -1 if first_target == "min" else 1
        first_raw_dir = tentative_dir * first_logical_dir
        confirm1 = input_fn(
            f"Ready to seek {ax_up} {first_target.upper()} switch "
            f"(raw {'+' if first_raw_dir > 0 else '-'}, <= {self.feed_rate_mm_min / 60.0:.1f} mm/s). "
            "Press Enter to start (Ctrl-C aborts), or 'quit': "
        ).strip().lower()
        if confirm1 in ("q", "quit", "exit", "abort"):
            return False

        raw_sw1, backed1 = self.seek_switch_and_backoff(ax, first_raw_dir)
        print_fn(
            f"Hit switch at raw {ax_up}={raw_sw1:.3f} mm and backed off {self.tolerance_mm:.1f} mm "
            f"to raw {ax_up}={backed1:.3f} mm."
        )

        while True:
            side_ans = input_fn(
                f"Confirm which limit switch was just reached ('min' or 'max', Enter={first_target}): "
            ).strip().lower()
            if side_ans == "":
                actual_first = first_target
                break
            if side_ans in ("min", "max"):
                actual_first = side_ans
                break
            print_fn("Please type 'min' or 'max' (or press Enter).")

        if actual_first != first_target:
            tentative_dir = -tentative_dir
            self.tentative_directions[ax] = tentative_dir
            print_fn(
                f"Updated {ax_up} polarity based on confirmed {actual_first.upper()} switch: "
                f"+{ax_up} = {'raw +' if tentative_dir > 0 else 'raw -'}."
            )

        other_side = "max" if actual_first == "min" else "min"
        second_raw_dir = -first_raw_dir
        confirm2 = input_fn(
            f"Step 3 ({ax_up} Opposite Switch): Ready to seek {ax_up} {other_side.upper()} switch "
            f"(raw {'+' if second_raw_dir > 0 else '-'}). Press Enter to start, or 'quit': "
        ).strip().lower()
        if confirm2 in ("q", "quit", "exit", "abort"):
            return False

        raw_sw2, backed2 = self.seek_switch_and_backoff(ax, second_raw_dir)
        print_fn(
            f"Hit {other_side.upper()} switch at raw {ax_up}={raw_sw2:.3f} mm and backed off "
            f"{self.tolerance_mm:.1f} mm to raw {ax_up}={backed2:.3f} mm."
        )

        raw_sw_min, raw_sw_max = (
            (raw_sw1, raw_sw2) if actual_first == "min" else (raw_sw2, raw_sw1)
        )
        ax_cal = compute_single_axis_calibration(
            raw_sw_min, raw_sw_max, tolerance_mm=self.tolerance_mm
        )
        self.axis_results[ax] = ax_cal
        self.tentative_directions[ax] = ax_cal.direction
        self.resting_logical[ax] = 0.0 if other_side == "min" else ax_cal.max_mm

        print_fn(
            f"Calibrated {ax_up}: direction={'+1' if ax_cal.direction > 0 else '-1'}, "
            f"usable=[{ax_cal.min_mm:.1f}, {ax_cal.max_mm:.1f}] mm, "
            f"switches=[{ax_cal.switch_min_mm:.1f}, {ax_cal.switch_max_mm:.1f}] mm "
            f"(raw travel={ax_cal.raw_travel_mm:.1f} mm), "
            f"current {ax_up}={self.resting_logical[ax]:.1f} mm"
        )
        return True

    def run_wizard(
        self,
        input_fn: Callable[[str], str] = input,
        print_fn: Callable[[str], None] = print,
    ) -> Tuple[AxisCalibrationData, Point3D]:
        """Run the interactive step-by-step calibration wizard across X, Y, and Z."""
        print_fn("\n=== Gantry Manual Axis & Limit-Switch Calibration ===")
        print_fn(
            f"Tolerance : {self.tolerance_mm:.1f} mm backoff from each limit switch\n"
            f"Feed Rate : {self.feed_rate_mm_min:.1f} mm/min ({self.feed_rate_mm_min / 60.0:.1f} mm/s)\n"
            f"Output    : {self.output_path}\n"
            f"Position  : {self.position_path}"
        )

        if not self._clear_initial_switches_wizard(input_fn, print_fn):
            raise RuntimeError("Axis calibration aborted while clearing initial limit switches.")

        for ax in AXIS_ORDER:
            ok = self._calibrate_single_axis_wizard(ax, input_fn, print_fn)
            if not ok:
                raise RuntimeError(f"Axis calibration aborted by operator during {ax.upper()} axis.")

        cal_data, pos = self.save_results()
        print_fn("\n=== Axis Calibration Complete ===")
        for ax in AXIS_ORDER:
            c = cal_data.axes[ax]
            print_fn(
                f"  {ax.upper()}: dir={'+1' if c.direction > 0 else '-1'} | "
                f"range=[{c.min_mm:.1f}, {c.max_mm:.1f}] mm | "
                f"switches=[{c.switch_min_mm:.1f}, {c.switch_max_mm:.1f}] mm"
            )
        print_fn(f"Saved axis calibration to {self.output_path}")
        print_fn(f"Saved current position {pos} to {self.position_path}")
        return cal_data, pos

    def process_line(self, raw_line: str) -> Tuple[bool, str]:
        """Process one manual calibration REPL command. Returns ``(keep_running, message)``."""
        cleaned = raw_line.strip()
        if not cleaned:
            return True, ""

        tokens = cleaned.split()
        cmd = tokens[0].lower()

        if cmd in ("quit", "exit", "q"):
            return False, "Exiting axis calibration."
        if cmd in ("help", "h"):
            return True, REPL_HELP_TEXT
        if cmd in ("pos", "status", "p", "?"):
            return True, self.format_status()
        if cmd in ("limits", "lim", "switches"):
            return True, self.format_limits()
        if cmd == "step":
            if len(tokens) != 2:
                return True, f"Current step: {self.step_mm:.3f} mm. Usage: step <mm>"
            val = float(tokens[1])
            if val <= 0:
                raise ValueError("Step size must be positive.")
            self.step_mm = val
            return True, f"Test-jog step set to {self.step_mm:.3f} mm."
        if cmd == "dir" and len(tokens) == 3 and tokens[1].lower() in AXIS_ORDER:
            ax = tokens[1].lower()
            sign = tokens[2]
            if sign not in ("+", "+1", "-", "-1"):
                raise ValueError("Usage: dir <x|y|z> <+|->")
            self.tentative_directions[ax] = 1 if sign in ("+", "+1") else -1
            return True, (
                f"Set {ax.upper()} polarity: +{ax.upper()} = "
                f"{'raw +' if self.tentative_directions[ax] > 0 else 'raw -'}."
            )
        if cmd == "invert" and len(tokens) == 2 and tokens[1].lower() in AXIS_ORDER:
            ax = tokens[1].lower()
            self.tentative_directions[ax] = -self.tentative_directions[ax]
            return True, (
                f"Flipped {ax.upper()} polarity: +{ax.upper()} = "
                f"{'raw +' if self.tentative_directions[ax] > 0 else 'raw -'}."
            )
        if cmd == "backoff":
            if len(tokens) != 3 or tokens[1].lower() not in AXIS_ORDER:
                return True, f"Usage: backoff <x|y|z> <raw_delta_mm> (<= {MAX_MANUAL_BACKOFF_MM:.0f} mm)"
            ax = tokens[1].lower()
            delta = float(tokens[2])
            if abs(delta) > MAX_MANUAL_BACKOFF_MM:
                raise ValueError(f"Backoff step must be <= {MAX_MANUAL_BACKOFF_MM:.0f} mm.")
            post = self._backoff_raw(ax, delta)
            return True, self.format_status(post)
        if cmd == "seek":
            if (
                len(tokens) != 3
                or tokens[1].lower() not in AXIS_ORDER
                or tokens[2].lower() not in ("min", "max")
            ):
                return True, "Usage: seek <x|y|z> <min|max>"
            ax = tokens[1].lower()
            side = tokens[2].lower()
            logical_dir = -1 if side == "min" else 1
            raw_dir = self.tentative_directions[ax] * logical_dir
            sw_pos, backed_pos = self.seek_switch_and_backoff(ax, raw_dir)
            self._recorded_switches[ax][side] = sw_pos
            msg = (
                f"Seek {ax.upper()} {side.upper()} complete: switch at raw {sw_pos:.3f} mm, "
                f"backed off {self.tolerance_mm:.1f} mm to raw {backed_pos:.3f} mm."
            )
            if "min" in self._recorded_switches[ax] and "max" in self._recorded_switches[ax]:
                ax_cal = compute_single_axis_calibration(
                    self._recorded_switches[ax]["min"],
                    self._recorded_switches[ax]["max"],
                    tolerance_mm=self.tolerance_mm,
                )
                self.axis_results[ax] = ax_cal
                self.tentative_directions[ax] = ax_cal.direction
                self.resting_logical[ax] = 0.0 if side == "min" else ax_cal.max_mm
                msg += (
                    f"\nComputed {ax.upper()}: range=[0.0, {ax_cal.max_mm:.1f}] mm, "
                    f"dir={'+1' if ax_cal.direction > 0 else '-1'}, "
                    f"current {ax.upper()}={self.resting_logical[ax]:.1f} mm."
                )
            return True, msg
        if cmd == "calibrate" and len(tokens) == 2 and tokens[1].lower() in AXIS_ORDER:
            ok = self._calibrate_single_axis_wizard(tokens[1].lower(), input, print)
            return True, (
                f"Calibrated {tokens[1].upper()}." if ok else f"Cancelled {tokens[1].upper()} calibration."
            )
        if cmd == "save":
            cal_data, pos = self.save_results()
            return True, (
                f"Saved axis calibration to {self.output_path} and position {pos} to {self.position_path}."
            )

        shorthand = {
            "+x": ("x", 1),
            "x+": ("x", 1),
            "-x": ("x", -1),
            "x-": ("x", -1),
            "+y": ("y", 1),
            "y+": ("y", 1),
            "-y": ("y", -1),
            "y-": ("y", -1),
            "+z": ("z", 1),
            "z+": ("z", 1),
            "-z": ("z", -1),
            "z-": ("z", -1),
        }
        if len(tokens) == 1 and cmd in shorthand:
            ax, sign = shorthand[cmd]
            raw_delta = self.tentative_directions[ax] * sign * self.step_mm
            return True, self._test_jog_raw(ax, raw_delta)
        if len(tokens) == 2 and cmd in AXIS_ORDER:
            logical_delta = float(tokens[1])
            if logical_delta == 0.0:
                return True, "Delta is 0 mm; no move sent."
            raw_delta = self.tentative_directions[cmd] * logical_delta
            return True, self._test_jog_raw(cmd, raw_delta)

        return True, f"Unknown command {raw_line!r}. Type 'help' for usage."


def _parse_mock_travel(spec: str, tolerance_mm: float) -> Dict[str, Tuple[float, float]]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated travel lengths for --mock-travel, got {spec!r}.")
    bounds: Dict[str, Tuple[float, float]] = {}
    for ax, raw in zip(AXIS_ORDER, parts):
        travel = float(raw)
        if travel <= 2.0 * tolerance_mm + 1e-6:
            raise ValueError(
                f"Mock travel {travel} mm for {ax.upper()} must exceed 2 x tolerance ({2*tolerance_mm} mm)."
            )
        half = travel / 2.0
        bounds[ax] = (-half, half)
    return bounds


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manual axis & limit-switch calibration tool for the 3-axis GRBL gantry."
    )
    parser.add_argument("--port", default="COM3", help="Serial port for Arduino Mega (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="GRBL serial baud rate (default: 115200)")
    parser.add_argument(
        "--feed",
        type=float,
        default=600.0,
        help="Calibration feed rate in mm/min, capped at 600.0 (10 mm/s) (default: 600.0)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_TOLERANCE_MM,
        help="Backoff tolerance in mm from each limit switch (default: 10.0)",
    )
    parser.add_argument(
        "--max-travel",
        type=float,
        default=DEFAULT_MAX_SEEK_MM,
        help="Max seek distance in mm before aborting if no switch triggers (default: 600.0)",
    )
    parser.add_argument("--step", type=float, default=5.0, help="Default test-jog increment in mm (default: 5.0)")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_AXIS_CALIBRATION_FILE),
        help="Output axis calibration JSON path (default: pi/axis_calibration.json)",
    )
    parser.add_argument(
        "--position-file",
        default=str(DEFAULT_POSITION_FILE),
        help="Output gantry position JSON path (default: pi/gantry_position.json)",
    )
    parser.add_argument(
        "--repl",
        action="store_true",
        help="Start directly in manual calibration REPL instead of the guided wizard",
    )
    parser.add_argument(
        "--invert-limits",
        action="store_true",
        help="Set GRBL $5=1 for NC/active-HIGH limit switches (default: $5=0)",
    )
    parser.add_argument(
        "--no-hard-limits",
        action="store_true",
        help="Leave GRBL $5 and $21 unchanged instead of enabling hard limits",
    )
    parser.add_argument("--dry-run", action="store_true", help="Simulate axis calibration without serial hardware")
    parser.add_argument(
        "--mock-travel",
        default="260,180,90",
        help="Simulated raw switch-to-switch X,Y,Z travel in mm for --dry-run (default: 260,180,90)",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    base = GantryConfig()
    config = replace(base, grbl=replace(base.grbl, port=args.port, baud_rate=args.baud))

    mock_bounds = (
        _parse_mock_travel(args.mock_travel, args.tolerance)
        if args.dry_run
        else None
    )
    grbl: BaseGrblController = (
        MockGrblController(config.grbl, config.workspace, mock_switch_bounds=mock_bounds)
        if args.dry_run
        else GrblController(config.grbl, config.workspace)
    )

    with grbl:
        try:
            grbl.initialize(allow_alarm=True)
        except (GrblAlarmError, GrblError):
            grbl.soft_reset()
            grbl.initialize(allow_alarm=True)

        if not args.no_hard_limits:
            try:
                grbl.configure_hard_limits(enable=True, invert_pins=args.invert_limits)
            except (GrblAlarmError, GrblError):
                grbl.soft_reset()
                grbl.configure_hard_limits(enable=True, invert_pins=args.invert_limits)

        session = AxisCalibrationSession(
            config=config,
            grbl=grbl,
            tolerance_mm=args.tolerance,
            max_seek_mm=args.max_travel,
            feed_rate_mm_min=args.feed,
            step_mm=args.step,
            manage_hard_limits=not args.no_hard_limits,
            invert_limits=args.invert_limits,
            poll_interval_s=0.0 if args.dry_run else 0.05,
            output_path=Path(args.output),
            position_path=Path(args.position_file),
        )

        if args.repl:
            print("\n=== Gantry Manual Axis Calibration REPL ===")
            print(REPL_HELP_TEXT)
            print(session.format_status())
            while True:
                try:
                    line = input("cal> ")
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting axis calibration.")
                    break
                try:
                    keep, msg = session.process_line(line)
                except (ValueError, GrblError) as exc:
                    print(f"Error: {exc}")
                    continue
                if msg:
                    print(msg)
                if not keep:
                    break
        else:
            try:
                session.run_wizard()
            except (KeyboardInterrupt, RuntimeError, ValueError, GrblError) as exc:
                print(f"\nCalibration stopped: {exc}")
                return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
