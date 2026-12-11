"""GRBL 1.1f serial controller and dry-run mock for the Arduino Mega gantry."""

from __future__ import annotations

import logging
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

try:
    import serial
except ImportError:  # pragma: no cover - handled cleanly when running without pyserial
    serial = None  # type: ignore[assignment]

from config import BoundingBox3D, GrblConfig, Point3D


class GrblError(RuntimeError):
    """Raised on GRBL protocol errors, alarms, or motion timeouts."""


class GrblAlarmError(GrblError):
    """Raised when GRBL enters an ALARM state (e.g. ALARM:1 hard limit)."""

    def __init__(
        self,
        message: str,
        alarm_code: Optional[int] = None,
        raw_line: str = "",
    ) -> None:
        super().__init__(message)
        self.alarm_code = alarm_code
        self.raw_line = raw_line


def _parse_alarm_code(line: str) -> Optional[int]:
    match = re.search(r"ALARM:\s*(\d+)", line, re.IGNORECASE)
    return int(match.group(1)) if match else None


_POS_FIELD_RE = re.compile(
    r"(MPos|WPos):([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?)"
)
_WCO_FIELD_RE = re.compile(
    r"WCO:([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?),([-+]?\d+(?:\.\d+)?)"
)
_PIN_FIELD_RE = re.compile(r"Pn:([A-Za-z]+)")
_ACC_FIELD_RE = re.compile(r"A:([A-Za-z]+)")
_OVR_FIELD_RE = re.compile(r"Ov:.+")
_SETTING_LINE_RE = re.compile(r"^\$(\d+)=(.+)$")
_G1_AXIS_RE = re.compile(r"\b([XYZ])([-+]?\d+(?:\.\d+)?)\b", re.IGNORECASE)


@dataclass(frozen=True)
class GrblStatus:
    """Parsed GRBL 1.1f real-time status report including pin and accessory states."""

    state: str
    position: Optional[Point3D]
    coord_label: str
    pins: FrozenSet[str] = frozenset()
    wco: Optional[Point3D] = None
    raw_report: str = ""
    accessories: FrozenSet[str] = frozenset()
    has_override_report: bool = False

    @property
    def limit_pins(self) -> Tuple[str, ...]:
        """Return active limit-switch axes in canonical (X, Y, Z) order."""
        return tuple(axis for axis in ("X", "Y", "Z") if axis in self.pins)

    @property
    def flood_coolant(self) -> Optional[bool]:
        """Hardware COOLANT_FLOOD (D8) state if included in this report, else None."""
        if "F" in self.accessories:
            return True
        if self.has_override_report:
            return False
        return None


def parse_grbl_status_full(report: str) -> GrblStatus:
    """Parse a GRBL 1.1f '<State|MPos:x,y,z|Pn:XYZ|Ov:...|A:F>' status report."""
    cleaned = report.strip()
    if not (cleaned.startswith("<") and cleaned.endswith(">")):
        raise GrblError(f"Malformed GRBL status report: {report!r}")

    inner = cleaned[1:-1]
    parts = inner.split("|")
    state = parts[0]

    pos: Optional[Point3D] = None
    coord_label = ""
    pins: FrozenSet[str] = frozenset()
    wco: Optional[Point3D] = None
    accessories: FrozenSet[str] = frozenset()
    has_override_report = False

    for field in parts[1:]:
        if pos is None:
            pos_match = _POS_FIELD_RE.fullmatch(field)
            if pos_match:
                coord_label = pos_match.group(1)
                pos = Point3D(
                    float(pos_match.group(2)),
                    float(pos_match.group(3)),
                    float(pos_match.group(4)),
                )
                continue
        if wco is None:
            wco_match = _WCO_FIELD_RE.fullmatch(field)
            if wco_match:
                wco = Point3D(
                    float(wco_match.group(1)),
                    float(wco_match.group(2)),
                    float(wco_match.group(3)),
                )
                continue
        pin_match = _PIN_FIELD_RE.fullmatch(field)
        if pin_match:
            pins = frozenset(pin_match.group(1).upper())
            continue
        if _OVR_FIELD_RE.fullmatch(field):
            has_override_report = True
            continue
        acc_match = _ACC_FIELD_RE.fullmatch(field)
        if acc_match:
            accessories = frozenset(acc_match.group(1).upper())
            has_override_report = True

    return GrblStatus(
        state=state,
        position=pos,
        coord_label=coord_label,
        pins=pins,
        wco=wco,
        raw_report=cleaned,
        accessories=accessories,
        has_override_report=has_override_report,
    )


def parse_grbl_status(report: str) -> Tuple[str, Optional[Point3D], str]:
    """Parse a GRBL 1.1f '<State|MPos:x,y,z|...>' status report.

    Returns ``(state, position_or_none, coord_label)`` where ``coord_label`` is
    ``"MPos"``, ``"WPos"``, or ``""`` if no coordinate field was present.
    """
    parsed = parse_grbl_status_full(report)
    return parsed.state, parsed.position, parsed.coord_label


class BaseGrblController(ABC):
    """Shared G-code formatting, safety validation, and motion API for GRBL 1.1f."""

    def __init__(
        self,
        grbl_config: GrblConfig,
        workspace: BoundingBox3D,
        logger: Optional[logging.Logger] = None,
        *,
        axis_directions: Tuple[int, int, int] = (1, 1, 1),
        initial_position: Optional[Point3D] = None,
        position_callback: Optional[Callable[[Point3D], None]] = None,
    ) -> None:
        self.grbl_config = grbl_config
        self.workspace = workspace
        self.logger = logger or logging.getLogger("gantry.grbl")

        if len(axis_directions) != 3 or any(
            isinstance(d, bool) or d not in (1, -1) for d in axis_directions
        ):
            raise ValueError(
                f"axis_directions must be a 3-tuple of +1 or -1, got {axis_directions!r}."
            )
        self.axis_directions: Tuple[int, int, int] = (
            int(axis_directions[0]),
            int(axis_directions[1]),
            int(axis_directions[2]),
        )
        init_pos = initial_position if initial_position is not None else Point3D(0.0, 0.0, 0.0)
        self._anchor_logical: Point3D = init_pos
        self._anchor_mpos: Point3D = Point3D(0.0, 0.0, 0.0)
        self._last_wco: Point3D = Point3D(0.0, 0.0, 0.0)
        self._current_x: float = float(init_pos.x)
        self._current_y: float = float(init_pos.y)
        self._current_z: float = float(init_pos.z)
        self._position_callback: Optional[Callable[[Point3D], None]] = position_callback
        self._motion_blocked_by_gripper: bool = False

        if grbl_config.feed_rate_mm_min <= 0:
            raise ValueError("GRBL feed_rate_mm_min must be positive.")
        if grbl_config.feed_rate_mm_min > grbl_config.max_feed_rate_mm_min + 1e-6:
            raise ValueError(
                f"Configured feed rate {grbl_config.feed_rate_mm_min} mm/min exceeds "
                f"max axis speed limit {grbl_config.max_feed_rate_mm_min} mm/min "
                f"({grbl_config.max_axis_speed_mm_s} mm/s)."
            )

    def _notify_position(self) -> None:
        if self._position_callback is not None:
            self._position_callback(
                Point3D(
                    round(self._current_x, 3),
                    round(self._current_y, 3),
                    round(self._current_z, 3),
                )
            )

    def raw_mpos_to_logical(self, raw_mpos: Point3D) -> Point3D:
        """Convert raw GRBL MPos coordinates to calibrated logical workspace coordinates."""
        dx, dy, dz = self.axis_directions
        return Point3D(
            self._anchor_logical.x + dx * (raw_mpos.x - self._anchor_mpos.x),
            self._anchor_logical.y + dy * (raw_mpos.y - self._anchor_mpos.y),
            self._anchor_logical.z + dz * (raw_mpos.z - self._anchor_mpos.z),
        )

    def logical_to_raw_wpos(self, logical: Point3D) -> Point3D:
        """Convert logical workspace coordinates to raw GRBL WPos target coordinates."""
        dx, dy, dz = self.axis_directions
        raw_mpos_x = self._anchor_mpos.x + dx * (logical.x - self._anchor_logical.x)
        raw_mpos_y = self._anchor_mpos.y + dy * (logical.y - self._anchor_logical.y)
        raw_mpos_z = self._anchor_mpos.z + dz * (logical.z - self._anchor_logical.z)
        return Point3D(
            raw_mpos_x - self._last_wco.x,
            raw_mpos_y - self._last_wco.y,
            raw_mpos_z - self._last_wco.z,
        )

    def _extract_raw_mpos(self, parsed: GrblStatus) -> Optional[Point3D]:
        if parsed.wco is not None:
            self._last_wco = parsed.wco
        if parsed.position is None:
            return None
        if parsed.coord_label.startswith("WPos"):
            return Point3D(
                parsed.position.x + self._last_wco.x,
                parsed.position.y + self._last_wco.y,
                parsed.position.z + self._last_wco.z,
            )
        return parsed.position

    def reanchor_logical_position(
        self,
        logical_pos: Point3D,
        raw_mpos: Optional[Point3D] = None,
    ) -> None:
        """Update the logical<->raw MPos anchor and notify the position persistence callback."""
        self._anchor_logical = logical_pos
        if raw_mpos is not None:
            self._anchor_mpos = raw_mpos
        self._current_x = float(logical_pos.x)
        self._current_y = float(logical_pos.y)
        self._current_z = float(logical_pos.z)
        self._notify_position()

    @abstractmethod
    def connect(self) -> None:
        """Open connection to GRBL."""

    @abstractmethod
    def close(self) -> None:
        """Close connection to GRBL."""

    @abstractmethod
    def send_command(self, command: str, timeout_s: Optional[float] = None) -> str:
        """Send one G-code or GRBL '$' line and wait for acknowledgement."""

    @abstractmethod
    def wait_for_idle(self, timeout_s: Optional[float] = None) -> None:
        """Block until GRBL finishes executing all buffered motion and reports Idle."""

    @abstractmethod
    def get_raw_detailed_status(self) -> GrblStatus:
        """Query raw GRBL state, raw MPos/WPos position, and input pin states."""

    @abstractmethod
    def feed_hold(self) -> None:
        """Send GRBL real-time feed hold ('!') immediately."""

    def get_detailed_status(self) -> GrblStatus:
        """Query current GRBL state, logical (X, Y, Z) position, and input pin states."""
        raw = self.get_raw_detailed_status()
        raw_mpos = self._extract_raw_mpos(raw)
        if raw_mpos is None:
            logical = Point3D(self._current_x, self._current_y, self._current_z)
            label = raw.coord_label or "Tracked"
        else:
            logical = self.raw_mpos_to_logical(raw_mpos)
            self._current_x, self._current_y, self._current_z = (
                logical.x,
                logical.y,
                logical.z,
            )
            self._notify_position()
            label = raw.coord_label
        return GrblStatus(
            state=raw.state,
            position=Point3D(
                round(logical.x, 3),
                round(logical.y, 3),
                round(logical.z, 3),
            ),
            coord_label=label,
            pins=raw.pins,
            wco=raw.wco,
            raw_report=raw.raw_report,
            accessories=raw.accessories,
            has_override_report=raw.has_override_report,
        )

    def get_status(self) -> Tuple[str, Point3D, str]:
        """Query current GRBL state and logical (X, Y, Z) position."""
        detailed = self.get_detailed_status()
        assert detailed.position is not None
        return detailed.state, detailed.position, detailed.coord_label

    @abstractmethod
    def soft_reset(self) -> List[str]:
        """Send GRBL real-time soft reset (Ctrl-X / 0x18) and drain startup messages."""

    @abstractmethod
    def read_settings(self) -> Dict[int, str]:
        """Read GRBL EEPROM settings via ``$$`` as ``{setting_id: value_str}``."""

    def ensure_modal_state(self) -> None:
        """Send G21 (mm), G90 (absolute), and G94 (mm/min) modal setup commands."""
        self.send_command("G21")
        self.send_command("G90")
        self.send_command("G94")

    def configure_hard_limits(
        self,
        enable: bool = True,
        invert_pins: bool = False,
    ) -> Dict[int, str]:
        """Ensure GRBL EEPROM ``$5`` (limit invert) and ``$21`` (hard limits) match config."""
        current = self.read_settings()
        target_invert = "1" if invert_pins else "0"
        target_hard = "1" if enable else "0"

        if current.get(5) != target_invert:
            self.logger.info("Setting GRBL $5=%s (limit pin invert)...", target_invert)
            self.send_command(f"$5={target_invert}")
        if current.get(21) != target_hard:
            self.logger.info("Setting GRBL $21=%s (hard limits)...", target_hard)
            self.send_command(f"$21={target_hard}")

        return {5: target_invert, 21: target_hard}

    def get_position(self) -> Point3D:
        """Return the current (X, Y, Z) position in mm."""
        _, pos, _ = self.get_status()
        return pos

    def __enter__(self) -> "BaseGrblController":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def _validate_target(
        self,
        x: Optional[float],
        y: Optional[float],
        z: Optional[float],
        feed_rate: float,
    ) -> Point3D:
        target = Point3D(
            x=self._current_x if x is None else float(x),
            y=self._current_y if y is None else float(y),
            z=self._current_z if z is None else float(z),
        )
        if not self.workspace.contains(target):
            raise ValueError(
                f"Target coordinate {target} is outside workspace bounds {self.workspace}."
            )
        max_feed = self.grbl_config.max_feed_rate_mm_min
        if feed_rate <= 0 or feed_rate > max_feed + 1e-6:
            raise ValueError(
                f"Feed rate {feed_rate:.2f} mm/min violates speed limit "
                f"(0 < F <= {max_feed:.2f} mm/min, i.e., {self.grbl_config.max_axis_speed_mm_s} mm/s)."
            )
        return target

    def format_linear_move(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        feed_rate: Optional[float] = None,
    ) -> str:
        """Format and validate a GRBL G1 linear move command."""
        if x is None and y is None and z is None:
            raise ValueError("At least one of x, y, or z must be provided for a move.")

        effective_feed = (
            self.grbl_config.feed_rate_mm_min if feed_rate is None else float(feed_rate)
        )
        target = self._validate_target(x, y, z, effective_feed)
        raw_wpos = self.logical_to_raw_wpos(target)

        tokens = ["G1"]
        if x is not None:
            tokens.append(f"X{raw_wpos.x:.3f}")
        if y is not None:
            tokens.append(f"Y{raw_wpos.y:.3f}")
        if z is not None:
            tokens.append(f"Z{raw_wpos.z:.3f}")
        tokens.append(f"F{effective_feed:.1f}")
        return " ".join(tokens)

    def initialize(
        self,
        home: bool = False,
        unlock: bool = False,
        configure_grbl_limits: bool = False,
        allow_alarm: bool = False,
    ) -> None:
        """Prepare GRBL modal state (mm, absolute positioning, mm/min feed)."""
        if home:
            self.logger.info("Running GRBL homing cycle ($H)...")
            self.send_command("$H", timeout_s=self.grbl_config.idle_timeout_s)
            self.wait_for_idle()
        elif unlock:
            self.logger.info("Unlocking GRBL alarm lock ($X)...")
            self.send_command("$X")

        if configure_grbl_limits:
            max_rate = self.grbl_config.max_feed_rate_mm_min
            self.logger.info(
                "Writing GRBL max rates (%.1f mm/min) and travel limits to EEPROM...",
                max_rate,
            )
            self.send_command(f"$110={max_rate:.1f}")
            self.send_command(f"$111={max_rate:.1f}")
            self.send_command(f"$112={max_rate:.1f}")
            self.send_command(f"$130={self.workspace.x_max:.1f}")
            self.send_command(f"$131={self.workspace.y_max:.1f}")
            self.send_command(f"$132={self.workspace.z_max:.1f}")

        if allow_alarm:
            status = self.get_detailed_status()
            if status.state == "Alarm":
                self.logger.warning(
                    "GRBL is in Alarm state on startup (limits=%s); skipping G21/G90/G94 until unlocked.",
                    ",".join(status.limit_pins) or "none",
                )
                return

        # G21: millimeter mode, G90: absolute coordinates, G94: units per minute feed mode
        self.ensure_modal_state()

    def move_to(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        feed_rate: Optional[float] = None,
        wait: bool = False,
    ) -> str:
        """Send a validated G1 linear move and optionally wait until physical Idle."""
        if self._motion_blocked_by_gripper:
            raise GrblError("Motion is blocked while gripper actuation ($21=0 guard) is in progress.")
        cmd = self.format_linear_move(x=x, y=y, z=z, feed_rate=feed_rate)
        self.send_command(cmd)
        if x is not None:
            self._current_x = float(x)
        if y is not None:
            self._current_y = float(y)
        if z is not None:
            self._current_z = float(z)
        self._notify_position()
        if wait:
            self.wait_for_idle()
            self.get_detailed_status()
        return cmd

    def move_xy(
        self,
        x: float,
        y: float,
        feed_rate: Optional[float] = None,
        wait: bool = False,
    ) -> str:
        """Move X and Y at the current Z height."""
        return self.move_to(x=x, y=y, feed_rate=feed_rate, wait=wait)

    def move_z(
        self,
        z: float,
        feed_rate: Optional[float] = None,
        wait: bool = False,
    ) -> str:
        """Move Z at the current X and Y position."""
        return self.move_to(z=z, feed_rate=feed_rate, wait=wait)

    def move_relative(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        feed_rate: Optional[float] = None,
        wait: bool = True,
        enforce_bounds: bool = False,
    ) -> str:
        """Send a relative G91 linear jog move (capped at <= max axis speed) and restore G90.

        Intended for manual axis-direction verification (e.g. +/-1 mm steps).
        """
        if self._motion_blocked_by_gripper:
            raise GrblError("Motion is blocked while gripper actuation ($21=0 guard) is in progress.")
        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            raise ValueError("At least one of dx, dy, or dz must be non-zero.")

        effective_feed = (
            self.grbl_config.feed_rate_mm_min if feed_rate is None else float(feed_rate)
        )
        max_feed = self.grbl_config.max_feed_rate_mm_min
        if effective_feed <= 0 or effective_feed > max_feed + 1e-6:
            raise ValueError(
                f"Feed rate {effective_feed:.2f} mm/min violates speed limit "
                f"(0 < F <= {max_feed:.2f} mm/min, i.e., {self.grbl_config.max_axis_speed_mm_s} mm/s)."
            )

        target = Point3D(
            self._current_x + float(dx),
            self._current_y + float(dy),
            self._current_z + float(dz),
        )
        if enforce_bounds and not self.workspace.contains(target):
            raise ValueError(
                f"Relative target {target} is outside workspace bounds {self.workspace}."
            )

        raw_dx = self.axis_directions[0] * float(dx)
        raw_dy = self.axis_directions[1] * float(dy)
        raw_dz = self.axis_directions[2] * float(dz)

        tokens = ["G1"]
        if dx != 0.0:
            tokens.append(f"X{raw_dx:.3f}")
        if dy != 0.0:
            tokens.append(f"Y{raw_dy:.3f}")
        if dz != 0.0:
            tokens.append(f"Z{raw_dz:.3f}")
        tokens.append(f"F{effective_feed:.1f}")
        cmd = " ".join(tokens)

        self.send_command("G91")
        try:
            self.send_command(cmd)
        except GrblAlarmError:
            # Do not send G90 while GRBL is halted on an alarm; let caller soft-reset/recover.
            raise
        except Exception:
            try:
                self.send_command("G90")
            except GrblError:
                pass
            raise
        self.send_command("G90")

        self._current_x = target.x
        self._current_y = target.y
        self._current_z = target.z
        self._notify_position()
        if wait:
            self.wait_for_idle()
        return cmd

    def set_work_origin_here(self) -> None:
        """Set the current physical position as work coordinate (0, 0, 0) via G92."""
        self.send_command("G92 X0 Y0 Z0")
        raw = self.get_raw_detailed_status()
        raw_mpos = self._extract_raw_mpos(raw)
        if raw_mpos is not None:
            self._last_wco = raw_mpos
        self.reanchor_logical_position(Point3D(0.0, 0.0, 0.0), raw_mpos=raw_mpos)


class GrblController(BaseGrblController):
    """Real serial controller for GRBL 1.1f running on an Arduino Mega."""

    def __init__(
        self,
        grbl_config: GrblConfig,
        workspace: BoundingBox3D,
        logger: Optional[logging.Logger] = None,
        *,
        axis_directions: Tuple[int, int, int] = (1, 1, 1),
        initial_position: Optional[Point3D] = None,
        position_callback: Optional[Callable[[Point3D], None]] = None,
    ) -> None:
        super().__init__(
            grbl_config=grbl_config,
            workspace=workspace,
            logger=logger,
            axis_directions=axis_directions,
            initial_position=initial_position,
            position_callback=position_callback,
        )
        self._serial = None

    def connect(self) -> None:
        if serial is None:
            raise ImportError(
                "pyserial is required for GrblController. Install it via: pip install pyserial"
            )
        self.logger.info(
            "Opening serial port %s at %d baud...",
            self.grbl_config.port,
            self.grbl_config.baud_rate,
        )
        self._serial = serial.Serial(
            port=self.grbl_config.port,
            baudrate=self.grbl_config.baud_rate,
            timeout=self.grbl_config.serial_timeout_s,
        )
        # Opening serial resets Arduino Mega; wait for GRBL boot banner
        time.sleep(self.grbl_config.boot_delay_s)
        self._serial.write(b"\r\n\r\n")
        self._serial.flush()
        # Wait past GRBL's 500 ms report_alarm_message() delay in case boot triggers ALARM:1
        time.sleep(0.6)
        startup_lines = self._drain_startup_messages()
        if any(
            line.upper().startswith("ALARM:") or "reset to continue" in line.lower()
            for line in startup_lines
        ):
            self.logger.warning(
                "GRBL emitted an alarm during boot (e.g. limit switch active); sending soft reset (Ctrl-X)..."
            )
            self.soft_reset(wait_s=0.1)

    def _drain_startup_messages(self) -> List[str]:
        assert self._serial is not None
        lines: List[str] = []
        while self._serial.in_waiting > 0:
            line = self._serial.readline().decode("utf-8", errors="replace").strip()
            if line:
                self.logger.info("GRBL startup: %s", line)
                lines.append(line)
        self._serial.reset_input_buffer()
        return lines

    def close(self) -> None:
        if self._serial is not None and self._serial.is_open:
            self.logger.info("Closing serial port %s", self.grbl_config.port)
            self._serial.close()
        self._serial = None

    def _send_command_collect(
        self, command: str, timeout_s: Optional[float] = None
    ) -> List[str]:
        if self._serial is None or not self._serial.is_open:
            raise GrblError("Serial connection to GRBL is not open.")

        cleaned = command.strip()
        if not cleaned:
            return []

        effective_timeout = (
            self.grbl_config.serial_timeout_s if timeout_s is None else float(timeout_s)
        )
        deadline = time.monotonic() + effective_timeout

        self.logger.info("GRBL >> %s", cleaned)
        self._serial.write((cleaned + "\n").encode("ascii"))
        self._serial.flush()

        info_lines: List[str] = []
        while True:
            raw = self._serial.readline()
            if not raw:
                if time.monotonic() >= deadline:
                    raise GrblError(
                        f"Timed out after {effective_timeout:.1f}s waiting for GRBL response to '{cleaned}'."
                    )
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            self.logger.debug("GRBL << %s", line)
            if line == "ok":
                return info_lines
            if line.lower().startswith("error:"):
                raise GrblError(f"GRBL rejected '{cleaned}': {line}")
            if line.upper().startswith("ALARM:"):
                raise GrblAlarmError(
                    f"GRBL entered alarm state on '{cleaned}': {line}",
                    alarm_code=_parse_alarm_code(line),
                    raw_line=line,
                )
            # Informational lines like [MSG:...] or $$ output are logged while awaiting ok
            self.logger.info("GRBL info: %s", line)
            info_lines.append(line)

    def send_command(self, command: str, timeout_s: Optional[float] = None) -> str:
        self._send_command_collect(command, timeout_s=timeout_s)
        return "ok"

    def read_settings(self) -> Dict[int, str]:
        lines = self._send_command_collect("$$")
        settings: Dict[int, str] = {}
        for line in lines:
            match = _SETTING_LINE_RE.match(line)
            if match:
                settings[int(match.group(1))] = match.group(2).strip()
        return settings

    def query_status(self) -> str:
        """Send GRBL real-time '?' status query and return the '<State|...>' report."""
        if self._serial is None or not self._serial.is_open:
            raise GrblError("Serial connection to GRBL is not open.")

        self._serial.write(b"?")
        self._serial.flush()
        deadline = time.monotonic() + self.grbl_config.serial_timeout_s
        while time.monotonic() < deadline:
            raw = self._serial.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.upper().startswith("ALARM:"):
                raise GrblAlarmError(
                    f"GRBL reported alarm during status query: {line}",
                    alarm_code=_parse_alarm_code(line),
                    raw_line=line,
                )
            if line.startswith("<") and line.endswith(">"):
                return line
        raise GrblError("Timed out waiting for GRBL status report ('?').")

    def get_raw_detailed_status(self) -> GrblStatus:
        """Query live raw GRBL state, raw MPos/WPos, and pin states via '?'."""
        report = self.query_status()
        return parse_grbl_status_full(report)

    def feed_hold(self) -> None:
        """Send GRBL real-time feed hold ('!') immediately."""
        if self._serial is not None and self._serial.is_open:
            self._serial.write(b"!")
            self._serial.flush()

    def soft_reset(self, wait_s: float = 0.6, timeout_s: float = 3.5) -> List[str]:
        """Send GRBL real-time Ctrl-X (0x18) soft reset and wait for the startup banner.

        GRBL blocks inside ``delay_ms(500)`` after printing ``ALARM:...`` and then
        clears ``EXEC_RESET`` before entering its reset-wait loop, so an early
        ``0x18`` is discarded. Waiting ``wait_s`` and retrying until ``Grbl ...``
        appears guarantees GRBL exits the ``[MSG:Reset to continue]`` halt loop.
        """
        if self._serial is None or not self._serial.is_open:
            raise GrblError("Serial connection to GRBL is not open.")
        self.logger.warning("Sending GRBL soft reset (Ctrl-X / 0x18)...")

        if wait_s > 0:
            time.sleep(wait_s)

        lines: List[str] = []
        while getattr(self._serial, "in_waiting", 0) > 0:
            raw = self._serial.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self.logger.info("GRBL reset: %s", line)
                lines.append(line)

        deadline = time.monotonic() + timeout_s
        banner_seen = False
        while time.monotonic() < deadline and not banner_seen:
            self._serial.write(b"\x18")
            self._serial.flush()
            attempt_deadline = min(deadline, time.monotonic() + 0.8)
            while time.monotonic() < attempt_deadline:
                raw = self._serial.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                self.logger.info("GRBL reset: %s", line)
                lines.append(line)
                if line.lower().startswith("grbl "):
                    banner_seen = True
                    break
                if "reset to continue" in line.lower():
                    # GRBL just finished its 500ms alarm delay and cleared EXEC_RESET;
                    # retry Ctrl-X immediately so the next 0x18 exits the halt loop.
                    if wait_s > 0:
                        time.sleep(0.05)
                    break

        if not banner_seen:
            raise GrblError(
                "Timed out waiting for GRBL startup banner after soft reset (Ctrl-X)."
            )

        if wait_s > 0:
            time.sleep(min(0.1, wait_s))
        while getattr(self._serial, "in_waiting", 0) > 0:
            raw = self._serial.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self.logger.info("GRBL reset: %s", line)
                lines.append(line)

        reset_buf = getattr(self._serial, "reset_input_buffer", None)
        if callable(reset_buf):
            reset_buf()
        # GRBL soft reset clears G92 work offsets (gc_init) while preserving MPos
        self._last_wco = Point3D(0.0, 0.0, 0.0)
        return lines

    def wait_for_idle(self, timeout_s: Optional[float] = None) -> None:
        """Wait for GRBL's planner buffer to drain and machine state to become Idle."""
        effective_timeout = (
            self.grbl_config.idle_timeout_s if timeout_s is None else float(timeout_s)
        )
        deadline = time.monotonic() + effective_timeout
        # G4 P0 forces GRBL to synchronize planner completion before moving past it.
        self.send_command("G4 P0", timeout_s=effective_timeout)
        while True:
            report = self.query_status()
            state = report[1:].split("|", 1)[0]
            self.logger.debug("GRBL status: %s", report)
            if state == "Idle":
                return
            if state == "Alarm":
                raise GrblAlarmError(
                    f"GRBL entered Alarm state while waiting for Idle: {report}",
                    alarm_code=None,
                    raw_line=report,
                )
            if time.monotonic() >= deadline:
                raise GrblError(
                    f"Timed out after {effective_timeout:.1f}s waiting for GRBL Idle."
                )
            time.sleep(self.grbl_config.idle_poll_interval_s)


class MockGrblController(BaseGrblController):
    """Dry-run GRBL controller that validates and logs G-code without serial hardware."""

    def __init__(
        self,
        grbl_config: GrblConfig,
        workspace: BoundingBox3D,
        logger: Optional[logging.Logger] = None,
        *,
        axis_directions: Tuple[int, int, int] = (1, 1, 1),
        initial_position: Optional[Point3D] = None,
        position_callback: Optional[Callable[[Point3D], None]] = None,
        mock_switch_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> None:
        super().__init__(
            grbl_config=grbl_config,
            workspace=workspace,
            logger=logger,
            axis_directions=axis_directions,
            initial_position=initial_position,
            position_callback=position_callback,
        )
        self.sent_commands: List[str] = []
        self.connected: bool = False
        self.state: str = "Idle"
        self.active_limit_pins: set[str] = set()
        self.flood_coolant_enabled: bool = False
        self.mist_coolant_enabled: bool = False
        self.settings: Dict[int, str] = {1: "25", 4: "0", 5: "0", 21: "0", 22: "0"}
        self.soft_reset_count: int = 0
        self.mock_switch_bounds: Optional[Dict[str, Tuple[float, float]]] = (
            {k.lower(): (float(v[0]), float(v[1])) for k, v in mock_switch_bounds.items()}
            if mock_switch_bounds is not None
            else None
        )
        self._raw_mpos_x: float = 0.0
        self._raw_mpos_y: float = 0.0
        self._raw_mpos_z: float = 0.0
        self._modal_relative: bool = False

    def connect(self) -> None:
        self.connected = True
        self.logger.info(
            "[DRY-RUN] Connected to mock GRBL controller (port=%s, baud=%d)",
            self.grbl_config.port,
            self.grbl_config.baud_rate,
        )

    def close(self) -> None:
        self.connected = False
        self.logger.info("[DRY-RUN] Closed mock GRBL controller")

    def _apply_mock_g1(self, command: str) -> None:
        matches = _G1_AXIS_RE.findall(command)
        if not matches:
            return
        start_raw = {"x": self._raw_mpos_x, "y": self._raw_mpos_y, "z": self._raw_mpos_z}
        target_raw = dict(start_raw)
        wco_map = {"x": self._last_wco.x, "y": self._last_wco.y, "z": self._last_wco.z}
        moved_axes: set[str] = set()

        for axis_char, num_str in matches:
            ax = axis_char.lower()
            val = float(num_str)
            moved_axes.add(ax)
            if self._modal_relative:
                target_raw[ax] = start_raw[ax] + val
            else:
                target_raw[ax] = val + wco_map[ax]

        if self.mock_switch_bounds is not None:
            t_min = 1.0
            tripped_axes: set[str] = set()
            for ax in moved_axes:
                bounds = self.mock_switch_bounds.get(ax)
                if bounds is None:
                    continue
                sw_lo, sw_hi = bounds
                s = start_raw[ax]
                e = target_raw[ax]
                delta = e - s
                if e <= sw_lo + 1e-9:
                    t = 0.0 if abs(delta) < 1e-9 else max(0.0, min(1.0, (sw_lo - s) / delta))
                    if t < t_min - 1e-9:
                        t_min = t
                        tripped_axes = {ax}
                    elif abs(t - t_min) <= 1e-9:
                        tripped_axes.add(ax)
                elif e >= sw_hi - 1e-9:
                    t = 0.0 if abs(delta) < 1e-9 else max(0.0, min(1.0, (sw_hi - s) / delta))
                    if t < t_min - 1e-9:
                        t_min = t
                        tripped_axes = {ax}
                    elif abs(t - t_min) <= 1e-9:
                        tripped_axes.add(ax)

            for ax in moved_axes:
                new_val = start_raw[ax] + t_min * (target_raw[ax] - start_raw[ax])
                bounds = self.mock_switch_bounds.get(ax)
                if bounds is not None and ax in tripped_axes:
                    sw_lo, sw_hi = bounds
                    if new_val <= sw_lo + 1e-6:
                        new_val = sw_lo
                    elif new_val >= sw_hi - 1e-6:
                        new_val = sw_hi
                target_raw[ax] = new_val

            self._raw_mpos_x = target_raw["x"]
            self._raw_mpos_y = target_raw["y"]
            self._raw_mpos_z = target_raw["z"]

            for ax in moved_axes:
                bounds = self.mock_switch_bounds.get(ax)
                if bounds is None:
                    continue
                sw_lo, sw_hi = bounds
                if ax in tripped_axes or target_raw[ax] <= sw_lo + 1e-6 or target_raw[ax] >= sw_hi - 1e-6:
                    self.active_limit_pins.add(ax.upper())
                else:
                    self.active_limit_pins.discard(ax.upper())

            if tripped_axes and self.settings.get(21) == "1":
                logical = self.raw_mpos_to_logical(
                    Point3D(self._raw_mpos_x, self._raw_mpos_y, self._raw_mpos_z)
                )
                self._current_x, self._current_y, self._current_z = (
                    logical.x,
                    logical.y,
                    logical.z,
                )
                self._notify_position()
                self.state = "Alarm"
                self.flood_coolant_enabled = False
                self.mist_coolant_enabled = False
                raise GrblAlarmError(
                    f"GRBL entered alarm state on '{command}': ALARM:1",
                    alarm_code=1,
                    raw_line="ALARM:1",
                )
        else:
            self._raw_mpos_x = target_raw["x"]
            self._raw_mpos_y = target_raw["y"]
            self._raw_mpos_z = target_raw["z"]

    def send_command(self, command: str, timeout_s: Optional[float] = None) -> str:
        if not self.connected:
            raise GrblError("Mock GRBL controller is not connected.")
        cleaned = command.strip()
        if cleaned:
            upper = cleaned.upper()
            if not cleaned.startswith("$") and self.state == "Alarm":
                raise GrblError(f"GRBL rejected '{cleaned}': error:9")
            self.sent_commands.append(cleaned)
            self.logger.info("[DRY-RUN] GRBL >> %s", cleaned)
            setting_match = _SETTING_LINE_RE.match(cleaned)
            if setting_match:
                self.settings[int(setting_match.group(1))] = setting_match.group(2).strip()
            elif upper == "$X":
                if self.state == "Alarm":
                    self.state = "Idle"
            elif upper == "$H":
                self.state = "Idle"
            elif upper == "$SLP":
                self.state = "Sleep"
            elif upper == "G91":
                self._modal_relative = True
            elif upper == "G90":
                self._modal_relative = False
            elif upper == "M8":
                self.flood_coolant_enabled = True
            elif upper == "M7":
                self.mist_coolant_enabled = True
            elif upper in ("M9", "M2", "M30"):
                self.flood_coolant_enabled = False
                self.mist_coolant_enabled = False
            elif upper.startswith("G92"):
                self._last_wco = Point3D(
                    self._raw_mpos_x,
                    self._raw_mpos_y,
                    self._raw_mpos_z,
                )
            elif upper.startswith("G1 ") or upper == "G1":
                self._apply_mock_g1(cleaned)
        return "ok"

    def read_settings(self) -> Dict[int, str]:
        if not self.connected:
            raise GrblError("Mock GRBL controller is not connected.")
        self.sent_commands.append("$$")
        self.logger.info("[DRY-RUN] GRBL >> $$")
        return dict(self.settings)

    def feed_hold(self) -> None:
        if self.connected:
            self.sent_commands.append("!")
            self.logger.info("[DRY-RUN] GRBL >> ! (feed hold)")

    def soft_reset(self) -> List[str]:
        if not self.connected:
            raise GrblError("Mock GRBL controller is not connected.")
        self.soft_reset_count += 1
        self.sent_commands.append("<CTRL-X>")
        self.logger.warning("[DRY-RUN] GRBL soft reset (Ctrl-X)")
        self._modal_relative = False
        self._last_wco = Point3D(0.0, 0.0, 0.0)
        self.flood_coolant_enabled = False
        self.mist_coolant_enabled = False
        if self.active_limit_pins and self.settings.get(21) == "1":
            self.state = "Alarm"
            return [
                "Grbl 1.1f ['$' for help]",
                "[MSG:Check Limits]",
                "[MSG:'$H'|'$X' to unlock]",
            ]
        if self.state == "Sleep":
            self.state = "Idle"
            return ["Grbl 1.1f ['$' for help]"]
        if self.state == "Alarm":
            return ["Grbl 1.1f ['$' for help]", "[MSG:'$H'|'$X' to unlock]"]
        return ["Grbl 1.1f ['$' for help]"]

    def wait_for_idle(self, timeout_s: Optional[float] = None) -> None:
        self.logger.debug("[DRY-RUN] GRBL state: %s", self.state)

    def get_raw_detailed_status(self) -> GrblStatus:
        pos = Point3D(
            round(self._raw_mpos_x, 3),
            round(self._raw_mpos_y, 3),
            round(self._raw_mpos_z, 3),
        )
        acc: set[str] = set()
        if self.flood_coolant_enabled:
            acc.add("F")
        if self.mist_coolant_enabled:
            acc.add("M")
        return GrblStatus(
            state=self.state,
            position=pos,
            coord_label="MPos (simulated)",
            pins=frozenset(self.active_limit_pins),
            wco=self._last_wco,
            accessories=frozenset(acc),
            has_override_report=True,
        )
