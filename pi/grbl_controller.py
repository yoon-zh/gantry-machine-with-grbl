"""GRBL 1.1f serial controller and dry-run mock for the Arduino Mega gantry."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import List, Optional

try:
    import serial
except ImportError:  # pragma: no cover - handled cleanly when running without pyserial
    serial = None  # type: ignore[assignment]

from config import BoundingBox3D, GrblConfig, Point3D


class GrblError(RuntimeError):
    """Raised on GRBL protocol errors, alarms, or motion timeouts."""


class BaseGrblController(ABC):
    """Shared G-code formatting, safety validation, and motion API for GRBL 1.1f."""

    def __init__(
        self,
        grbl_config: GrblConfig,
        workspace: BoundingBox3D,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.grbl_config = grbl_config
        self.workspace = workspace
        self.logger = logger or logging.getLogger("gantry.grbl")
        self._current_x: float = 0.0
        self._current_y: float = 0.0
        self._current_z: float = 0.0

        if grbl_config.feed_rate_mm_min <= 0:
            raise ValueError("GRBL feed_rate_mm_min must be positive.")
        if grbl_config.feed_rate_mm_min > grbl_config.max_feed_rate_mm_min + 1e-6:
            raise ValueError(
                f"Configured feed rate {grbl_config.feed_rate_mm_min} mm/min exceeds "
                f"max axis speed limit {grbl_config.max_feed_rate_mm_min} mm/min "
                f"({grbl_config.max_axis_speed_mm_s} mm/s)."
            )

    @abstractmethod
    def connect(self) -> None:
        """Open connection to GRBL."""

    @abstractmethod
    def close(self) -> None:
        """Close connection to GRBL."""

    @abstractmethod
    def send_command(self, command: str) -> str:
        """Send one G-code or GRBL '$' line and wait for acknowledgement."""

    @abstractmethod
    def wait_for_idle(self, timeout_s: Optional[float] = None) -> None:
        """Block until GRBL finishes executing all buffered motion and reports Idle."""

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
        self._validate_target(x, y, z, effective_feed)

        tokens = ["G1"]
        if x is not None:
            tokens.append(f"X{x:.3f}")
        if y is not None:
            tokens.append(f"Y{y:.3f}")
        if z is not None:
            tokens.append(f"Z{z:.3f}")
        tokens.append(f"F{effective_feed:.1f}")
        return " ".join(tokens)

    def initialize(
        self,
        home: bool = False,
        unlock: bool = False,
        configure_grbl_limits: bool = False,
    ) -> None:
        """Prepare GRBL modal state (mm, absolute positioning, mm/min feed)."""
        if home:
            self.logger.info("Running GRBL homing cycle ($H)...")
            self.send_command("$H")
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

        # G21: millimeter mode, G90: absolute coordinates, G94: units per minute feed mode
        self.send_command("G21")
        self.send_command("G90")
        self.send_command("G94")

    def move_to(
        self,
        x: Optional[float] = None,
        y: Optional[float] = None,
        z: Optional[float] = None,
        feed_rate: Optional[float] = None,
        wait: bool = False,
    ) -> str:
        """Send a validated G1 linear move and optionally wait until physical Idle."""
        cmd = self.format_linear_move(x=x, y=y, z=z, feed_rate=feed_rate)
        self.send_command(cmd)
        if x is not None:
            self._current_x = float(x)
        if y is not None:
            self._current_y = float(y)
        if z is not None:
            self._current_z = float(z)
        if wait:
            self.wait_for_idle()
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


class GrblController(BaseGrblController):
    """Real serial controller for GRBL 1.1f running on an Arduino Mega."""

    def __init__(
        self,
        grbl_config: GrblConfig,
        workspace: BoundingBox3D,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__(grbl_config=grbl_config, workspace=workspace, logger=logger)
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
        time.sleep(0.5)
        self._drain_startup_messages()

    def _drain_startup_messages(self) -> None:
        assert self._serial is not None
        while self._serial.in_waiting > 0:
            line = self._serial.readline().decode("utf-8", errors="replace").strip()
            if line:
                self.logger.info("GRBL startup: %s", line)
        self._serial.reset_input_buffer()

    def close(self) -> None:
        if self._serial is not None and self._serial.is_open:
            self.logger.info("Closing serial port %s", self.grbl_config.port)
            self._serial.close()
        self._serial = None

    def send_command(self, command: str) -> str:
        if self._serial is None or not self._serial.is_open:
            raise GrblError("Serial connection to GRBL is not open.")

        cleaned = command.strip()
        if not cleaned:
            return "ok"

        self.logger.info("GRBL >> %s", cleaned)
        self._serial.write((cleaned + "\n").encode("ascii"))
        self._serial.flush()

        while True:
            raw = self._serial.readline()
            if not raw:
                raise GrblError(f"Timed out waiting for GRBL response to '{cleaned}'.")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            self.logger.debug("GRBL << %s", line)
            if line == "ok":
                return line
            if line.lower().startswith("error:"):
                raise GrblError(f"GRBL rejected '{cleaned}': {line}")
            if line.upper().startswith("ALARM:"):
                raise GrblError(f"GRBL entered alarm state on '{cleaned}': {line}")
            # Informational lines like [MSG:...] or $$ output are logged while awaiting ok
            self.logger.info("GRBL info: %s", line)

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
            if line.startswith("<") and line.endswith(">"):
                return line
        raise GrblError("Timed out waiting for GRBL status report ('?').")

    def wait_for_idle(self, timeout_s: Optional[float] = None) -> None:
        """Wait for GRBL's planner buffer to drain and machine state to become Idle."""
        # G4 P0 forces GRBL to synchronize planner completion before moving past it.
        self.send_command("G4 P0")
        effective_timeout = (
            self.grbl_config.idle_timeout_s if timeout_s is None else timeout_s
        )
        deadline = time.monotonic() + effective_timeout
        while time.monotonic() < deadline:
            report = self.query_status()
            state = report[1:].split("|", 1)[0]
            self.logger.debug("GRBL status: %s", report)
            if state == "Idle":
                return
            if state == "Alarm":
                raise GrblError(f"GRBL entered Alarm state while waiting for Idle: {report}")
            time.sleep(self.grbl_config.idle_poll_interval_s)
        raise GrblError(f"Timed out after {effective_timeout:.1f}s waiting for GRBL Idle.")


class MockGrblController(BaseGrblController):
    """Dry-run GRBL controller that validates and logs G-code without serial hardware."""

    def __init__(
        self,
        grbl_config: GrblConfig,
        workspace: BoundingBox3D,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        super().__init__(grbl_config=grbl_config, workspace=workspace, logger=logger)
        self.sent_commands: List[str] = []
        self.connected: bool = False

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

    def send_command(self, command: str) -> str:
        if not self.connected:
            raise GrblError("Mock GRBL controller is not connected.")
        cleaned = command.strip()
        if cleaned:
            self.sent_commands.append(cleaned)
            self.logger.info("[DRY-RUN] GRBL >> %s", cleaned)
        return "ok"

    def wait_for_idle(self, timeout_s: Optional[float] = None) -> None:
        self.logger.debug("[DRY-RUN] GRBL state: Idle")
