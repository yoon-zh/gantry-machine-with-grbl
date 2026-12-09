"""Interactive pneumatic gripper test script for the GRBL Arduino Mega gantry.

Controls a solenoid valve relay wired to Arduino Mega Digital Pin 8 (D8,
GRBL's ``COOLANT_FLOOD`` output in ``cpu_map.h`` under ``CPU_MAP_2560_INITIAL``)
without modifying any GRBL firmware files:
  - ``M8`` drives Digital Pin 8 HIGH (5V)
  - ``M9`` drives Digital Pin 8 LOW (0V)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence, Tuple

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from config import GantryConfig
from grbl_controller import BaseGrblController, GrblController, GrblError, MockGrblController


GRIPPER_ARDUINO_PIN = "Digital Pin 8 (D8 / PORTH bit 5, COOLANT_FLOOD)"
GRIPPER_PIN_HIGH_CMD = "M8"
GRIPPER_PIN_LOW_CMD = "M9"

HELP_TEXT = """\
Pneumatic gripper test commands (Arduino Mega Digital Pin 8 / D8 via M8 & M9):
  close | c | 1          Close gripper (default: M8 -> D8 HIGH / 5V)
  open  | o | 0          Open gripper  (default: M9 -> D8 LOW  / 0V)
  toggle | t             Toggle between open and closed
  cycle [count] [delay]  Run close->open cycles (default: count=1, delay=1.0 s)
  m8                     Send raw M8 (force D8 HIGH / 5V)
  m9                     Send raw M9 (force D8 LOW  / 0V)
  status | s | ?         Read current GRBL status, D8 level, and gripper state
  dwell <seconds>        Set actuation dwell time after open/close (default: 0.25 s)
  unlock                 Unlock GRBL alarm lock ($X)
  settings | $$          Print current GRBL EEPROM settings ($$)
  help | h               Show this help message
  quit | exit | q        De-energize D8 (M9), close GRBL connection, and exit

Wiring & polarity tip:
  Wire the relay input to Arduino Mega Digital Pin 8 (D8).
  Many 5V relay modules are active-LOW (energize when D8 = 0V). If your gripper
  closes on M9 and opens on M8, either switch between NO/NC relay terminals or
  launch this script with --invert.
"""


class GripperTestSession:
    """Interactive command processor for testing the pneumatic gripper via GRBL."""

    def __init__(
        self,
        config: GantryConfig,
        grbl: BaseGrblController,
        dwell_s: float = 0.25,
        invert_logic: bool = False,
    ) -> None:
        if dwell_s < 0:
            raise ValueError("dwell_s must be non-negative.")
        self.config = config
        self.grbl = grbl
        self.dwell_s = float(dwell_s)
        self.invert_logic = bool(invert_logic)
        self.close_cmd = GRIPPER_PIN_LOW_CMD if self.invert_logic else GRIPPER_PIN_HIGH_CMD
        self.open_cmd = GRIPPER_PIN_HIGH_CMD if self.invert_logic else GRIPPER_PIN_LOW_CMD
        self.pin_high: bool = False

    @property
    def is_closed(self) -> bool:
        """Whether the gripper is currently commanded closed."""
        return (not self.pin_high) if self.invert_logic else self.pin_high

    def _pin_level_label(self) -> str:
        return "HIGH (5V)" if self.pin_high else "LOW (0V)"

    def _gripper_state_label(self) -> str:
        return "CLOSED" if self.is_closed else "OPEN"

    def _send_pin_command(self, cmd: str, action_label: str, wait_dwell: bool = True) -> str:
        self.grbl.send_command(cmd)
        self.pin_high = cmd == GRIPPER_PIN_HIGH_CMD
        if wait_dwell and self.dwell_s > 0:
            time.sleep(self.dwell_s)
        return (
            f"{action_label} -> sent {cmd} | "
            f"D8={self._pin_level_label()} | Gripper={self._gripper_state_label()}"
        )

    def close_gripper(self, wait_dwell: bool = True) -> str:
        return self._send_pin_command(self.close_cmd, "GRIPPER CLOSE", wait_dwell=wait_dwell)

    def open_gripper(self, wait_dwell: bool = True) -> str:
        return self._send_pin_command(self.open_cmd, "GRIPPER OPEN", wait_dwell=wait_dwell)

    def toggle_gripper(self) -> str:
        return self.open_gripper() if self.is_closed else self.close_gripper()

    def cycle_gripper(self, count: int = 1, delay_s: float = 1.0) -> str:
        if count < 1:
            raise ValueError("Cycle count must be at least 1.")
        if delay_s < 0:
            raise ValueError("Cycle delay must be non-negative.")

        lines = [f"Running {count} gripper cycle(s) with {delay_s:.2f} s delay..."]
        for idx in range(1, count + 1):
            close_msg = self.close_gripper(wait_dwell=False)
            lines.append(f"  [{idx}/{count}] {close_msg}")
            if delay_s > 0:
                time.sleep(delay_s)
            open_msg = self.open_gripper(wait_dwell=False)
            lines.append(f"  [{idx}/{count}] {open_msg}")
            if delay_s > 0 and idx < count:
                time.sleep(delay_s)
        return "\n".join(lines)

    def format_status(self) -> str:
        query_fn = getattr(self.grbl, "query_status", None)
        if callable(query_fn):
            grbl_summary = str(query_fn())
        else:
            state, pos, label = self.grbl.get_status()
            grbl_summary = (
                f"State={state} | {label}: "
                f"X={pos.x:.3f}, Y={pos.y:.3f}, Z={pos.z:.3f}"
            )
        return (
            f"GRBL={grbl_summary} | "
            f"D8={self._pin_level_label()} | "
            f"Gripper={self._gripper_state_label()} | "
            f"Mapping(close={self.close_cmd}, open={self.open_cmd})"
        )

    def process_line(self, raw_line: str) -> Tuple[bool, str]:
        """Execute one gripper test command. Returns ``(keep_running, output_message)``."""
        cleaned = raw_line.strip()
        if not cleaned:
            return True, ""

        tokens = cleaned.split()
        cmd = tokens[0].lower()

        if cmd in ("quit", "exit", "q"):
            return False, "Exiting gripper test."

        if cmd in ("help", "h"):
            return True, HELP_TEXT

        if cmd in ("status", "s", "?"):
            return True, self.format_status()

        if cmd in ("close", "c", "1") and len(tokens) == 1:
            return True, self.close_gripper()

        if cmd in ("open", "o", "0") and len(tokens) == 1:
            return True, self.open_gripper()

        if cmd in ("toggle", "t") and len(tokens) == 1:
            return True, self.toggle_gripper()

        if cmd == "m8" and len(tokens) == 1:
            return True, self._send_pin_command(GRIPPER_PIN_HIGH_CMD, "RAW M8")

        if cmd == "m9" and len(tokens) == 1:
            return True, self._send_pin_command(GRIPPER_PIN_LOW_CMD, "RAW M9")

        if cmd == "cycle":
            if len(tokens) > 3:
                return True, "Usage: cycle [count] [delay_seconds]"
            count = int(tokens[1]) if len(tokens) >= 2 else 1
            delay_s = float(tokens[2]) if len(tokens) == 3 else 1.0
            return True, self.cycle_gripper(count=count, delay_s=delay_s)

        if cmd == "dwell":
            if len(tokens) != 2:
                return True, f"Current dwell time is {self.dwell_s:.3f} s. Usage: dwell <seconds>"
            new_dwell = float(tokens[1])
            if new_dwell < 0:
                raise ValueError("Dwell time must be 0 or greater.")
            self.dwell_s = new_dwell
            return True, f"Gripper actuation dwell set to {self.dwell_s:.3f} s."

        if cmd == "unlock" and len(tokens) == 1:
            self.grbl.send_command("$X")
            return True, f"GRBL unlocked ($X).\n{self.format_status()}"

        if cmd in ("settings", "$$") and len(tokens) == 1:
            self.grbl.send_command("$$")
            return True, "Printed GRBL settings ($$)."

        return True, f"Unknown command {raw_line!r}. Type 'help' for usage."


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive pneumatic gripper test tool via GRBL Digital Pin 8 (M8/M9)."
    )
    parser.add_argument(
        "--port",
        default="COM3",
        help="Serial port for Arduino Mega (e.g. COM3 or /dev/ttyACM0)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="GRBL serial baud rate (default: 115200)",
    )
    parser.add_argument(
        "--dwell",
        type=float,
        default=0.25,
        help="Dwell time in seconds after open/close commands (default: 0.25)",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Swap M8/M9 mapping (use M9 to close and M8 to open, e.g. for active-LOW relays)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate gripper commands without opening serial hardware",
    )
    parser.add_argument(
        "--unlock",
        action="store_true",
        help="Send GRBL alarm unlock ($X) on startup",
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
    config = replace(
        base,
        grbl=replace(base.grbl, port=args.port, baud_rate=args.baud),
    )

    grbl: BaseGrblController = (
        MockGrblController(config.grbl, config.workspace)
        if args.dry_run
        else GrblController(config.grbl, config.workspace)
    )

    with grbl:
        grbl.initialize(home=False, unlock=args.unlock)
        session = GripperTestSession(
            config=config,
            grbl=grbl,
            dwell_s=args.dwell,
            invert_logic=args.invert,
        )

        print("\n=== Pneumatic Gripper Test (GRBL Digital Pin 8 / M8 & M9) ===")
        print(f"Arduino Pin : {GRIPPER_ARDUINO_PIN}")
        print(f"Mapping     : close={session.close_cmd}, open={session.open_cmd} (invert={session.invert_logic})")
        print(HELP_TEXT)
        print(f"Initial -> {session.format_status()}\n")

        try:
            while True:
                try:
                    line = input("gripper> ")
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting gripper test.")
                    break

                try:
                    keep_running, message = session.process_line(line)
                except (ValueError, GrblError) as exc:
                    print(f"Error: {exc}")
                    continue

                if message:
                    print(message)
                if not keep_running:
                    break
        finally:
            if session.pin_high:
                try:
                    grbl.send_command(GRIPPER_PIN_LOW_CMD)
                    session.pin_high = False
                    print("Safety reset: sent M9 to de-energize D8 (LOW / 0V) on exit.")
                except GrblError as exc:
                    print(f"Warning: failed to send M9 on exit: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
