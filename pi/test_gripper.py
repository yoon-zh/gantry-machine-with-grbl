"""Interactive pneumatic gripper test script for the GRBL Arduino Mega gantry.

Controls a solenoid valve relay wired to Arduino Mega Digital Pin 8 (D8,
GRBL's ``COOLANT_FLOOD`` output in ``cpu_map.h`` under ``CPU_MAP_2560_INITIAL``)
without modifying any GRBL firmware files:
  - ``M8`` drives Digital Pin 8 HIGH (5V)
  - ``M9`` drives Digital Pin 8 LOW (0V)

Each individual actuation uses the hard-limit switching guard by default:
  1. Wait for GRBL Idle (motion stationary)
  2. Block gantry motion and set ``$21=0``
  3. Send ``M8`` or ``M9`` and wait >= 250 ms for relay + solenoid settling
  4. Restore ``$21=1`` and query live ``?`` status to verify hardware D8
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from config import GantryConfig
from grbl_controller import (
    BaseGrblController,
    GrblAlarmError,
    GrblController,
    GrblError,
    GrblStatus,
    MockGrblController,
)
from gripper import (
    GRIPPER_PIN_HIGH_CMD,
    GRIPPER_PIN_LOW_CMD,
    MIN_HARD_LIMIT_GUARD_DELAY_S,
    execute_guarded_coolant_command,
    resolve_guard_delay_s,
)


GRIPPER_ARDUINO_PIN = "Digital Pin 8 (D8 / PORTH bit 5, COOLANT_FLOOD)"

HELP_TEXT = """\
Pneumatic gripper test commands (Arduino Mega Digital Pin 8 / D8 via M8 & M9):
  close | c | 1          Close gripper (default: M8 -> D8 HIGH / 5V)
  open  | o | 0          Open gripper  (default: M9 -> D8 LOW  / 0V)
  toggle | t             Toggle between open and closed
  cycle [count] [delay]  Run close->open cycles (default: count=1, delay=1.0 s)
  m8                     Send raw M8 (force D8 HIGH / 5V)
  m9                     Send raw M9 (force D8 LOW  / 0V)
  status | s | ?         Read current GRBL status, verified D8 level, and gripper state
  dwell <seconds>        Set actuation dwell time after open/close (default: 0.25 s)
  unlock                 Unlock GRBL alarm lock ($X) and restore modal state
  reset                  Send GRBL soft reset (Ctrl-X), forcing D8 LOW (0V)
  settings | $$          Print current GRBL EEPROM settings ($$)
  help | h               Show this help message
  quit | exit | q        Safely de-energize D8 (M9 under $21 guard) and exit

Per-toggle guard (active unless --keep-hard-limits or --no-hard-limits is passed):
  Every toggle sends $21=0 -> M8/M9 -> >=250 ms wait (motion blocked) -> $21=1.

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
        dwell_s: float = MIN_HARD_LIMIT_GUARD_DELAY_S,
        invert_logic: bool = False,
        manage_hard_limits: bool = True,
        guard_delay_s: Optional[float] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if dwell_s < 0:
            raise ValueError("dwell_s must be non-negative.")
        self.config = config
        self.grbl = grbl
        self.dwell_s = float(dwell_s)
        self.invert_logic = bool(invert_logic)
        self.manage_hard_limits = bool(manage_hard_limits)
        self.guard_delay_s = None if guard_delay_s is None else max(0.0, float(guard_delay_s))
        self.sleep_fn = sleep_fn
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

    def _query_live_status(self) -> GrblStatus:
        """Query live GRBL status and sync pin_high with hardware COOLANT_FLOOD (|A:F)."""
        status = self.grbl.get_detailed_status()
        if status.flood_coolant is None:
            # When GRBL refreshes |WCO:, it defers |Ov:/|A: by one '?' report.
            status = self.grbl.get_detailed_status()
        if status.state == "Alarm":
            self.pin_high = False
        elif status.flood_coolant is not None:
            self.pin_high = status.flood_coolant
        return status

    def handle_alarm(self, exc: GrblAlarmError) -> str:
        """Exit GRBL's critical alarm loop via Ctrl-X soft reset and sync D8=LOW."""
        self.pin_high = False
        try:
            self.grbl.soft_reset()
            post_status = self._query_live_status()
            if post_status.state == "Idle":
                self.grbl.ensure_modal_state()
            limits_note = (
                f" (active limit pins: {', '.join(post_status.limit_pins)})"
                if post_status.limit_pins
                else ""
            )
            next_hint = (
                "Run 'unlock' ($X) to clear Alarm lock and continue."
                if post_status.state == "Alarm"
                else "GRBL returned to Idle."
            )
            return (
                f"ALARM TRIGGERED ({exc}) — GRBL forced D8=LOW (0V){limits_note}.\n"
                f"Auto-sent soft reset (Ctrl-X) so GRBL remains responsive. {next_hint}\n"
                f"{self.format_status(post_status)}"
            )
        except GrblError as reset_exc:
            return (
                f"ALARM TRIGGERED ({exc}) — GRBL forced D8=LOW (0V), "
                f"and auto soft-reset failed ({reset_exc}). Try 'reset'."
            )

    def _send_pin_command(self, cmd: str, action_label: str, wait_dwell: bool = True) -> str:
        expected_high = cmd == GRIPPER_PIN_HIGH_CMD
        pre_status = self.grbl.get_detailed_status()
        if pre_status.state == "Alarm":
            self.pin_high = False
            raise GrblError("GRBL is in Alarm lock — run 'unlock' first.")

        guard_s = resolve_guard_delay_s(
            self.grbl,
            manage_hard_limits=self.manage_hard_limits,
            guard_delay_s=self.guard_delay_s,
        )
        wait_s = max(self.dwell_s if wait_dwell else 0.0, guard_s)

        def _on_sent() -> None:
            self.pin_high = expected_high

        try:
            execute_guarded_coolant_command(
                self.grbl,
                cmd,
                wait_s=wait_s,
                guard_s=guard_s,
                manage_hard_limits=self.manage_hard_limits,
                sleep_fn=self.sleep_fn,
                on_command_sent=_on_sent,
            )
        except GrblAlarmError:
            raise
        except GrblError as exc:
            if "error:9" in str(exc).lower():
                self.pin_high = False
                raise GrblError(
                    f"{exc} (GRBL is in Alarm lock — run 'unlock' first)."
                ) from exc
            raise

        status = self._query_live_status()
        verify_note = ""
        if status.flood_coolant is not None:
            if status.flood_coolant != expected_high:
                verify_note = (
                    f" | WARNING: hardware D8 readback is {self._pin_level_label()} "
                    f"(expected {'HIGH (5V)' if expected_high else 'LOW (0V)'})!"
                )
            else:
                verify_note = " [verified]"
        return (
            f"{action_label} -> sent {cmd} | "
            f"D8={self._pin_level_label()}{verify_note} | "
            f"Gripper={self._gripper_state_label()}"
        )

    def close_gripper(self, wait_dwell: bool = True) -> str:
        return self._send_pin_command(self.close_cmd, "GRIPPER CLOSE", wait_dwell=wait_dwell)

    def open_gripper(self, wait_dwell: bool = True) -> str:
        return self._send_pin_command(self.open_cmd, "GRIPPER OPEN", wait_dwell=wait_dwell)

    def toggle_gripper(self) -> str:
        return self.open_gripper() if self.is_closed else self.close_gripper()

    def safe_deenergize(self) -> bool:
        """Safely de-energize D8 (M9) under per-toggle hard-limit guard on exit."""
        if not self.pin_high:
            return False
        try:
            self._send_pin_command(GRIPPER_PIN_LOW_CMD, "SAFETY RESET")
        except GrblAlarmError:
            self.grbl.soft_reset()
            self.pin_high = False
        return True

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
                self.sleep_fn(delay_s)
                self._query_live_status()
            open_msg = self.open_gripper(wait_dwell=False)
            lines.append(f"  [{idx}/{count}] {open_msg}")
            if delay_s > 0 and idx < count:
                self.sleep_fn(delay_s)
                self._query_live_status()
        return "\n".join(lines)

    def format_status(self, status: Optional[GrblStatus] = None) -> str:
        current = status if status is not None else self._query_live_status()
        if current.raw_report:
            grbl_summary = current.raw_report
        elif current.position is not None:
            pos = current.position
            grbl_summary = (
                f"State={current.state} | {current.coord_label}: "
                f"X={pos.x:.3f}, Y={pos.y:.3f}, Z={pos.z:.3f}"
            )
        else:
            grbl_summary = f"State={current.state}"
        d8_note = " [verified]" if current.flood_coolant is not None else ""
        return (
            f"GRBL={grbl_summary} | "
            f"D8={self._pin_level_label()}{d8_note} | "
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

        try:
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

            if cmd == "reset" and len(tokens) == 1:
                self.pin_high = False
                self.grbl.soft_reset()
                post_status = self._query_live_status()
                if post_status.state == "Idle":
                    self.grbl.ensure_modal_state()
                return (
                    True,
                    "Sent GRBL soft reset (Ctrl-X); D8 de-energized to LOW (0V).\n"
                    f"{self.format_status(post_status)}",
                )

            if cmd == "unlock" and len(tokens) == 1:
                self.grbl.send_command("$X")
                self.grbl.ensure_modal_state()
                return True, f"GRBL unlocked ($X) and modal state restored.\n{self.format_status()}"

            if cmd in ("settings", "$$") and len(tokens) == 1:
                self.grbl.send_command("$$")
                return True, "Printed GRBL settings ($$)."

            return True, f"Unknown command {raw_line!r}. Type 'help' for usage."
        except GrblAlarmError as exc:
            return True, self.handle_alarm(exc)


def _configure_startup_hard_limits(
    grbl: BaseGrblController,
    *,
    keep_hard_limits: bool,
    no_hard_limits: bool,
) -> Tuple[bool, str]:
    """Configure initial $21 state and return ``(manage_hard_limits, description)``."""
    if no_hard_limits:
        try:
            settings = grbl.read_settings()
        except GrblAlarmError:
            grbl.soft_reset()
            settings = grbl.read_settings()
        if settings.get(21) != "0":
            try:
                grbl.send_command("$21=0")
            except GrblAlarmError:
                grbl.soft_reset()
                grbl.send_command("$21=0")
        return False, "disabled ($21=0 via --no-hard-limits)"

    if keep_hard_limits:
        return False, "unchanged (--keep-hard-limits; raw unguarded M8/M9)"

    try:
        settings = grbl.read_settings()
    except GrblAlarmError:
        grbl.soft_reset()
        settings = grbl.read_settings()
    if settings.get(21) != "1":
        try:
            grbl.send_command("$21=1")
        except GrblAlarmError:
            grbl.soft_reset()
            grbl.send_command("$21=1")
    return True, "armed ($21=1; per-toggle $21=0 -> 250 ms wait -> $21=1 guard)"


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
        default=MIN_HARD_LIMIT_GUARD_DELAY_S,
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
    parser.add_argument(
        "--keep-hard-limits",
        action="store_true",
        help="Leave GRBL $21 unchanged and send M8/M9 without per-toggle $21=0/$21=1 guarding",
    )
    parser.add_argument(
        "--no-hard-limits",
        action="store_true",
        help="Set GRBL $21=0 on startup and omit per-toggle $21=0/$21=1 switching",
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
        try:
            grbl.initialize(home=False, unlock=args.unlock, allow_alarm=True)
        except (GrblAlarmError, GrblError):
            grbl.soft_reset()
            grbl.initialize(home=False, unlock=args.unlock, allow_alarm=True)

        manage_hard_limits, hard_limits_desc = _configure_startup_hard_limits(
            grbl,
            keep_hard_limits=args.keep_hard_limits,
            no_hard_limits=args.no_hard_limits,
        )

        session = GripperTestSession(
            config=config,
            grbl=grbl,
            dwell_s=args.dwell,
            invert_logic=args.invert,
            manage_hard_limits=manage_hard_limits,
        )
        try:
            print("\n=== Pneumatic Gripper Test (GRBL Digital Pin 8 / M8 & M9) ===")
            print(f"Arduino Pin : {GRIPPER_ARDUINO_PIN}")
            print(f"Mapping     : close={session.close_cmd}, open={session.open_cmd} (invert={session.invert_logic})")
            print(f"Hard Limits : {hard_limits_desc}")
            print(HELP_TEXT)
            try:
                initial_status = session.format_status()
            except GrblAlarmError as exc:
                initial_status = session.handle_alarm(exc)
            print(f"Initial -> {initial_status}\n")

            while True:
                try:
                    line = input("gripper> ")
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting gripper test.")
                    break

                try:
                    keep_running, message = session.process_line(line)
                except GrblAlarmError as exc:
                    print(session.handle_alarm(exc))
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
                if session.safe_deenergize():
                    print("Safety reset: de-energized D8 (M9 -> LOW / 0V) on exit.")
            except GrblError as exc:
                print(f"Warning: failed to de-energize D8 on exit: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
