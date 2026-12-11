"""Interactive test script replacing the OpenCV camera with typed object coordinates.

Use this script to test the full gantry pick-and-place workflow (disorganized-zone
filtering, nearest-to-origin sorting, GRBL G-code generation/execution, placeholder
gripper logging, and drop-off grid progression) before installing a camera.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import List, Optional, Sequence

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from axis_calibration import DEFAULT_AXIS_CALIBRATION_FILE, DEFAULT_POSITION_FILE
from config import GantryConfig, Point3D
from grbl_controller import (
    BaseGrblController,
    GrblAlarmError,
    GrblController,
    GrblError,
    MockGrblController,
)
from gripper import GripperController, run_gripper_subcommand
from main import (
    GantryOrchestrator,
    handle_limit_switch_intervention,
    load_calibrated_runtime,
)
from planner import DropGridPlanner, filter_disorganized_objects


HELP_TEXT = """\
Commands (replacing OpenCV camera detections):
  <x> <y> [z]        Add a simulated RED object coordinate in mm (default z=10)
  add <x> <y> [z]    Same as above
  run | go           Run the main pick-and-place flow on all queued objects
  pick <x> <y> [z]   Immediately run the main pick-and-place flow for one object
  list               Show queued objects and next drop-off grid slot
  clear              Clear queued objects
  reset-grid         Reset drop-off grid back to (180, 280, 10)
  park               Move gantry to safe scan park position
  grip <cmd>         Test gripper (close|open|toggle|status) under $21=0 guard
  pos | status       Read current GRBL state and (X, Y, Z) position
  help               Show this help message
  quit | exit | q    Close GRBL connection and exit
"""


def _parse_point(tokens: Sequence[str], default_z: float) -> Point3D:
    if len(tokens) not in (2, 3):
        raise ValueError("Expected '<x> <y>' or '<x> <y> <z>' in mm (e.g. '25 30' or '25 30 10').")
    x = float(tokens[0])
    y = float(tokens[1])
    z = float(tokens[2]) if len(tokens) == 3 else default_z
    return Point3D(round(x, 3), round(y, 3), round(z, 3))


class ManualCameraSession:
    """REPL session that feeds typed object coordinates into GantryOrchestrator."""

    def __init__(
        self,
        config: GantryConfig,
        grbl: BaseGrblController,
        orchestrator: GantryOrchestrator,
        drop_planner: DropGridPlanner,
    ) -> None:
        self.config = config
        self.grbl = grbl
        self.orchestrator = orchestrator
        self.drop_planner = drop_planner
        self.pending_objects: List[Point3D] = []

    def _next_slot_preview(self) -> str:
        if self.drop_planner.remaining_slots == 0:
            return "NONE (grid full; use 'reset-grid')"
        idx = self.drop_planner.total_slots - self.drop_planner.remaining_slots
        return str(self.drop_planner.all_slots[idx])

    def _add_object(self, pt: Point3D) -> str:
        if not self.config.workspace.contains(pt):
            return (
                f"Rejected {pt}: outside workspace bounds "
                f"(0..{self.config.workspace.x_max:.0f}, "
                f"0..{self.config.workspace.y_max:.0f}, "
                f"0..{self.config.workspace.z_max:.0f}) mm."
            )
        self.pending_objects.append(pt)
        in_disorg = self.config.disorganized_zone.contains(pt)
        note = (
            "inside disorganized zone"
            if in_disorg
            else "OUTSIDE disorganized zone (0..100, 0..150, 0..100) — will be ignored on 'run'"
        )
        return f"Queued object #{len(self.pending_objects)}: {pt} ({note})."

    def process_line(self, raw_line: str) -> tuple[bool, str]:
        """Execute one user command. Returns ``(keep_running, output_message)``."""
        cleaned = raw_line.strip()
        if not cleaned:
            return True, ""

        tokens = cleaned.split()
        cmd = tokens[0].lower()

        if cmd in ("quit", "exit", "q"):
            return False, "Exiting manual camera test."

        if cmd in ("help", "h", "?"):
            return True, HELP_TEXT

        if cmd == "list":
            disorg = filter_disorganized_objects(
                self.pending_objects, self.config.disorganized_zone
            )
            lines = [
                f"Queued detections ({len(self.pending_objects)} total, {len(disorg)} disorganized):",
            ]
            for idx, pt in enumerate(self.pending_objects, start=1):
                tag = "DISORG" if self.config.disorganized_zone.contains(pt) else "IGNORE"
                lines.append(f"  {idx}. {pt} [{tag}]")
            lines.append(
                f"Next drop-off slot: {self._next_slot_preview()} "
                f"({self.drop_planner.remaining_slots}/{self.drop_planner.total_slots} remaining)"
            )
            return True, "\n".join(lines)

        if cmd == "clear":
            count = len(self.pending_objects)
            self.pending_objects.clear()
            return True, f"Cleared {count} queued detection(s)."

        if cmd == "reset-grid":
            self.drop_planner.reset()
            return True, f"Drop-off grid reset. Next slot: {self._next_slot_preview()}."

        if cmd == "park":
            self.orchestrator.park_for_scan()
            return True, f"Parked at {self.config.scan_park_position}."

        if cmd in ("grip", "gripper"):
            return True, run_gripper_subcommand(self.orchestrator.gripper, tokens[1:])

        if cmd in ("pos", "status"):
            state, pos, label = self.grbl.get_status()
            return True, f"GRBL state={state} | {label}: X={pos.x:.3f}, Y={pos.y:.3f}, Z={pos.z:.3f} mm"

        if cmd in ("run", "go"):
            if not self.pending_objects:
                return True, "No queued objects. Type '<x> <y> [z]' to add objects first."
            batch = list(self.pending_objects)
            self.pending_objects.clear()
            moved = self.orchestrator.run_single_scan(batch)
            return (
                True,
                f"Finished batch: moved {moved} object(s). Next drop slot: {self._next_slot_preview()}.",
            )

        if cmd == "pick":
            pt = _parse_point(tokens[1:], self.config.pick_z)
            if not self.config.workspace.contains(pt):
                return True, f"Rejected {pt}: outside workspace bounds."
            moved = self.orchestrator.run_single_scan([pt])
            if moved == 0:
                return (
                    True,
                    f"Object {pt} was not moved (outside disorganized zone or drop grid full).",
                )
            return (
                True,
                f"Moved 1 object from {pt}. Next drop slot: {self._next_slot_preview()}.",
            )

        if cmd == "add":
            pt = _parse_point(tokens[1:], self.config.pick_z)
            return True, self._add_object(pt)

        # Bare numeric coordinates: "<x> <y>" or "<x> <y> <z>"
        try:
            pt = _parse_point(tokens, self.config.pick_z)
        except ValueError:
            return True, f"Unknown command {raw_line!r}. Type 'help' for usage."
        return True, self._add_object(pt)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manual test script: type object coordinates in place of the camera."
    )
    parser.add_argument("--port", default="COM3", help="Serial port for Arduino Mega (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="GRBL serial baud rate (default: 115200)")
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
    parser.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help="Allow running uncalibrated at (0, 0, 0) for simulation",
    )
    parser.add_argument("--dry-run", action="store_true", help="Log G-code without connecting to serial hardware")
    parser.add_argument("--home", action="store_true", help="Run GRBL homing cycle ($H) on startup")
    parser.add_argument("--unlock", action="store_true", help="Send GRBL alarm unlock ($X) on startup")
    parser.add_argument(
        "--configure-grbl",
        action="store_true",
        help="Write max speed ($110-$112=600 mm/min) and travel limits ($130-$132) to GRBL EEPROM",
    )
    parser.add_argument(
        "--invert-limits",
        action="store_true",
        help="Set GRBL $5=1 for NC/active-HIGH limit switches (default: $5=0)",
    )
    parser.add_argument(
        "--no-hard-limits",
        action="store_true",
        help="Leave GRBL $5/$21 unchanged instead of arming hard limits ($21=1)",
    )
    parser.add_argument(
        "--invert-gripper",
        action="store_true",
        help="Swap gripper M8/M9 mapping (use M9 to close and M8 to open, e.g. for active-LOW relays)",
    )
    parser.add_argument(
        "--placeholder-gripper",
        action="store_true",
        help="Log GRIPPER CLOSE / GRIPPER OPEN without sending M8/M9 commands to GRBL",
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
    base = replace(
        base,
        grbl=replace(base.grbl, port=args.port, baud_rate=args.baud),
        gripper_dwell_s=0.0 if args.dry_run else base.gripper_dwell_s,
    )
    try:
        config, axis_directions, initial_position, pos_cb, _ = load_calibrated_runtime(
            base,
            Path(args.axis_calibration),
            Path(args.position_file),
            allow_uncalibrated=args.allow_uncalibrated,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1

    drop_planner = DropGridPlanner(config.drop_grid, config.workspace)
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
    gripper = GripperController(
        dwell_s=config.gripper_dwell_s,
        grbl=None if args.placeholder_gripper else grbl,
        invert_logic=args.invert_gripper or config.gripper_invert,
        manage_hard_limits=not args.no_hard_limits,
    )

    with grbl:
        try:
            try:
                grbl.initialize(
                    home=args.home,
                    unlock=args.unlock,
                    configure_grbl_limits=args.configure_grbl,
                    allow_alarm=True,
                )
            except (GrblAlarmError, GrblError):
                grbl.soft_reset()
                grbl.initialize(
                    home=args.home,
                    unlock=args.unlock,
                    configure_grbl_limits=args.configure_grbl,
                    allow_alarm=True,
                )

            if not args.no_hard_limits:
                try:
                    grbl.configure_hard_limits(enable=True, invert_pins=args.invert_limits)
                except (GrblAlarmError, GrblError):
                    grbl.soft_reset()
                    grbl.configure_hard_limits(enable=True, invert_pins=args.invert_limits)

            status = grbl.get_detailed_status()
            if status.state == "Alarm" or status.limit_pins:
                if not handle_limit_switch_intervention(
                    grbl,
                    manage_hard_limits=not args.no_hard_limits,
                ):
                    return 2

            orchestrator = GantryOrchestrator(config, grbl, gripper, drop_planner)
            session = ManualCameraSession(config, grbl, orchestrator, drop_planner)

            print("\n=== Gantry Manual Camera-Replacement Test ===")
            print(HELP_TEXT)
            while True:
                try:
                    line = input("camera> ")
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting manual camera test.")
                    break

                try:
                    keep_running, message = session.process_line(line)
                except GrblAlarmError as exc:
                    if not handle_limit_switch_intervention(
                        grbl,
                        manage_hard_limits=not args.no_hard_limits,
                        from_alarm_exc=exc,
                    ):
                        return 2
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
                gripper.safe_release()
            except GrblError as exc:
                print(f"Warning: failed to release gripper on exit: {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
