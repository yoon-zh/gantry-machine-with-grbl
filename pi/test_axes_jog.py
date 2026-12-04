"""Interactive axis jog and position check script for the 3-axis GRBL gantry.

Allows adding or subtracting 1 mm (configurable) on X, Y, or Z and reading the
live GRBL position to verify:
  1. Each axis starts at the expected origin/position.
  2. Moving in the positive direction (+X, +Y, +Z) goes toward the expected side.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence, Tuple

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from config import GantryConfig
from grbl_controller import BaseGrblController, GrblController, GrblError, MockGrblController


HELP_TEXT = """\
Axis jog & position commands (default step = 1.0 mm, max speed = 10 mm/s):
  +x | x+ | x +1     Add 1 mm (or current step) to X
  -x | x- | x -1     Subtract 1 mm (or current step) from X
  +y | y+ | y +1     Add 1 mm (or current step) to Y
  -y | y- | y -1     Subtract 1 mm (or current step) from Y
  +z | z+ | z +1     Add 1 mm (or current step) to Z
  -z | z- | z -1     Subtract 1 mm (or current step) from Z
  <axis> <delta>     Move axis ('x', 'y', or 'z') by custom mm (e.g. 'x -1', 'z 2.5')
  pos | p | ?        Read current GRBL state and (X, Y, Z) position
  step <mm>          Change default step size for +x/-x/+y/-y/+z/-z (default: 1.0 mm)
  zero               Set current physical position as work origin (G92 X0 Y0 Z0)
  home               Run GRBL homing cycle ($H)
  unlock             Unlock GRBL alarm lock ($X)
  settings | $$      Print current GRBL EEPROM settings ($$)
  help               Show this help message
  quit | exit | q    Close GRBL connection and exit

Tip: If an axis moves in the opposite direction of +1 mm, invert its direction in GRBL
     using the $3 direction-invert bitmask (bit 0 = X [+1], bit 1 = Y [+2], bit 2 = Z [+4]).
"""


class AxisJogSession:
    """Interactive command processor for +/-1 mm axis jogging and live position reads."""

    def __init__(
        self,
        config: GantryConfig,
        grbl: BaseGrblController,
        step_mm: float = 1.0,
        feed_rate_mm_min: Optional[float] = None,
        enforce_bounds: bool = False,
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

    def format_position(self) -> str:
        state, pos, label = self.grbl.get_status()
        ws = self.config.workspace
        bound_note = ""
        if not ws.contains(pos):
            bound_note = (
                f" [WARNING: outside workspace 0..{ws.x_max:.0f} x "
                f"0..{ws.y_max:.0f} x 0..{ws.z_max:.0f} mm]"
            )
        return (
            f"State={state} | {label}: "
            f"X={pos.x:.3f} mm, Y={pos.y:.3f} mm, Z={pos.z:.3f} mm{bound_note}"
        )

    def _jog_axis(self, axis: str, delta: float) -> str:
        dx = delta if axis == "x" else 0.0
        dy = delta if axis == "y" else 0.0
        dz = delta if axis == "z" else 0.0
        cmd = self.grbl.move_relative(
            dx=dx,
            dy=dy,
            dz=dz,
            feed_rate=self.feed_rate_mm_min,
            wait=True,
            enforce_bounds=self.enforce_bounds,
        )
        return f"Moved {axis.upper()} by {delta:+.3f} mm ({cmd})\n{self.format_position()}"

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

        if cmd == "zero":
            self.grbl.set_work_origin_here()
            return True, f"Work origin set to (0, 0, 0) via G92.\n{self.format_position()}"

        if cmd == "home":
            self.grbl.send_command("$H", timeout_s=self.config.grbl.idle_timeout_s)
            self.grbl.wait_for_idle()
            return True, f"Homing complete.\n{self.format_position()}"

        if cmd == "unlock":
            self.grbl.send_command("$X")
            return True, f"GRBL unlocked ($X).\n{self.format_position()}"

        if cmd in ("settings", "$$"):
            self.grbl.send_command("$$")
            return True, "Printed GRBL settings ($$)."

        if cmd == "step":
            if len(tokens) != 2:
                return True, f"Current default step is {self.step_mm:.3f} mm. Usage: step <mm>"
            new_step = float(tokens[1])
            if new_step <= 0:
                raise ValueError("Step size must be greater than 0 mm.")
            self.step_mm = new_step
            return True, f"Default jog step set to {self.step_mm:.3f} mm."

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
    parser.add_argument("--dry-run", action="store_true", help="Simulate jogs without opening serial hardware")
    parser.add_argument("--home", action="store_true", help="Run GRBL homing cycle ($H) on startup")
    parser.add_argument("--unlock", action="store_true", help="Send GRBL alarm unlock ($X) on startup")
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
        grbl.initialize(home=args.home, unlock=args.unlock)
        session = AxisJogSession(
            config=config,
            grbl=grbl,
            step_mm=args.step,
            feed_rate_mm_min=args.feed,
            enforce_bounds=args.enforce_bounds,
        )

        print("\n=== Gantry Axis Jog & Direction Test (+/-1 mm) ===")
        print(HELP_TEXT)
        print(f"Initial -> {session.format_position()}\n")

        while True:
            try:
                line = input("jog> ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting axis jog test.")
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
