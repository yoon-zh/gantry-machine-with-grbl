"""Main controller entry point for the 3-axis gantry pick-and-place prototype.

Flow:
  1. Capture a frame from the fixed overhead camera and detect RED objects via OpenCV
     within the 200 x 300 x 100 mm workspace.
  2. Filter to disorganized objects inside (0, 0, 0) .. (100, 150, 100) mm.
  3. Pick the object nearest to (0, 0, 0) first by translating coordinates into GRBL
     G-code (G1 linear moves capped at 10 mm/s = 600 mm/min per axis) and logging
     placeholder 'GRIPPER CLOSE' / 'GRIPPER OPEN' actions (no GRBL gripper commands).
  4. Carry each object to (180, 280, 10) mm, reducing X by 30 mm per object down to
     X = 30 mm, then reducing Y by 30 mm (280 -> 250 -> ...) and repeating until all
     disorganized red objects have been moved.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

# Ensure imports work whether invoked from repo root (`python pi/main.py`) or `pi/`
_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from axis_calibration import (
    AxisCalibrationData,
    DEFAULT_AXIS_CALIBRATION_FILE,
    DEFAULT_POSITION_FILE,
    LIMIT_SWITCH_PINS,
    apply_calibration_to_config,
    load_gantry_position,
    save_gantry_position,
)
from config import GantryConfig, Point3D
from grbl_controller import (
    BaseGrblController,
    GrblAlarmError,
    GrblController,
    GrblError,
    MockGrblController,
)
from gripper import GripperController
from planner import (
    DropGridExhaustedError,
    DropGridPlanner,
    distance_from_origin,
    filter_disorganized_objects,
    select_nearest_to_origin,
)
from vision import (
    CoordinateMapper,
    DetectedObject,
    RedObjectDetector,
    cv2,
    generate_synthetic_workspace_frame,
)


class GantryOrchestrator:
    """Coordinates vision detections, drop-grid planning, GRBL motion, and gripper control."""

    def __init__(
        self,
        config: GantryConfig,
        grbl: BaseGrblController,
        gripper: GripperController,
        drop_planner: DropGridPlanner,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.config = config
        self.grbl = grbl
        self.gripper = gripper
        self.drop_planner = drop_planner
        self.logger = logger or logging.getLogger("gantry.main")

    def park_for_scan(self) -> None:
        """Move gantry to safe Z and park outside the disorganized zone for fixed-camera scan."""
        park = self.config.scan_park_position
        self.logger.info("Parking gantry at %s for unobstructed camera scan.", park)
        self.grbl.move_z(self.config.safe_z)
        self.grbl.move_xy(park.x, park.y, wait=True)

    def execute_pick_and_place(self, pick_pos: Point3D, drop_pos: Point3D) -> None:
        """Move to pick_pos, close gripper, carry to drop_pos, open gripper."""
        self.logger.info(
            "Moving object from %s (dist=%.2f mm) -> %s",
            pick_pos,
            distance_from_origin(pick_pos),
            drop_pos,
        )
        # 1. Approach above object at safe clearance height
        self.grbl.move_z(self.config.safe_z)
        self.grbl.move_xy(pick_pos.x, pick_pos.y)
        # 2. Lower to object Z and wait for physical arrival before closing gripper
        self.grbl.move_z(pick_pos.z, wait=True)
        # 3. Actuate gripper close (M8/M9 under $21=0 guard, or placeholder log)
        self.gripper.close()
        # 4. Lift to safe travel height
        self.grbl.move_z(self.config.safe_z)
        # 5. Carry object to drop-off XY
        self.grbl.move_xy(drop_pos.x, drop_pos.y)
        # 6. Lower to drop Z (10 mm) and wait for physical arrival before opening gripper
        self.grbl.move_z(drop_pos.z, wait=True)
        # 7. Actuate gripper open (M9/M8 under $21=0 guard, or placeholder log)
        self.gripper.open()
        # 8. Retract to safe clearance height
        self.grbl.move_z(self.config.safe_z, wait=True)

    def run_single_scan(self, detected_positions: Sequence[Point3D]) -> int:
        """Move all disorganized objects detected in a single fixed-camera snapshot.

        This is the default prototype mode because the placeholder gripper does not
        physically remove objects from the workspace between camera frames.
        """
        remaining: List[Point3D] = filter_disorganized_objects(
            detected_positions, self.config.disorganized_zone
        )
        dz = self.config.disorganized_zone
        self.logger.info(
            "Found %d disorganized RED object(s) in zone (%.1f,%.1f,%.1f)..(%.1f,%.1f,%.1f) "
            "out of %d total workspace detection(s).",
            len(remaining),
            dz.x_min,
            dz.y_min,
            dz.z_min,
            dz.x_max,
            dz.y_max,
            dz.z_max,
            len(detected_positions),
        )
        if not remaining:
            self.logger.info("No disorganized RED objects to move.")
            return 0

        moved = 0
        while remaining:
            target = select_nearest_to_origin(remaining)
            assert target is not None
            remaining.remove(target)

            try:
                drop_pos = self.drop_planner.next_slot()
            except DropGridExhaustedError as exc:
                self.logger.warning("%s Stopping with %d object(s) remaining.", exc, len(remaining) + 1)
                break

            self.execute_pick_and_place(target, drop_pos)
            moved += 1

        self.logger.info("Single-scan job complete. Moved %d object(s).", moved)
        return moved

    def run_closed_loop_rescan(
        self,
        scan_fn: Callable[[], Sequence[Point3D]],
    ) -> int:
        """Re-scan the fixed camera after each pick-and-place until no disorganized objects remain.

        Use this mode (--rescan) once the physical gripper is installed and physically
        removes objects from the disorganized zone.
        """
        moved = 0
        max_cycles = self.drop_planner.total_slots
        while moved < max_cycles:
            self.park_for_scan()
            detected_positions = list(scan_fn())
            disorganized = filter_disorganized_objects(
                detected_positions, self.config.disorganized_zone
            )
            if not disorganized:
                self.logger.info("No disorganized RED objects remain. Job complete.")
                break

            target = select_nearest_to_origin(disorganized)
            assert target is not None

            try:
                drop_pos = self.drop_planner.next_slot()
            except DropGridExhaustedError as exc:
                self.logger.warning("%s", exc)
                break

            self.execute_pick_and_place(target, drop_pos)
            moved += 1

        self.logger.info("Closed-loop rescan job complete. Moved %d object(s).", moved)
        return moved


def _build_config_from_args(args: argparse.Namespace) -> GantryConfig:
    base = GantryConfig()
    grbl_cfg = replace(
        base.grbl,
        port=args.port,
        baud_rate=args.baud,
    )
    vision_cfg = replace(
        base.vision,
        camera_index=args.camera,
        calibration_file=Path(args.calibration) if args.calibration else base.vision.calibration_file,
    )
    return replace(
        base,
        grbl=grbl_cfg,
        vision=vision_cfg,
        gripper_dwell_s=0.0 if args.dry_run else base.gripper_dwell_s,
    )


def _sample_mock_detections(pick_z: float) -> List[Point3D]:
    """Sample workspace coordinates (including one outside disorganized zone) for non-OpenCV dry runs."""
    return [
        Point3D(75.0, 120.0, pick_z),   # Disorganized
        Point3D(25.0, 30.0, pick_z),    # Disorganized (nearest to origin)
        Point3D(85.0, 40.0, pick_z),    # Disorganized
        Point3D(40.0, 110.0, pick_z),   # Disorganized
        Point3D(160.0, 240.0, pick_z),  # Outside disorganized zone (ignored)
    ]


def _make_scan_function(
    args: argparse.Namespace,
    config: GantryConfig,
    logger: logging.Logger,
) -> Callable[[], List[Point3D]]:
    if args.mock_detections:
        logger.info("Using built-in mock object coordinates (OpenCV skipped).")
        return lambda: _sample_mock_detections(config.pick_z)

    mapper = (
        CoordinateMapper(config.workspace, config.vision, homography_matrix=None, logger=logger)
        if args.simulate_camera
        else CoordinateMapper.from_calibration_file(
            config.workspace, config.vision, logger=logger
        )
    )
    detector = RedObjectDetector(config=config, mapper=mapper, logger=logger)

    def scan() -> List[Point3D]:
        if args.simulate_camera:
            frame = generate_synthetic_workspace_frame(config)
        elif args.image:
            if cv2 is None:
                raise ImportError(
                    "OpenCV is required for --image. Install with: pip install -r pi/requirements.txt"
                )
            frame = cv2.imread(args.image)
            if frame is None:
                raise FileNotFoundError(f"Could not read image file: {args.image}")
        else:
            frame = detector.capture_frame()

        detected: List[DetectedObject] = detector.detect_in_frame(frame)
        positions = [obj.position for obj in detected]

        if args.show_preview and cv2 is not None:
            disorg = filter_disorganized_objects(positions, config.disorganized_zone)
            nearest = select_nearest_to_origin(disorg)
            annotated = detector.annotate_frame(frame, detected, disorg, nearest)
            cv2.imshow("Gantry Vision - Red Object Detection (press any key)", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return positions

    return scan


def load_calibrated_runtime(
    base_config: GantryConfig,
    axis_cal_path: Path,
    position_path: Path,
    *,
    allow_uncalibrated: bool = False,
    logger: Optional[logging.Logger] = None,
) -> Tuple[
    GantryConfig,
    Tuple[int, int, int],
    Point3D,
    Optional[Callable[[Point3D], None]],
    Optional[AxisCalibrationData],
]:
    """Load calibrated axis geometry and last saved gantry position for autonomous runs."""
    log = logger or logging.getLogger("gantry.main")
    if axis_cal_path.exists() and position_path.exists():
        cal = AxisCalibrationData.load(axis_cal_path)
        init_pos = load_gantry_position(position_path)
        scaled_cfg = apply_calibration_to_config(base_config, cal)
        log.info(
            "Loaded axis calibration from %s (workspace X=[%.1f..%.1f], Y=[%.1f..%.1f], Z=[%.1f..%.1f], dirs=%s) "
            "and initial position %s from %s.",
            axis_cal_path,
            scaled_cfg.workspace.x_min,
            scaled_cfg.workspace.x_max,
            scaled_cfg.workspace.y_min,
            scaled_cfg.workspace.y_max,
            scaled_cfg.workspace.z_min,
            scaled_cfg.workspace.z_max,
            cal.axis_directions,
            init_pos,
            position_path,
        )
        return (
            scaled_cfg,
            cal.axis_directions,
            init_pos,
            lambda pos: save_gantry_position(pos, position_path),
            cal,
        )

    missing = []
    if not axis_cal_path.exists():
        missing.append(str(axis_cal_path))
    if not position_path.exists():
        missing.append(str(position_path))

    if allow_uncalibrated:
        log.warning(
            "Running uncalibrated at (0, 0, 0) (--allow-uncalibrated); missing: %s",
            ", ".join(missing),
        )
        return (base_config, (1, 1, 1), Point3D(0.0, 0.0, 0.0), None, None)

    raise FileNotFoundError(
        f"Gantry is not calibrated (missing: {', '.join(missing)}). "
        f"Please calibrate first by running: python pi/axis_calibration.py --port {base_config.grbl.port}"
    )


def handle_limit_switch_intervention(
    grbl: BaseGrblController,
    *,
    manage_hard_limits: bool = True,
    from_alarm_exc: Optional[GrblAlarmError] = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Halt on limit-switch trigger, persist stopped position, and wait for manual intervention.

    Returns True if the operator cleared/unlocked the fault and requested ``resume``,
    or False if the operator chose ``abort`` / ``quit``.
    """
    log = logger or logging.getLogger("gantry.main")
    if from_alarm_exc is not None:
        log.error("Limit switch alarm triggered: %s", from_alarm_exc)
        try:
            grbl.soft_reset()
        except GrblError as reset_exc:
            log.warning("Soft reset during alarm handling raised: %s", reset_exc)

    try:
        status = grbl.get_detailed_status()
    except GrblAlarmError:
        grbl.soft_reset()
        status = grbl.get_detailed_status()

    pins_desc = (
        ", ".join(f"{ax} ({LIMIT_SWITCH_PINS[ax.lower()]})" for ax in status.limit_pins)
        or "none"
    )
    print_fn("\n=== LIMIT SWITCH / ALARM STOP — MANUAL INTERVENTION REQUIRED ===")
    print_fn(f"State    : {status.state}")
    print_fn(f"Switches : {pins_desc}")
    print_fn(f"Position : {status.position} (saved to gantry position file)")
    print_fn(
        "Commands : 'pos' / 'limits' | 'backoff <x|y|z> <+/-mm>' (<= 10 mm) | "
        "'unlock' | 'resume' | 'abort'"
    )

    while True:
        try:
            raw = input_fn("intervention> ").strip()
        except (EOFError, KeyboardInterrupt):
            print_fn("\nIntervention aborted; current position remains saved.")
            return False

        if not raw:
            continue
        tokens = raw.split()
        cmd = tokens[0].lower()

        if cmd in ("abort", "quit", "q", "exit"):
            print_fn("Aborting run; current position remains saved.")
            return False

        if cmd in ("pos", "status", "limits", "lim", "?"):
            try:
                cur = grbl.get_detailed_status()
            except GrblAlarmError:
                grbl.soft_reset()
                cur = grbl.get_detailed_status()
            active = (
                ", ".join(f"{ax} ({LIMIT_SWITCH_PINS[ax.lower()]})" for ax in cur.limit_pins)
                or "CLEAR"
            )
            print_fn(f"State={cur.state} | Pos={cur.position} | Switches={active}")
            continue

        if cmd == "backoff":
            if len(tokens) != 3 or tokens[1].lower() not in ("x", "y", "z"):
                print_fn("Usage: backoff <x|y|z> <delta_mm> (e.g. 'backoff x -5')")
                continue
            axis = tokens[1].lower()
            try:
                delta = float(tokens[2])
            except ValueError:
                print_fn("Invalid backoff distance.")
                continue
            if delta == 0.0 or abs(delta) > 10.0:
                print_fn("Backoff delta must be non-zero and <= 10.0 mm.")
                continue

            dx = delta if axis == "x" else 0.0
            dy = delta if axis == "y" else 0.0
            dz = delta if axis == "z" else 0.0
            if manage_hard_limits:
                grbl.send_command("$21=0")
            try:
                cur = grbl.get_detailed_status()
                if cur.state == "Alarm":
                    grbl.send_command("$X")
                grbl.ensure_modal_state()
                grbl.move_relative(dx=dx, dy=dy, dz=dz, wait=True, enforce_bounds=False)
            finally:
                if manage_hard_limits:
                    try:
                        grbl.send_command("$21=1")
                    except GrblAlarmError:
                        grbl.soft_reset()

            post = grbl.get_detailed_status()
            active = (
                ", ".join(f"{ax} ({LIMIT_SWITCH_PINS[ax.lower()]})" for ax in post.limit_pins)
                or "CLEAR"
            )
            print_fn(f"Backoff complete. State={post.state} | Pos={post.position} | Switches={active}")
            continue

        if cmd == "unlock":
            cur = grbl.get_detailed_status()
            if cur.limit_pins:
                print_fn(
                    f"Refused: switch(es) still triggered ({', '.join(cur.limit_pins)}). "
                    "Use 'backoff <axis> <mm>' or clear physically first."
                )
                continue
            grbl.send_command("$X")
            grbl.ensure_modal_state()
            post = grbl.get_detailed_status()
            print_fn(f"Unlocked. State={post.state} | Pos={post.position}")
            continue

        if cmd in ("resume", "continue"):
            cur = grbl.get_detailed_status()
            if cur.limit_pins:
                print_fn(
                    f"Cannot resume: limit switch(es) still triggered ({', '.join(cur.limit_pins)})."
                )
                continue
            if cur.state != "Idle":
                print_fn(f"Cannot resume while GRBL state is {cur.state!r}; run 'unlock' first.")
                continue
            return True

        print_fn(
            f"Unknown command {raw!r}. Use 'pos', 'backoff <axis> <mm>', 'unlock', 'resume', or 'abort'."
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Main controller prototype for 3-axis GRBL gantry + OpenCV red object sorting."
    )
    parser.add_argument("--port", default="COM3", help="Serial port for Arduino Mega (e.g. COM3 or /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="GRBL serial baud rate (default: 115200)")
    parser.add_argument("--camera", type=int, default=0, help="Fixed camera index for OpenCV (default: 0)")
    parser.add_argument("--image", default=None, help="Load a static image file instead of opening a live camera")
    parser.add_argument("--calibration", default=None, help="Path to camera homography calibration.json")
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
        help="Allow running uncalibrated at (0, 0, 0) for hardware-free simulation",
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
        "--simulate-camera",
        action="store_true",
        help="Synthesize a test workspace image and run OpenCV red-object detection on it",
    )
    parser.add_argument(
        "--mock-detections",
        action="store_true",
        help="Bypass OpenCV and use sample workspace object coordinates for GRBL/planner testing",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log validated GRBL G-code commands without opening a serial port",
    )
    parser.add_argument(
        "--rescan",
        action="store_true",
        help="Re-scan camera after every pick-and-place (use once physical gripper is installed)",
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
    parser.add_argument("--home", action="store_true", help="Run GRBL homing cycle ($H) on startup")
    parser.add_argument("--unlock", action="store_true", help="Send GRBL alarm unlock ($X) on startup")
    parser.add_argument(
        "--configure-grbl",
        action="store_true",
        help="Write max speed ($110-$112=600 mm/min) and travel limits ($130-$132) to GRBL EEPROM",
    )
    parser.add_argument("--show-preview", action="store_true", help="Display annotated OpenCV detection window")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args(argv)


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("gantry.main")
    base_config = _build_config_from_args(args)

    try:
        config, axis_directions, initial_position, pos_cb, _ = load_calibrated_runtime(
            base_config,
            Path(args.axis_calibration),
            Path(args.position_file),
            allow_uncalibrated=args.allow_uncalibrated,
            logger=logger,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        print_fn(f"Error: {exc}")
        return 1

    scan_fn = _make_scan_function(args, config, logger)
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
        logger=logger,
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

            startup_status = grbl.get_detailed_status()
            if startup_status.state == "Alarm" or startup_status.limit_pins:
                resumed = handle_limit_switch_intervention(
                    grbl,
                    manage_hard_limits=not args.no_hard_limits,
                    input_fn=input_fn,
                    print_fn=print_fn,
                    logger=logger,
                )
                if not resumed:
                    return 2

            orchestrator = GantryOrchestrator(
                config=config,
                grbl=grbl,
                gripper=gripper,
                drop_planner=drop_planner,
                logger=logger,
            )

            while True:
                try:
                    if args.rescan:
                        orchestrator.run_closed_loop_rescan(scan_fn)
                    else:
                        orchestrator.park_for_scan()
                        detections = scan_fn()
                        orchestrator.run_single_scan(detections)
                        orchestrator.park_for_scan()
                    break
                except GrblAlarmError as exc:
                    resumed = handle_limit_switch_intervention(
                        grbl,
                        manage_hard_limits=not args.no_hard_limits,
                        from_alarm_exc=exc,
                        input_fn=input_fn,
                        print_fn=print_fn,
                        logger=logger,
                    )
                    if not resumed:
                        return 2
                    logger.info("Resuming gantry controller after manual limit-switch intervention.")
        finally:
            try:
                gripper.safe_release()
            except GrblError as exc:
                logger.warning("Failed to release gripper on exit: %s", exc)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
