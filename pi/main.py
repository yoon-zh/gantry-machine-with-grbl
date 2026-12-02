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
from typing import Callable, List, Optional, Sequence

# Ensure imports work whether invoked from repo root (`python pi/main.py`) or `pi/`
_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from config import GantryConfig, Point3D
from grbl_controller import BaseGrblController, GrblController, MockGrblController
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
    """Coordinates vision detections, drop-grid planning, GRBL motion, and gripper logs."""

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
        # 3. Placeholder gripper close (logs 'GRIPPER CLOSE', sends no GRBL command)
        self.gripper.close()
        # 4. Lift to safe travel height
        self.grbl.move_z(self.config.safe_z)
        # 5. Carry object to drop-off XY
        self.grbl.move_xy(drop_pos.x, drop_pos.y)
        # 6. Lower to drop Z (10 mm) and wait for physical arrival before opening gripper
        self.grbl.move_z(drop_pos.z, wait=True)
        # 7. Placeholder gripper open (logs 'GRIPPER OPEN', sends no GRBL command)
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
        self.logger.info(
            "Found %d disorganized RED object(s) in zone (0,0,0)..(100,150,100) "
            "out of %d total workspace detection(s).",
            len(remaining),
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("gantry.main")
    config = _build_config_from_args(args)

    scan_fn = _make_scan_function(args, config, logger)
    drop_planner = DropGridPlanner(config.drop_grid, config.workspace)
    gripper = GripperController(dwell_s=config.gripper_dwell_s)
    grbl: BaseGrblController = (
        MockGrblController(config.grbl, config.workspace)
        if args.dry_run
        else GrblController(config.grbl, config.workspace)
    )

    with grbl:
        grbl.initialize(
            home=args.home,
            unlock=args.unlock,
            configure_grbl_limits=args.configure_grbl,
        )
        orchestrator = GantryOrchestrator(
            config=config,
            grbl=grbl,
            gripper=gripper,
            drop_planner=drop_planner,
            logger=logger,
        )

        if args.rescan:
            orchestrator.run_closed_loop_rescan(scan_fn)
        else:
            orchestrator.park_for_scan()
            detections = scan_fn()
            orchestrator.run_single_scan(detections)
            orchestrator.park_for_scan()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
