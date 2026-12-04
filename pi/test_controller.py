"""Unit tests for the gantry main controller prototype."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from config import GantryConfig, GrblConfig, Point3D
from grbl_controller import GrblController, GrblError, MockGrblController, parse_grbl_status
from gripper import GripperController
from main import GantryOrchestrator
from planner import (
    DropGridExhaustedError,
    DropGridPlanner,
    filter_disorganized_objects,
    select_nearest_to_origin,
)
from test_axes_jog import AxisJogSession
from test_camera_vision import COLOR_PRESETS, analyze_frame
from test_manual_pick_place import ManualCameraSession
from vision import CoordinateMapper, RedObjectDetector, cv2, generate_synthetic_workspace_frame


class TestDropGridPlanner(unittest.TestCase):
    def test_exact_drop_sequence_and_wraparound(self) -> None:
        cfg = GantryConfig()
        planner = DropGridPlanner(cfg.drop_grid, cfg.workspace)

        expected_first_row = [
            Point3D(180.0, 280.0, 10.0),
            Point3D(150.0, 280.0, 10.0),
            Point3D(120.0, 280.0, 10.0),
            Point3D(90.0, 280.0, 10.0),
            Point3D(60.0, 280.0, 10.0),
            Point3D(30.0, 280.0, 10.0),
        ]
        expected_second_row = [
            Point3D(180.0, 250.0, 10.0),
            Point3D(150.0, 250.0, 10.0),
            Point3D(120.0, 250.0, 10.0),
            Point3D(90.0, 250.0, 10.0),
            Point3D(60.0, 250.0, 10.0),
            Point3D(30.0, 250.0, 10.0),
        ]

        actual = [planner.next_slot() for _ in range(12)]
        self.assertEqual(actual[:6], expected_first_row)
        self.assertEqual(actual[6:12], expected_second_row)
        self.assertEqual(planner.next_slot(), Point3D(180.0, 220.0, 10.0))

    def test_default_grid_never_overlaps_disorganized_zone_and_exhausts_cleanly(self) -> None:
        cfg = GantryConfig()
        planner = DropGridPlanner(cfg.drop_grid, cfg.workspace)
        self.assertEqual(planner.total_slots, 30)  # 6 X slots x 5 Y rows (280..160)

        for slot in planner.all_slots:
            self.assertTrue(cfg.workspace.contains(slot))
            self.assertFalse(cfg.disorganized_zone.contains(slot))

        for _ in range(planner.total_slots):
            planner.next_slot()

        with self.assertRaises(DropGridExhaustedError):
            planner.next_slot()


class TestFilteringAndSelection(unittest.TestCase):
    def test_disorganized_zone_filtering(self) -> None:
        cfg = GantryConfig()
        points = [
            Point3D(0.0, 0.0, 0.0),       # Inside (boundary)
            Point3D(100.0, 150.0, 100.0), # Inside (boundary)
            Point3D(45.0, 80.0, 10.0),    # Inside
            Point3D(100.5, 80.0, 10.0),   # Outside X
            Point3D(50.0, 151.0, 10.0),   # Outside Y
            Point3D(180.0, 280.0, 10.0),  # Drop zone (outside)
        ]
        filtered = filter_disorganized_objects(points, cfg.disorganized_zone)
        self.assertEqual(
            filtered,
            [
                Point3D(0.0, 0.0, 0.0),
                Point3D(100.0, 150.0, 100.0),
                Point3D(45.0, 80.0, 10.0),
            ],
        )

    def test_select_nearest_to_origin(self) -> None:
        points = [
            Point3D(80.0, 90.0, 10.0),
            Point3D(15.0, 20.0, 10.0),
            Point3D(50.0, 10.0, 10.0),
        ]
        self.assertEqual(select_nearest_to_origin(points), Point3D(15.0, 20.0, 10.0))
        self.assertIsNone(select_nearest_to_origin([]))


class TestGrblSafetyAndFormatting(unittest.TestCase):
    def test_rejects_out_of_workspace_coordinates(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            with self.assertRaises(ValueError):
                grbl.move_xy(201.0, 50.0)
            with self.assertRaises(ValueError):
                grbl.move_xy(50.0, 301.0)
            with self.assertRaises(ValueError):
                grbl.move_z(101.0)
            with self.assertRaises(ValueError):
                grbl.move_xy(-1.0, 10.0)

    def test_enforces_10_mm_per_sec_speed_limit(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            cmd = grbl.move_xy(50.0, 60.0)
            self.assertEqual(cmd, "G1 X50.000 Y60.000 F600.0")
            with self.assertRaises(ValueError):
                grbl.move_xy(50.0, 60.0, feed_rate=601.0)
            with self.assertRaises(ValueError):
                grbl.move_z(20.0, feed_rate=0.0)

        with self.assertRaises(ValueError):
            bad_grbl_cfg = replace(GrblConfig(), feed_rate_mm_min=700.0)
            MockGrblController(bad_grbl_cfg, cfg.workspace)


class TestOrchestratorEndToEnd(unittest.TestCase):
    def test_single_scan_pick_order_gcode_and_placeholder_gripper(self) -> None:
        cfg = replace(GantryConfig(), gripper_dwell_s=0.0)
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        gripper = GripperController(dwell_s=0.0)
        planner = DropGridPlanner(cfg.drop_grid, cfg.workspace)

        detections = [
            Point3D(70.0, 120.0, 10.0),   # 3rd nearest
            Point3D(20.0, 25.0, 10.0),    # 1st nearest -> drop at (180, 280, 10)
            Point3D(60.0, 10.0, 10.0),    # 2nd nearest -> drop at (150, 280, 10)
            Point3D(150.0, 200.0, 10.0),  # Outside disorganized zone (ignored)
        ]

        with grbl:
            grbl.initialize()
            orchestrator = GantryOrchestrator(cfg, grbl, gripper, planner)
            moved = orchestrator.run_single_scan(detections)

        self.assertEqual(moved, 3)
        self.assertEqual(
            gripper.event_log,
            [
                "GRIPPER CLOSE",
                "GRIPPER OPEN",
                "GRIPPER CLOSE",
                "GRIPPER OPEN",
                "GRIPPER CLOSE",
                "GRIPPER OPEN",
            ],
        )

        # Ensure GRBL never received any gripper command
        for cmd in grbl.sent_commands:
            self.assertNotIn("GRIPPER", cmd.upper())
            self.assertFalse(cmd.startswith("M3"))
            self.assertFalse(cmd.startswith("M5"))
            self.assertFalse(cmd.startswith("M8"))
            self.assertFalse(cmd.startswith("M9"))

        # Check XY motion sequence reflects nearest-to-origin picks and drop grid slots
        xy_moves = [c for c in grbl.sent_commands if c.startswith("G1 X")]
        self.assertEqual(
            xy_moves,
            [
                "G1 X20.000 Y25.000 F600.0",
                "G1 X180.000 Y280.000 F600.0",
                "G1 X60.000 Y10.000 F600.0",
                "G1 X150.000 Y280.000 F600.0",
                "G1 X70.000 Y120.000 F600.0",
                "G1 X120.000 Y280.000 F600.0",
            ],
        )

    def test_closed_loop_rescan_stops_when_disorganized_zone_empty(self) -> None:
        cfg = replace(GantryConfig(), gripper_dwell_s=0.0)
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        gripper = GripperController(dwell_s=0.0)
        planner = DropGridPlanner(cfg.drop_grid, cfg.workspace)

        simulated_world = [
            Point3D(40.0, 50.0, 10.0),
            Point3D(10.0, 15.0, 10.0),
            Point3D(180.0, 280.0, 10.0),  # Already outside disorganized zone
        ]

        def fake_camera_scan():
            return list(simulated_world)

        class RemovingOrchestrator(GantryOrchestrator):
            def execute_pick_and_place(self, pick_pos: Point3D, drop_pos: Point3D) -> None:
                super().execute_pick_and_place(pick_pos, drop_pos)
                simulated_world.remove(pick_pos)
                simulated_world.append(drop_pos)

        with grbl:
            grbl.initialize()
            orchestrator = RemovingOrchestrator(cfg, grbl, gripper, planner)
            moved = orchestrator.run_closed_loop_rescan(fake_camera_scan)

        self.assertEqual(moved, 2)
        self.assertEqual(
            gripper.event_log,
            ["GRIPPER CLOSE", "GRIPPER OPEN", "GRIPPER CLOSE", "GRIPPER OPEN"],
        )


@unittest.skipIf(cv2 is None, "OpenCV (cv2) is not installed in this environment")
class TestOpenCVRedDetection(unittest.TestCase):
    def test_detects_only_red_objects_and_filters_disorganized_zone(self) -> None:
        cfg = GantryConfig()
        frame = generate_synthetic_workspace_frame(cfg)
        mapper = CoordinateMapper(cfg.workspace, cfg.vision, homography_matrix=None)
        detector = RedObjectDetector(cfg, mapper=mapper)

        detected = detector.detect_in_frame(frame)
        # 4 disorganized red + 1 outside-zone red = 5 red total; blue & green ignored
        self.assertEqual(len(detected), 5)

        positions = [d.position for d in detected]
        disorganized = filter_disorganized_objects(positions, cfg.disorganized_zone)
        self.assertEqual(len(disorganized), 4)

        nearest = select_nearest_to_origin(disorganized)
        self.assertIsNotNone(nearest)
        assert nearest is not None
        self.assertAlmostEqual(nearest.x, 25.0, delta=2.0)
        self.assertAlmostEqual(nearest.y, 30.0, delta=2.0)
        self.assertEqual(nearest.z, 10.0)

    def test_camera_vision_tool_switches_color_presets_and_maps_inverse(self) -> None:
        cfg = GantryConfig()
        frame = generate_synthetic_workspace_frame(cfg)
        mapper = CoordinateMapper(cfg.workspace, cfg.vision, homography_matrix=None)

        # Round-trip world_to_pixel <-> pixel_to_world
        u, v = mapper.world_to_pixel(60.0, 80.0, frame.shape[1], frame.shape[0])
        wx, wy = mapper.pixel_to_world(u, v, frame.shape[1], frame.shape[0])
        self.assertAlmostEqual(wx, 60.0, delta=0.1)
        self.assertAlmostEqual(wy, 80.0, delta=0.1)

        # Switching preset to BLUE detects only the synthetic blue object at (35, 60)
        blue_det, blue_disorg, blue_next, _, _ = analyze_frame(
            frame, cfg, COLOR_PRESETS["blue"], mapper
        )
        self.assertEqual(len(blue_det), 1)
        self.assertEqual(len(blue_disorg), 1)
        self.assertIsNotNone(blue_next)
        assert blue_next is not None
        self.assertAlmostEqual(blue_next.x, 35.0, delta=2.0)
        self.assertAlmostEqual(blue_next.y, 60.0, delta=2.0)

        # Switching preset to GREEN detects only the synthetic green object at (60, 80)
        green_det, _, green_next, _, _ = analyze_frame(
            frame, cfg, COLOR_PRESETS["green"], mapper
        )
        self.assertEqual(len(green_det), 1)
        self.assertIsNotNone(green_next)
        assert green_next is not None
        self.assertAlmostEqual(green_next.x, 60.0, delta=2.0)
        self.assertAlmostEqual(green_next.y, 80.0, delta=2.0)


class TestGrblStatusAndRelativeJog(unittest.TestCase):
    def test_parse_grbl_status_mpos_and_wpos(self) -> None:
        state, pos, label = parse_grbl_status("<Idle|MPos:12.500,34.000,-1.250|FS:0,0>")
        self.assertEqual(state, "Idle")
        self.assertEqual(label, "MPos")
        self.assertEqual(pos, Point3D(12.5, 34.0, -1.25))

        state2, pos2, label2 = parse_grbl_status("<Run|WPos:0.000,1.000,2.000|Bf:15,128>")
        self.assertEqual(state2, "Run")
        self.assertEqual(label2, "WPos")
        self.assertEqual(pos2, Point3D(0.0, 1.0, 2.0))

    def test_axis_jog_session_add_subtract_1mm_and_read_pos(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            keep, out = session.process_line("+x")
            self.assertTrue(keep)
            self.assertIn("X=1.000 mm", out)

            session.process_line("-x")
            session.process_line("+y")
            session.process_line("+y")
            session.process_line("-y")
            session.process_line("+z")
            session.process_line("z -1")

            keep, pos_out = session.process_line("pos")
            self.assertTrue(keep)
            self.assertIn("X=0.000 mm, Y=1.000 mm, Z=0.000 mm", pos_out)

            # Verify G91 relative mode is always followed by G90 restore
            self.assertEqual(grbl.sent_commands[-1], "G90")
            self.assertIn("G1 X1.000 F600.0", grbl.sent_commands)
            self.assertIn("G1 Z-1.000 F600.0", grbl.sent_commands)

            keep_settings, msg_settings = session.process_line("$$")
            self.assertTrue(keep_settings)
            self.assertIn("$$", msg_settings)
            self.assertEqual(grbl.sent_commands[-1], "$$")

    def test_wait_for_idle_waits_past_single_serial_read_timeout(self) -> None:
        class FakeSerial:
            is_open = True

            def __init__(self) -> None:
                self.written: list[bytes] = []
                self._responses: list[bytes] = [
                    b"",
                    b"",
                    b"ok\n",
                    b"<Idle|MPos:0.000,10.000,0.000|FS:0,0>\n",
                ]

            def write(self, data: bytes) -> int:
                self.written.append(data)
                return len(data)

            def flush(self) -> None:
                pass

            def readline(self) -> bytes:
                if self._responses:
                    return self._responses.pop(0)
                return b""

        cfg = GantryConfig()
        grbl = GrblController(cfg.grbl, cfg.workspace)
        fake_serial = FakeSerial()
        grbl._serial = fake_serial

        grbl.wait_for_idle(timeout_s=5.0)
        self.assertEqual(fake_serial.written, [b"G4 P0\n", b"?"])

    def test_send_command_raises_after_custom_timeout(self) -> None:
        class SilentSerial:
            is_open = True

            def write(self, data: bytes) -> int:
                return len(data)

            def flush(self) -> None:
                pass

            def readline(self) -> bytes:
                return b""

        cfg = GantryConfig()
        grbl = GrblController(cfg.grbl, cfg.workspace)
        grbl._serial = SilentSerial()

        with self.assertRaises(GrblError):
            grbl.send_command("G4 P0", timeout_s=0.05)


class TestManualCameraSession(unittest.TestCase):
    def test_typed_coordinates_follow_main_pick_and_place_flow(self) -> None:
        cfg = replace(GantryConfig(), gripper_dwell_s=0.0)
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        gripper = GripperController(dwell_s=0.0)
        planner = DropGridPlanner(cfg.drop_grid, cfg.workspace)

        with grbl:
            grbl.initialize()
            orchestrator = GantryOrchestrator(cfg, grbl, gripper, planner)
            session = ManualCameraSession(cfg, grbl, orchestrator, planner)

            session.process_line("80 90")          # 2nd nearest (disorganized)
            session.process_line("20 15 10")       # 1st nearest (disorganized)
            session.process_line("160 220")        # Outside disorganized zone (ignored)
            keep, msg = session.process_line("run")
            self.assertTrue(keep)
            self.assertIn("moved 2 object(s)", msg)

            # Single immediate pick command continues from next drop slot (120, 280, 10)
            keep, msg2 = session.process_line("pick 50 50")
            self.assertTrue(keep)
            self.assertIn("Moved 1 object", msg2)

        self.assertEqual(
            gripper.event_log,
            [
                "GRIPPER CLOSE",
                "GRIPPER OPEN",
                "GRIPPER CLOSE",
                "GRIPPER OPEN",
                "GRIPPER CLOSE",
                "GRIPPER OPEN",
            ],
        )
        xy_moves = [c for c in grbl.sent_commands if c.startswith("G1 X")]
        self.assertEqual(
            xy_moves,
            [
                "G1 X20.000 Y15.000 F600.0",
                "G1 X180.000 Y280.000 F600.0",
                "G1 X80.000 Y90.000 F600.0",
                "G1 X150.000 Y280.000 F600.0",
                "G1 X50.000 Y50.000 F600.0",
                "G1 X120.000 Y280.000 F600.0",
            ],
        )


if __name__ == "__main__":
    unittest.main()
