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
from grbl_controller import (
    GrblAlarmError,
    GrblController,
    GrblError,
    MockGrblController,
    parse_grbl_status,
    parse_grbl_status_full,
)
from gripper import GripperController
from main import GantryOrchestrator
from planner import (
    DropGridExhaustedError,
    DropGridPlanner,
    filter_disorganized_objects,
    select_nearest_to_origin,
)
from test_axes_jog import AxisJogSession, parse_limit_sides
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


class TestLimitSwitchSupport(unittest.TestCase):
    def test_parse_grbl_status_full_parses_pin_states(self) -> None:
        s1 = parse_grbl_status_full("<Idle|MPos:1.000,2.000,3.000|FS:0,0|Pn:X>")
        self.assertEqual(s1.state, "Idle")
        self.assertEqual(s1.position, Point3D(1.0, 2.0, 3.0))
        self.assertEqual(s1.limit_pins, ("X",))

        s2 = parse_grbl_status_full("<Alarm|MPos:0.000,0.000,0.000|Pn:XYZ>")
        self.assertEqual(s2.limit_pins, ("X", "Y", "Z"))

        s3 = parse_grbl_status_full("<Idle|MPos:0.000,0.000,0.000|Pn:PY>")
        self.assertEqual(s3.pins, frozenset({"P", "Y"}))
        self.assertEqual(s3.limit_pins, ("Y",))

        s4 = parse_grbl_status_full("<Idle|MPos:0.000,0.000,0.000|FS:0,0>")
        self.assertEqual(s4.pins, frozenset())
        self.assertEqual(s4.limit_pins, ())

    def test_configure_hard_limits_idempotent_and_invert(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            # Initially $5=0 and $21=0 -> should only write $21=1
            res1 = grbl.configure_hard_limits(enable=True, invert_pins=False)
            self.assertEqual(res1, {5: "0", 21: "1"})
            self.assertEqual(grbl.sent_commands, ["$$", "$21=1"])

            # Already configured -> skips EEPROM writes
            grbl.sent_commands.clear()
            res2 = grbl.configure_hard_limits(enable=True, invert_pins=False)
            self.assertEqual(res2, {5: "0", 21: "1"})
            self.assertEqual(grbl.sent_commands, ["$$"])

            # Invert pins -> writes $5=1
            grbl.sent_commands.clear()
            res3 = grbl.configure_hard_limits(enable=True, invert_pins=True)
            self.assertEqual(res3, {5: "1", 21: "1"})
            self.assertEqual(grbl.sent_commands, ["$$", "$5=1"])

    def test_query_status_and_move_relative_raise_alarm_without_g90_timeout(self) -> None:
        class AlarmSerial:
            is_open = True

            def __init__(self, responses: list[bytes]) -> None:
                self.written: list[bytes] = []
                self._responses = list(responses)

            def write(self, data: bytes) -> int:
                self.written.append(data)
                return len(data)

            def flush(self) -> None:
                pass

            def readline(self) -> bytes:
                return self._responses.pop(0) if self._responses else b""

        cfg = GantryConfig()
        grbl_q = GrblController(cfg.grbl, cfg.workspace)
        grbl_q._serial = AlarmSerial([b"ALARM:1\n"])
        with self.assertRaises(GrblAlarmError) as ctx_q:
            grbl_q.query_status()
        self.assertEqual(ctx_q.exception.alarm_code, 1)

        grbl_m = GrblController(cfg.grbl, cfg.workspace)
        alarm_serial = AlarmSerial([b"ok\n", b"ALARM:1\n"])
        grbl_m._serial = alarm_serial
        with self.assertRaises(GrblAlarmError) as ctx_m:
            grbl_m.move_relative(dx=1.0, wait=False)
        self.assertEqual(ctx_m.exception.alarm_code, 1)
        # G91 + G1 sent; G90 must NOT be sent after ALARM:1
        self.assertEqual(alarm_serial.written, [b"G91\n", b"G1 X1.000 F600.0\n"])

    def test_jog_session_pos_limits_and_alarm_blocking(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            grbl.active_limit_pins.add("X")
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            keep, pos_out = session.process_line("pos")
            self.assertTrue(keep)
            self.assertIn("Limits: TRIGGERED [X (D10)]", pos_out)

            keep, lim_out = session.process_line("limits")
            self.assertTrue(keep)
            self.assertIn("X (D10): TRIGGERED (LOW)", lim_out)
            self.assertIn("Y (D11): CLEAR (HIGH)", lim_out)
            self.assertIn("Z (D12): CLEAR (HIGH)", lim_out)

            # In Alarm state -> jog blocked
            grbl.state = "Alarm"
            grbl.sent_commands.clear()
            keep, alarm_msg = session.process_line("+y")
            self.assertTrue(keep)
            self.assertIn("BLOCKED: GRBL is in Alarm state", alarm_msg)
            self.assertEqual(grbl.sent_commands, [])

    def test_jog_session_hard_limit_trip_blocks_same_dir_and_allows_backoff_and_release(self) -> None:
        class TripOnMoveMock(MockGrblController):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.trip_next_alarm = False

            def send_command(self, command: str, timeout_s=None) -> str:
                res = super().send_command(command, timeout_s=timeout_s)
                if self.trip_next_alarm and command.strip().startswith("G1 "):
                    self.trip_next_alarm = False
                    self.state = "Alarm"
                    raise GrblAlarmError("ALARM:1", alarm_code=1, raw_line="ALARM:1")
                return res

        cfg = GantryConfig()
        grbl = TripOnMoveMock(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            grbl.configure_hard_limits(enable=True, invert_pins=False)
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            # Simulate hitting +X limit switch mid-move (X starts clear, triggers during G1)
            grbl.trip_next_alarm = True
            orig_send_for_trip = grbl.send_command

            def trip_on_g1(command: str, timeout_s=None) -> str:
                if grbl.trip_next_alarm and command.strip().startswith("G1 "):
                    grbl.active_limit_pins.add("X")
                return orig_send_for_trip(command, timeout_s=timeout_s)

            grbl.send_command = trip_on_g1  # type: ignore[method-assign]
            _, msg_trip = session.process_line("+x")
            grbl.send_command = orig_send_for_trip  # type: ignore[method-assign]
            self.assertIn("HARD LIMIT TRIGGERED (ALARM:1)", msg_trip)
            self.assertEqual(grbl.soft_reset_count, 1)
            self.assertEqual(grbl.state, "Alarm")

            # Unlock ($X) restores modal state
            grbl.sent_commands.clear()
            _, msg_unlock = session.process_line("unlock")
            self.assertIn("GRBL unlocked ($X)", msg_unlock)
            self.assertEqual(grbl.sent_commands, ["$X", "G21", "G90", "G94"])

            # Further +X move must be blocked while X switch is triggered
            grbl.sent_commands.clear()
            _, msg_blocked = session.process_line("+x")
            self.assertIn("BLOCKED: X limit switch (D10) is TRIGGERED on the + side", msg_blocked)
            self.assertEqual(grbl.sent_commands, [])

            # Backing off in -X direction is allowed; simulate rising-edge release ALARM:1
            grbl.trip_next_alarm = True
            original_send = grbl.send_command

            def clear_on_g1(command: str, timeout_s=None) -> str:
                if command.strip().startswith("G1 "):
                    grbl.active_limit_pins.clear()
                return original_send(command, timeout_s=timeout_s)

            grbl.send_command = clear_on_g1  # type: ignore[method-assign]
            _, msg_disengaged = session.process_line("-x")
            self.assertIn("disengaged", msg_disengaged)
            self.assertIn("Limits: CLEAR", msg_disengaged)
            self.assertNotIn("x", session._blocked_dir)

    def test_unknown_side_blocks_normal_jog_and_validates_backoff(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            grbl.active_limit_pins.add("Y")
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            grbl.sent_commands.clear()
            _, msg_block = session.process_line("+y")
            self.assertIn("switch side is unknown", msg_block)
            self.assertEqual(grbl.sent_commands, [])

            with self.assertRaises(ValueError):
                session.process_line("backoff y 15")

            # Safe backoff <= 10 mm is permitted
            _, msg_backoff = session.process_line("backoff y 2")
            self.assertIn("Moved Y by +2.000 mm", msg_backoff)

    def test_parse_limit_sides_and_reset_command(self) -> None:
        sides = parse_limit_sides("x:-,y:-,z:+")
        self.assertEqual(sides, {"x": -1, "y": -1, "z": 1})
        with self.assertRaises(ValueError):
            parse_limit_sides("w:-")
        with self.assertRaises(ValueError):
            parse_limit_sides("x:*")

        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            grbl.active_limit_pins.add("Z")
            session = AxisJogSession(cfg, grbl, step_mm=1.0, limit_sides=sides)

            grbl.sent_commands.clear()
            _, blocked_z = session.process_line("+z")
            self.assertIn("BLOCKED: Z limit switch (D12) is TRIGGERED on the + side", blocked_z)
            self.assertEqual(grbl.sent_commands, [])

            # -Z moves away from + side switch
            _, ok_z = session.process_line("-z")
            self.assertIn("Moved Z by -1.000 mm", ok_z)

            # reset sends Ctrl-X
            _, reset_msg = session.process_line("reset")
            self.assertIn("Sent GRBL soft reset (Ctrl-X)", reset_msg)
            self.assertIn("<CTRL-X>", grbl.sent_commands)

    def test_soft_reset_retries_after_reset_to_continue_and_waits_for_grbl_banner(self) -> None:
        class ResetRaceSerial:
            is_open = True

            def __init__(self) -> None:
                self.written: list[bytes] = []
                self._queue: list[bytes] = []
                self._resets = 0

            @property
            def in_waiting(self) -> int:
                return len(self._queue)

            def write(self, data: bytes) -> int:
                self.written.append(data)
                if data == b"\x18":
                    self._resets += 1
                    if self._resets == 1:
                        # Simulate GRBL finishing delay_ms(500) and clearing EXEC_RESET
                        self._queue.append(b"[MSG:Reset to continue]\n")
                    else:
                        self._queue.extend([
                            b"\r\n",
                            b"Grbl 1.1f ['$' for help]\n",
                            b"[MSG:Check Limits]\n",
                            b"[MSG:'$H'|'$X' to unlock]\n",
                        ])
                return len(data)

            def flush(self) -> None:
                pass

            def readline(self) -> bytes:
                return self._queue.pop(0) if self._queue else b""

            def reset_input_buffer(self) -> None:
                self._queue.clear()

        cfg = GantryConfig()
        grbl = GrblController(cfg.grbl, cfg.workspace)
        fake = ResetRaceSerial()
        grbl._serial = fake

        lines = grbl.soft_reset(wait_s=0.0, timeout_s=0.5)
        self.assertEqual(fake.written, [b"\x18", b"\x18"])
        self.assertTrue(any(line.startswith("Grbl 1.1f") for line in lines))
        self.assertIn("[MSG:'$H'|'$X' to unlock]", lines)

    def test_soft_reset_raises_if_banner_never_arrives(self) -> None:
        class SilentSerial:
            is_open = True
            in_waiting = 0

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
            grbl.soft_reset(wait_s=0.0, timeout_s=0.05)

    def test_drain_startup_messages_auto_resets_when_boot_emits_alarm1(self) -> None:
        class BootAlarmSerial:
            is_open = True

            def __init__(self) -> None:
                self.written: list[bytes] = []
                self._queue: list[bytes] = [
                    b"Grbl 1.1f ['$' for help]\r\n",
                    b"[MSG:Check Limits]\r\n",
                    b"[MSG:'$H'|'$X' to unlock]\r\n",
                    b"ALARM:1\r\n",
                    b"[MSG:Reset to continue]\r\n",
                ]

            @property
            def in_waiting(self) -> int:
                return len(self._queue)

            def write(self, data: bytes) -> int:
                self.written.append(data)
                if data == b"\x18":
                    self._queue.extend([
                        b"Grbl 1.1f ['$' for help]\r\n",
                        b"[MSG:Check Limits]\r\n",
                        b"[MSG:'$H'|'$X' to unlock]\r\n",
                    ])
                elif data == b"?":
                    self._queue.append(b"<Alarm|MPos:0.000,0.000,0.000|Pn:X>\r\n")
                return len(data)

            def flush(self) -> None:
                pass

            def readline(self) -> bytes:
                return self._queue.pop(0) if self._queue else b""

            def reset_input_buffer(self) -> None:
                self._queue.clear()

        cfg = GantryConfig()
        grbl = GrblController(cfg.grbl, cfg.workspace)
        fake = BootAlarmSerial()
        grbl._serial = fake

        startup_lines = grbl._drain_startup_messages()
        self.assertIn("ALARM:1", startup_lines)
        grbl.soft_reset(wait_s=0.0, timeout_s=0.5)
        self.assertIn(b"\x18", fake.written)
        status = grbl.get_detailed_status()
        self.assertEqual(status.state, "Alarm")
        self.assertEqual(status.limit_pins, ("X",))

    def test_backoff_works_directly_from_alarm_state_and_rearms_hard_limits(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            grbl.configure_hard_limits(enable=True, invert_pins=False)
            grbl.state = "Alarm"
            grbl.active_limit_pins.add("X")

            orig_send = grbl.send_command

            def clear_x_on_backoff(command: str, timeout_s=None) -> str:
                res = orig_send(command, timeout_s=timeout_s)
                if command.strip() == "G1 X-5.000 F600.0":
                    grbl.active_limit_pins.clear()
                return res

            grbl.send_command = clear_x_on_backoff  # type: ignore[method-assign]

            session = AxisJogSession(cfg, grbl, step_mm=1.0, limit_sides={"x": 1})

            # Moving into the + side via backoff is refused
            grbl.sent_commands.clear()
            _, blocked_msg = session.process_line("backoff x 5")
            self.assertIn("BLOCKED: X limit switch (D10) is on the + side", blocked_msg)
            self.assertEqual(grbl.sent_commands, [])

            # Backing off in -X directly from Alarm succeeds in one command and re-arms $21=1
            _, ok_msg = session.process_line("backoff x -5")
            self.assertIn("backoff complete: X (D10) CLEAR, $21=1 armed", ok_msg)
            self.assertEqual(grbl.settings[21], "1")
            self.assertEqual(grbl.state, "Idle")
            self.assertEqual(
                grbl.sent_commands,
                ["$21=0", "$X", "G21", "G90", "G94", "G91", "G1 X-5.000 F600.0", "G90", "$21=1"],
            )


class TestStepperEnableSupport(unittest.TestCase):
    def test_enable_status_defaults_and_enable_disable_cycle(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            # Default $1=25, $4=0, Idle -> DISABLED at idle, D13 HIGH (5V), L LED ON
            grbl.sent_commands.clear()
            keep, status_out = session.process_line("en")
            self.assertTrue(keep)
            self.assertIn("DISABLED at idle", status_out)
            self.assertIn("HIGH (5V)", status_out)
            self.assertIn("Mega 'L' LED: ON", status_out)
            self.assertEqual(grbl.sent_commands, ["$$"])

            # enable -> $1=255 + soft reset + modal restore -> ENABLED, D13 LOW (0V), L LED OFF
            grbl.sent_commands.clear()
            _, en_out = session.process_line("enable")
            self.assertIn("Steppers set to ENABLED at idle ($1=255", en_out)
            self.assertIn("ENABLED (holding torque ON at idle)", en_out)
            self.assertIn("LOW (0V)", en_out)
            self.assertIn("Mega 'L' LED: OFF", en_out)
            self.assertEqual(grbl.settings[1], "255")
            self.assertEqual(grbl.sent_commands, ["$$", "$1=255", "<CTRL-X>", "G21", "G90", "G94"])

            # Repeating enable is idempotent (no extra EEPROM write or reset)
            grbl.sent_commands.clear()
            _, en_again = session.process_line("enable")
            self.assertIn("already ENABLED at idle ($1=255)", en_again)
            self.assertEqual(grbl.sent_commands, ["$$"])

            # disable restores saved 25 ms delay
            grbl.sent_commands.clear()
            _, dis_out = session.process_line("disable")
            self.assertIn("Steppers set to DISABLED at idle ($1=25 ms", dis_out)
            self.assertIn("DISABLED at idle", dis_out)
            self.assertIn("HIGH (5V)", dis_out)
            self.assertEqual(grbl.settings[1], "25")
            self.assertEqual(grbl.sent_commands, ["$$", "$1=25", "<CTRL-X>", "G21", "G90", "G94"])

    def test_disable_custom_delay_validation_and_persistence(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            with self.assertRaises(ValueError):
                session.process_line("disable 255")
            with self.assertRaises(ValueError):
                session.process_line("disable -1")

            _, custom_out = session.process_line("disable 50")
            self.assertIn("$1=50 ms", custom_out)
            self.assertEqual(grbl.settings[1], "50")

            # enable then disable remembers custom 50 ms delay
            session.process_line("enable")
            self.assertEqual(grbl.settings[1], "255")
            _, restored_out = session.process_line("disable")
            self.assertIn("$1=50 ms", restored_out)
            self.assertEqual(grbl.settings[1], "50")

    def test_toggle_enable_and_invert_enable(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            # toggle-enable flips 25 -> 255 -> 25
            _, t1 = session.process_line("toggle-enable")
            self.assertEqual(grbl.settings[1], "255")
            self.assertIn("ENABLED (holding torque ON at idle)", t1)

            _, t2 = session.process_line("toggle-enable")
            self.assertEqual(grbl.settings[1], "25")
            self.assertIn("DISABLED at idle", t2)

            # invert-enable flips $4=0 -> $4=1 (disabled becomes LOW 0V / LED OFF)
            grbl.sent_commands.clear()
            _, inv_on = session.process_line("invert-enable")
            self.assertEqual(grbl.settings[4], "1")
            self.assertIn("Polarity ($4): 1 (active-HIGH enable)", inv_on)
            self.assertIn("LOW (0V)", inv_on)
            self.assertIn("Mega 'L' LED: OFF", inv_on)
            self.assertEqual(grbl.sent_commands, ["$$", "$4=1", "<CTRL-X>", "G21", "G90", "G94"])

            # With $4=1 and enabled ($1=255), D13 is HIGH (5V) / LED ON
            _, en_inv = session.process_line("enable")
            self.assertIn("HIGH (5V)", en_inv)
            self.assertIn("Mega 'L' LED: ON", en_inv)

            # Explicit invert-enable 0 restores $4=0
            _, inv_off = session.process_line("invert-enable 0")
            self.assertEqual(grbl.settings[4], "0")
            self.assertIn("Polarity ($4): 0 (active-LOW enable (default))", inv_off)
            self.assertIn("LOW (0V)", inv_off)

    def test_sleep_and_alarm_edge_cases_for_enable_commands(self) -> None:
        cfg = GantryConfig()
        grbl = MockGrblController(cfg.grbl, cfg.workspace)
        with grbl:
            grbl.initialize()
            session = AxisJogSession(cfg, grbl, step_mm=1.0)

            # In Sleep state, 'en' must NOT send $$ and must report Sleep/DISABLED
            grbl.send_command("$SLP")
            grbl.sent_commands.clear()
            _, sleep_status = session.process_line("en")
            self.assertIn("GRBL State   : Sleep", sleep_status)
            self.assertIn("DISABLED (Sleep mode", sleep_status)
            self.assertIn("HIGH (5V)", sleep_status)
            self.assertEqual(grbl.sent_commands, [])

            # 'enable' in Sleep wakes via Ctrl-X first before $$ and $1=255
            _, wake_en = session.process_line("enable")
            self.assertEqual(grbl.state, "Idle")
            self.assertEqual(grbl.settings[1], "255")
            self.assertIn("ENABLED (holding torque ON at idle)", wake_en)
            self.assertEqual(
                grbl.sent_commands,
                ["<CTRL-X>", "$$", "$1=255", "<CTRL-X>", "G21", "G90", "G94"],
            )

            # In Alarm after reset (active limit pin + $21=1), 'disable' skips G21/G90/G94
            grbl.configure_hard_limits(enable=True, invert_pins=False)
            grbl.active_limit_pins.add("X")
            grbl.state = "Alarm"
            grbl.sent_commands.clear()
            _, alarm_dis = session.process_line("disable")
            self.assertEqual(grbl.state, "Alarm")
            self.assertIn("DISABLED at idle", alarm_dis)
            self.assertEqual(grbl.sent_commands, ["$$", "$1=25", "<CTRL-X>"])


if __name__ == "__main__":
    unittest.main()
