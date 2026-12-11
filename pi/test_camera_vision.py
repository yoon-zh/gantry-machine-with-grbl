"""Standalone OpenCV camera testing & HSV/lighting tuning script (no gantry required).

Shows the live camera feed side-by-side with the binary HSV color mask using the
exact same RedObjectDetector, CoordinateMapper, disorganized-zone filter, and
nearest-to-(0,0,0) selection used by `pi/main.py`.

Features:
  - Live HSV, saturation, value (lighting), minimum area, and morphology trackbars
  - Quick color presets (1=RED, 2=GREEN, 3=BLUE, 4=YELLOW, 5=ORANGE)
  - Click anywhere on the camera image to inspect exact HSV & workspace (X, Y) mm
  - Visual overlays for workspace (200x300 mm) and disorganized zone (100x150 mm)
  - Press 'p' to print ready-to-paste VisionConfig settings, 's' to save snapshot/JSON
  - `--list-cameras` flag to discover available camera indices (e.g. RealSense D435i)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from axis_calibration import (
    AxisCalibrationData,
    DEFAULT_AXIS_CALIBRATION_FILE,
    apply_calibration_to_config,
)
from config import GantryConfig, Point3D
from planner import (
    distance_from_origin,
    filter_disorganized_objects,
    select_nearest_to_origin,
)
from vision import (
    CoordinateMapper,
    DetectedObject,
    RedObjectDetector,
    _require_opencv,
    cv2,
    generate_synthetic_workspace_frame,
    np,
)


@dataclass
class HsvTuningParams:
    """Live-tunable HSV and contour filtering parameters."""

    name: str
    h1_min: int
    h1_max: int
    use_h2: bool
    h2_min: int
    h2_max: int
    s_min: int
    s_max: int
    v_min: int
    v_max: int
    min_area: int = 250
    morph_k: int = 5

    def apply_to_config(self, base: GantryConfig) -> GantryConfig:
        h1_lo, h1_hi = sorted((int(self.h1_min), int(self.h1_max)))
        s_lo, s_hi = sorted((int(self.s_min), int(self.s_max)))
        v_lo, v_hi = sorted((int(self.v_min), int(self.v_max)))

        lower_1 = (h1_lo, s_lo, v_lo)
        upper_1 = (h1_hi, s_hi, v_hi)

        if self.use_h2:
            h2_lo, h2_hi = sorted((int(self.h2_min), int(self.h2_max)))
            lower_2 = (h2_lo, s_lo, v_lo)
            upper_2 = (h2_hi, s_hi, v_hi)
        else:
            # Repeat range 1 so bitwise_or(mask_1, mask_2) == mask_1 cleanly
            lower_2 = lower_1
            upper_2 = upper_1

        new_vision = replace(
            base.vision,
            red_lower_1=lower_1,
            red_upper_1=upper_1,
            red_lower_2=lower_2,
            red_upper_2=upper_2,
            min_contour_area=float(max(1, self.min_area)),
            morph_kernel_size=max(1, int(self.morph_k)),
        )
        return replace(base, vision=new_vision)

    def format_config_snippet(self) -> str:
        cfg = self.apply_to_config(GantryConfig()).vision
        return (
            f"# Tuned HSV preset: {self.name}\n"
            f"red_lower_1 = {cfg.red_lower_1}\n"
            f"red_upper_1 = {cfg.red_upper_1}\n"
            f"red_lower_2 = {cfg.red_lower_2}\n"
            f"red_upper_2 = {cfg.red_upper_2}\n"
            f"min_contour_area = {cfg.min_contour_area:.1f}\n"
            f"morph_kernel_size = {cfg.morph_kernel_size}"
        )


COLOR_PRESETS: Dict[str, HsvTuningParams] = {
    "red": HsvTuningParams(
        name="red",
        h1_min=0,
        h1_max=10,
        use_h2=True,
        h2_min=170,
        h2_max=180,
        s_min=100,
        s_max=255,
        v_min=80,
        v_max=255,
    ),
    "green": HsvTuningParams(
        name="green",
        h1_min=35,
        h1_max=85,
        use_h2=False,
        h2_min=170,
        h2_max=180,
        s_min=80,
        s_max=255,
        v_min=60,
        v_max=255,
    ),
    "blue": HsvTuningParams(
        name="blue",
        h1_min=95,
        h1_max=135,
        use_h2=False,
        h2_min=170,
        h2_max=180,
        s_min=80,
        s_max=255,
        v_min=60,
        v_max=255,
    ),
    "yellow": HsvTuningParams(
        name="yellow",
        h1_min=18,
        h1_max=35,
        use_h2=False,
        h2_min=170,
        h2_max=180,
        s_min=100,
        s_max=255,
        v_min=100,
        v_max=255,
    ),
    "orange": HsvTuningParams(
        name="orange",
        h1_min=8,
        h1_max=22,
        use_h2=False,
        h2_min=170,
        h2_max=180,
        s_min=120,
        s_max=255,
        v_min=100,
        v_max=255,
    ),
}

PRESET_KEY_MAP = {
    ord("1"): "red",
    ord("2"): "green",
    ord("3"): "blue",
    ord("4"): "yellow",
    ord("5"): "orange",
}


def list_available_cameras(max_index: int = 6) -> List[Tuple[int, bool, Optional[Tuple[int, int]]]]:
    """Probe OpenCV camera indices 0..max_index-1 and return status summaries."""
    _require_opencv()
    results: List[Tuple[int, bool, Optional[Tuple[int, int]]]] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        opened = cap.isOpened()
        ok, frame = cap.read() if opened else (False, None)
        dims = (int(frame.shape[1]), int(frame.shape[0])) if (ok and frame is not None) else None
        cap.release()
        if opened:
            results.append((idx, bool(ok), dims))
    return results


def _draw_zone_polygon(
    vis,
    mapper: CoordinateMapper,
    x_min: float,
    y_min: float,
    x_max: float,
    y_max: float,
    color: Tuple[int, int, int],
    label: str,
) -> None:
    frame_h, frame_w = vis.shape[:2]
    corners_mm = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
    pts_px = [
        [int(round(u)), int(round(v))]
        for u, v in (mapper.world_to_pixel(x, y, frame_w, frame_h) for x, y in corners_mm)
    ]
    poly = np.array(pts_px, dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [poly], isClosed=True, color=color, thickness=1, lineType=cv2.LINE_AA)
    lx = max(6, min(frame_w - 160, pts_px[0][0] + 4))
    ly = max(18, min(frame_h - 8, pts_px[0][1] - 6))
    cv2.putText(vis, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def analyze_frame(
    frame_bgr,
    base_config: GantryConfig,
    params: HsvTuningParams,
    mapper: CoordinateMapper,
) -> Tuple[List[DetectedObject], List[Point3D], Optional[Point3D], object, object]:
    """Run detection, disorganized-zone filtering, nearest selection, and build annotated views."""
    _require_opencv()
    active_config = params.apply_to_config(base_config)
    detector = RedObjectDetector(active_config, mapper=mapper)
    mask = detector.build_red_mask(frame_bgr)
    detected = detector.detect_in_frame(frame_bgr)
    positions = [obj.position for obj in detected]
    disorg = filter_disorganized_objects(positions, active_config.disorganized_zone)
    nearest = select_nearest_to_origin(disorg)

    annotated = detector.annotate_frame(frame_bgr, detected, disorg, nearest)

    # Overlay workspace and disorganized-zone polygons + origin marker
    ws = active_config.workspace
    dz = active_config.disorganized_zone
    _draw_zone_polygon(
        annotated, mapper, ws.x_min, ws.y_min, ws.x_max, ws.y_max, (200, 200, 0), "WORKSPACE"
    )
    _draw_zone_polygon(
        annotated, mapper, dz.x_min, dz.y_min, dz.x_max, dz.y_max, (0, 220, 120), "DISORG ZONE"
    )
    origin_u, origin_v = mapper.world_to_pixel(0.0, 0.0, annotated.shape[1], annotated.shape[0])
    cv2.circle(annotated, (int(round(origin_u)), int(round(origin_v))), 5, (0, 0, 255), -1)

    return detected, disorg, nearest, annotated, mask


def _create_tuning_window(window_name: str, params: HsvTuningParams) -> None:
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 420, 420)
    noop = lambda _val: None  # noqa: E731
    cv2.createTrackbar("H1_min", window_name, params.h1_min, 180, noop)
    cv2.createTrackbar("H1_max", window_name, params.h1_max, 180, noop)
    cv2.createTrackbar("Use_H2", window_name, 1 if params.use_h2 else 0, 1, noop)
    cv2.createTrackbar("H2_min", window_name, params.h2_min, 180, noop)
    cv2.createTrackbar("H2_max", window_name, params.h2_max, 180, noop)
    cv2.createTrackbar("S_min", window_name, params.s_min, 255, noop)
    cv2.createTrackbar("S_max", window_name, params.s_max, 255, noop)
    cv2.createTrackbar("V_min", window_name, params.v_min, 255, noop)
    cv2.createTrackbar("V_max", window_name, params.v_max, 255, noop)
    cv2.createTrackbar("Min_Area", window_name, params.min_area, 20000, noop)
    cv2.createTrackbar("Morph_K", window_name, params.morph_k, 21, noop)


def _set_trackbars(window_name: str, params: HsvTuningParams) -> None:
    cv2.setTrackbarPos("H1_min", window_name, params.h1_min)
    cv2.setTrackbarPos("H1_max", window_name, params.h1_max)
    cv2.setTrackbarPos("Use_H2", window_name, 1 if params.use_h2 else 0)
    cv2.setTrackbarPos("H2_min", window_name, params.h2_min)
    cv2.setTrackbarPos("H2_max", window_name, params.h2_max)
    cv2.setTrackbarPos("S_min", window_name, params.s_min)
    cv2.setTrackbarPos("S_max", window_name, params.s_max)
    cv2.setTrackbarPos("V_min", window_name, params.v_min)
    cv2.setTrackbarPos("V_max", window_name, params.v_max)
    cv2.setTrackbarPos("Min_Area", window_name, params.min_area)
    cv2.setTrackbarPos("Morph_K", window_name, params.morph_k)


def _read_trackbars(window_name: str, active_name: str) -> HsvTuningParams:
    return HsvTuningParams(
        name=active_name,
        h1_min=cv2.getTrackbarPos("H1_min", window_name),
        h1_max=cv2.getTrackbarPos("H1_max", window_name),
        use_h2=bool(cv2.getTrackbarPos("Use_H2", window_name)),
        h2_min=cv2.getTrackbarPos("H2_min", window_name),
        h2_max=cv2.getTrackbarPos("H2_max", window_name),
        s_min=cv2.getTrackbarPos("S_min", window_name),
        s_max=cv2.getTrackbarPos("S_max", window_name),
        v_min=cv2.getTrackbarPos("V_min", window_name),
        v_max=cv2.getTrackbarPos("V_max", window_name),
        min_area=max(1, cv2.getTrackbarPos("Min_Area", window_name)),
        morph_k=max(1, cv2.getTrackbarPos("Morph_K", window_name)),
    )


def _print_detection_summary(
    params: HsvTuningParams,
    detected: Sequence[DetectedObject],
    disorg: Sequence[Point3D],
    nearest: Optional[Point3D],
) -> None:
    print("\n--- Current Vision Settings (paste into pi/config.py VisionConfig) ---")
    print(params.format_config_snippet())
    print(f"--- Detections: {len(detected)} total, {len(disorg)} disorganized ---")
    for idx, obj in enumerate(detected, start=1):
        tag = (
            "NEXT"
            if (nearest is not None and obj.position == nearest)
            else ("DISORG" if obj.position in disorg else "IGNORE")
        )
        print(
            f"  {idx}. [{tag}] pos={obj.position} "
            f"dist={distance_from_origin(obj.position):.1f}mm area={obj.area_px:.0f}px"
        )
    print()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live OpenCV camera testing & HSV/lighting tuning tool (no gantry needed)."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (e.g. 2 for RealSense D435i RGB)")
    parser.add_argument("--list-cameras", action="store_true", help="Probe and list readable OpenCV camera indices")
    parser.add_argument("--image", default=None, help="Test on a static image file instead of a live camera")
    parser.add_argument(
        "--simulate-camera",
        action="store_true",
        help="Test on the built-in synthetic workspace frame (contains red, green, and blue objects)",
    )
    parser.add_argument(
        "--color",
        choices=sorted(COLOR_PRESETS.keys()),
        default="red",
        help="Initial HSV target color preset (default: red)",
    )
    parser.add_argument("--calibration", default=None, help="Path to camera homography calibration.json")
    parser.add_argument(
        "--axis-calibration",
        default=str(DEFAULT_AXIS_CALIBRATION_FILE),
        help="Path to axis_calibration.json (default: pi/axis_calibration.json)",
    )
    parser.add_argument("--width", type=int, default=640, help="Requested camera width (default: 640)")
    parser.add_argument("--height", type=int, default=480, help="Requested camera height (default: 480)")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Analyze one frame and print detections to terminal without opening GUI windows",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    _require_opencv()

    if args.list_cameras:
        cameras = list_available_cameras()
        if not cameras:
            print("No OpenCV cameras detected.")
            return 1
        print("Detected OpenCV camera indices:")
        for idx, readable, dims in cameras:
            status = f"readable {dims[0]}x{dims[1]}" if readable and dims else "opened, NOT readable as RGB"
            print(f"  --camera {idx} : {status}")
        return 0

    base = GantryConfig()
    axis_cal_path = Path(args.axis_calibration)
    if axis_cal_path.exists():
        base = apply_calibration_to_config(base, AxisCalibrationData.load(axis_cal_path))
    vision_cfg = replace(
        base.vision,
        camera_index=args.camera,
        frame_width=args.width,
        frame_height=args.height,
        calibration_file=Path(args.calibration) if args.calibration else base.vision.calibration_file,
    )
    config = replace(base, vision=vision_cfg)
    params = replace(COLOR_PRESETS[args.color])

    mapper = (
        CoordinateMapper(config.workspace, config.vision, homography_matrix=None)
        if args.simulate_camera
        else CoordinateMapper.from_calibration_file(config.workspace, config.vision)
    )

    cap = None
    static_frame = None
    if args.simulate_camera:
        static_frame = generate_synthetic_workspace_frame(config)
    elif args.image:
        static_frame = cv2.imread(args.image)
        if static_frame is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
    else:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera index {args.camera}. "
                f"Run `python pi/test_camera_vision.py --list-cameras` to see available indices."
            )
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    try:
        if args.headless:
            if static_frame is not None:
                frame = static_frame
            else:
                assert cap is not None
                frame = None
                for _ in range(5):
                    ok, frame = cap.read()
                    if not ok:
                        frame = None
                if frame is None:
                    raise RuntimeError(f"Failed to read frame from camera index {args.camera}.")
            detected, disorg, nearest, _, _ = analyze_frame(frame, config, params, mapper)
            _print_detection_summary(params, detected, disorg, nearest)
            return 0

        view_win = "Camera Vision Test (Left: Detection | Right: Mask)"
        tune_win = "HSV & Lighting Tuning"
        _create_tuning_window(tune_win, params)
        cv2.namedWindow(view_win, cv2.WINDOW_NORMAL)

        sampled_info = {"text": "Click on left image to sample pixel HSV & (X, Y) mm"}
        state_holder = {"frame": None, "scale": 1.0, "half_w": 0}

        def on_mouse(event, x, y, flags, userdata) -> None:
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            frm = state_holder["frame"]
            if frm is None:
                return
            half_w = state_holder["half_w"]
            scale = state_holder["scale"]
            if x >= half_w:
                return  # Click was on the mask side
            orig_x = min(frm.shape[1] - 1, max(0, int(round(x / scale))))
            orig_y = min(frm.shape[0] - 1, max(0, int(round(y / scale))))
            bgr = frm[orig_y, orig_x]
            hsv_px = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0][0]
            wx, wy = mapper.pixel_to_world(orig_x, orig_y, frm.shape[1], frm.shape[0])
            msg = (
                f"Sample ({orig_x},{orig_y})px -> ({wx:.1f},{wy:.1f})mm | "
                f"HSV=({int(hsv_px[0])}, {int(hsv_px[1])}, {int(hsv_px[2])})"
            )
            sampled_info["text"] = msg
            print(msg)

        cv2.setMouseCallback(view_win, on_mouse)

        print("\n=== Live Camera Vision & HSV Lighting Tester ===")
        print("Hotkeys: [1]RED [2]GREEN [3]BLUE [4]YELLOW [5]ORANGE | [r]Reset | [p]Print config | [s]Save | [q]Quit")
        print("Tip: Click any object on the left camera feed to inspect its exact HSV values.\n")

        active_preset_name = params.name
        last_time = time.monotonic()

        while True:
            if static_frame is not None:
                frame = static_frame.copy()
            else:
                assert cap is not None
                ok, frame = cap.read()
                if not ok or frame is None:
                    print(
                        f"Error: Could not read frame from camera index {args.camera}. "
                        "Check if another app is using it or try --list-cameras."
                    )
                    break

            params = _read_trackbars(tune_win, active_preset_name)
            detected, disorg, nearest, annotated, mask = analyze_frame(
                frame, config, params, mapper
            )

            now = time.monotonic()
            fps = 1.0 / max(1e-3, now - last_time)
            last_time = now

            cal_text = "CALIBRATED" if mapper.is_calibrated else "UNCALIBRATED (linear)"
            hud_top = (
                f"Color:{params.name.upper()} | Det:{len(detected)} Disorg:{len(disorg)} | "
                f"{cal_text} | {fps:.1f} FPS"
            )
            hud_keys = "[1-5]Color  [r]Reset  [p]Print  [s]Save  [q]Quit"

            mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            cv2.putText(
                mask_bgr,
                f"HSV Mask | S:[{params.s_min}..{params.s_max}] V:[{params.v_min}..{params.v_max}] Area>={params.min_area}",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

            # Draw clean HUD bars on left detection pane
            cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 44), (20, 20, 20), -1)
            cv2.putText(annotated, hud_top, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(annotated, sampled_info["text"], (8, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 255, 180), 1, cv2.LINE_AA)
            cv2.rectangle(
                annotated,
                (0, annotated.shape[0] - 24),
                (annotated.shape[1], annotated.shape[0]),
                (20, 20, 20),
                -1,
            )
            cv2.putText(
                annotated,
                hud_keys,
                (8, annotated.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            combined = np.hstack((annotated, mask_bgr))
            scale = 1.0
            max_display_w = 1360
            if combined.shape[1] > max_display_w:
                scale = max_display_w / float(combined.shape[1])
                combined = cv2.resize(
                    combined,
                    (int(round(combined.shape[1] * scale)), int(round(combined.shape[0] * scale))),
                )

            state_holder["frame"] = frame
            state_holder["scale"] = scale
            state_holder["half_w"] = int(round(annotated.shape[1] * scale))

            cv2.imshow(view_win, combined)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break
            if key in PRESET_KEY_MAP:
                active_preset_name = PRESET_KEY_MAP[key]
                preset = COLOR_PRESETS[active_preset_name]
                _set_trackbars(tune_win, preset)
                print(f"Switched HSV preset to: {active_preset_name.upper()}")
            elif key == ord("r"):
                preset = COLOR_PRESETS[active_preset_name]
                _set_trackbars(tune_win, preset)
                print(f"Reset sliders to default {active_preset_name.upper()} preset.")
            elif key == ord("p"):
                _print_detection_summary(params, detected, disorg, nearest)
            elif key == ord("s"):
                img_out = _PI_DIR / "vision_snapshot.png"
                json_out = _PI_DIR / "hsv_tuning.json"
                cv2.imwrite(str(img_out), combined)
                json_out.write_text(json.dumps(asdict(params), indent=2), encoding="utf-8")
                print(f"Saved snapshot to {img_out} and HSV settings to {json_out}")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
