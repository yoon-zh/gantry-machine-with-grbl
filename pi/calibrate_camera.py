"""Interactive 4-corner homography calibration utility for the fixed overhead camera.

Click the four physical corners of the 200 x 300 mm workspace in this order:
  1. (0, 0) mm     - origin corner
  2. (200, 0) mm   - max X, min Y
  3. (200, 300) mm - max X, max Y
  4. (0, 300) mm   - min X, max Y

Saves the calibration to `pi/calibration.json` for use by `pi/vision.py`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

_PI_DIR = Path(__file__).resolve().parent
if str(_PI_DIR) not in sys.path:
    sys.path.insert(0, str(_PI_DIR))

from axis_calibration import AxisCalibrationData, DEFAULT_AXIS_CALIBRATION_FILE
from config import GantryConfig
from vision import _require_opencv, cv2, np


def resolve_camera_world_bounds(
    axis_cal_path: Path = DEFAULT_AXIS_CALIBRATION_FILE,
    allow_uncalibrated: bool = False,
) -> Tuple[float, float, float, float]:
    """Return ``(x_min, x_max, y_min, y_max)`` from axis calibration JSON (or defaults if allowed)."""
    if axis_cal_path.exists():
        cal = AxisCalibrationData.load(axis_cal_path)
        return (
            cal.axes["x"].min_mm,
            cal.axes["x"].max_mm,
            cal.axes["y"].min_mm,
            cal.axes["y"].max_mm,
        )
    if allow_uncalibrated:
        ws = GantryConfig().workspace
        print(
            f"WARNING: Axis calibration file not found at {axis_cal_path}; "
            f"using uncalibrated default bounds X=[{ws.x_min:g}, {ws.x_max:g}], "
            f"Y=[{ws.y_min:g}, {ws.y_max:g}] mm."
        )
        return (ws.x_min, ws.x_max, ws.y_min, ws.y_max)
    raise FileNotFoundError(
        f"Axis calibration file not found at {axis_cal_path}. "
        "Run 'python pi/axis_calibration.py' first to measure workspace limits "
        "(or pass --allow-uncalibrated to use default bounds)."
    )


def calibrate(
    camera_index: int,
    image_path: str | None,
    output_path: Path,
    axis_cal_path: Path = DEFAULT_AXIS_CALIBRATION_FILE,
    allow_uncalibrated: bool = False,
) -> None:
    _require_opencv()
    x_min, x_max, y_min, y_max = resolve_camera_world_bounds(
        axis_cal_path=axis_cal_path,
        allow_uncalibrated=allow_uncalibrated,
    )
    world_points = [
        [x_min, y_min],
        [x_max, y_min],
        [x_max, y_max],
        [x_min, y_max],
    ]
    labels = [
        f"1: ({x_min:g}, {y_min:g}) mm",
        f"2: ({x_max:g}, {y_min:g}) mm",
        f"3: ({x_max:g}, {y_max:g}) mm",
        f"4: ({x_min:g}, {y_max:g}) mm",
    ]

    if image_path:
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
    else:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open camera index {camera_index}")
        try:
            frame = None
            for _ in range(5):
                ok, frame = cap.read()
                if not ok:
                    frame = None
            if frame is None:
                raise RuntimeError(f"Could not capture frame from camera index {camera_index}")
        finally:
            cap.release()

    clicked: List[Tuple[int, int]] = []
    window_name = "Click 4 Workspace Corners (r=reset, q=quit)"

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((x, y))

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        vis = frame.copy()
        for idx, (px, py) in enumerate(clicked):
            cv2.circle(vis, (px, py), 6, (0, 255, 0), -1)
            cv2.putText(
                vis,
                labels[idx],
                (px + 8, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        prompt = (
            f"Click corner {labels[len(clicked)]}"
            if len(clicked) < 4
            else "Press ENTER/SPACE to save, 'r' to reset, 'q' to cancel"
        )
        cv2.putText(
            vis,
            prompt,
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window_name, vis)

        key = cv2.waitKey(30) & 0xFF
        if key == ord("q"):
            cv2.destroyAllWindows()
            print("Calibration cancelled.")
            return
        if key == ord("r"):
            clicked.clear()
        elif len(clicked) == 4 and key in (13, 32):  # Enter or Space
            break

    cv2.destroyAllWindows()

    payload = {
        "image_points": [[float(x), float(y)] for x, y in clicked],
        "world_points": world_points,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved fixed-camera calibration to {output_path}")

    # Show top-down warped preview scaled proportionally to the calibrated (x, y) span
    span_x = max(1.0, x_max - x_min)
    span_y = max(1.0, y_max - y_min)
    longest = max(span_x, span_y)
    preview_w = max(200, int(round(600.0 * span_x / longest)))
    preview_h = max(200, int(round(600.0 * span_y / longest)))
    img_pts = np.array(payload["image_points"], dtype=np.float32)
    dst_pts = np.array(
        [[0, preview_h], [preview_w, preview_h], [preview_w, 0], [0, 0]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(img_pts, dst_pts)
    warped = cv2.warpPerspective(frame, matrix, (preview_w, preview_h))
    cv2.imshow("Calibrated Workspace Preview (press any key)", warped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main() -> int:
    parser = argparse.ArgumentParser(description="4-corner homography calibration for fixed camera.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--image", default=None, help="Calibrate using an existing image file")
    parser.add_argument(
        "--output",
        default=str(_PI_DIR / "calibration.json"),
        help="Output calibration JSON file path",
    )
    parser.add_argument(
        "--axis-calibration",
        default=str(DEFAULT_AXIS_CALIBRATION_FILE),
        help="Path to axis_calibration.json (default: pi/axis_calibration.json)",
    )
    parser.add_argument(
        "--allow-uncalibrated",
        action="store_true",
        help="Fall back to default 200x300 mm bounds if axis_calibration.json is missing",
    )
    args = parser.parse_args()
    try:
        calibrate(
            args.camera,
            args.image,
            Path(args.output),
            axis_cal_path=Path(args.axis_calibration),
            allow_uncalibrated=args.allow_uncalibrated,
        )
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
