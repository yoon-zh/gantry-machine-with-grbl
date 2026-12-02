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

from config import GantryConfig
from vision import _require_opencv, cv2, np


def calibrate(camera_index: int, image_path: str | None, output_path: Path) -> None:
    _require_opencv()
    config = GantryConfig()
    ws = config.workspace
    world_points = [
        [ws.x_min, ws.y_min],
        [ws.x_max, ws.y_min],
        [ws.x_max, ws.y_max],
        [ws.x_min, ws.y_max],
    ]
    labels = [
        f"1: ({ws.x_min:.0f}, {ws.y_min:.0f}) mm",
        f"2: ({ws.x_max:.0f}, {ws.y_min:.0f}) mm",
        f"3: ({ws.x_max:.0f}, {ws.y_max:.0f}) mm",
        f"4: ({ws.x_min:.0f}, {ws.y_max:.0f}) mm",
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

    # Show top-down warped preview so the operator can verify corner alignment
    img_pts = np.array(payload["image_points"], dtype=np.float32)
    dst_pts = np.array([[0, 600], [400, 600], [400, 0], [0, 0]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(img_pts, dst_pts)
    warped = cv2.warpPerspective(frame, matrix, (400, 600))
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
    args = parser.parse_args()
    calibrate(args.camera, args.image, Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
