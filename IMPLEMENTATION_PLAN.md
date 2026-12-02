# Gantry Machine Main Controller — Implementation Plan

## 1. Objective

Build a modular Python prototype for the main controller (running on a laptop or Raspberry Pi inside `pi/`) that coordinates:

1. **Fixed-camera OpenCV vision** to locate red objects within a `200 x 300 x 100 mm` gantry workspace.
2. **Object filtering & selection** to target only "disorganized" red objects inside `(0, 0, 0)` to `(100, 150, 100)` mm, always selecting the object nearest to `(0, 0, 0)` first.
3. **GRBL 1.1f G-code serial control** to drive the Arduino Mega (`grbl-Mega-1.1f.20170802`) within workspace bounds and a strict `10 mm/s` (`600 mm/min`) per-axis speed limit.
4. **Placeholder gripper actuation** that logs `GRIPPER CLOSE` / `GRIPPER OPEN` on the host controller without sending GRBL gripper commands.
5. **Structured drop-off placement** starting at `(180, 280, 10)` mm, decrementing `X` by `30 mm` down to `X = 30 mm`, then stepping `Y` down by `30 mm` (`280 -> 250 -> 220 -> ...`) and repeating until all disorganized red objects have been moved.

---

## 2. System Architecture & Module Layout

All main controller code lives inside `pi/`:

```text
pi/
├── config.py             # Workspace, zone, speed, grid, camera, and serial configuration
├── vision.py             # Fixed-camera OpenCV red-object detection & pixel-to-mm mapping
├── planner.py            # Nearest-to-origin selection & drop-off grid slot generator
├── grbl_controller.py    # GRBL 1.1f serial protocol client + MockGrblController (--dry-run)
├── gripper.py            # Placeholder gripper controller logging GRIPPER CLOSE / GRIPPER OPEN
├── calibrate_camera.py   # 4-corner homography calibration helper -> pi/calibration.json
├── main.py               # Main controller entry point and pick-and-place orchestration loop
├── test_controller.py    # Automated unit tests for planning, G-code, safety, and vision
└── requirements.txt      # Python package dependencies (pyserial, opencv-python, numpy)
```

---

## 3. Coordinate System & Motion Assumptions

- **Workspace bounds**: `X ∈ [0, 200] mm`, `Y ∈ [0, 300] mm`, `Z ∈ [0, 100] mm`.
- **Z-axis convention**: Because the drop coordinate is `(180, 280, 10)`, `Z = 0 mm` is the work surface (bottom), `Z = 10 mm` is the pick/drop height, and higher `Z` (default `SAFE_Z = 60 mm`, within `[0, 100]`) is the safe travel clearance height.
- **2D overhead camera height**: Because the fixed camera is monocular, OpenCV computes `(X, Y)` in millimeters and assigns a configurable `PICK_Z = 10.0 mm`.
- **Speed limit (`10 mm/s` max per axis)**:
  - GRBL `G21` (mm) + `G94` (mm/min) feed rates use `F600` (`10 mm/s * 60 s/min = 600 mm/min`).
  - All motion uses linear interpolated `G1 ... F600` moves (no unbounded `G0` rapids). Because `F` caps the Euclidean vector speed, every individual axis component is guaranteed to satisfy `|v_x|, |v_y|, |v_z| <= 10 mm/s`.
  - An optional `--configure-grbl` command can also write GRBL EEPROM max-rate limits (`$110=600`, `$111=600`, `$112=600`).

---

## 4. Detailed Component Design

### 4.1 Vision (`pi/vision.py` & `pi/calibrate_camera.py`)
- **Fixed-camera calibration**:
  - Uses a `3x3` perspective homography matrix computed from 4 known workspace corners `(0, 0)`, `(200, 0)`, `(200, 300)`, `(0, 300)` mm, saved in `pi/calibration.json` via `pi/calibrate_camera.py`.
  - Falls back to a linear image-to-workspace mapping (`width -> 0..200 mm`, `height -> 0..300 mm`) if no calibration file exists yet.
- **Red color segmentation (HSV)**:
  - Red wraps around Hue `0°/180°` in OpenCV HSV space, so two masks are combined via bitwise OR:
    - Lower red: `H ∈ [0, 10]`, `S ∈ [100, 255]`, `V ∈ [80, 255]`
    - Upper red: `H ∈ [170, 180]`, `S ∈ [100, 255]`, `V ∈ [80, 255]`
  - Morphological open + close removes noise and fills interior gaps.
- **Object extraction**:
  - Contours are filtered by area (`min_contour_area` to `max_contour_area`).
  - Centroids `(u, v)` are computed via image moments and transformed to `(x_mm, y_mm, PICK_Z)`.
- **Testing & prototyping support**:
  - Supports live webcam (`--camera 0`), static image (`--image path.png`), and a synthetic workspace frame (`--simulate-camera`) for hardware-free verification.

### 4.2 Filtering, Selection & Drop Grid (`pi/planner.py`)
- **Disorganized zone filter**: Keep only detected red objects where `0 <= x <= 100`, `0 <= y <= 150`, and `0 <= z <= 100`.
- **Pickup priority**: Choose the disorganized object minimizing Euclidean distance from `(0, 0, 0)`:
  $$\text{dist}(x, y, z) = \sqrt{x^2 + y^2 + z^2}$$
- **Drop-off grid sequence**:
  - Starts at `X = 180 mm`, `Y = 280 mm`, `Z = 10 mm`.
  - Decrements `X` by `30 mm` for each subsequent object: `180, 150, 120, 90, 60, 30`.
  - After `X = 30 mm`, resets `X = 180 mm` and decrements `Y` by `30 mm`: `280, 250, 220, 190, 160, ...`.
  - By default, `DROP_MIN_Y = 160 mm` (30 non-overlapping slots in `Y ∈ [160, 280]`) so dropped objects never re-enter the disorganized zone `(0..100, 0..150)`. This lower bound is configurable in `pi/config.py`.

### 4.3 GRBL 1.1f Controller (`pi/grbl_controller.py`)
- **Serial connection**: `115200` baud, 8N1 (matching `BAUD_RATE 115200` in `grbl-Mega-1.1f.20170802/grbl/config.h`).
- **Startup sequence**: Wait 2 seconds after port open (Arduino Mega auto-reset), send wake-up `\r\n\r\n`, flush banner, optionally run `$H` (homing) or `$X` (unlock), then configure `G21` (mm), `G90` (absolute), and `G94` (mm/min).
- **Safety validation**: Every coordinate and feed rate is validated against workspace bounds `[0..200, 0..300, 0..100]` and `0 < F <= 600` before transmission.
- **Motion synchronization (`wait_for_idle`)**: Because GRBL returns `ok` as soon as a line enters the planner buffer, the controller polls real-time status `?` until GRBL reports `<Idle|...>` before logging `GRIPPER CLOSE` or `GRIPPER OPEN`.
- **Dry-run mode (`--dry-run`)**: `MockGrblController` implements the same interface and logs all generated G-code without requiring an attached Arduino Mega.

### 4.4 Gripper Placeholder (`pi/gripper.py`)
- Does **not** send any GRBL commands.
- `close()` logs `GRIPPER CLOSE` (with an optional configurable dwell delay).
- `open()` logs `GRIPPER OPEN` (with an optional configurable dwell delay).

### 4.5 Pick-and-Place Flow (`pi/main.py`)
1. Initialize GRBL controller (or mock in `--dry-run`) and move Z to `SAFE_Z`, then park outside the disorganized zone so the fixed camera has an unobstructed view.
2. **Prototype scan mode (default, safe without a physical gripper)**:
   - Capture one frame, detect all red objects inside `(0, 0, 0) .. (100, 150, 100)`, and iteratively pick the remaining unpicked object nearest to `(0, 0, 0)`.
   - This avoids infinite loops while the gripper is still a placeholder (objects are not physically removed yet).
3. **Closed-loop rescan mode (`--rescan`, for use once a physical gripper is installed)**:
   - After each drop-off, park clear of the disorganized zone, capture a fresh frame, find the remaining red object nearest to `(0, 0, 0)`, and continue until no red objects remain in the disorganized zone.
4. For each selected object `(ox, oy, oz)` and next drop coordinate `(dx, dy, dz)`:
   1. Ensure `Z = SAFE_Z` (`G1 Z60.000 F600.0`).
   2. Approach XY above object (`G1 X{ox} Y{oy} F600.0`).
   3. Lower Z to pick height (`G1 Z{oz} F600.0`) and `wait_for_idle()`.
   4. `gripper.close()` -> logs `GRIPPER CLOSE`.
   5. Lift to `SAFE_Z` (`G1 Z60.000 F600.0`).
   6. Carry to drop XY (`G1 X{dx} Y{dy} F600.0`).
   7. Lower Z to drop height (`G1 Z{dz} F600.0`) and `wait_for_idle()`.
   8. `gripper.open()` -> logs `GRIPPER OPEN`.
   9. Lift to `SAFE_Z` (`G1 Z60.000 F600.0`).
5. Return gantry to park position and cleanly close serial/camera handles.

---

## 5. Verification Plan

1. **Automated unit tests (`pi/test_controller.py`)**:
   - Verify drop-off grid progression: `(180,280,10) -> (150,280,10) -> ... -> (30,280,10) -> (180,250,10) -> ...`
   - Verify disorganized zone filtering (`(0,0,0)` to `(100,150,100)`) rejects objects outside the zone.
   - Verify nearest-to-`(0,0,0)` ordering across random object placements.
   - Verify workspace bounds enforcement and `<= 10 mm/s` (`F <= 600`) speed clamping/validation.
   - Verify complete pick-and-place G-code and placeholder gripper log sequence (`GRIPPER CLOSE` / `GRIPPER OPEN`, never sending GRBL commands for gripper).
   - Verify OpenCV red detection (ignoring non-red colors such as blue/green) when `cv2` is installed.
2. **End-to-end dry-run CLI test**:
   - Execute `python pi/main.py --dry-run --simulate-camera` (or mock detection fallback) to verify full workflow execution and log output.
