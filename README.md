# 3-Axis Gantry Machine Controller Prototype

Control software for a 3-axis gantry machine prototype equipped with a fixed overhead camera and placeholder gripper:

- **Lower controller:** Arduino Mega running `grbl-Mega-1.1f.20170802` (`115200` baud over USB serial).
- **Main controller (`pi/`):** Python application (laptop or Raspberry Pi) using OpenCV to detect **RED** objects in the disorganized zone `(0, 0, 0)` to `(100, 150, 100)` mm within a `200 x 300 x 100` mm workspace, pick the object nearest to `(0, 0, 0)` first, and place objects on a grid starting at `(180, 280, 10)` mm (`X` decrements by `30` mm down to `30` mm, then `Y` decrements by `30` mm and repeats).
- **Speed limit:** Capped at `10 mm/s` (`600 mm/min`, `F600`) per axis.
- **Gripper placeholder:** Logs `GRIPPER CLOSE` / `GRIPPER OPEN` on the host controller without sending GRBL gripper commands.

---

## 1. Setup

### 1.1 Arduino Mega Firmware (GRBL 1.1f)
1. Upload `grbl-Mega-1.1f.20170802/grbl/examples/grblUpload/grblUpload.ino` to the Arduino Mega using the Arduino IDE (see `https://github.com/gnea/grbl-Mega`).
2. Connect the Arduino Mega to your laptop or Raspberry Pi via USB and note its serial port:
   - **Windows:** e.g. `COM3` (check Device Manager -> Ports)
   - **Raspberry Pi / Linux:** e.g. `/dev/ttyACM0` or `/dev/ttyUSB0`
   - **macOS:** e.g. `/dev/cu.usbmodem...`

### 1.2 Create & Activate the Python Virtual Environment
Open a terminal in the repository root and create `.venv`:

```bash
python3 -m venv .venv
```

On Windows (Command Prompt or PowerShell), use `python` instead if `python3` is not found:

```bash
python -m venv .venv
```

Activate the virtual environment:

- **macOS / Linux (bash / zsh):**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (Command Prompt):**
  ```cmd
  .venv\Scripts\activate.bat
  ```
- **Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
  ```
- **Git Bash (Windows):**
  ```bash
  source .venv/Scripts/activate
  ```

### 1.3 Install Python Dependencies
With `.venv` active:

```bash
pip install -r pi/requirements.txt
```

This installs `pyserial`, `opencv-python`, and `numpy`.

---

## 2. Recommended Commissioning & Usage Workflow

Every script supports `--dry-run` so you can test command flows without connecting the Arduino Mega. Replace `COM3` with your serial port (e.g. `/dev/ttyACM0` on Raspberry Pi).

### Step 1: Verify Axis Directions & Starting Position (`pi/test_axes_jog.py`)
Use this script first to confirm each axis starts at the expected position and that `+1 mm` moves in the expected positive direction for `X`, `Y`, and `Z`:

```bash
# Real hardware
python pi/test_axes_jog.py --port COM3

# Dry-run without Arduino Mega
python pi/test_axes_jog.py --dry-run
```

Interactive commands at `jog> `:
- `+x` / `-x` (or `x +1` / `x -1`) — add or subtract `1 mm` on X
- `+y` / `-y` (or `y +1` / `y -1`) — add or subtract `1 mm` on Y
- `+z` / `-z` (or `z +1` / `z -1`) — add or subtract `1 mm` on Z
- `pos` (or `?`) — read live GRBL state and `(X, Y, Z)` position
- `step <mm>` — change default step size (default `1.0 mm`)
- `zero` — set current physical position as work origin `(0, 0, 0)` via `G92`
- `home` / `unlock` — send GRBL `$H` or `$X`
- `quit` — close serial port and exit

> **Tip:** If an axis moves opposite to the expected positive direction when sent `+1 mm`, invert its direction in GRBL with `$3=<mask>` (X = `1`, Y = `2`, Z = `4`; sum values to invert multiple axes).

### Step 2: Test Pick-and-Place Without a Camera (`pi/test_manual_pick_place.py`)
Type object coordinates in place of the camera while running the exact same main-controller logic (disorganized-zone filtering, nearest-to-origin priority, GRBL `G1 ... F600` moves, placeholder `GRIPPER CLOSE` / `GRIPPER OPEN`, and drop-grid placement):

```bash
# Real hardware
python pi/test_manual_pick_place.py --port COM3

# Dry-run without Arduino Mega
python pi/test_manual_pick_place.py --dry-run
```

Interactive commands at `camera> `:
- `<x> <y> [z]` (e.g. `25 30` or `75 120 10`) — queue a simulated RED object detection (`z` defaults to `10 mm`)
- `run` (or `go`) — process all queued objects through the main controller flow
- `pick <x> <y> [z]` — immediately pick and place one typed object
- `list` / `clear` / `reset-grid` — inspect queue, clear queue, or reset drop grid to `(180, 280, 10)`
- `park` / `pos` — move to scan park position or query current GRBL position
- `quit` — exit

### Step 3: Test Camera Vision, Colors & Lighting (`pi/test_camera_vision.py`)
Test OpenCV object detection, change target colors, and tune HSV thresholds for your lighting **without** connecting the gantry machine:

```bash
# 1. Discover available camera indices (useful for Intel RealSense D435i, etc.)
python pi/test_camera_vision.py --list-cameras

# 2. Launch live side-by-side detection + HSV mask viewer with tuning sliders
python pi/test_camera_vision.py --camera 2 --color red

# 3. Test without any physical camera using the built-in synthetic workspace image
python pi/test_camera_vision.py --simulate-camera --color red
```

Interactive controls:
- **Trackbars (`HSV & Lighting Tuning` window):** Adjust `H1_min/max`, `Use_H2` & `H2_min/max` (for wrap-around red), `S_min/max`, `V_min/max` (brightness/shadows), `Min_Area`, and `Morph_K` live.
- **Click anywhere on the left camera feed:** Inspect the exact pixel `(H, S, V)` and mapped workspace `(X, Y)` mm coordinates.
- **Hotkeys:** `1` = RED, `2` = GREEN, `3` = BLUE, `4` = YELLOW, `5` = ORANGE, `r` = reset sliders, `p` = print ready-to-paste `VisionConfig` values to terminal, `s` = save snapshot (`pi/vision_snapshot.png`) and HSV JSON (`pi/hsv_tuning.json`), `q` = quit.

### Step 4: Calibrate the Fixed Overhead Camera (`pi/calibrate_camera.py`)
Once the fixed camera is mounted above the `200 x 300 mm` bed, run the 4-corner homography calibration tool:

```bash
python pi/calibrate_camera.py --camera 2
```

Click the 4 workspace corners in order: `(0, 0)` -> `(200, 0)` -> `(200, 300)` -> `(0, 300)` mm, then press `Enter` or `Space` to save `pi/calibration.json`.

### Step 5: Run the Full Main Controller (`pi/main.py`)

```bash
# 1. Hardware-free test with simulated OpenCV workspace image
python pi/main.py --dry-run --simulate-camera

# 2. Live fixed camera + Arduino Mega (with visual detection preview)
python pi/main.py --port COM3 --camera 0 --show-preview

# 3. Optional one-time GRBL EEPROM speed & travel setup ($110-$112=600, $130-$132=200/300/100)
python pi/main.py --port COM3 --camera 0 --configure-grbl
```

Useful `pi/main.py` flags:
- `--home` — run GRBL `$H` homing on startup (when limit switches are installed)
- `--unlock` — send GRBL `$X` unlock on startup
- `--rescan` — re-capture a fresh camera frame after each pick-and-place (enable once a physical gripper is installed so objects are physically removed)
- `--image <path>` — test OpenCV detection on a saved workspace photo instead of a live webcam
- `--dry-run` — log validated G-code commands without opening serial hardware

---

## 3. Running Automated Unit Tests

```bash
python -m unittest discover -s pi -p "test_*.py" -v
```

---

## 4. Deactivate the Virtual Environment

When finished:

```bash
deactivate
```
