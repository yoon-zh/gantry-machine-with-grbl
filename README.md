# 3-Axis Gantry Machine Controller Prototype

Control software for a 3-axis gantry machine prototype equipped with a fixed overhead camera and placeholder gripper:

- **Lower controller:** Arduino Mega running `grbl-Mega-1.1f.20170802` (`115200` baud over USB serial).
- **Main controller (`pi/`):** Python application (laptop or Raspberry Pi) using OpenCV to detect **RED** objects in the disorganized zone `(0, 0, 0)` to `(100, 150, 100)` mm within a `200 x 300 x 100` mm workspace, pick the object nearest to `(0, 0, 0)` first, and place objects on a grid starting at `(180, 280, 10)` mm (`X` decrements by `30` mm down to `30` mm, then `Y` decrements by `30` mm and repeats).
- **Speed limit:** Capped at `10 mm/s` (`600 mm/min`, `F600`) per axis.
- **Gripper:** Pneumatic solenoid valve controlled on Arduino Mega `D8` (`M8` / `M9` in `pi/gripper.py` and `pi/test_gripper.py`), using a stationary hard-limit guard (`$21=0` -> `M8`/`M9` -> `250 ms` settle wait -> `$21=1`) so relay/solenoid switching never trips `ALARM:1`. Pass `--placeholder-gripper` for log-only simulation.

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

### 1.4 Pneumatic Gripper Pinout (No GRBL Firmware Changes)
Under the default `CPU_MAP_2560_INITIAL` configuration in `grbl-Mega-1.1f.20170802/grbl/config.h`, GRBL's `COOLANT_FLOOD` output in `grbl-Mega-1.1f.20170802/grbl/cpu_map.h` provides a built-in digital ON/OFF pin without modifying GRBL:

- **Arduino Mega Pin:** **Digital Pin 8 (`D8`)** (`PORTH` bit 5, `COOLANT_FLOOD`)
- **Serial G-code Commands (`115200` baud):**
  - `M8` — Drives `D8` **HIGH (`5V`)** (default: **close** gripper)
  - `M9` — Drives `D8` **LOW (`0V`)** (default: **open** gripper; also forced LOW automatically by GRBL on boot, reset, alarm/abort, and `M2`/`M30` program end)
- **Relay Wiring & Polarity:** Connect Arduino Mega `D8` -> relay `IN` (plus `5V` -> `VCC` and `GND` -> `GND`), and wire the solenoid valve power through the relay switch terminals (`COM` + `NO` or `NC`). Many 5V relay modules are active-LOW (energize at `0V`); either choose the `NO`/`NC` terminal that keeps the gripper open when `D8 = 0V` (`M9`), or pass `--invert` / `--invert-gripper`.
- **Hard-Limit Switching Guard (`$21=0` -> `M8`/`M9` -> `250 ms` -> `$21=1`):** Whenever hard limits are enabled (`$21=1`), `pi/gripper.py`, `pi/test_gripper.py`, `pi/test_axes_jog.py`, `pi/test_manual_pick_place.py`, and `pi/main.py` automatically wait for GRBL `Idle`, block axis motion, send `$21=0`, toggle `M8`/`M9`, wait `250 ms` (`0.25 s`) for the 5V/24V relays and solenoid coil to settle, and re-arm `$21=1` before any subsequent move.
- *(Optional notes: `COOLANT_MIST` on Digital Pin 9 via `M7`/`M9` is also available if a second digital output is needed; if `CPU_MAP_2560_RAMPS_BOARD` is used instead, `COOLANT_FLOOD` maps to Digital Pin 10.)*

---

## 2. Recommended Commissioning & Usage Workflow

Every script supports `--dry-run` so you can test command flows without connecting the Arduino Mega. Replace `COM3` with your serial port (e.g. `/dev/ttyACM0` on Raspberry Pi).

### Step 1: Calibrate Axis Directions & Travel Limits (`pi/axis_calibration.py`)
Run the manual axis calibration wizard before autonomous operation to determine `+`/`-` axis polarity and physical switch-to-switch travel on `X` (`D10`), `Y` (`D11`), and `Z` (`D12`) with a `10 mm` backoff safety tolerance:

```bash
# Real hardware (interactive wizard: verify direction, seek min/max switches, back off 10 mm)
python pi/axis_calibration.py --port COM3

# Manual REPL mode (jog and seek switches manually)
python pi/axis_calibration.py --port COM3 --repl

# Dry-run without Arduino Mega (simulates 260 x 180 x 90 mm switch-to-switch travel)
python pi/axis_calibration.py --dry-run
```

This writes two machine-local files:
- `pi/axis_calibration.json` — calibrated axis directions (`+1`/`-1`), usable `[0, travel - 20] mm` bounds, and physical switch positions (`-10 mm` and `max + 10 mm`).
- `pi/gantry_position.json` — the gantry's current `(X, Y, Z)` logical position, automatically updated during moves and restored across power cycles.

### Step 2: Verify Axis Directions & Limit Switches (`pi/test_axes_jog.py`)
Use this script to manually jog, check limit switches (`X` -> `D10`, `Y` -> `D11`, `Z` -> `D12` per `CPU_MAP_2560_INITIAL`), and verify calibrated bounds and initial position:

```bash
# Real hardware (automatically loads pi/axis_calibration.json & pi/gantry_position.json if present;
# otherwise warns and starts uncalibrated at origin (0, 0, 0))
python pi/test_axes_jog.py --port COM3

# Optional: specify which side each limit switch sits on (blocks driving deeper into a triggered switch)
python pi/test_axes_jog.py --port COM3 --limit-side x:-,y:-,z:+

# Optional flags: --invert-limits ($5=1 for NC/active-HIGH) | --no-hard-limits (leave $5/$21 unchanged)

# Dry-run without Arduino Mega
python pi/test_axes_jog.py --dry-run
```

If calibrated and you jog past `[0, max]` into the `10 mm` tolerance zone, `pi/test_axes_jog.py` prints a soft-limit warning and allows the move; if the physical switch triggers (`ALARM:1`), GRBL halts in Alarm lock and updates `pi/gantry_position.json` to the stopped position.

Interactive commands at `jog> `:
- `+x` / `-x` (or `x +1` / `x -1`) — add or subtract `1 mm` on X
- `+y` / `-y` (or `y +1` / `y -1`) — add or subtract `1 mm` on Y
- `+z` / `-z` (or `z +1` / `z -1`) — add or subtract `1 mm` on Z
- `pos` (or `?`) — read live GRBL state, `(X, Y, Z)` position, and limit pin states
- `limits` (or `lim`) — print `X (D10)`, `Y (D11)`, `Z (D12)` limit-switch states (`TRIGGERED`/`CLEAR`)
- `watch` — poll and print limit-switch transitions live until `Ctrl-C`
- `en` / `enable` / `disable [ms]` / `toggle-enable` / `invert-enable [0|1]` — check and toggle the shared stepper Enable pin on `D13` (onboard Mega `L` LED, `$1` idle lock, `$4` polarity)
- `backoff <axis> <mm>` — carefully jog off a triggered switch when its side is unknown (`<= 10 mm`)
- `grip <close|open|toggle|status>` — actuate the pneumatic gripper under the `$21=0` -> `250 ms` -> `$21=1` guard (use `--invert-gripper` if active-LOW)
- `step <mm>` — change default step size (default `1.0 mm`)
- `zero` — set current physical position as work origin `(0, 0, 0)` via `G92`
- `home` / `unlock` / `reset` — send GRBL `$H`, `$X` (restoring `G21`/`G90`/`G94`), or `Ctrl-X` soft reset
- `quit` — close serial port and exit

> **Tip:** If an axis moves opposite to the expected positive direction when sent `+1 mm`, invert its direction in GRBL with `$3=<mask>` (X = `1`, Y = `2`, Z = `4`; sum values to invert multiple axes).

### Step 3: Test the Pneumatic Gripper (`pi/test_gripper.py`)
Use this standalone script to test opening and closing the solenoid valve on Arduino Mega **Digital Pin 8 (`D8`)** via GRBL `M8`/`M9` commands. By default, every toggle waits for `Idle`, sends `$21=0`, toggles `M8`/`M9`, waits `250 ms` (motion blocked), restores `$21=1`, and verifies hardware `D8` via `?`:

```bash
# Real hardware (per-toggle $21=0 -> 250 ms -> $21=1 guard active; add --unlock if in Alarm)
python pi/test_gripper.py --port COM3 --unlock

# Real hardware with an active-LOW relay (swaps M8/M9 mapping)
python pi/test_gripper.py --port COM3 --unlock --invert

# Optional flags: --keep-hard-limits (unguarded M8/M9) | --no-hard-limits ($21=0)

# Dry-run without Arduino Mega
python pi/test_gripper.py --dry-run
```

Interactive commands at `gripper> `:
- `close` / `c` / `1` — close gripper (`M8` -> `D8 HIGH / 5V`, or `M9` with `--invert`)
- `open` / `o` / `0` — open gripper (`M9` -> `D8 LOW / 0V`, or `M8` with `--invert`)
- `toggle` / `t` — toggle between open and closed
- `cycle [count] [delay]` — run `count` close/open cycles (defaults: `1` cycle, `1.0 s` delay)
- `m8` / `m9` — send raw `M8` (`5V`) or `M9` (`0V`) directly (still guarded by default)
- `status` / `s` / `?` — read current GRBL state, verified `D8` level, and gripper state
- `dwell <seconds>` — set post-actuation dwell time (default `0.25 s`)
- `unlock` / `reset` / `$$` — send GRBL `$X` unlock, `Ctrl-X` soft reset, or print `$$` settings
- `quit` — safely de-energize `D8` (`M9` under guard), close serial port, and exit

### Step 4: Test Pick-and-Place Without a Camera (`pi/test_manual_pick_place.py`)
Type object coordinates in place of the camera while running the exact same main-controller logic (disorganized-zone filtering, nearest-to-origin priority, GRBL `G1 ... F600` moves, guarded `M8`/`M9` gripper actuation, and drop-grid placement):

```bash
# Real hardware (requires pi/axis_calibration.json & pi/gantry_position.json, or pass --allow-uncalibrated)
python pi/test_manual_pick_place.py --port COM3

# Optional flags: --invert-gripper | --placeholder-gripper | --invert-limits | --no-hard-limits

# Dry-run without Arduino Mega
python pi/test_manual_pick_place.py --dry-run --allow-uncalibrated
```

Interactive commands at `camera> `:
- `<x> <y> [z]` (e.g. `25 30` or `75 120 10`) — queue a simulated RED object detection (`z` defaults to `10 mm`)
- `run` (or `go`) — process all queued objects through the main controller flow
- `pick <x> <y> [z]` — immediately pick and place one typed object
- `list` / `clear` / `reset-grid` — inspect queue, clear queue, or reset drop grid to `(180, 280, 10)`
- `park` / `grip <close|open|toggle|status>` / `pos` — move to scan park position, test gripper, or query GRBL position
- `quit` — safely release gripper, close serial port, and exit

### Step 5: Test Camera Vision, Colors & Lighting (`pi/test_camera_vision.py`)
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

### Step 6: Calibrate the Fixed Overhead Camera (`pi/calibrate_camera.py`)
Once axes are calibrated (`pi/axis_calibration.json`) and the fixed camera is mounted above the bed, run the 4-corner homography calibration tool:

```bash
python pi/calibrate_camera.py --camera 2
```

Click the 4 workspace corners in order using the calibrated `(x_min, y_min) -> (x_max, y_min) -> (x_max, y_max) -> (x_min, y_max)` limits from `pi/axis_calibration.json` (pass `--allow-uncalibrated` only for uncalibrated `200 x 300 mm` testing), then press `Enter` or `Space` to save `pi/calibration.json`.

### Step 7: Run the Full Main Controller (`pi/main.py`)
`pi/main.py` requires `pi/axis_calibration.json` and `pi/gantry_position.json` so it always remembers its position across power cycles (unless `--allow-uncalibrated` is passed for hardware-free simulation). If any limit switch triggers during startup or autonomous motion, it immediately halts GRBL, saves the stopped coordinates to `pi/gantry_position.json`, and opens an `intervention> ` prompt (`pos`, `backoff <axis> <mm>`, `unlock`, `resume`, `abort`) waiting for manual intervention.

```bash
# 1. Hardware-free test with simulated OpenCV workspace image (uncalibrated demo)
python pi/main.py --dry-run --simulate-camera --allow-uncalibrated

# 2. Live fixed camera + Arduino Mega (uses pi/axis_calibration.json & pi/gantry_position.json)
python pi/main.py --port COM3 --camera 0 --show-preview

# 3. Optional one-time GRBL EEPROM speed & travel setup ($110-$112=600, $130-$132=calibrated max)
python pi/main.py --port COM3 --camera 0 --configure-grbl
```

Useful `pi/main.py` flags:
- `--home` — run GRBL `$H` homing on startup (when limit switches are installed)
- `--unlock` — send GRBL `$X` unlock on startup
- `--rescan` — re-capture a fresh camera frame after each pick-and-place (removes objects with the physical gripper)
- `--invert-gripper` — swap `M8`/`M9` mapping (use `M9` to close and `M8` to open, e.g. for active-LOW relays)
- `--placeholder-gripper` — log `GRIPPER CLOSE` / `GRIPPER OPEN` without sending `M8`/`M9` commands to GRBL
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
