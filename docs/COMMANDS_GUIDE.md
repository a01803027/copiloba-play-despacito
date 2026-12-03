# CV-DAW — Complete Commands & Modes Reference Guide (macOS & STM32MP257F-DK)

All commands below assume you run from the repository root (`~/workspace/copiloba-play-despacito` on macOS, or `~/cv-daw` on the **STM32MP257F-DK**).
- On **macOS**, use `.venv-mac/bin/python` (or run `source .venv-mac/bin/activate` once per terminal).
- On **STM32MP257F-DK**, use `python3` (see [Section 1](#1-full-system-with-gtk3-interface-interfazpy--macos--stm32mp257f-dk) and [Section 8](#8-stm32mp257f-dk-embedded-board-commands)).

---

## 1. Full System With GTK3 Interface (`interfaz.py` — macOS & STM32MP257F-DK)

[interfaz/interfaz.py](../interfaz/interfaz.py) launches the full-screen interactive UI (**Baile**, **Fiesta**, **Instrumento**, **Extremidades**) backed by a single persistent headless `composer.app --no-window --ui-ipc --launch-engine` process (instant mode switching, zero camera preview overhead, NPU sleeps automatically on menu screens). Press **`Esc`** to quit cleanly.

### 1.1 STM32MP257F-DK (Board — Recommended Launcher)
Uses Core 0 (`taskset -c 0`) for GTK3 + YOLOv8n-Pose NPU + raw `YUY2` `/dev/video7` capture, Core 1 (`SCHED_FIFO 90`) for the C++20 ALSA engine, and `Playera_LED_ESP32` over BLE:

```bash
# 1. Default full system on HDMI screen speaker + BLE LED strip (Playera_LED_ESP32):
./scripts/run_stm32_ui.sh

# 2. Same setup WITHOUT the BLE LED strip:
./scripts/run_stm32_ui.sh --wearable off

# 3. Same setup using a Bluetooth A2DP speaker instead of HDMI:
./scripts/run_stm32_ui.sh --alsa-device default --period-frames 256 --alsa-periods 4

# 4. Ultra-low-latency HDMI wired audio (128-frame ALSA period):
./scripts/run_stm32_ui.sh --alsa-device plughw:0,0 --period-frames 128 --alsa-periods 3

# 5. If HDMI audio is routed through PipeWire (check `wpctl status`), raise volume & use `default`:
PIPEWIRE_RUNTIME_DIR=/run/user/0 wpctl set-volume @DEFAULT_AUDIO_SINK@ 0.85
./scripts/run_stm32_ui.sh --alsa-device default --period-frames 128 --alsa-periods 3

# 6. Test the full UI + audio without a camera plugged in (synthetic motion):
python3 interfaz/interfaz.py --mode mock --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3
```

### 1.2 macOS (Apple Silicon / Dev Laptop)
One-time GTK3 prerequisite on macOS (if `import gi` fails inside `.venv-mac`):
```bash
brew install gtk+3 pygobject3
.venv-mac/bin/pip install PyGObject
```

Launch the full GTK3 interface + MediaPipe Pose + CoreAudio DSP on macOS:
```bash
# 1. Full interactive UI with built-in webcam + CoreAudio:
.venv-mac/bin/python interfaz/interfaz.py

# 2. Full UI + synced BLE LED strip (Playera_LED_ESP32):
.venv-mac/bin/python interfaz/interfaz.py --wearable ble

# 3. Full UI using a specific OpenCV camera index (e.g. external USB webcam):
.venv-mac/bin/python interfaz/interfaz.py --camera 1

# 4. Full UI in synthetic mock mode (test menus & audio without webcam):
.venv-mac/bin/python interfaz/interfaz.py --mode mock

# 5. Full UI with custom dance moves enabled for Baile mode:
.venv-mac/bin/python interfaz/interfaz.py --dtw-dir datasets/moves
```

*(Note: Any extra arguments passed to `interfaz/interfaz.py` are forwarded straight to the persistent `composer.app` backend!)*

---

## 2. Direct CLI Modes & Musical Styles (`composer.app`)

Use these when you want the OpenCV camera/HUD preview window (macOS or STM32 with screen) or want to test a single mode directly from the terminal.

### Quick-Start Cheat Sheet (macOS)
```bash
# Default Live Full-Body Band (Lo-Fi):
.venv-mac/bin/python -m composer.app --mode camera --style lofi --launch-engine

# Acoustic Unplugged Band (Studio Grand Piano + Nylon Guitar + Upright Bass):
.venv-mac/bin/python -m composer.app --mode camera --style unplugged --launch-engine

# Mode A — 4-Limb Band (Assign an instrument to each arm & leg):
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets nylon_guitar,electric_guitar,marimba,drums --launch-engine

# Mode B — Physical 6-String Air Guitar:
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --style unplugged --launch-engine

# Song Remix Mode (Built-in 4-stem demo pack):
.venv-mac/bin/python -m composer.remix_prep --demo songs/sunset_groove
.venv-mac/bin/python -m composer.app --mode camera --song songs/sunset_groove --launch-engine

# Record a 30-Second Live Diagnostic Session (WAV + JSONL + Markdown Report):
.venv-mac/bin/python -m composer.app --mode camera --style lofi --launch-engine --diagnose 30
```

### 2.1 Mode D — Full-Body Band Conductor (`--play-mode band` — Default)
Your whole body conducts an interactive band (legs/hips drive rhythm & bass; arms/torso/shoulders/head sculpt chords, melodies, harmonies & studio FX).

```bash
# Choose any of the five available styles (macOS):
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style lofi --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style latin --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style synthwave --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style dnb --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style unplugged --launch-engine

# Full-Body Band + Custom Dance Move Recognition (DTW templates and/or trained TCN):
.venv-mac/bin/python -m composer.app --mode camera --style lofi --dtw-dir datasets/moves --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --style lofi --tcn-model models/dance_tcn.npz --launch-engine
```

### 2.2 Mode A — 4-Limb Instrument Mapper (`--play-mode limbs`)
Assigns independent instruments to **`Left Arm, Right Arm, Left Leg, Right Leg`** with automatic harmonic scale locking and duet voicings.

**Available Instrument IDs for `--limb-presets L_ARM,R_ARM,L_LEG,R_LEG`:**
`nylon_guitar` · `electric_guitar` · `rhodes` · `marimba` · `synth` · `drums`

Rigs are `guitars`, `keys`, `acoustic` and `full_drum_perc`.

```bash
# Launch with a named 4-limb rig (macOS):
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets guitars --style unplugged --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets keys --style unplugged --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets acoustic --style latin --launch-engine

# Launch with your own custom 4-limb combination (Left Arm, Right Arm, Left Leg, Right Leg):
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets nylon_guitar,electric_guitar,marimba,drums --launch-engine
```

### 2.3 Mode B — Hero "Air Instrument" Mode (`--play-mode air`)
Turns your entire body into one physical instrument (`guitar`, `piano`, or `drums`).

```bash
# 6-String Air Guitar (Left hand = chord neck, Right hand = 6-string strum, Lean = tube crunch/bend, Feet = kick/hat):
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --style unplugged --launch-engine

# Concert Grand Air Piano (both hands share a chromatic keyboard; squat = sustain):
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument piano --style unplugged --launch-engine

# Spatial Air Drum Kit (three heights per arm and two foot pedals):
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument drums --launch-engine
```

### 2.4 Mode E — Multi-Person Ensemble / Fiesta (`--play-mode ensemble`)
Supports 1–4 people simultaneously (`congas`, `guitar`, `piano`, `drums` without duplicate instruments). Works with MediaPipe multipose on macOS and YOLOv8n-Pose (`max_poses=4`) on STM32MP257F-DK!

```bash
# macOS (1-4 people):
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-players 4 --launch-engine

# Custom slot assignments:
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-instruments guitar,drums,congas,piano --launch-engine
```

### 2.5 Song Playback & Body DJ Remixing (`--song`)
```bash
# Generate the built-in 4-stem demo pack (or pass any .wav/.mp3 directly to --song):
.venv-mac/bin/python -m composer.remix_prep --demo songs/sunset_groove
.venv-mac/bin/python -m composer.app --mode camera --play-mode remix --song songs/sunset_groove --launch-engine
```


## 3. Live Keyboard Shortcuts (While Window Is Focused)

### Main Studio Window (`composer.app`)
| Key | Effect |
| :---: | :--- |
| **1–5** | Select the current style |
| **`N` / `]`** or **`P` / `[`** | Cycle Next / Previous musical style |
| **`M`** | Cycle **Play Mode**: `FULL-BODY BAND` $\rightarrow$ `4-LIMB MAPPER` $\rightarrow$ `AIR INSTRUMENT` |
| **`I`** | Cycle sub-instrument: swaps **Air Instrument** (`Guitar → Piano → Drums`) in `air` mode, **4-Limb Rig** in `limbs` mode, or **Style** in `band` mode |
| **`Z` / `X` / `C` / `V`** | Cycle individual instrument on **Left Arm (`Z`)**, **Right Arm (`X`)**, **Left Leg (`C`)**, **Right Leg (`V`)** *(auto-switches to `limbs` mode)* |
| **`Space` / `B`** | Toggle backing drum beat ON / OFF |
| **`T`** | Lock / unlock automatic body BPM sync |
| **`q`** | Quit cleanly |

### Moves Lab Window (`composer.moves.lab`)
| Key | Effect |
| :---: | :--- |
| **`Space` / `m`** | Mark an attempted move timestamp in `--diagnose` logs |
| **`u` / `Backspace`** | *(During `--record-move`)* **Undo & delete** the last flopped clip immediately |
| **`r`** | Reset recognizer state & move counters |
| **`q`** | Quit & print session summary |

---

## 4. Diagnostics, Flight Recorder & Offline Testing

```bash
# 1. Live Audio + Vision Flight Recorder (saves .wav + .jsonl + _report.md in artifacts/):
.venv-mac/bin/python -m composer.app --mode camera --style lofi --launch-engine --diagnose 30
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --style unplugged --launch-engine --diagnose 30

# 2. Re-analyze any previously recorded diagnostic JSONL (+ WAV) into a fresh report:
.venv-mac/bin/python -m composer.diagnose artifacts/diag_lofi_<timestamp>.jsonl

# 3. Pre-recorded Video File Input (instead of live webcam):
.venv-mac/bin/python -m composer.app --mode video --video path/to/dance.mp4 --style lofi --launch-engine

# 4. Headless / No-Camera Synthetic Mock Run (renders offline WAV without speakers or webcam):
.venv-mac/bin/python -m composer.app --mode mock --style unplugged --launch-engine --offline-audio --no-window --record artifacts/mock_preview.wav --seconds 15
```

---

## 5. Moves Lab & Custom Dance Move Recording (`composer.moves.lab`)

Zero-audio workbench for testing kinematics, recording custom dance moves, auditing datasets, and diagnosing recognition thresholds.

```bash
# 1. Live Moves Lab (Tier 1 moves only):
.venv-mac/bin/python -m composer.moves.lab

# 2. Live Moves Lab with Few-Shot DTW Templates and/or Trained TCN Model:
.venv-mac/bin/python -m composer.moves.lab --dtw-dir datasets/moves
.venv-mac/bin/python -m composer.moves.lab --tcn-model models/dance_tcn.npz
.venv-mac/bin/python -m composer.moves.lab --dtw-dir datasets/moves --threshold 0.45

# 3. Record a New Custom Dance Move (press [u] anytime to undo/delete a bad take!):
.venv-mac/bin/python -m composer.moves.lab --record-move quadradinho --clips 12 --clip-seconds 1.5 --countdown 2.0

# 4. Record Idle / Casual Negative Clips (recommended so TCN learns what is NOT a custom move):
.venv-mac/bin/python -m composer.moves.lab --record-move idle_random --clips 12 --clip-seconds 1.5

# 5. Audit All Recorded Move Clips (duration, 2D visibility, and class separability):
.venv-mac/bin/python -m composer.moves.lab --audit-dataset

# 6. Record a Moves Lab Diagnostic Flight Report (press [Space]/[m] when attempting a move):
.venv-mac/bin/python -m composer.moves.lab --dtw-dir datasets/moves --diagnose 25

# 7. Replay an Old Diagnostic JSONL Through the Current Recognizer Pipeline Offline:
.venv-mac/bin/python -m composer.moves.lab --replay artifacts/diag_lofi_<timestamp>.jsonl --dtw-dir datasets/moves
```

---

## 6. Custom Dance Neural Network Training (`ml/train_move_net.py`)

Trains the 1D-TCN on `datasets/moves/<label>/*.npz` and exports a `< 100 KB` pure-NumPy runtime `.npz` (auto-loaded by `composer.app` and `composer.moves.lab`) plus optional INT8 `.tflite` for the STM32 NPU.

```bash
# Train & export pure-NumPy runtime model (auto-loaded from models/dance_tcn.npz):
.venv-mac/bin/python ml/train_move_net.py --data datasets/moves --out models/dance_tcn.npz

# Train & also export full-integer INT8 quantized TFLite for STM32MP257F-DK NPU:
.venv-mac/bin/python ml/train_move_net.py \
  --data datasets/moves \
  --out models/dance_tcn.npz \
  --export-tflite-int8 models/dance_tcn_int8.tflite \
  --epochs 35

# Self-test training pipeline on synthetic clips without touching datasets/:
.venv-mac/bin/python ml/train_move_net.py --demo-synthetic --epochs 14 --out /tmp/demo_tcn.npz
```

---

## 7. Wearable ESP32 WS2812 300-LED (5 m) Shirt Commands (`composer.wearable`)

Works over **BLE Low Energy (`Playera_LED_ESP32`, MAC `38:18:2B:8A:F6:AA`, NUS RX `6e400002-b5a3-f393-e0a9-e50e24dcca9e`)** or **USB Serial (`115200` baud)** for the full **5 m / 300-LED WS2812** strip (`Waist -> Right Arm -> Chest -> Left Arm -> Lower Left Armpit`). *(Safety reminder: disconnect the 5V power bank wire before plugging ESP32 into PC USB.)*

```bash
# 1. Turn ON all 300 LEDs end-to-end (verify full strip & 1.6A power bank scaling):
.venv-mac/bin/python -m composer.wearable.cli --mode ble --protocol full --all-on

# 2. Turn OFF all 300 LEDs immediately:
.venv-mac/bin/python -m composer.wearable.cli --mode ble --protocol full --off

# 3. Interactive 300-LED Segment Calibration Wizard (walk white beacon, mark boundaries, save segments.json):
.venv-mac/bin/python -m composer.wearable.cli --mode ble --protocol full --calibrate

# 4. Preview manual 5-zone lengths (Waist,RightArm,Chest,LeftArm,Tail = Yellow/Blue/Green/Red/Purple):
.venv-mac/bin/python -m composer.wearable.cli --mode ble --protocol full --leds 15,115,35,115,20 --show-segments

# 5. Standalone 124-BPM Beat-Pulse Showcase (swap `.venv-mac/bin/python` -> `python3` on STM32):
.venv-mac/bin/python -m composer.wearable.cli --mode ble --protocol full --demo

# 6. Bench Test over USB Serial Cable (Arduino Serial Monitor or CLI):
.venv-mac/bin/python -m composer.wearable.cli --mode serial --port /dev/cu.usbserial-0001 --calibrate

# 7. Run Full GTK3 Interface + Synced BLE LED Strip (auto-loads saved composer/wearable/segments.json):
#    Use `--wearable-mode hybrid` for Chest = music rhythm + Arms = limb height + move FX!
.venv-mac/bin/python interfaz/interfaz.py --wearable ble --wearable-protocol full --wearable-mode hybrid  # macOS
./scripts/run_stm32_ui.sh --wearable-protocol full --wearable-mode hybrid                                 # STM32MP257F-DK
```

---

## 8. STM32MP257F-DK Embedded Board Commands

Full setup details live in [docs/STM32MP257F_DK.md](STM32MP257F_DK.md). All commands run from `cd ~/cv-daw` on the board.

### 8.1 Full GTK3 Interface Launcher (Recommended on STM32MP257F-DK)
```bash
# HDMI screen audio (lowest latency) + BLE LED strip + NPU YOLOv8n-Pose + raw YUY2 /dev/video7:
./scripts/run_stm32_ui.sh

# Bluetooth speaker audio instead of HDMI:
./scripts/run_stm32_ui.sh --alsa-device default --period-frames 256 --alsa-periods 4

# Without BLE LED strip:
./scripts/run_stm32_ui.sh --wearable off
```

### 8.2 Direct Headless CLI Modes on STM32MP257F-DK (Without GTK3 UI)
*(Replace `--alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3` with `--alsa-device default --period-frames 256 --alsa-periods 4` for Bluetooth speakers, or drop `--no-window` if you want the OpenCV HUD.)*

```bash
# Reusable camera + NPU flags for direct CLI tests:
CAM='v4l2src device=/dev/video7 ! video/x-raw,format=YUY2,width=320,height=240,framerate=30/1 ! videoconvert ! video/x-raw,format=BGR ! queue max-size-buffers=1 leaky=downstream ! appsink drop=true max-buffers=1 sync=false'
MODEL='/usr/local/x-linux-ai/pose-estimation/models/yolov8n_pose/yolov8n_256_quant_pt_uf_pose_coco-st.nb'

# Band Mode (styles: lofi, latin, synthwave, dnb, unplugged):
python3 -m composer.app --launch-engine --play-mode band --style latin \
  --pose-backend stai-npu --npu-model "$MODEL" --gstreamer "$CAM" \
  --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3 --wearable ble --no-window

# Air Guitar / Air Piano / Air Drums:
python3 -m composer.app --launch-engine --play-mode air --air-instrument guitar \
  --pose-backend stai-npu --npu-model "$MODEL" --gstreamer "$CAM" \
  --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3 --wearable ble --no-window

# 4-Limb Mode (L_ARM,R_ARM,L_LEG,R_LEG):
python3 -m composer.app --launch-engine --play-mode limbs --limb-presets nylon_guitar,electric_guitar,rhodes,drums \
  --pose-backend stai-npu --npu-model "$MODEL" --gstreamer "$CAM" \
  --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3 --wearable ble --no-window

# Multi-Person Fiesta / Ensemble Mode on NPU (up to 4 players):
python3 -m composer.app --launch-engine --play-mode ensemble --ensemble-players 4 \
  --pose-backend stai-npu --npu-model "$MODEL" --gstreamer "$CAM" \
  --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3 --wearable ble --no-window

# Song Remix Mode (generate demo pack once on board):
python3 -m composer.remix_prep --demo songs/sunset_groove
python3 -m composer.app --launch-engine --play-mode remix --song songs/sunset_groove --no-stretch-stems \
  --pose-backend stai-npu --npu-model "$MODEL" --gstreamer "$CAM" \
  --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3 --wearable ble --no-window
```

### 8.3 Build, Audio & NPU Diagnostics on STM32MP257F-DK
```bash
# Cross-compile (with OpenSTLinux SDK sourced) or native-compile C++20 engine for Cortex-A35:
./scripts/build_stm32mp257.sh realtime/build

# Benchmark Cortex-A35 DSP callback headroom offline (no speaker needed):
./realtime/build/cv-daw-engine --offline 2000 --demo --profile

# Test ALSA HDMI audio output directly for 8 seconds:
./realtime/build/cv-daw-engine --demo --seconds 8 --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3

# Run Moves Lab using VeriSilicon NPU + GStreamer V4L2 camera:
python3 -m composer.moves.lab --pose-backend stai-npu --npu-model "$MODEL" --gstreamer "$CAM"
```

---

## 9. Build & Automated Test Commands (macOS Dev)

```bash
# Compile C++20 Real-Time Audio Engine & Shared-Memory IPC Library:
/opt/homebrew/bin/cmake -S realtime -B realtime/build-mac -DCMAKE_BUILD_TYPE=Release
/opt/homebrew/bin/cmake --build realtime/build-mac --parallel 4

# Run Full C++20 RT/IPC + Python Test Suite via CTest (6/6 suites):
/opt/homebrew/bin/ctest --test-dir realtime/build-mac --output-on-failure

# Run All Python Unit Tests Directly:
MPLCONFIGDIR=/tmp/mplcache .venv-mac/bin/python -m unittest discover -s tests -v
```

---

## 10. Complete `composer.app` CLI Flags Summary

| Flag | Values / Default | Description |
| :--- | :--- | :--- |
| `--mode` | `camera` *(default)*, `video`, `mock` | Input source (`camera`, `--video file.mp4`, or synthetic `mock`) |
| `--style` / `--genre` | `lofi` (default), `latin`, `synthwave`, `dnb`, `unplugged` | Musical style |
| `--play-mode` | `band` *(default)*, `limbs`, `air`, `remix`, `ensemble` | Mode D (`band`), Mode A (`limbs`), Mode B (`air`), Song Remix (`remix`), or 1–4 player Fiesta (`ensemble`) |
| `--song` | path (`None`) | 4-stem Song Pack folder or `.wav`/`.mp3` file for live remixing |
| `--no-stretch-stems` / `--fast-split` | flags (`False`) | Lock song stems to native BPM / use fast pure-NumPy 4-stem split |
| `--limb-presets` | `L_ARM,R_ARM,L_LEG,R_LEG` or rig key | Custom 4-limb instruments (`nylon_guitar`, `electric_guitar`, `rhodes`, `marimba`, `synth`, `drums`) |
| `--air-instrument` | `guitar` *(default)*, `piano`, `drums` | Hero instrument for `--play-mode air` |
| `--ui-ipc` | flag (`False`) | Persistent headless JSON-lines control over `stdin` (used automatically by `interfaz/interfaz.py`) |
| `--launch-engine` | flag (`False`) | Automatically start & stop the C++20 `cv-daw-engine` process |
| `--camera` | int (`None`) | Explicit OpenCV camera index override |
| `--gstreamer` | pipeline str (`None`) | GStreamer capture pipeline (e.g. STM32 CSI/V4L2) |
| `--pose-backend` | `auto` *(default)*, `mediapipe`, `stai-npu`, `movenet-tflite` | Pose estimation runtime |
| `--pose-model` | `lite` *(default)*, `full` | MediaPipe Pose model variant (`lite` = fastest FPS) |
| `--inference-width` | int (`320`) | Pose resize width in pixels (`0` = native camera resolution) |
| `--npu-model` | path (`None`) | Explicit `.nb` / `.tflite` MoveNet path for NPU/TFLite |
| `--tcn-model` | path (`None`) | Pure-NumPy Tier 2 TCN `.npz` (auto-loads `models/dance_tcn.npz` if present) |
| `--dtw-dir` | path (`None`) | Folder of recorded `.npz` clips for few-shot Tier 2 DTW matching |
| `--tempo-lock` | flag (`False`) | Lock BPM instead of auto-syncing to body tempo |
| `--no-mirror` | flag (`False`) | Disable horizontal selfie mirror on camera preview |
| `--no-window` | flag (`False`) | Run headless without OpenCV GUI window |
| `--diagnose` | seconds (`15.0` if flag given) | Record synchronized `.wav` + `.jsonl` + `_report.md` in `artifacts/` |
| `--diagnose-dir` | path (`artifacts/`) | Output directory for `--diagnose` |
| `--offline-audio` | flag (`False`) | Render DSP offline without opening CoreAudio/ALSA hardware |
| `--record` | `.wav` path (`None`) | Save offline rendered WAV (requires `--offline-audio --launch-engine`) |
| `--seconds` | float (`0` = unlimited) | Auto-stop after N seconds |
| `--alsa-device` | str (`None`) | Linux/STM32 ALSA playback device (e.g. `default`, `plughw:0,0`) |
| `--period-frames` | int (`128` / `256`) | Audio callback period size (multiple of `128`) |
| `--alsa-periods` | int (`2..8`) | ALSA ring buffer period count |
| `--audio-cpu` / `--fifo-priority` / `--mlock` | Linux RT flags | Pin ALSA audio thread CPU (e.g. `1`), `SCHED_FIFO` priority (`90`), and `mlockall` |
| `--strict-alsa` / `--strict-rt` | flags (`False`) | Enforce exclusive hardware ALSA / mandatory `SCHED_FIFO` & `mlockall` |
| `--wearable` | `off` *(default)*, `ble`, `serial`, `mock` | Stream music- & move-synced commands to the ESP32 WS2812B LED Strip |
| `--wearable-protocol` | `lr` *(default)*, `full` | `lr` = `L0..24`/`R0..24`/`OFF` (current ESP32 firmware), `full` = `S...`/`FX...`/`CFG` |
| `--wearable-mode` | `music` *(default)*, `limb`, `hybrid` | `music` = whole strip pulses to beat; `limb` = arm heights; `hybrid` = **chest pulses to music rhythm + arms track limb heights** |
| `--wearable-leds` | `L,C,R` (`25,10,25`) | LED counts for `Left Arm, Chest, Right Arm` |
| `--wearable-name` / `--wearable-addr` | `Playera_LED_ESP32` / `38:18:2B:8A:F6:AA` | Target BLE peripheral name or explicit MAC/UUID |
| `--wearable-port` | str (`None`) | Serial port when `--wearable serial` |
| `--wearable-no-reverse-left` | flag (`False`) | Disable shoulder$\rightarrow$wrist indexing inversion on left arm |
