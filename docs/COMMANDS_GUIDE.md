# CV-DAW — Complete Commands & Modes Reference Guide

All commands below assume you run from the project root (`/Users/yucateco/workspace/copiloba-play-despacito`).
- On **macOS**, either run `source .venv-mac/bin/activate` once per terminal (and replace `.venv-mac/bin/python` with `python`), or copy-paste the `.venv-mac/bin/python ...` commands directly.
- On **STM32MP257F-DK**, replace `.venv-mac/bin/python` with `python3` (see [Section 8](#8-stm32mp257f-dk-embedded-board-commands)).

---

## 1. Quick-Start Cheat Sheet (Most Used Commands)

```bash
# Default Live Full-Body Band (Melodic House):
.venv-mac/bin/python -m composer.app --mode camera --style house --launch-engine

# Acoustic Unplugged Band (Studio Grand Piano + Nylon Guitar + Upright Bass):
.venv-mac/bin/python -m composer.app --mode camera --style unplugged --launch-engine

# Live Funk & Rock Band (Steel Guitar + Electric Tube Guitar + Slap Bass + Studio Drums):
.venv-mac/bin/python -m composer.app --mode camera --style funk_band --launch-engine

# Mode A — 4-Limb Band (Assign an instrument to each arm & leg):
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets piano,electric_guitar,electric_bass,drums --launch-engine

# Mode B — Physical 6-String Air Guitar:
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --style funk_band --launch-engine

# Christmas Sleigh Bells & Celesta Easter Egg:
.venv-mac/bin/python -m composer.app --mode camera --style unplugged --christmas --launch-engine

# Record a 30-Second Live Diagnostic Session (WAV + JSONL + Markdown Report):
.venv-mac/bin/python -m composer.app --mode camera --style house --launch-engine --diagnose 30
```

---

## 2. Play Modes, Musical Styles & Instruments (`composer.app`)

### 2.1 Mode D — Full-Body Band Conductor (`--play-mode band` — Default)
Your whole body conducts an interactive band (legs/hips drive rhythm & bass; arms/torso/shoulders/head sculpt chords, melodies, harmonies & studio FX).

```bash
# Choose any of the 8 built-in electronic, acoustic, and live-band styles:
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style ambient --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style house --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style lofi --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style latin --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style synthwave --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style dnb --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style unplugged --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style funk_band --launch-engine

# Full-Body Band + Custom Dance Move Recognition (DTW templates and/or trained TCN):
.venv-mac/bin/python -m composer.app --mode camera --style house --dtw-dir datasets/moves --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --style house --tcn-model models/dance_tcn.npz --launch-engine
```

### 2.2 Mode A — 4-Limb Instrument Mapper (`--play-mode limbs`)
Assigns independent instruments to **`Left Arm, Right Arm, Left Leg, Right Leg`** with automatic harmonic scale locking and duet voicings.

**Available Instrument IDs for `--limb-presets L_ARM,R_ARM,L_LEG,R_LEG`:**
`piano` · `nylon_guitar` · `steel_guitar` · `electric_guitar` · `electric_bass` · `upright_bass` · `drums` · `latin_perc` · `rhodes` · `synth` · `christmas_bells`

**Curated Rig Shortcuts for `--limb-presets`:**
- `rock_funk_band` $\rightarrow$ `steel_guitar,electric_guitar,electric_bass,drums`
- `piano_jazz_trio` $\rightarrow$ `piano,piano,upright_bass,drums`
- `acoustic_fiesta` $\rightarrow$ `nylon_guitar,piano,latin_perc,electric_bass`
- `full_drum_perc` $\rightarrow$ `latin_perc,drums,drums,drums`

```bash
# Launch with a named 4-limb rig:
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets rock_funk_band --style funk_band --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets piano_jazz_trio --style unplugged --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets acoustic_fiesta --style latin --launch-engine

# Launch with your own custom 4-limb combination (Left Arm, Right Arm, Left Leg, Right Leg):
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets nylon_guitar,electric_guitar,upright_bass,latin_perc --launch-engine
```

### 2.3 Mode B — Hero "Air Instrument" Mode (`--play-mode air`)
Turns your entire body into one physical instrument (`guitar`, `piano`, or `drums`).

```bash
# 6-String Air Guitar (Left hand = chord neck, Right hand = 6-string strum, Lean = tube crunch/bend, Feet = kick/hat):
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --style funk_band --launch-engine

# Concert Grand Air Piano (Left hand = bass/5th shells, Right hand = 2-octave keys, Squat = sustain pedal):
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument piano --style unplugged --launch-engine

# Spatial Air Drum Kit (6 virtual upper-body drum/cymbal pads + 2 foot pedals):
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument drums --launch-engine
```

### 2.4 Christmas Bell Easter Egg (`--christmas` or Live `[J]` Key)
Works on top of **any** mode (`band`, `limbs`, or `air`): adds beat-locked Sleigh Jingle Bells, Celesta chimes, festive burst hooks, and falling snow on the HUD.

```bash
.venv-mac/bin/python -m composer.app --mode camera --style unplugged --christmas --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument piano --christmas --launch-engine
```

---

## 3. Live Keyboard Shortcuts (While Window Is Focused)

### Main Studio Window (`composer.app`)
| Key | Effect |
| :---: | :--- |
| **`1` – `8`** | Switch directly to Style `1..8` (`1` Ambient, `2` House, `3` Lo-Fi, `4` Latin, `5` Synthwave, `6` DnB, `7` Unplugged, `8` Funk Band) |
| **`N` / `]`** or **`P` / `[`** | Cycle Next / Previous musical style |
| **`M`** | Cycle **Play Mode**: `FULL-BODY BAND` $\rightarrow$ `4-LIMB MAPPER` $\rightarrow$ `AIR INSTRUMENT` |
| **`I`** | Cycle sub-instrument: swaps **Air Instrument** (`Guitar → Piano → Drums`) in `air` mode, **4-Limb Rig** in `limbs` mode, or **Style** in `band` mode |
| **`Z` / `X` / `C` / `V`** | Cycle individual instrument on **Left Arm (`Z`)**, **Right Arm (`X`)**, **Left Leg (`C`)**, **Right Leg (`V`)** *(auto-switches to `limbs` mode)* |
| **`J`** | Toggle **Christmas Bell Easter Egg** ON / OFF |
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
.venv-mac/bin/python -m composer.app --mode camera --style house --launch-engine --diagnose 30
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --style funk_band --launch-engine --diagnose 30

# 2. Re-analyze any previously recorded diagnostic JSONL (+ WAV) into a fresh report:
.venv-mac/bin/python -m composer.diagnose artifacts/diag_house_<timestamp>.jsonl

# 3. Pre-recorded Video File Input (instead of live webcam):
.venv-mac/bin/python -m composer.app --mode video --video path/to/dance.mp4 --style house --launch-engine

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
.venv-mac/bin/python -m composer.moves.lab --replay artifacts/diag_house_<timestamp>.jsonl --dtw-dir datasets/moves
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

## 7. Wearable ESP32 WS2812B LED Shirt Commands (`composer.wearable`)

Works over **BLE Low Energy (`CV-DAW-SHIRT`)** or **USB Serial (`115200` baud)**. *(Safety reminder: disconnect the 5V power bank wire before plugging ESP32 into PC USB.)*

```bash
# 1. Segment Calibration Pattern (Red = Left Arm, Green = Chest, Blue = Right Arm):
.venv-mac/bin/python -m composer.wearable.cli --mode ble --leds 25,10,25 --test-segments

# 2. Standalone 15-Second 124-BPM Music + Move FX Showcase on the Shirt:
.venv-mac/bin/python -m composer.wearable.cli --mode ble --leds 25,10,25 --demo

# 3. Turn All Shirt LEDs Off Cleanly:
.venv-mac/bin/python -m composer.wearable.cli --mode ble --off

# 4. Bench Test on Protoboard via USB Serial Cable:
.venv-mac/bin/python -m composer.wearable.cli --mode serial --port /dev/cu.usbserial-0001 --demo

# 5. Run Full Live CV-DAW Instrument + Synced BLE LED Shirt:
.venv-mac/bin/python -m composer.app --mode camera --style house --launch-engine --wearable ble --wearable-leds 25,10,25

# 6. Test Moves Lab Directly With the BLE LED Shirt (Zero Audio):
.venv-mac/bin/python -m composer.moves.lab --dtw-dir datasets/moves --wearable ble --wearable-leds 25,10,25
```

---

## 8. STM32MP257F-DK Embedded Board Commands

Full setup details live in [docs/STM32MP257F_DK.md](STM32MP257F_DK.md).

```bash
# Cross-compile (with OpenSTLinux SDK sourced) or native-compile C++20 engine for Cortex-A35:
./scripts/build_stm32mp257.sh realtime/build

# Benchmark Cortex-A35 DSP callback headroom offline (no speaker needed):
./realtime/build/cv-daw-engine --offline 2000 --demo --profile

# Test ALSA audio output for 8 seconds:
./realtime/build/cv-daw-engine --demo --seconds 8 --alsa-device plughw:0,0 --period-frames 256 --alsa-periods 3

# Run Moves Lab using VeriSilicon NPU MoveNet INT8 + GStreamer V4L2 camera:
python3 -m composer.moves.lab \
  --pose-backend stai-npu \
  --gstreamer "v4l2src device=/dev/video0 ! video/x-raw,width=640,height=480,framerate=30/1 ! videoconvert ! appsink drop=true max-buffers=1"

# Run Full Headless CV-DAW + NPU Pose + ALSA Audio + BLE LED Shirt on STM32MP257F-DK:
python3 -m composer.app \
  --mode camera \
  --pose-backend stai-npu \
  --gstreamer "v4l2src device=/dev/video0 ! video/x-raw,width=640,height=480,framerate=30/1 ! videoconvert ! appsink drop=true max-buffers=1" \
  --style unplugged \
  --play-mode band \
  --launch-engine \
  --alsa-device plughw:0,0 \
  --period-frames 256 \
  --alsa-periods 3 \
  --wearable ble \
  --wearable-leds 25,10,25 \
  --no-window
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
| `--style` / `--genre` | `ambient`, `house` *(default)*, `lofi`, `latin`, `synthwave`, `dnb`, `unplugged`, `funk_band` | Musical style & harmonic key |
| `--play-mode` | `band` *(default)*, `limbs`, `air` | Mode D (`band`), Mode A (`limbs`), or Mode B (`air`) |
| `--limb-presets` | `L_ARM,R_ARM,L_LEG,R_LEG` or rig key | Custom 4-limb instruments for `--play-mode limbs` |
| `--air-instrument` | `guitar` *(default)*, `piano`, `drums` | Hero instrument for `--play-mode air` |
| `--christmas` | flag (`False`) | Enable Christmas Sleigh Bells & Celesta Easter Egg (`[J]` in live window) |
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
| `--strict-alsa` / `--strict-rt` | flags (`False`) | Enforce exclusive hardware ALSA / mandatory `SCHED_FIFO` & `mlockall` |
| `--wearable` | `off` *(default)*, `ble`, `serial`, `mock` | Stream music- & move-synced commands to the ESP32 WS2812B LED Shirt |
| `--wearable-leds` | `L,C,R` (`25,10,25`) | LED counts for `Left Arm, Chest, Right Arm` |
| `--wearable-name` / `--wearable-addr` | str (`CV-DAW-SHIRT`) | Target BLE peripheral name or explicit MAC/UUID |
| `--wearable-port` | str (`None`) | Serial port when `--wearable serial` |
| `--wearable-no-reverse-left` | flag (`False`) | Disable shoulder$\rightarrow$wrist indexing inversion on left arm |
