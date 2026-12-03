# CV-DAW — System Capabilities Reference

> **Living Document**: This file is the single source of truth for everything CV-DAW currently recognizes, synthesizes, and controls. Keep it updated whenever moves, thresholds, styles, or DSP features are tuned. For a complete copy-paste CLI & keyboard reference across every mode and tool, see **[docs/COMMANDS_GUIDE.md](COMMANDS_GUIDE.md)**.
>
> **STM32MP257F-DK Compatibility Mandate**: Every tweak to vision, moves, ML, or DSP **must** remain compatible with the **STM32MP257F-DK (OpenSTLinux 6.6 Scarthgap, dual Cortex-A35 + 1.35 TOPS NPU)** — use only the 15 shared 2D COCO-17/MediaPipe joints, never import `mediapipe` or `tensorflow`/`keras` in the core runtime path, keep Tier 2 TCN models pure-NumPy `.npz` (plus optional INT8 `.tflite`), and preserve Cortex-A35 DSP budget & flexible ALSA options. See [docs/STM32MP257F_DK.md](STM32MP257F_DK.md).

---

## 1. High-Level Pipeline

CV-DAW is a real-time full-body interactive music production instrument:

1. **Fast Pose-Only Computer Vision (30–60 FPS)** — MediaPipe Tasks `PoseLandmarker` (`models/pose_landmarker_lite.task` default @ `320px` inference resize for maximum responsiveness, or `--pose-model full`) running on a dedicated `AsyncPoseWorker` thread (`composer/vision/camera.py`) so camera inference never stalls the 60 Hz musical clock.
2. **Tier 0 Anti-Wiggle 2D Pose Sanitizer + Canonical `PoseFrame` + Dual-Channel `MoveArbiter` v2** — Projects landmarks to hip-centered, torso-scaled 2D `(x, y)` coordinates (eliminating 10× monocular MediaPipe `z`-depth noise spikes), enforces anatomical bone-length & teleport/ping-pong wiggle guards (`composer/moves/sanitizer.py`), generates a canonical 24-float feature vector (`composer/moves/pose_frame.py`), and arbitrates Upper-Body vs. Lower-Body channels with rolling temporal spotlight locks & Tier 2 Intent Shielding (`composer/moves/arbiter.py`).
3. **Lower-Body-Weighted Kinematics + Two-Tier Move & Footwork Recognizer** — Scale- and translation-invariant kinematics (`composer/kinematics/body.py`) where **legs, feet, and hips drive 62% of global energy and 80% of drum/bass rhythm** (keeping drums minimal/sparse when feet stay planted!), lower-body-prioritized BPM auto-sync (`composer/rhythm.py`), two-tier punches (`LIGHT_PUNCH` vs `HARD_PUNCH`), and sensitive `FOOT_STEP` + `KNEE_STOMP` detection (`composer/moves/recognizer.py`).
4. **Dynamic Studio Composer & Multi-Bar Custom Move Director** — Structured 4-bar `A → A' → B → A''` phrasing in a stable singable register (`composer/arrangement.py`), 6 modular JSON styles (`composer/styles/presets/`), melodic ducking on wave ripples, real-time Tier 2 anticipation, and 3-bar Groove/Section shifts triggered by custom ML/DTW dance moves (`composer/brain.py`).
5. **Lock-Free C++20 Studio DSP Engine** — Communicates over POSIX shared memory (`/cv_daw_shm`, ABI v3, 4544 bytes, zero locks, zero RT heap allocations) and plays via **CoreAudio** on macOS or **ALSA** on Linux ARM64 (Raspberry Pi 5 / STM32MP257F-DK).
6. **BLE Low Energy Wearable WS2812B LED Shirt (`composer/wearable/` + `wearable_esp32/`)** — Streams compact `<= 20`-byte `\n`-terminated ASCII state & choreography triggers over **BLE Nordic UART Service (`NUS`)** (or USB Serial) from an isolated background thread on the STM32MP257F-DK / Mac to a **30-pin ESP32 DevKit** driving a continuous **Left Arm → Chest → Right Arm** WS2812B strip at 120 FPS.

---

## 2. Recognized Full-Body & Leg Moves (11 Core Moves)

All moves run purely from the 33-point 3D pose skeleton (zero fist/hand-model overhead).

### Upper & Full-Body Moves (8)

| # | Move ID | How to Perform | Musical Effect | Current Tuning |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **`LIGHT_PUNCH` & `HARD_PUNCH`** *(Two-Tier Right / Left)* | **Light Jab**: Moderate outward jab.<br>**Heavy Punch**: Exaggerated, full-extension power punch (casual arm swings stay in a silent deadzone). | **Light Jab**: Beat-quantized subtle percussion accent ONLY (soft closed/open hat on Right; ghost rim + short muted sub tap on Left — zero synth stabs!).<br>**Heavy Right**: Immediate Octave Power Synth Stab + Snare Crack + `+3.2 kHz` filter flash.<br>**Heavy Left**: Deep 808/Sub-Bass Boom + Warm Low Chord + arbitrated kick. | Deadzone `<2.85` reach_vel; **Light**: `reach_vel 2.85..4.59`, `speed ≥3.80`; **Heavy**: `reach_vel ≥4.60`, `speed ≥5.20`; bilateral arm swings rejected. |
| 2 | **`DOUBLE_ARM_RISE`** *(Continuous Atmospheric Swell)* | Raise both arms symmetrically together from waist/chest overhead. | Launches the warm C++ **Atmospheric Shimmer Swell** (`MIDI 120`: harmonic root + fifth + octave triangle/sine choir bloom + velvety filtered breath, `res=0.85`, zero pitch siren!) + gentle fifth pad glow + smooth filter lift. | Both wrists sync (`\|lh-rh\| ≤0.25`), `soundwave_rise ≥0.18`; cooldown `1.50 s`. Releases smoothly when arms drop `<0.08`. |
| 3 | **`OVERHEAD_DROP`** | Slam both arms rapidly down from overhead (`>0.64`) below chest (`≤0.48`). | Releases any active Soundwave Riser and fires a synchronized **Beat Drop** (`Kick 36 + Crash 49 + Deep Sub Root + Full Strummed Power Chord`) entering `DROP` section. | Both `vy ≤ -1.6`; cooldown `0.90 s`. |
| 4 | **`ARMS_CROSS_CUT`** *(Continuous State)* | Cross wrists/forearms in an **"X"** in front of your chest (mirror-invariant). | **DJ Breakdown Cut**: mutes drums & bass smoothly, sweeps chords warm (`≤1300 Hz`) with lush reverb & delay. Uncrossing triggers an immediate `OPEN_BURST` drop back into the groove. | Hold `≥0.18 s` at chest height (`0.20..0.80`). |
| 5 | **`OPEN_BURST`** | Throw both arms wide open rapidly from close to your chest. | Fires a euphoric **3-Note Ascending Harmonic Fanfare + Open Hat Splash (`46`)** and launches full `DROP` / `CHORUS` energy. | `expansion` jumps `≤0.36 → ≥0.68`, rate `≥0.90/s`; cooldown `1.00 s`. |
| 6 | **`ARM_WAVE`** *(L→R or R→L)* | Perform a single arm wave OR continuous fluid arm waving across `L_wrist → L_elbow → R_elbow → R_wrist` (or reverse). | Plays a **6-Note Liquid Stereo Arpeggio Ripple** in the active chord/scale while sweeping lead stereo pan smoothly Left→Right (or Right→Left) over `0.75 s`. | Dual-path: traveling crest (`20–450 ms` lag) OR phase-lagged vertical velocity cross-correlation (`r ≥0.48`, non-in-phase wrist lag); cooldown `0.85 s`. |
| 7 | **`BODY_FREEZE`** *(Continuous State)* | Dance actively (`energy ≥0.44`), then abruptly **freeze** completely still. | **Dramatic Echo Tail Freeze**: instantly cuts drums, bass, and sequencer notes while ringing one high harmonic bell into a lush dotted-8th delay (`0.86`) & reverb tail. Resumes automatically when you move (`speed > 0.78`). | Stillness (`speed < 0.36`) held `≥0.28 s`; cooldown `1.20 s`. |
| 8 | **`SIDE_STEP_GROOVE`** *(Continuous State)* | Dance side-to-side with periodic hip sway and rhythmic bounce. | Locks into full **Groove Pocket**, upgrades kick/hat pattern to full groove, adds syncopated octave bass movement, and reinforces BPM lock. | Hip sway span `≥0.48`, `periodicity ≥0.44`, `energy ≥0.18`. |

### Leg & Lower-Body Moves (3 — Works with Knees `25/26` OR Ankles `27/28`)

| # | Move ID | How to Perform | Musical Effect | Current Tuning |
| :---: | :--- | :--- | :--- | :--- |
| 9 | **`FOOT_STEP` & `KNEE_STOMP`** *(Two-Tier Right / Left)* | **Foot Step**: Natural dance steps, foot taps, or weight shifts.<br>**Knee Stomp**: High asymmetric single-leg lift + crisp stomp down. | **Foot Step**: Beat-quantized pocket kick + walking bass root (Right) or groove hat + bass 5th (Left).<br>**Knee Stomp**: Immediate Heavy Kick + Sub Root (Right) or Crisp Genre Snare + Bass 5th (Left). | **Step**: `lift 0.12..0.34`, asymmetry `≥0.08`, cooldown `0.26 s`.<br>**Stomp**: `lift ≥0.35`, asymmetry `≥0.18`, cooldown `0.32 s`. |
| 10 | **`SQUAT_DIVE` & `SQUAT_RISE`** *(Continuous + Release)* | Dip hips low into a squat, hold briefly, then spring back up. | **While Low (`SQUAT_DIVE`)**: Underwater low-pass filter dive (chords/lead/drums sweep deep & warm while bass swells `+24%`).<br>**Spring Up (`SQUAT_RISE`)**: Explosive filter snap-open + Kick + Sub + Bright Strummed Chord pop! | Squat depth from `body_level < 0.50`; arms at depth `≥0.42` for `0.14 s`; fires `SQUAT_RISE` at `body_level ≥0.56` or `hip_bounce_vel ≥1.05`; cooldown `0.80 s`. |
| 11 | **`JUMP_HIT`** | Hop/jump upward noticeably above your standing baseline. | Uplifting **Air Crash (`49`) + Heavy Kick (`36`) + High Sparkle Octave Lead** and enters `DROP` momentum. | `hip_bounce_vel ≥1.65` & `body_level ≥0.78`; cooldown `0.90 s`. |

---

## 3. Continuous Full-Body Studio Macros

Between trigger moves, your entire body continuously automates studio mix parameters without creating stray pops:

- **Overall Energy**: Smoothly transitions song sections (`INTRO → GROOVE → CHORUS`) with hysteresis; complete stillness leaves a soft, warm breathing ambient pad alive.
- **Left Arm Height**: Controls chord voicing openness (voice-led inversions) and chord/pad low-pass filter cutoff.
- **Right Arm Height**: Controls lead filter brightness, velocity expression, and **hysteretic 3-zone octave register** (`low < 0.24`, `mid 0.24..0.76`, `high > 0.76`, updated on quarter-note beats so melodies stay singable and never scramble mid-phrase).
- **Arm Expansion (Width)**: Swells stereo chorus/pad fullness, lead presence, and opens hi-hats (`46`).
- **Head Tilt (Left / Right)**: Steers lead stereo panning, boosts tempo-synced ping-pong delay throws, and engages **parallel dual-voice harmony** (`+3rd` right, `+5th` left when `|head_tilt| > 0.28`).
- **Head Pitch (Looking Up)**: Brightens chord & lead filters and shifts alternating bars toward bright chord voicings (`bright_chord`).
- **Torso Lean & Twist**: Lean increases filter resonance and shifts pad panning; sideways twist enriches reverb depth and pulls harmony toward `tension_chord`.
- **Shoulders**: Deliberate shoulder shrug (`≥0.65`, ear-verified so looking down never fakes a shrug) builds rising filter tension + 8th-note snare `BUILDUP`; releasing triggers a `DROP`. Alternating shoulder bobbing adds octave bass lifts and subtle ghost snares.
- **Hips & Legs (Continuous)**: Hip sway modulates groove swing and bass momentum; wide stance (`stance_width`) warms and opens bass cutoff; leg activity (`leg_energy`, using knees automatically when ankles are off-screen) drives bass & drum energy.
- **Auto-Synced Multi-Source BPM**: 30 Hz resampled autocorrelation (`composer/rhythm.py`) across `legs`, `hip`, `head`, `shoulders`, and `arms`, peak-latched on every frame (`threshold = 0.48`, `2.0 s` hold, `±2 BPM` smooth slew inside the active genre's tempo range; toggleable with `T`).

---

## 4. Musical Styles & Genre-Authentic Drum Kits

Styles are modular JSON blueprints in `composer/styles/presets/` (drop a new `.json` file there and it is discovered automatically).

| Key | Style | BPM Range (Default) | Synth Presets (Chords / Lead / Bass) | Dedicated C++ Drum Kit (`limb 3`) |
| :---: | :--- | :---: | :--- | :--- |
| **`1`** | **Dream Ambient** (`ambient`) | `66–86` (`74`) | Analog Pad (`8`) / Marimba-Bell (`14`) / Moog Sub (`11`) | Kit `17`: Organic Felt Kick & Soft Rim Tap |
| **`2`** | **Melodic House / Anjuna** (`house`) | `118–130` (`124`) | Analog Pad (`8`) / Melodic Pluck (`13`) / Moog Sub (`11`) | Kit `12`: Club 909 Kick, Layered Clap, Silky Hats |
| **`3`** | **Lo-Fi / Nu-Jazz** (`lofi`) | `76–92` (`84`) | Studio Rhodes (`9`) / Rhodes (`9`) / Moog Sub (`11`) | Kit `13`: Dusty Boom-Bap Kick, Woody Vinyl Snare |
| **`4`** | **Latin / Afrobeat** (`latin`) | `94–108` (`100`) | Studio Rhodes (`9`) / Marimba-Nylon (`14`) / Moog Sub (`11`) | Kit `14`: Round Kick, Cross-Stick Rim/Conga, Shaker |
| **`5`** | **Retro Synthwave / 80s** (`synthwave`) | `106–122` (`114`) | Analog Pad (`8`) / Prophet Supersaw (`10`) / Moog Sub (`11`) | Kit `15`: Big 80s Kick, Gated LinnDrum Snare |
| **`6`** | **Liquid Drum & Bass** (`dnb`) | `160–176` (`168`) | Analog Pad (`8`) / Studio Rhodes (`9`) / Moog Sub (`11`) | Kit `16`: Tight Fast Breakbeat Kick & Crisp Snare |
| **`7`** | **Acoustic Unplugged** (`unplugged`) | `78–110` (`94`) | Grand Piano (`18`) / Nylon Guitar (`19`) / Upright Bass (`23`) | Kit `17`: Organic Felt Kick, Rimshot & Toms |
| **`8`** | **Live Funk & Rock Band** (`funk_band`) | `98–126` (`112`) | Steel Guitar (`20`) / Electric Guitar (`21`) / Slap Bass (`22`) | Kit `13`: Studio Kick, Snare, Claps (`39`) & Toms |

---

## 4.5. Three Selectable Play Modes & Christmas Bell Easter Egg (`composer/modes/`)

Switch anytime in live performance with **`[M]`** (or launch via `--play-mode {band,limbs,air}`):

1. **Mode D — `band` (Full-Body Band Conductor)**: Dance freely across all **8 electronic & acoustic/band styles** (`1`–`8`), with lower-body rhythm gating, upper-body harmony/lead expression, and custom Tier 2 move groove shifts.
2. **Mode A — `limbs` (4-Limb Instrument Mapper)**: Assign any real instrument (`piano`, `nylon_guitar`, `steel_guitar`, `electric_guitar`, `electric_bass`, `upright_bass`, `drums`, `latin_perc`, `rhodes`, `synth`, `christmas_bells`) independently to **`L_ARM`, `R_ARM`, `L_LEG`, `R_LEG`** via `--limb-presets` or live **`[I]`** (curated rigs) & **`[Z/X/C/V]`** (per-limb cycle), backed by **Smart Harmonic Scale Lock** and wrist-shake guitar vibrato.
3. **Mode B — `air` (Physical Air Instrument Hero Mode — cycle with `[I]` or `--air-instrument`)**:
   - **6-String Air Guitar (`guitar`)**: Left hand selects chords along the virtual neck (`I..vi`); Right hand physically strums down or up across 6 glowing on-screen strings (`12–22 ms` sequential string timing, or single-string fingerpicking); leaning torso engages Electric Tube Guitar crunch & string bends; feet play stomp-box Kick & Hat.
   - **Concert Grand Air Piano (`piano`)**: Studio Grand Piano (`Preset 18`) with Left-Hand bass/5th shells + Right-Hand 2-octave keyboard arc and **Squat Damper Sustain Pedal**.
   - **Spatial Air Drum Kit (`drums`)**: 6 velocity-sensitive upper-body virtual pads (`Crash 49`, `Ride Bell 51`, `Hi-Hat 42/46`, `Snare 38`, `High Tom 48`, `Floor Tom 41`) + `Right Foot = Kick (36)` & `Left Foot = Handclap/Hat (39/42)`.
4. **Christmas Bell Easter Egg (`--christmas` or live `[J]` key)**: Layers quarter-note Sleigh Jingle Bells (`MIDI 83`), sparkling Celesta & Sleigh Chimes (`Preset 24`), an 8-note diatonic *"Jingle Bells"* chime hook on celebratory bursts, and falling HUD snow!

---

## 5. C++20 Studio DSP Engine (`realtime/`)

- **Real-Time Guarantees**: Zero heap allocations, zero mutexes, zero syscalls inside `AudioEngine::processBlock()` and `data_callback` (verified by `modules45` RT test). Fixed `128`-frame blocks at `48 kHz` stereo float32.
- **Expressive Synthesis & Physical Modeling (`Presets 8..24` + Percussion `36..83`)**:
  - Exponential analog-curve `Adsr` envelopes & release-first voice stealing (`8` voices/bus on Cortex-A35, `12` on Mac).
  - **Studio Grand Piano (`Preset 18`)**: Filtered wooden hammer-felt knock + 3-string stretched unison partials & key-scaled decay (`0.42–4.5 s`).
  - **Karplus-Strong / Digital Waveguide Strings (`Presets 19..23`, zero heap)**: **Acoustic Nylon Guitar (`19`)**, **Steel-String Guitar (`20`)**, **Electric Clean/Tube-Crunch Guitar (`21`)**, **Electric Fingered/Slap Bass (`22`)**, and **Upright Acoustic Bass (`23`)** with pick-position comb filtering, body resonance, and smooth `limb_pitch_bend` vibrato.
  - **Christmas Sleigh Bells & Celesta (`Preset 24`)**: Crystalline bell harmonics + 18 Hz sleigh-bell shimmer.
  - **Expanded Procedural Percussion (`Presets 12..17` on any limb)**: Rimshot (`37`), Multi-Burst Handclap (`39`), Low/Mid/High Toms (`41/45/48`), Crash (`49`), Ride Bell (`51`), 808 Phonk/Funk Cowbell (`56`), Bongo/Conga (`60/61`), Baile Funk Tamborzão (`62`), Phone Chime Beat (`64`), and Sleigh Jingle Bells (`83`).
  - **Per-Voice Resonant Filter Envelopes** (`CytomicSvf` + velocity-sensitive `filt_env`) & **Atmospheric Shimmer Swell** (`MIDI 120`).
- **Studio Mixing & Mastering Chain**:
  - `210–240 Hz` high-pass mud carve + `PresenceEq` midrange clarity boost on Chords & Lead.
  - Juno-style quadrature `StereoChorus` on Chords/Keys (`limb 0`).
  - Smooth attack/release sidechain ducking (`~2.6 ms` attack, `~150 ms` release — zero step clicks).
  - Tempo-synced dotted-eighth ping-pong `StereoDelay` + damped 4-channel Hadamard FDN `Reverb` (dry drums: `reverb = 0.02`).
  - `MonoSubCrossover` (`<120 Hz` centered tight mono + `1.14x` stereo widening above 120 Hz) → feed-forward SSL-style `MasterGlueCompressor` (2.4:1) → ARM NEON vectorized `limit_stereo`.

---

## 5.5. Wearable BLE Low Energy WS2812B LED Shirt (`composer/wearable/` & `wearable_esp32/`)

- **Hardware Topology**: 30-pin ESP32 DevKit (`GPIO 13` → 3.3V-to-5V HV/LV logic shifter → `330–470 Ω` resistor → continuous 5V WS2812B strip routed **Left Arm `0..24` → Chest/Back `25..34` → Right Arm `35..59`**), powered by a `5V ≥ 2A` power bank + `1000 µF` capacitor with hardware-safe `FastLED.setMaxPowerInVoltsAndMilliamps(5, 1600)`.
- **Transport**: **BLE Low Energy Nordic UART Service (`NUS`)** advertising as `CV-DAW-SHIRT` (`WriteWithoutResponse`, `< 12 ms` latency, auto-reconnect + automatic `CFG` restore on power-cycle) via BlueZ D-Bus on **STM32MP257F-DK** and CoreBluetooth on **macOS**, plus simultaneous `115200` USB Serial support for protoboard testing.
- **Music & Choreography Sync (`LedShirtOrchestrator`)**:
  - **Exact Quarter-Note Beat Pulses (`B=1`)**: Locked to `composer.tick // 4` so the chest core flashes in exact phase with the C++ drum kick/BPM and ripples outward into the shoulders.
  - **6 Genre Color Palettes (`0..5`)**: Automatically switches shirt colors when changing styles (`1` Ambient Cyan/Violet, `2` House Gold/Magenta/Cyan, `3` Lo-Fi Warm Amber/Rose, `4` Latin Coral/Emerald, `5` Synthwave Neon Pink/Cyber Blue, `6` DnB Electric Lime/Ice).
  - **Continuous Arm Fill + 120 FPS Choreography FX**: Maps `left_height` / `right_height` symmetrically from shoulder → wrist (`reverse_left=True` default, legacy `L<idx>\n` / `R<idx>\n` / `OFF\n` compatible) and fires instant 120 FPS shaders for `HARD_PUNCH` (`FX PL`/`PR` comet), `ARM_WAVE` (`FX WL`/`WR` wrist-to-wrist wave), `DOUBLE_ARM_RISE` (`FX UP` aurora), `OVERHEAD_DROP`/`JUMP_HIT`/`SQUAT_RISE` (`FX DR` burst), `ARMS_CROSS_CUT` (`FX XC` dimmed arms + deep chest heartbeat), `BODY_FREEZE` (`FX FR` ice sparkles), `KNEE_STOMP` (`FX KL`/`KR`), and custom Tier 2 ML/DTW dance moves (`FX CU` prismatic spiral).
  - **Live Segment Calibration (Zero Reflash)**: `CFG <left>,<chest>,<right>,<revLeft>\n` + `TEST\n` lights **Red = Left Arm**, **Green = Chest**, **Blue = Right Arm** (with white wrist tips) to calibrate exact LED counts once the physical strip is cut.

---

## 6. Live Controls, CLI Modes & Diagnostic Flight Recorder

### Live Keyboard Shortcuts (OpenCV Window)
| Key | Action |
| :--- | :--- |
| **`1` – `8`** | Jump directly to style (`1–6` Electronic/Groove + **`7` Acoustic Unplugged**, **`8` Live Funk & Rock Band**) |
| **`M`** | Cycle Play Mode (`FULL-BODY BAND` $\rightarrow$ `4-LIMB MAPPER` $\rightarrow$ `AIR INSTRUMENT`) |
| **`I`** | Cycle active **Air Instrument** (`Guitar` / `Piano` / `Drums`) or **4-Limb Rig** |
| **`Z / X / C / V`** | Swap individual instrument on `Left Arm` / `Right Arm` / `Left Leg` / `Right Leg` (enters `limbs` mode) |
| **`J`** | Toggle **Christmas Bell Easter Egg** (`Sleigh Bells + Celesta + Snow`) ON / OFF |
| **`N` / `]`** or **`P` / `[`** | Next / previous musical style |
| **`Space` / `B`** | Toggle backing drum beat ON / OFF |
| **`T`** | Lock / unlock automatic body BPM sync |
| **`q`** | Quit cleanly |

### Common CLI Commands
- **Standalone Moves Lab (Zero Audio — Pure Move Recognition, Clip Recorder & ML HUD)**:
  ```bash
  .venv-mac/bin/python -m composer.moves.lab
  .venv-mac/bin/python -m composer.moves.lab --replay artifacts/diag_<style>_<timestamp>.jsonl
  .venv-mac/bin/python -m composer.moves.lab --record-move arm_wave_lr --clips 10 --clip-seconds 1.2
  .venv-mac/bin/python -m composer.moves.lab --dtw-dir datasets/moves
  .venv-mac/bin/python -m composer.moves.lab --tcn-model models/dance_tcn.npz
  ```
- **Train Keras 3 1D-TCN & Export Embedded Pure-NumPy Runtime (`< 0.5 ms/frame`, zero TF at runtime)**:
  ```bash
  .venv-mac/bin/python ml/train_move_net.py --data datasets/moves --out models/dance_tcn.npz
  ```
- **Live Camera Performance (Modes, Instruments, Christmas Easter Egg & BLE LED Shirt)**:
  ```bash
  .venv-mac/bin/python -m composer.app --mode camera --style unplugged --launch-engine
  .venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --style funk_band --launch-engine
  .venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets piano,electric_guitar,electric_bass,drums --launch-engine
  .venv-mac/bin/python -m composer.app --mode camera --style unplugged --christmas --launch-engine --wearable ble
  ```
- **Wearable LED Shirt Calibration & Standalone 124-BPM Lightshow Demo**:
  ```bash
  .venv-mac/bin/python -m composer.wearable.cli --mode ble --leds 25,10,25 --test-segments
  .venv-mac/bin/python -m composer.wearable.cli --mode ble --leds 25,10,25 --demo
  ```
- **Live Diagnostic Flight Recorder** (captures synchronized live CoreAudio `.wav`, per-frame `.jsonl` telemetry, and automatic `_report.md` with spectral balance, correlations, landmark visibility, and detected move counts):
  ```bash
  .venv-mac/bin/python -m composer.app --mode camera --style house --launch-engine --diagnose 30
  ```
- **Re-analyze an existing session**:
  ```bash
  .venv-mac/bin/python -m composer.diagnose artifacts/diag_<style>_<timestamp>.jsonl
  ```
- **Offline Mock / Video Testing**:
  ```bash
  .venv-mac/bin/python -m composer.app --mode mock --style lofi --launch-engine --offline-audio --no-window --diagnose 10
  .venv-mac/bin/python -m composer.app --mode video --video brazo.mp4 --launch-engine --seconds 10
  ```
- **Full Automated Test Suite** (`6/6` CTest + `37/37` Python unit tests):
  ```bash
  /opt/homebrew/bin/cmake --build realtime/build-mac --parallel 4
  /opt/homebrew/bin/ctest --test-dir realtime/build-mac --output-on-failure
  ```

---

## 7. Tuning & Change Log

| Date | Milestone / Tuning Update |
| :--- | :--- |
| **2026-11-21** | Upgraded C++20 DSP to Studio v2 (per-voice filter envelopes, exponential ADSR, Juno chorus, presence EQ, mono-sub, SSL glue compressor, 6 genre-specific drum kits `12–17`); eliminated hiss & sidechain/voice-stealing pops; refactored Python into modular `vision/`, `kinematics/`, `ui/`, `styles/`. |
| **2026-11-22** | Removed clunky `HandLandmarker` fist controls (restoring ~28–30 FPS pose tracking); added `composer/moves/` with **11 core full-body & leg moves** (`HARD_PUNCH`, `DOUBLE_ARM_RISE`, `OVERHEAD_DROP`, `ARMS_CROSS_CUT`, `OPEN_BURST`, `ARM_WAVE`, `BODY_FREEZE`, `SIDE_STEP_GROOVE`, `KNEE_STOMP`, `SQUAT_DIVE`/`SQUAT_RISE`, `JUMP_HIT`) and the C++20 **Sweeping Soundwave Riser** (`MIDI 120`). |
| **2026-11-23** | **Phase 1 Modular Recognition & Python 3.13**: Migrated `.venv-mac` to Python `3.13.14` (MediaPipe `1.2.3` + TensorFlow `2.21` / Keras `3.15`); added Tier 0 Anti-Wiggle 2D `PoseSanitizer` (`composer/moves/sanitizer.py`), canonical 24-D `PoseFrame` (`pose_frame.py`), `MoveArbiter` (`arbiter.py`), fast `lite @ 320px` pose inference, and standalone zero-audio **Moves Lab** (`composer/moves/lab.py`) with offline JSONL replay benchmarking. |
| **2026-11-24** | **Phase 2 Fast Tier 1 Kinematics**: Rebuilt `HARD_PUNCH` on 2D outward shoulder→wrist thrust velocity (`reach_vel`) with instant retraction re-arm & `0.18 s` refractory for rapid sequential 1-2-1-2 combos; upgraded `ARM_WAVE` with vertical-velocity phase-lag cross-correlation for continuous fluid waving; enforced single-leg asymmetry & floor-anchored leg baseline on `KNEE_STOMP` (eliminating simultaneous double-stomp glitches). |
| **2026-11-24** | **Phase 3 Tier 2 ML & Few-Shot Dance Recognition**: Added guided clip recorder (`composer/moves/lab.py --record-move`), zero-training few-shot banded DTW matcher (`composer/moves/dtw.py`), Keras 3 1D-TCN training + dance augmentation + BatchNorm-folded `.npz`/`.tflite` exporter (`ml/train_move_net.py`), and embedded pure-NumPy TCN runtime (`composer/moves/tcn_runtime.py`, `< 0.5 ms/frame`, zero TensorFlow dependency at runtime). |
| **2026-11-24** | **Phase 4 Audio Polish & STM32MP257F-DK Compatibility**: Replaced harsh `MIDI 120` sawtooth pitch-siren with a warm harmonic fifth/octave Atmospheric Shimmer Swell (`res=0.85`); added `190 ms` cross-bus kick arbitration (zero double-flammed kick flooding), `3.3 ms` move scheduling, and custom Tier 2 dance move musical bloom; added flexible STM32MP257F-DK ALSA flags (`--alsa-device`, `--period-frames`, `--alsa-periods`, graceful non-root RT fallback), `CV_DAW_VOICES_PER_LIMB=8` on Cortex-A35, COCO-17 NPU adapter (`coco17_to_mediapipe33`), `--gstreamer`, `scripts/build_stm32mp257.sh`, and `docs/STM32MP257F_DK.md`. |
| **2026-11-24** | **ML Audit & Multi-Person Generalization Hardening**: Fixed train/val clip leakage (`load_dataset_split` splits raw clips BEFORE augmentation/mirroring); fixed `hip_rel_elev` aspect-ratio bug (4:3 vs 16:9); added standing-neutral off-screen knee fallback + 25% knee-occlusion training dropout; aligned clip extraction to true-speed `0.80 s` peak slices; added multi-proportion augmentation (yaw, arm-length, ±10° camera roll, 0.68×–1.32× speed warp, cross-label mirroring); upgraded TCN to GAP+GMP dual pooling (`~15k` params, `~62 KB`, `~0.57 MFLOPs`) with label smoothing, balanced class weights, EarlyStopping & stillness gate; added `docs/MOVES_LAB_GUIDE.md`. |
| **2026-11-25** | **Multi-Scale Time/Posture Tolerance & Moves Lab Diagnostics**: Added `StaiMpuPoseTracker` + `--export-tflite-int8` for STM32MP257F-DK; upgraded DTW (`composer/moves/dtw.py`) & TCN (`tcn_runtime.py`) with multi-scale speed querying (`0.72×`, `1.0×`, `1.35×`), auto-adapted active move durations, posture-centered trajectory normalization, and intra-class threshold calibration; added Moves Lab flight recorder (`--diagnose`, `--audit-dataset`, `--threshold`, `[Space]` Attempt Marker, `[u]` Undo Last Clip) in `composer/moves/lab_diagnose.py`. |
| **2026-11-25** | **Modular BLE Low Energy Wearable WS2812B LED Shirt (`composer/wearable/` + `wearable_esp32/`)**: Added non-blocking BLE NUS (`bleak`) & USB Serial (`pyserial`) transport, `<= 20`-byte ASCII protocol (`L/R/OFF/S/FX/CFG/TEST`), `LedShirtOrchestrator` synced to `composer.tick // 4` BPM beats, 6 genre palettes & all Tier 1/Tier 2 moves, standalone calibration CLI (`composer.wearable.cli`), `--wearable*` flags in `composer.app` & `composer.moves.lab`, and 120 FPS FastLED + `BLEDevice` ESP32 firmware (`wearable_esp32/playera_led_esp32/playera_led_esp32.ino`) with `1.6 A` power-bank protection. |
| **2026-11-26** | **Dual-Channel Move Priority, Two-Tier Punches, Lower-Body Rhythm Engine & Multi-Bar Custom Move Director**: Upgraded `MoveArbiter` v2 (`composer/moves/arbiter.py`) with independent Upper/Lower channels, `0.55–0.75 s` temporal spotlight locks, and Tier 2 Intent Shielding; split punches into deadzone / quantized `LIGHT_PUNCH` percussion / exaggerated `HARD_PUNCH` stabs; added sensitive `FOOT_STEP` detection, lower-body BPM priority (`composer/rhythm.py`), and sparse/minimal drum & bass gating when feet stay planted (`composer/brain.py`); converted custom Tier 2 moves into a 3-bar Groove & Section Director (`CHORUS`/`DROP` + 3 harmonic/rhythmic groove flavors + continuous `tier2_anticipation`). |
| **2026-11-30** | **Real Acoustic/Band Instruments, Selectable Play Modes (Band / 4-Limb Mapper / Air) & Christmas Easter Egg**: Added zero-heap C++20 Grand Piano (`18`), Karplus-Strong Nylon/Steel/Electric Guitars (`19..21`), Electric Slap & Upright Basses (`22..23`), Christmas Sleigh Bells & Celesta (`24`), and 12 procedural percussion voices (`37..83`, including Phonk Cowbell `56`, Tamborzão `62`, Phone Chime `64`, Sleigh Bells `83`); added `unplugged` & `funk_band` styles, `PerformanceController` (`composer/modes/`) supporting live-toggleable Mode D (`band`), Mode A (`limbs`), Mode B (`air`: 6-String Air Guitar, Air Grand Piano + Squat Sustain, Spatial Air Drums), and `[J]` / `--christmas` Easter Egg. |
| **2026-11-30** | **Floor-Calibrated Anti-Phantom-Beat Gate, Full-Core Expressivity (Head/Shoulders/Torso/Hips), Harmonized 4-Limb Band & High-Impact Drum Bus**: Added `BodyExpressionCalibrator` (`composer/modes/calibrator.py`) eliminating 2D torso-foreshortening false leg energy & phantom stomps when feet stay planted; gated idle automatic drum loops when `rhythm_intent < 0.22`; added `CoreBodyConductor` (`composer/modes/core_conductor.py`) so Head nods/tilts, Shoulder shimmies/shrugs, Torso leans/twists, and Hip sways/bounces actively generate melodies, dyads, chord chucks, claps, congas, and groove bass across all modes; upgraded `LimbMapperMode` with gentle 8-zone harmonic gliding & duet harmony; boosted C++20 drum transient drive, Maple/909 kick & snare punch, and `>2 kHz` studio filter brilliance. |

## Remezcla, bucles y calificación en STM32

`composer.performance` permite tocar con las cuatro extremidades, grabar y
repetir patrones de 32 semicorcheas y ajustar la mezcla de cuatro stems
alineados. Usa el motor y el ABI compartidos con `composer.app`. En Linux
acepta la pose de STAI y conserva los ajustes `--period`, `--periods`,
`--audio-cpu`, `--fifo-priority` y `--mlock` para calificación de audio.
`composer.app` conserva `--period-frames` y `--alsa-periods`.
La profundidad y las manos quedan fuera de la cinemática musical de remezcla.

### Ensamble de cámara

Cada músico recibe un número y un instrumento. El valor inicial es cuatro personas. Con `--ensemble-players 8` se habilitan ocho puestos. Al entrar juntos, el orden inicial de izquierda a derecha en la vista espejo es guitarra, batería, maracas, bajo, piano, congas, cencerro y cascabeles. Pulsa el número del puesto y luego **I** para recorrer los instrumentos. Si el instrumento elegido ya tiene músico, los dos intercambian su instrumento.

- **Guitarra y bajo.** Elige el acorde con la altura de la mano izquierda y rasguea con la derecha.
- **Batería y congas.** Golpea hacia abajo. Cada mano y altura selecciona un parche o plato.
- **Maracas y cascabeles.** Sacude las manos horizontal o verticalmente.
- **Piano.** Golpea hacia abajo con cualquiera de las manos. Su posición lateral elige la tecla dentro de la escala.
- **Cencerro.** Marca el ritmo con golpes descendentes.

El seguimiento predice el desplazamiento del torso y reserva el puesto durante 0.85 s de oclusión. Un cruce prolongado puede intercambiar identidades. La cámara y el modo vídeo usan MediaPipe multipose. El modo de una persona sigue disponible con MoveNet en STM32.

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-players 8 --launch-engine
```

Para guardar la mezcla estéreo, añade `--live-record artifacts/ensayo.wav`. Usa un nombre distinto por sesión. **Q** finaliza la grabación. Para ensayar el audio sin cámara, usa `--mode mock --seconds 10` con el mismo modo de juego.
