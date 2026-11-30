# Two-Agent Parallel Sprint Plan — Instruments/Modes (Agent 1) & Custom Move Fluency/FX (Agent 2)

This document coordinates **Agent 1** and **Agent 2** working **simultaneously on separate Git branches / worktrees** so both streams merge into `main` with **zero file conflicts**, **100% STM32MP257F-DK compatibility**, and **hard real-time audio safety** (see [AGENTS.md](../AGENTS.md)).

---

## 1. How to Run Both Agents in Parallel (Git Worktree Setup)

Do **not** run two agents inside the exact same folder at the same time (they would overwrite each other's uncommitted edits). Instead, create two isolated branches/worktrees from `main`:

```bash
# From /Users/yucateco/workspace/copiloba-play-despacito (after committing this plan to main):
git checkout -b feat/agent1-instruments-modes
git worktree add ../copiloba-agent2 -b feat/agent2-custom-move-fx main
```

- **Agent 1** works in `/Users/yucateco/workspace/copiloba-play-despacito` (branch `feat/agent1-instruments-modes`).
- **Agent 2** works in `/Users/yucateco/workspace/copiloba-agent2` (branch `feat/agent2-custom-move-fx`).
- *(Note when running `ctest` simultaneously on the same Mac: C++ IPC tests briefly open `/cv_daw_shm`, so avoid running `ctest` at the exact same second, or run pure Python `unittest` freely at any time!)*

---

## 2. Frozen Interface & Sound Contract (Shared Between Agent 1 & Agent 2)

Neither agent may alter `SharedMemory` ABI v3 (`4544` bytes in `realtime/ipc_bridge.hpp`). Both agents communicate over the existing `(limb, kind, note, value, frame)` `Event` contract using the **frozen Preset IDs and MIDI Percussion Map** below:

### 2.1 Instrument Preset IDs (`EventType::PRESET_CHANGE = 4` on `limb 0..3`)

| Preset ID | Instrument Name | Engine / Synthesis (C++20, Zero Heap, `< 50 KB` Static RAM) | Owner |
| :---: | :--- | :--- | :---: |
| `8..11, 13..14` | Existing Synths, FM Rhodes (`9`), Moog Sub (`11`), Plucks | Existing Studio v2 Wavetables + SVF | Frozen |
| `12..17` | Existing 6 Genre Drum Kits (`House`, `Lo-Fi`, `Latin`, `Synthwave`, `DnB`, `Felt`) | Existing Samples + Procedural Cymbal + New Articulations below | Agent 1 |
| **`18`** | **Studio Grand Piano** | Wooden hammer-felt strike micro-transient + 3-partial inharmonic strings + key-scaled decay | Agent 1 |
| **`19`** | **Acoustic Nylon Guitar** | Karplus-Strong waveguide string + warm cedar body-resonator EQ | Agent 1 |
| **`20`** | **Acoustic Steel-String Guitar** | Crisp pick impulse waveguide + bright dreadnought body resonance | Agent 1 |
| **`21`** | **Electric Guitar (Clean / Crunch Lead)** | Waveguide string + velocity-driven `tanh` tube overdrive + cab filter + pitch-bend vibrato | Agent 1 |
| **`22`** | **Electric Bass Guitar (Fingered / Slap)** | Waveguide bass string + fret click & high-velocity slap pop + `<120 Hz` thump | Agent 1 |
| **`23`** | **Upright Acoustic Bass** | Woody double-bass pizzicato envelope & body resonance | Agent 1 |
| **`24`** | **Christmas Sleigh Bells & Celesta** *(Easter Egg)* | Sparkling metallic sleigh-bell shimmer + Tchaikovsky celesta bell harmonics | Agent 1 |

### 2.2 Expanded Drum & Percussion MIDI Map on `limb 3` (Available to Both Agents!)

Agent 2 can emit any of these MIDI notes on `limb = 3` (`kind = 0`) for custom move beats and sub-phase hits:

| MIDI Note | Percussion Sound | Primary Use Case |
| :---: | :--- | :--- |
| `36` | Studio Kick Drum (triggers sidechain) | Core kick / heavy drop / bass impact |
| `37` | Side-Stick / Rim Click | Light groove accents & Latin cascara |
| `38` | Snare Drum | Backbeat / stomp / punch crack |
| `39` | **Handclap** *(NEW)* | Funk/Pop claps & dance accents |
| `41, 45, 48` | **Low / Mid / High Toms** *(NEW)* | Air Drums fills & tribal/dance rolls |
| `42, 46` | Closed / Open Hi-Hat | Groove hats & transitions |
| `49, 51` | Crash Cymbal (`49`) / **Ride Bell (`51`)** *(NEW)* | Drops & Jazz/Rock ride grooves |
| **`56`** | **808 Phonk / Baile Funk Cowbell** *(NEW)* | Tuned metallic phonk/funk beat for custom dance moves |
| **`60, 61, 62`** | **Bongo (`60`) / Conga (`61`) / Baile Funk Tamborzão Hit (`62`)** *(NEW)* | **Per-cheek / hip-drop beats** (e.g. *quadradinho* corner drops!) |
| **`64`** | **Crisp Phone / Digital Chime Beat** *(NEW)* | Tuned rhythmic "phone ping" percussive accent for custom moves |
| **`83`** | **Christmas Sleigh Jingle Bells** *(NEW)* | Holiday Easter Egg jingle pulse on beats & moves |

*(Note for Agent 2 before merge: on unmerged `main`, `AudioEngine::trigger()` already accepts all MIDI notes `0..127` on `limb 3` without error via fallback slot `3`; once merged with Agent 1, each note above automatically renders its dedicated C++20 percussion synthesis!)*

---

## 3. Strict Non-Overlapping File Ownership

To guarantee a **conflict-free `git merge`**, each agent **MUST ONLY** create/modify files in its assigned column:

| Subsystem | **Agent 1 ONLY** (`feat/agent1-instruments-modes`) | **Agent 2 ONLY** (`feat/agent2-custom-move-fx`) |
| :--- | :--- | :--- |
| **C++20 DSP (`realtime/`)** | `realtime/dsp_primitives.hpp`<br>`realtime/audio_engine.hpp`<br>`realtime/audio_engine.cpp`<br>`realtime/tests/rt_tests.cpp` | *(Do NOT edit `realtime/`)* |
| **Play Modes & Instruments** | `composer/modes/__init__.py` *(new)*<br>`composer/modes/instruments.py` *(new)*<br>`composer/modes/limb_mapper.py` *(new — Mode A)*<br>`composer/modes/air_instruments.py` *(new — Mode B)*<br>`composer/modes/christmas.py` *(new — Easter Egg)*<br>`composer/modes/router.py` *(new — wraps `Composer` for Mode D/A/B)*<br>`composer/styles/presets/unplugged.json` *(new)*<br>`composer/styles/presets/funk_band.json` *(new)* | *(Do NOT edit `composer/modes/` or `styles/`)* |
| **Custom Moves, Sub-Phases & Priority** | *(Do NOT edit `composer/moves/` or `composer/kinematics/`)* | `composer/moves/custom_fx.py` *(new)*<br>`composer/moves/subphase.py` *(new)*<br>`composer/moves/arbiter.py`<br>`composer/moves/dtw.py`<br>`composer/moves/tcn_runtime.py`<br>`composer/moves/recognizer.py`<br>`composer/kinematics/body.py` *(append new `Features` fields at end with defaults!)*<br>`datasets/moves/*/profile.json` *(new, never delete `.npz` clips!)* |
| **Composer vs. App Entrypoint** | `composer/app.py` *(CLI & keyboard mode/instrument/Christmas toggles via `PerformanceController`)*<br>`composer/ui/hud.py` *(Mode/Instrument HUD, Air Guitar strings, Christmas snow/bells badge)*<br>*(Agent 1 does **NOT** edit `composer/brain.py`!)* | `composer/brain.py` *(Hook `CustomMoveDirector` from `composer/moves/custom_fx.py` into `_translate_moves()` & `controls()`)*<br>`composer/moves/lab.py` *(Optional Lab HUD preview of sub-phases / complexity)*<br>*(Agent 2 does **NOT** edit `composer/app.py` or `composer/ui/hud.py`!)* |
| **Tests & Docs** | `tests/test_instruments_modes.py` *(new)*<br>`docs/CAPABILITIES.md` | `tests/test_custom_move_fx.py` *(new)*<br>`docs/CUSTOM_MOVES_FX.md` *(new)*<br>`docs/MOVES_LAB_GUIDE.md` |

---

## 4. Detailed Work Breakdown

### Agent 1 Scope — Real Instruments, Play Modes (A, B, D) & Christmas Bell Easter Egg
1. **C++20 Physical-Modeling & Multi-Instrument DSP (`realtime/`)**:
   - Pre-allocated, zero-heap Karplus-Strong / waveguide string & hammer-transient voices inside `Voice` (`Presets 18..24`: Grand Piano, Nylon Guitar, Steel Guitar, Electric Guitar, Electric/Slap Bass, Upright Bass, Christmas Sleigh Bells & Celesta).
   - Expand `PRESET_CHANGE` ceiling in `audio_engine.hpp` (`< 32`) and synthesize new `limb 3` percussion articulations (`37, 39, 41, 45, 48, 51, 56, 60, 61, 62, 64, 83`).
   - Verify Cortex-A35 real-time callback budget (`<< 2666 µs` for 128 frames) and `6/6` CTest.
2. **Three Selectable & Live-Toggleable Play Modes (`composer/modes/`)**:
   - **Mode D (`band` — Full-Body Band Conductor)**: Wraps `Composer` seamlessly + adds organic band genres (`unplugged` Grand Piano + Nylon Guitar + Upright Bass; `funk_band` Electric Guitar + Slap Bass + Acoustic Kit).
   - **Mode A (`limbs` — Limb-to-Instrument Mapper)**: Assigns independent instruments (`Piano`, `Nylon/Steel/Electric Guitar`, `Electric/Upright Bass`, `Drums`, `Synths`, `Christmas Bells`) to `L_ARM`, `R_ARM`, `L_LEG`, `R_LEG` with **Smart Harmonic Scale Lock** (every strike/strum lands in-key!) + live keyboard rig/limb cycling.
   - **Mode B (`air` — Air Instrument Hero Mode)**:
     - **Air Guitar**: Left hand height selects chord (`I–vi`), Right hand sweeping across waist/hip physically strums all 6 strings sequentially (`12–25 ms` per string) at hand speed; torso lean adds solo bend/crunch!
     - **Air Grand Piano**: Semicircular two-hand key zones with real wrist-velocity hammer dynamics + squat/left-leg sustain pedal!
     - **Air Drum Kit**: Spatial hit pads (`Snare`, `Hi-Hat`, `Toms`, `Crash/Ride`) + `Right Leg = Kick`, `Left Leg = Hat/Clap`.
3. **Optional Christmas Bell Easter Egg (`--christmas` CLI flag or live **`J`** key)**:
   - Layers sparkling Sleigh Bells (`MIDI 83`) on quarter-note beats, switches lead/chords option to Celesta & Sleigh Chimes (`Preset 24`), quotes optional festive chime motifs on bursts, and renders a subtle festive gold/crimson/snow HUD indicator!
4. **CLI & Live Keyboard UX (`composer/app.py`, `composer/ui/hud.py`)**:
   - CLI: `--play-mode {band,limbs,air}`, `--air-instrument {guitar,piano,drums}`, `--limb-presets L_ARM,R_ARM,L_LEG,R_LEG`, `--christmas`.
   - Live Keys: **`M`** cycles Play Mode (`Band -> Limbs -> Air`), **`I`** cycles active Air Instrument / Limb Rig, **`7`–`8`** selects new Acoustic/Band styles, **`J`** toggles Christmas Bell Easter Egg.

---

### Agent 2 Scope — Fluent Custom Moves, Sub-Phase Micro-Beats (*Quadradinho*) & Complexity Priority
1. **Real-Time Sub-Phase & Hip/Pelvis Micro-Beat Detector (`composer/moves/subphase.py` + `kinematics/body.py`)**:
   - Must strictly obey the **15-joint 2D `(x, y)` STM32MP257F-DK rule** (`l_hip 23`, `r_hip 24`, `l_shoulder 11`, `r_shoulder 12`, `l_knee 25`, `r_knee 26` — zero `z` depth!).
   - Track 2D pelvis mechanics: **left/right hip tilt oscillation** (`(l_hip_y - r_hip_y) / torso_scale` — captures each individual butt-cheek / hip-side drop!), **lateral pelvis excursion**, and **2D pelvis phase angle** (`atan2(hip_dy, hip_dx)` around the 4 quadrants of a *quadradinho*!).
   - Emit instantaneous `MoveEvent` sub-beats (e.g. `HIP_DROP_LEFT`, `HIP_DROP_RIGHT`, or custom move phase ticks) **on the exact frame each cheek/hip corner snaps downward**, without waiting `1.2 s` for a full clip window to finish!
2. **Personalized Custom Move Sound Profiles (`composer/moves/custom_fx.py` + `datasets/moves/<move>/profile.json`)**:
   - Allow every recorded move (`kakaka`, `quadradinho`, etc.) to have a customizable JSON sound profile (with smart defaults if no `profile.json` exists):
     - **`quadradinho` profile**: Fires a punchy **Phone / Phonk / Baile Funk beat** (`MIDI 64` phone chime / `MIDI 56` 808 cowbell + `MIDI 62` tamborzão / `808` sub note on `limb 2`) **every time a hip/butt cheek drops**, locking the backing groove into a syncopated Baile Funk / Phonk pocket while active!
     - **`kakaka` & user-recorded moves**: Configurable per-move signature riff, percussion hit, filter/sidechain envelope, and multi-bar groove/chord mood so every custom dance move has its own unmistakable sonic identity!
3. **Fluent Continuous Move Shaping & Complexity-Weighted Priority (`arbiter.py`, `dtw.py`, `tcn_runtime.py`, `brain.py`)**:
   - Compute a **Biomechanical Complexity Score** (`0..1`) for each custom move template (based on active joint count across arms + torso + hips + legs, directional reversals, and motion span).
   - Map higher complexity to higher `MoveArbiter` priority (`90..96`) and longer spotlight protection so complex multi-joint moves effortlessly override simple 1-limb Tier 1 triggers (`PUNCH`, `FOOT_STEP`, `OPEN_BURST`) and smoothly morph filter/reverb/groove parameters (`custom_move_fluency`) **throughout** the movement rather than abruptly switching after completion.
4. **Verification**:
   - Add `tests/test_custom_move_fx.py` testing *quadradinho* 4-corner / cheek-drop micro-beats, `kakaka` personalized profile loading, complexity priority over Tier 1 moves, and STM32 zero-MediaPipe/zero-TF import safety.
   - Run `MPLCONFIGDIR=/tmp/mplcache .venv-mac/bin/python -m unittest discover -s tests -v`.
