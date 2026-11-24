# Modules 4 and 5 — macOS / Cortex-A35 / OpenSTLinux

For the four-limb instrument, dance composer, and macOS instructions, start with
[MAC_SETUP.md](../MAC_SETUP.md). macOS now uses miniaudio CoreAudio for live audio.
The producer ABI is version 3, with smoothed per-limb gains (control group 6) and
optional callback timing telemetry. Rebuild the native library and engine together.
The following low-level instructions remain useful for standalone/board work.


This directory is a standalone C++20 implementation of the requested IPC ABI and
miniaudio audio engine, driven by the Python composer in `composer/`. It is independent of the earlier `include/cvdaw` engine:
use **one** engine/brain pipeline at a time. Its shared memory is `/cv_daw_shm`,
not the earlier `/cvdaw`. The existing musical brain/frontend must use this new
ABI/native producer bridge to drive this engine.

## Files and build

* `ipc_bridge.hpp`: 16-byte/aligned command ABI, 256-command wait-free SPSC,
  atomic controls, validated POSIX mapping/ownership.
* `ipc_bridge_c.cpp`: shared library exposing acquire/release atomic operations
  to Python; direct ctypes field writes into C++ atomics are not supported.
* `dsp_primitives.hpp`: smoothing, ADSR, eight-voice pool, RAM samples,
  octave-bandlimited Fourier saw tables, sine table, Cytomic TPT SVF, reverb,
  scalar/NEON bounded rational limiter.
* `audio_engine.hpp`: pure DSP `processBlock`, frame clock, bounded future-event
  heap, four two-bar pattern tables, independent stem volume/mute controls.
* `audio_engine.cpp`: WAV decoding at startup, miniaudio ALSA runtime, device
  geometry verification, RT startup hook and offline IPC demonstration.
* `rt_startup.hpp`: process memory lock, actual device-thread affinity/FIFO/FPCR.
* `stem_worker.hpp`: four preloaded stereo stems and real Rubber Band streaming
  worker; only its preallocated FIFO is touched from the DSP thread.
* `vision_mock_sender.py`: 60 Hz controls/events and native-consumer verification.

On a normal Linux build host, install CMake, a C++20 compiler, pthreads and Rubber
Band >=3.0 development files (Debian/Ubuntu package `librubberband-dev`). ALSA is
dynamically loaded by miniaudio; `libasound.so.2` must exist on the target.
Miniaudio 0.11.21 is vendored with its license, so no configure-time download is
needed. Build natively on the board:

```sh
cmake -S realtime -B realtime/build \
  -DCMAKE_BUILD_TYPE=Release -DCV_DAW_CORTEX_A35=ON \
  -DCV_DAW_WITH_RUBBERBAND=ON
cmake --build realtime/build --parallel 2
ctest --test-dir realtime/build --output-on-failure
```

The optimized targets use `-O3 -mcpu=cortex-a35 -ffast-math -ftree-vectorize`.
NEON is part of ARMv8-A AArch64: do not add the ARM32-only `-mfpu=neon` option.
Input finite checks inspect IEEE-754 bits so `-ffast-math` cannot erase them.
`-DCV_DAW_FAST_MATH=OFF` is available for numerical comparisons.

The [STM32 setup guide](../STM32_SETUP.md) documents cross-compilation with
the OpenSTLinux SDK, deployment and ABI checks.

For host-only functional testing, omit the Cortex flag and disable Rubber Band
if it is not installed. This build still contains real sample/synth/looper DSP:

```sh
cmake -S realtime -B realtime/build -DCV_DAW_WITH_RUBBERBAND=OFF
cmake --build realtime/build --parallel 2
ctest --test-dir realtime/build --output-on-failure
```

Linux CMake enables Rubber Band by default. An explicit build without it
still supports prealigned stems in fixed-tempo performance mode. Dynamic
time stretch requires Rubber Band.

## Linux deployment and IPC

Follow the [board setup guide](../STM32_SETUP.md) for the matching SDK, board
inventory and offline tests. Select the live PCM with `--alsa-device`. ALSA
reports the negotiated format, rate, channel count, period size and period
count at startup. Request alternatives with `--period` and `--periods` after
probing the device. Audio stays at 48 kHz stereo in the DSP.

Linux defaults to normal scheduling, with no CPU pinned or memory locked.
Use `--audio-cpu`, `--fifo-priority` and `--mlock` only after checking the
board permissions. The ALSA worker applies affinity and scheduling before
playback. On ARM64 the render thread enables FPCR.FZ. ALSA stream failures
terminate the session and report an error. An underrun is counted as an XRUN.

The [target validation protocol](../docs/target-validation.md) describes the
measurements required before changing RT policy or kernel settings.

## Command and DSP behavior

`AudioCommand` is exactly 16 bytes, alignment 16: limb/event/note/reserved at
bytes 0/1/2/3, value at 4, target frame at 8. `target_frame=0` means the earliest
sample of the next processing block that ingests the command. Future commands
use the engine's absolute rendered-frame domain, not wall-clock nanoseconds or
the DAC clock. Commands scheduled in the past execute at the earliest available
sample and increment `late_commands`. Queue capacity and future heap capacity
are both 256; queue-full drops newest, heap-full counts and drops newest.
Events with the same target frame retain producer order, including preset/mute
changes before note triggers. Future
events farther than ten seconds are rejected. One bounded 256-event ingestion
pass per block prevents producer floods from extending callback work indefinitely.

* NOTE_ON: limb 0..3, MIDI note 0..127, velocity in [0,1]. Allocates a pool voice
  or steals the oldest. Live hits record to the nearest sixteenth-note slot.
  Flag 1 in byte 3 requests the previous boundary for an immediate note.
* NOTE_OFF: release matching voices for that limb and note.
* MUTE_TOGGLE: toggle limb mute and immediately stop its active voices.
* LOOP_LOCK: value >=0.5 locks, <0.5 unlocks. Locked limbs ignore live NOTE_ON and
  replay their table on sixteenth boundaries. Muting preserves the pattern.
* PRESET_CHANGE: note_or_param selects preset 0..7; existing voices keep their
  selected waveform/sample until release. Presets 6 and 7 synthesize kick and snare.
* STEM_MUTE: limb MASTER, note_or_param 0..3; toggle that stem mute with smoothing.

Each limb table contains 32 slots and at most eight hits per slot. Live operation
is overdubbing: existing hits persist across two-bar turns; a full slot replaces
its last hit. There is no unbounded event list or callback allocation. The sample
clock and fractional beat phase preserve tempo continuity; smoothed BPM controls
samples per sixteenth (`48000*15/BPM`). Quarter-note beat semantics assume 4/4.
The engine does not perform motion-to-grid early/late quantization; that policy
belongs in the producer, which supplies target frames. In performance mode
the engine publishes the next boundary and grid interval as metric 13, with
tempo changes latched at each grid boundary.

Controls are read atomically once per block, then smoothed per sample, including
per-limb gains 0..1. Other parameters: cutoff
20..18000 Hz, send 0..1, bend -12..12 semitones, BPM 60..200, energy 0..1, stem
volumes 0..1. Filter low/band/high outputs are available; the engine uses lowpass.
Reverb uses two fixed cross-coupled comb delays. The rational master saturator
bounds output to [-1,1] with no lookahead; it is not a true-peak oversampling
limiter. NEON handles two stereo frames per limiter iteration on AArch64.

Rubber Band construction, padding/delay compensation, streaming and ratio updates
run on a CPU-0 worker. The DSP thread stores a target BPM and consumes independent
four-stem frames from a preallocated FIFO. The time ratio is source/target BPM.
4096-frame prebuffering (~85 ms), stretch latency and ratio slew limit stem tempo
response; they do not delay live limb voices. Starvation counts missing frames
and emits silence on that bus. Worker starvation/CPU budget under vision load
requires target measurement. Independent stretchers do not guarantee perfect
transient phase coherence across all four stems. See the
[Rubber Band streaming API](https://breakfastquay.com/rubberband/code-doc/classRubberBand_1_1RubberBandStretcher.html).

## Verification and limits

The tests cover queue full/empty/wrap and 200000 concurrent transfers, POSIX
cross-process attachment, command layout, smoothing convergence, filter stability,
finite limiter bounds, exact sample scheduling, 32-slot/two-bar loop playback,
tempo changes, sample note-off, stem mixing and allocation-free rendering. Linux
adds allocator/pthread linker guards (including uncontended mutexes) and a
seccomp child which kills the process if a tested processBlock call makes
any syscall (exit is allowed only to finish the test). This is runtime evidence
for the exercised paths, not a formal WCET proof. A Python/C++ process test runs
the mock sender against the real offline engine and requires acknowledgments.

CoreAudio has been exercised on the development Mac; camera access and video-based
composition were also tested (see the Spanish implementation report).
No STM32 board is connected here. Host tests cannot prove Cortex-A35 WCET, ALSA XRUN
behavior, driver timestamps or <35 ms physical motion-to-sound latency. Measure
all of those on STM32MP257F-DK under simultaneous camera/NPU/stem/thermal stress.
The renderer deliberately has no wall-clock calls; use an external profiler or
instrument the callback wrapper, outside processBlock, for timing measurements.
