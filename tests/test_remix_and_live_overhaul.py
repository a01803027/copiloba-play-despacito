"""Comprehensive tests for Live-Feel Overhauls + Real-Time Song Playback & Body Remixing."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

from composer.app import _build_parser
from composer.brain import Composer
from composer.features import Features
from composer.modes import PerformanceController
from composer.modes.air_instruments import AirInstrumentMode, AirPose, AirSettings
from composer.modes.ensemble import Ensemble
from composer.moves import MoveEvent
from composer.remix import (
    CMD_SONG_SEEK,
    CMD_STEM_SET_MUTE_BASE,
    CMD_STUTTER_ROLL,
    CMD_TAPE_STOP,
    EVENT_STEM_CMD,
    LIMB_MASTER,
    load_song_pack,
)
from composer.remix_prep import generate_demo_song_pack, prepare_song_pack, _write_stereo_wav
from composer.rhythm import MultiSourceTempoTracker
from composer.styles import get_style
from composer.wearable import LedShirtOrchestrator, MockWearableTransport, STYLE_PALETTE_IDS, encode_fx
from tests.test_air_redesign import landmarks


class LiveOverhaulAndRemixTests(unittest.TestCase):
    def test_phase_locked_tempo_tracker_and_composer_call_response(self):
        tracker = MultiSourceTempoTracker(initial_bpm=110.0)
        freq = 110.0 / 60.0
        for i in range(120):
            t = i / 30.0
            hip_y = 0.65 + 0.06 * math.sin(2.0 * math.pi * freq * t)
            tracker.update(t, hip_y=hip_y, head_y=0.4, arm_speed=0.0, bpm_min=80.0, bpm_max=150.0)
        self.assertGreater(tracker.confidence, 0.55)
        self.assertGreaterEqual(tracker.beat_phase, 0.0)
        self.assertLess(tracker.beat_phase, 1.0)

        # Conversational Call-and-Response: registering a performer call ducks immediate lead
        # and prompts PhraseSequencer to echo a consonant scale-locked answer on off-beat slots!
        brain = Composer(seed=7, genre='lofi')
        brain.update(Features(energy=0.65, legs_visible=True, leg_energy=0.65), 0, 0.0)
        brain.register_performer_call((0, 4), frame=4800)
        self.assertEqual(brain._call_degrees, (0, 4))
        resp_evs = []
        for step in range(1, 56):
            resp_evs.extend(
                brain.update(
                    Features(energy=0.65, right_height=0.65, legs_visible=True, leg_energy=0.65,
                             body_bpm=84.0, body_bpm_confidence=0.80, beat_phase=0.15),
                    4800 + step * 1600,
                    0.1 + step / 30.0,
                )
            )
        allowed = {(brain.profile.base_midi + s) % 12 for s in brain.profile.scale}
        lead_notes = [e.note for e in resp_evs if e.kind == 0 and e.limb == 1]
        self.assertGreaterEqual(len(lead_notes), 2)
        for n in lead_notes:
            self.assertIn(n % 12, allowed)

    def test_air_piano_harmonic_magnet_and_keybed_hold_sustain(self):
        mode = AirInstrumentMode(get_style('lofi'), 'piano', AirSettings(2.0, 2, harmonic_magnet=True))
        scale_pcs = {(mode.style.base_midi + s) % 12 for s in mode.style.scale}
        # Lower plane (y >= -0.04) magnetizes out-of-scale borderline pitches into scale;
        # upper row (y < -0.04) unlocks full chromatic accidentals.
        in_scale_hits = sum(
            1 for k in range(-20, 21)
            if (mode.piano_key_expressive(k * 0.04, 0.12) % 12) in scale_pcs
        )
        self.assertEqual(in_scale_hits, 41)

        # Pressing deeper into the keybed extends sustain beyond initial note duration.
        p0 = AirPose.from_landmarks(landmarks(left=(-0.50, 0.0), right=(0.50, 0.0)), 0.0, 1.0)
        p1 = AirPose.from_landmarks(landmarks(left=(-0.50, 0.14), right=(0.50, 0.0)), 0.05, 1.0)
        mode.update(Features(), 0, 0.0, 100.0, pose=p0)
        strike_evs = mode.update(Features(), 2400, 0.05, 100.0, pose=p1)
        note = next(e.note for e in strike_evs if e.kind == 0)
        initial_end = mode.playing_notes[note]
        # Hold hand deeper (+0.20 below strike_y) across continuous 20 FPS frames -> extends end frame!
        for k in range(2, 12):
            ts = k * 0.05
            p_hold = AirPose.from_landmarks(landmarks(left=(-0.50, 0.34), right=(0.50, 0.0)), ts, 1.0)
            mode.update(Features(), round(ts * 48000), ts, 100.0, pose=p_hold)
        self.assertGreater(mode.playing_notes[note], initial_end)

    def test_ensemble_shared_chord_and_dynamic_spatial_panning(self):
        from tests.test_ensemble import pose

        ens = Ensemble(get_style('lofi'), 112.0, 4)
        # Players positioned from left to right across the camera frame.
        f = ens.observe([pose(0.82), pose(0.60), pose(0.38), pose(0.18)], 0.0, 1.0, mirror=True)
        self.assertTrue(f.tracked)
        ctrl = ens.controls()
        # Different stage positions yield distinct stereo pans across instrument buses!
        self.assertNotEqual(ctrl['pan'][0], ctrl['pan'][1])
        self.assertNotEqual(ctrl['pan'][2], ctrl['pan'][3])

    def test_demo_song_pack_and_single_wav_fast_numpy_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            demo_dir = generate_demo_song_pack(root / 'demo')
            pack = load_song_pack(demo_dir)
            self.assertAlmostEqual(pack.bpm, 104.0)
            self.assertEqual(pack.key_name, 'Am')
            for p in pack.stem_paths():
                self.assertTrue(p.is_file())
                self.assertGreater(p.stat().st_size, 100_000)

            # Single stereo WAV -> pure-NumPy 4-stem separator + auto BPM & Key detection!
            sr = 48_000
            t = np.arange(sr * 3, dtype=np.float32) / sr
            # Synthesize 120 BPM kick + A2 bass + A4 center vocal + stereo E5 pad.
            beat_env = np.exp(-16.0 * (t % 0.5)).astype(np.float32)
            l_ch = (0.35 * np.sin(2 * np.pi * 110.0 * t)
                    + 0.30 * np.sin(2 * np.pi * 440.0 * t)
                    + 0.25 * beat_env * np.sin(2 * np.pi * 60.0 * t)
                    + 0.15 * np.sin(2 * np.pi * 659.25 * t))
            r_ch = (0.35 * np.sin(2 * np.pi * 110.0 * t)
                    + 0.30 * np.sin(2 * np.pi * 440.0 * t)
                    + 0.25 * beat_env * np.sin(2 * np.pi * 60.0 * t)
                    - 0.15 * np.sin(2 * np.pi * 659.25 * t))
            src_wav = root / 'track.wav'
            _write_stereo_wav(src_wav, np.stack([l_ch, r_ch], axis=1))

            out_dir = prepare_song_pack(src_wav, root / 'split_pack', fast=True)
            split_pack = load_song_pack(out_dir)
            self.assertTrue(72.0 <= split_pack.bpm <= 164.0)
            meta = json.loads((out_dir / 'song.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['separator'], 'numpy_hpss_ms')
            for p in split_pack.stem_paths():
                self.assertTrue(p.is_file())

    def test_song_remix_body_dj_and_join_the_band_stem_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = generate_demo_song_pack(Path(tmp) / 'demo')
            pack = load_song_pack(demo_dir)
            ctrl = PerformanceController(seed=7, song_pack=pack, play_mode='remix')
            self.assertTrue(ctrl.song_loaded)
            self.assertEqual(ctrl.play_mode, 'remix')
            self.assertAlmostEqual(ctrl.bpm, 104.0)

            # 1) Planted feet -> Breakdown (drums & bass ducked, vocals & chords clear!)
            c_still = ctrl.controls(Features(tracked=True, energy=0.25, legs_visible=True, leg_energy=0.02))
            self.assertLess(c_still['stem_volumes'][0], 0.25)
            self.assertGreater(c_still['stem_volumes'][2], 0.80)

            # 2) Active dancing -> Full Groove Mix!
            c_dance = ctrl.controls(Features(tracked=True, energy=0.80, legs_visible=True, leg_energy=0.82))
            self.assertGreater(c_dance['stem_volumes'][0], 0.80)
            self.assertGreater(c_dance['stem_volumes'][1], 0.80)

            # 3) ARMS_CROSS_CUT -> Vocal Acapella Isolation!
            c_cross = ctrl.controls(Features(tracked=True, energy=0.5, arms_crossed=True))
            self.assertEqual(c_cross['stem_volumes'][0], 0.0)
            self.assertGreater(c_cross['stem_volumes'][2], 0.90)

            # 4) BODY_FREEZE -> Vocal echo tail spike!
            c_freeze = ctrl.controls(Features(tracked=True, energy=0.1, body_frozen=True))
            self.assertGreater(c_freeze['delay_send'], 0.75)

            # 5) DOUBLE_ARM_RISE -> Progressive DJ Stutter Roll -> OVERHEAD_DROP releases!
            evs_rise = ctrl.update(Features(tracked=True, soundwave_rise=0.80), 4800, 0.1)
            self.assertTrue(
                any(e.limb == LIMB_MASTER and e.kind == EVENT_STEM_CMD and e.note == CMD_STUTTER_ROLL and e.value > 0
                    for e in evs_rise)
            )
            evs_drop = ctrl.update(
                Features(tracked=True, soundwave_rise=0.0, moves=(MoveEvent('OVERHEAD_DROP', 'both', 0.95),)),
                9600, 0.2,
            )
            self.assertTrue(
                any(e.limb == LIMB_MASTER and e.kind == EVENT_STEM_CMD and e.note == CMD_STUTTER_ROLL and e.value == 0.0
                    for e in evs_drop)
            )

            # 6) Join the Band: switching to Air Guitar mutes 'other' (stem 3), Air Drums mutes 'drums' (stem 0)!
            ctrl.set_play_mode('air')
            evs_air_g = ctrl.update(Features(tracked=True), 14400, 0.3)
            self.assertTrue(
                any(e.limb == LIMB_MASTER and e.kind == EVENT_STEM_CMD and e.note == CMD_STEM_SET_MUTE_BASE + 3 and e.value == 1.0
                    for e in evs_air_g)
            )
            ctrl.air_mode.set_instrument('drums')
            ctrl._sync_song_stem_mutes()
            evs_air_d = ctrl.update(Features(tracked=True), 19200, 0.4)
            self.assertTrue(
                any(e.limb == LIMB_MASTER and e.kind == EVENT_STEM_CMD and e.note == CMD_STEM_SET_MUTE_BASE + 0 and e.value == 1.0
                    for e in evs_air_d)
            )

            # 7) Restart & Tape-Stop commands stay valid under ABI v3!
            ctrl.restart_song()
            ctrl.toggle_tape_stop()
            ctrl.set_play_mode('remix')
            evs_deck = ctrl.update(Features(tracked=True), 24000, 0.5)
            self.assertTrue(any(e.note == CMD_SONG_SEEK for e in evs_deck))
            self.assertTrue(any(e.note == CMD_TAPE_STOP for e in evs_deck))

    def test_wearable_new_palettes_and_squat_dive_stay_within_20_bytes(self):
        self.assertIn('unplugged', STYLE_PALETTE_IDS)
        self.assertIn('remix', STYLE_PALETTE_IDS)
        cmd_sd = encode_fx('SD', 0.85)
        self.assertTrue(cmd_sd.endswith('\n') and len(cmd_sd.encode('ascii')) <= 20)

        mock_tx = MockWearableTransport()
        shirt = LedShirtOrchestrator(mock_tx, state_hz=25.0)
        mock_tx.events.clear()
        shirt.update(Features(tracked=True, squat_depth=0.65), None, now=1.0)
        self.assertTrue(any(ev.startswith('FX SD,') for ev in mock_tx.events))
        for ev in list(mock_tx.events) + list(mock_tx.states):
            self.assertLessEqual(len(ev.encode('ascii')), 20)

    def test_cli_song_flags_and_stm32_zero_heavy_imports(self):
        parser = _build_parser()
        args = parser.parse_args(['--song', 'songs/sunset_groove', '--no-stretch-stems', '--fast-split'])
        self.assertEqual(args.song, Path('songs/sunset_groove'))
        self.assertTrue(args.no_stretch_stems)
        self.assertTrue(args.fast_split)

        script = """
import sys
for name in ('tensorflow', 'keras', 'mediapipe', 'bleak', 'serial', 'stai_mpu', 'demucs', 'librosa', 'scipy'):
    sys.modules[name] = None
from composer.remix import SongPack, SongRemixerMode, load_song_pack
from composer.modes import PerformanceController
PerformanceController()
"""
        subprocess.run([sys.executable, '-c', script], check=True)


if __name__ == '__main__':
    unittest.main()
