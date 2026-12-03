"""Unit tests for Agent 1: Real Instruments, Play Modes (Band / 4-Limb Mapper / Air) & Christmas Easter Egg."""
from __future__ import annotations

import unittest

from composer.app import _build_parser
from composer.features import Features
from composer.modes import (
    EXTENDED_STYLES,
    EXTENDED_STYLE_ORDER,
    MIDI_SLEIGH_BELLS,
    PRESET_CHRISTMAS_BELLS,
    PerformanceController,
    parse_limb_assignment,
)
from composer.moves import MoveEvent
from composer.ui import handle_window_key


class InstrumentsAndModesTests(unittest.TestCase):
    def test_extended_acoustic_and_funk_band_styles_load_and_play(self):
        self.assertIn('unplugged', EXTENDED_STYLE_ORDER)
        self.assertIn('funk_band', EXTENDED_STYLE_ORDER)
        self.assertEqual(EXTENDED_STYLES['unplugged'].presets, (18, 19, 23, 17))
        self.assertEqual(EXTENDED_STYLES['funk_band'].presets, (20, 21, 22, 13))

        for style_key in ('unplugged', 'funk_band'):
            ctrl = PerformanceController(seed=7, genre=style_key, play_mode='band')
            evs = []
            for n in range(120):
                evs.extend(
                    ctrl.update(
                        Features(energy=0.65, right_height=0.70, legs_visible=True, leg_energy=0.65),
                        n * 1600,
                        n / 30.0,
                    )
                )
            preset_evs = [e.note for e in evs if e.kind == 4]
            self.assertEqual(tuple(preset_evs[:4]), EXTENDED_STYLES[style_key].presets)
            self.assertGreater(sum(1 for e in evs if e.kind == 0), 15)

    def test_mode_a_four_limb_mapper_custom_assignments_and_strikes(self):
        parsed = parse_limb_assignment('piano,electric_guitar,electric_bass,drums')
        self.assertEqual(parsed, ('piano', 'electric_guitar', 'electric_bass', 'drums'))

        ctrl = PerformanceController(
            seed=7,
            genre='funk_band',
            play_mode='limbs',
            limb_presets='piano,electric_guitar,electric_bass,drums',
        )
        # Frame 0 emits PRESET_CHANGE (18, 21, 22, 13) across the 4 limbs.
        init_evs = ctrl.update(Features(tracked=True, left_height=0.5, right_height=0.5), 0, 0.0)
        self.assertEqual([e.note for e in init_evs if e.kind == 4], [18, 21, 22, 13])

        # Strike Left Arm (Grand Piano chord), Right Arm (Electric Guitar lead), Left Leg (Slap Bass), Right Leg (Kick)!
        hit_evs = ctrl.update(
            Features(
                tracked=True,
                left_height=0.72,
                left_speed=3.4,
                left_vy=-2.1,
                right_height=0.80,
                right_speed=3.8,
                right_vy=-2.4,
                moves=(
                    MoveEvent('KNEE_STOMP', 'left', 0.90),
                    MoveEvent('FOOT_STEP', 'right', 0.72),
                ),
            ),
            4800,
            0.25,
        )
        limbs_triggered = {e.limb for e in hit_evs if e.kind == 0}
        self.assertEqual(limbs_triggered, {0, 1, 2, 3})

        # Vibrato pitch bend activates on Electric Guitar when wrist shakes!
        c_snap = ctrl.controls(Features(tracked=True, right_speed=3.2, torso_lean=0.4))
        self.assertNotEqual(c_snap['bend'][1], 0.0)

    def test_mode_b_air_guitar_6_string_strum_piano_sustain_and_spatial_drums(self):
        # 1) 6-String Air Guitar: sweeping right hand downward from 0.72 -> 0.22 strums all 6 strings sequentially!
        air = PerformanceController(seed=7, genre='unplugged', play_mode='air', air_instrument='guitar')
        air.update(Features(tracked=True, left_height=0.25, right_height=0.72, right_speed=0.2), 0, 0.0)
        down_evs = air.update(
            Features(tracked=True, left_height=0.25, right_height=0.22, right_speed=3.5, right_vy=-3.0),
            1600,
            0.10,
        )
        gtr_ons = [e for e in down_evs if e.kind == 0 and e.limb == 0]
        self.assertEqual(len(gtr_ons), 6, f'Expected all 6 guitar strings on full down-strum, got {len(gtr_ons)}')
        # Down-strum plays low string -> high string in ascending pitch & ascending sample frame order!
        self.assertLess(gtr_ons[0].note, gtr_ons[-1].note)
        self.assertLess(gtr_ons[0].frame, gtr_ons[-1].frame)

        # Up-strum (`0.20 -> 0.72`) reverses string order (high string -> low string)!
        up_evs = air.update(
            Features(tracked=True, left_height=0.25, right_height=0.72, right_speed=3.5, right_vy=3.0),
            9600,
            0.30,
        )
        up_ons = [e for e in up_evs if e.kind == 0 and e.limb == 0]
        self.assertEqual(len(up_ons), 6)
        self.assertGreater(up_ons[0].note, up_ons[-1].note)

        # 2) Air Grand Piano: squat engages damper sustain pedal (> 2s note length vs < 0.7s dry)!
        air.cycle_sub_option(1)  # guitar -> piano
        self.assertEqual(air.air_mode.instrument, 'piano')
        dry_evs = air.update(
            Features(tracked=True, right_height=0.6, right_speed=2.6, right_vy=-1.9, squat_depth=0.0),
            16000,
            0.50,
        )
        ped_evs = air.update(
            Features(tracked=True, right_height=0.7, right_speed=2.8, right_vy=-2.1, squat_depth=0.55),
            28000,
            0.80,
        )
        dry_dur = next(e.frame for e in dry_evs if e.kind == 1 and e.limb == 1) - next(
            e.frame for e in dry_evs if e.kind == 0 and e.limb == 1
        )
        ped_dur = next(e.frame for e in ped_evs if e.kind == 1 and e.limb == 1) - next(
            e.frame for e in ped_evs if e.kind == 0 and e.limb == 1
        )
        self.assertGreater(ped_dur, dry_dur * 3)

        # 3) Spatial Air Drum Kit: high left strike hits Crash (49), high right strike hits Ride Bell (51)!
        air.cycle_sub_option(1)  # piano -> drums
        self.assertEqual(air.air_mode.instrument, 'drums')
        drum_evs = air.update(
            Features(
                tracked=True,
                left_height=0.85,
                left_speed=3.2,
                left_vy=-2.2,
                right_height=0.85,
                right_speed=3.2,
                right_vy=-2.2,
                moves=(MoveEvent('KNEE_STOMP', 'right', 0.92),),
            ),
            40000,
            1.10,
        )
        drum_notes = {e.note for e in drum_evs if e.kind == 0}
        self.assertIn(49, drum_notes)
        self.assertIn(51, drum_notes)
        self.assertIn(36, drum_notes)

    def test_christmas_bell_easter_egg_and_live_keyboard_toggles(self):
        ctrl = PerformanceController(seed=7, genre='house', play_mode='band', christmas=True)
        self.assertTrue(ctrl.christmas_active)

        all_evs = []
        for n in range(40):
            mvs = (MoveEvent('OPEN_BURST', 'both', 0.92),) if n == 10 else ()
            all_evs.extend(
                ctrl.update(
                    Features(energy=0.65, legs_visible=True, leg_energy=0.60, moves=mvs),
                    n * 2400,
                    n / 20.0,
                )
            )
        # Preset 24 (Christmas Bells & Celesta) + MIDI 83 (Sleigh Jingle Bells) + celebratory chime hook!
        self.assertTrue(any(e.kind == 4 and e.limb == 1 and e.note == PRESET_CHRISTMAS_BELLS for e in all_evs))
        self.assertTrue(any(e.kind == 0 and e.limb == 3 and e.note == MIDI_SLEIGH_BELLS for e in all_evs))
        self.assertGreaterEqual(sum(1 for e in all_evs if e.kind == 0 and e.limb == 1), 8)

        # Verify keyboard shortcuts: M (mode), I (sub-option), Z (single limb), J (Christmas), 7 (unplugged).
        handle_window_key(ord('m'), ctrl)
        self.assertEqual(ctrl.play_mode, 'limbs')
        handle_window_key(ord('z'), ctrl)
        handle_window_key(ord('j'), ctrl)
        self.assertFalse(ctrl.christmas_active)
        handle_window_key(ord('7'), ctrl)
        self.assertEqual(ctrl.genre_key, 'unplugged')

        parser = _build_parser()
        args = parser.parse_args([
            '--style', 'funk_band',
            '--play-mode', 'limbs',
            '--limb-presets', 'piano,nylon_guitar,upright_bass,drums',
            '--christmas',
        ])
        self.assertEqual(args.genre, 'funk_band')
        self.assertEqual(args.play_mode, 'limbs')
        self.assertTrue(args.christmas)

    def test_foreshortening_calibrator_idle_beat_gate_and_core_body_head_sounds(self):
        from composer.features import FeatureExtractor
        from tests.test_moves import _pose

        ext = FeatureExtractor()
        ctrl = PerformanceController(seed=7, genre='house', play_mode='band')

        # 1) Planted feet while leaning torso forward (`sh_y` drops closer to `hip_y`, shrinking 2D torso scale!):
        #    Ankles stay planted at y=0.95 -> calibrated `leg_energy` stays ~0 and ZERO phantom kicks/stomps fire!
        def planted_pose(sh_y=0.35):
            pts = _pose(l_sh=(0.40, sh_y, 0.0), r_sh=(0.60, sh_y, 0.0))
            pts[27] = (0.44, 0.95, 0.0, 0.98)
            pts[28] = (0.56, 0.95, 0.0, 0.98)
            return pts

        idle_drums = []
        for i in range(45):
            t = i / 30.0
            # Simulate upper-body lean foreshortening without moving feet at all!
            sh_y = 0.35 + (0.06 if 15 <= i <= 30 else 0.0)
            pts = planted_pose(sh_y)
            raw_f = ext.update(pts, t)
            cal_f = ctrl.calibrate_features(raw_f, pts, t)
            self.assertLess(cal_f.leg_energy, 0.12)
            evs = ctrl.update(cal_f, i * 1600, t)
            idle_drums.extend(e for e in evs if e.kind == 0 and e.limb == 3)
        self.assertEqual(idle_drums, [], 'Standing with planted feet & no groove intent should emit zero phantom beats!')

        # 2) Moving the HEAD by default produces melodic notes (nod + tilt dyads)!
        head_evs = ctrl.update(
            Features(tracked=True, energy=0.25, head_nod_vel=-1.35, head_pitch=0.45, head_tilt=0.55),
            80000,
            2.0,
        )
        self.assertTrue(any(e.kind == 0 and e.limb == 1 for e in head_evs), 'Head movement should produce lead notes')

        # 3) Shoulder shimmy & Hip sway actively produce chord chucks, claps/congas, and groove bass!
        core_evs = ctrl.update(
            Features(tracked=True, energy=0.45, shoulder_bounce=0.72, hip_sway=0.55),
            96000,
            2.6,
        )
        self.assertTrue(any(e.kind == 0 and e.limb == 0 for e in core_evs), 'Shoulder bounce should comp chords')
        self.assertTrue(any(e.kind == 0 and e.limb == 2 for e in core_evs), 'Hip sway should pluck groove bass')
        self.assertTrue(any(e.kind == 0 and e.limb == 3 and e.note in (39, 61) for e in core_evs))

        # 4) Gentle 4-Limb arm glide (`speed=0.85`) produces multi-note duet harmony without needing hard jabs!
        limbs_ctrl = PerformanceController(
            seed=7, genre='unplugged', play_mode='limbs', limb_presets='piano,nylon_guitar,upright_bass,drums'
        )
        limbs_ctrl.update(Features(tracked=True, left_height=0.35, right_height=0.30, left_speed=0.1, right_speed=0.1), 0, 0.0)
        glide_evs = limbs_ctrl.update(
            Features(tracked=True, left_height=0.55, right_height=0.52, left_speed=0.90, right_speed=0.95, expansion=0.50),
            4800,
            0.25,
        )
        # Left arm strums 4-note chord + anchors Upright Bass (limb 2), Right arm plays duet harmony (>= 2 notes)!
        self.assertGreaterEqual(sum(1 for e in glide_evs if e.kind == 0 and e.limb == 0), 3)
        self.assertGreaterEqual(sum(1 for e in glide_evs if e.kind == 0 and e.limb == 1), 2)
        self.assertGreaterEqual(sum(1 for e in glide_evs if e.kind == 0 and e.limb == 2), 1)


if __name__ == '__main__':
    unittest.main()
