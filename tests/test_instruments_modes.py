from __future__ import annotations

import unittest

from composer.app import _build_parser
from composer.features import Features
from composer.modes import (
    EXTENDED_STYLES,
    EXTENDED_STYLE_ORDER,
    PerformanceController,
    parse_limb_assignment,
)
from composer.moves import MoveEvent
from composer.ui import handle_window_key


class InstrumentsAndModesTests(unittest.TestCase):
    def test_acoustic_style_loads_and_plays(self):
        self.assertIn('unplugged', EXTENDED_STYLE_ORDER)
        self.assertEqual(EXTENDED_STYLES['unplugged'].presets, (18, 19, 23, 17))

        for style_key in ('unplugged',):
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
        parsed = parse_limb_assignment('rhodes,electric_guitar,drums,drums')
        self.assertEqual(parsed, ('rhodes', 'electric_guitar', 'drums', 'drums'))

        ctrl = PerformanceController(
            seed=7,
            genre='lofi',
            play_mode='limbs',
            limb_presets='rhodes,electric_guitar,drums,drums',
        )
        # Frame 0 emits PRESET_CHANGE (9, 21, 13, 13) across the 4 limbs.
        init_evs = ctrl.update(Features(tracked=True, left_height=0.5, right_height=0.5), 0, 0.0)
        self.assertEqual([e.note for e in init_evs if e.kind == 4], [9, 21, 13, 13])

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

    def test_live_modes_and_removed_options(self):
        ctrl = PerformanceController()
        handle_window_key(ord('m'), ctrl)
        self.assertEqual(ctrl.play_mode, 'limbs')
        allowed = {'nylon_guitar', 'electric_guitar', 'drums', 'rhodes', 'synth', 'marimba'}
        for _ in range(len(allowed)):
            ctrl.cycle_single_limb(0)
            self.assertIn(ctrl.limbs_mode.limb_keys[0], allowed)
        for name in ('piano', 'steel_guitar', 'electric_bass', 'upright_bass', 'latin_perc', 'xmas', 'christmas_bells'):
            with self.subTest(instrument=name), self.assertRaises(ValueError):
                parse_limb_assignment(f'{name},rhodes,synth,drums')
        parser = _build_parser()
        choices = next(action.choices for action in parser._actions if action.dest == 'genre')
        self.assertEqual(set(choices), {'unplugged', 'lofi', 'latin', 'synthwave', 'dnb', 'rock', 'techno', 'disco', 'afrobeat'})
        self.assertFalse(any('--christmas' in action.option_strings for action in parser._actions))

    def test_foreshortening_calibrator_idle_beat_gate_and_core_body_head_sounds(self):
        from composer.features import FeatureExtractor
        from tests.test_moves import _pose

        ext = FeatureExtractor()
        ctrl = PerformanceController(seed=7, genre='lofi', play_mode='band')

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
            seed=7, genre='unplugged', play_mode='limbs', limb_presets='rhodes,nylon_guitar,synth,drums'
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


if __name__ == '__main__':
    unittest.main()
