import json
import os
import unittest
from unittest.mock import patch

from composer.modes import PerformanceController
from composer.modes.ensemble import BUSES
from composer.ui.control import MenuControl


class MenuControlTests(unittest.TestCase):
    def setUp(self):
        self.read_fd, self.write_fd = os.pipe()
        self.addCleanup(os.close, self.read_fd)
        self.addCleanup(os.close, self.write_fd)
        with patch('composer.ui.control.sys.stdin') as stream:
            stream.fileno.return_value = self.read_fd
            self.menu = MenuControl(None)
        self.composer = PerformanceController()

    def apply(self, kind, payload):
        self.menu.apply((kind, payload), self.composer, None)

    def test_partial_and_coalesced_commands(self):
        os.write(self.write_fd, b'{"tipo":"detener",')
        self.assertIsNone(self.menu.poll())
        os.write(self.write_fd, b'"payload":null}\n' + json.dumps(
            {'tipo': 'modo_instrumento', 'payload': 'guitarra'}).encode() + b'\n')
        self.assertEqual(self.menu.poll(), ('modo_instrumento', 'guitarra'))

    def test_switch_and_mute(self):
        self.apply('modo_baile', 'disco')
        self.assertEqual(self.composer.genre_key, 'disco')
        self.apply('extremidades', dict(brazo_der='ELECTRICA', brazo_izq='MARIMBA',
                                       pierna_der='BATERIA', pierna_izq=None))
        self.assertEqual(self.composer.limbs_mode.limb_keys,
                         ['marimba', 'electric_guitar', 'rhodes', 'drums'])
        self.assertEqual(self.menu.muted, {2})
        self.apply('fiesta', {})
        self.assertTrue(self.menu.paused)
        self.apply('fiesta', {'2': 'CONGAS'})
        self.assertEqual(self.menu.party.roles[1], 'congas')
        self.assertEqual(set(range(4)) - self.menu.muted, {BUSES['congas']})
        self.apply('detener', None)
        self.assertIsNone(self.menu.party)
        self.assertTrue(self.menu.paused)
        self.apply('modo_instrumento', 'bateria')
        self.assertFalse(self.menu.paused)
        self.assertEqual(self.composer.air_mode.instrument, 'drums')

    def test_direct_strokes_require_excursion_and_rearm(self):
        from dataclasses import replace
        from composer.features import Features
        from composer.modes.air_instruments import AirPose, demo_landmarks

        self.apply('extremidades', dict(brazo_der='PIANO', brazo_izq=None,
                                       pierna_der=None, pierna_izq=None))
        pose = AirPose.from_landmarks(demo_landmarks(0), 0, 1)
        hits = []
        heights = [0, .04, 0, .05, .01, .12, .28, .34, .32, .35, .10, .12, .36]
        for i, y in enumerate(heights):
            sample = replace(pose, timestamp=i/30, hands=(None, (0, y)))
            features = Features(right_vy=-2, right_height=.5, torso_lean=.8)
            events = self.composer.update(features, i*1600, i/30, pose=sample)
            notes = [e for e in events if e.kind == 0]
            if notes:
                self.assertEqual([e.limb for e in notes], [1])
                self.assertFalse(any(e.kind == 1 for e in events))
                hits.append(i)
        self.assertEqual(hits, [6, 12])
        releases = self.composer.update(features, 70000, 1.5, pose=sample)
        self.assertTrue(any(e.kind == 1 and e.limb == 1 for e in releases))

    def test_knee_fallback_does_not_play_a_planted_foot(self):
        from composer.features import Features
        from composer.modes.air_instruments import AirPose, demo_landmarks

        self.apply('extremidades', dict(brazo_der=None, brazo_izq=None,
                                       pierna_der='BATERIA', pierna_izq='PIANO'))
        for i in range(24):
            points = demo_landmarks(0)
            for joint, y in ((25, .66), (26, .69), (27, .90), (28, .94)):
                x, _, z, _ = points[joint]
                visible = joint < 27 or i < 8 or i >= 16
                points[joint] = (x, y, z, float(visible))
            pose = AirPose.from_landmarks(points, i/30, 1)
            f = self.composer.calibrate_features(Features(), points, i/30)
            events = self.composer.update(f, i*1600, i/30, pose=pose)
            self.assertFalse(any(e.kind == 0 for e in events))

    def test_strike_start_height_and_direct_controls(self):
        from dataclasses import replace
        from composer.features import Features
        from composer.modes.air_instruments import AirPose, demo_landmarks
        from composer.modes.instruments import PRESET_MARIMBA

        self.apply('extremidades', dict(brazo_der='BATERIA', brazo_izq='MARIMBA',
                                       pierna_der=None, pierna_izq='ELECTRICA'))
        pose = AirPose.from_landmarks(demo_landmarks(0), 0, 1)
        features = Features(right_vy=-3.0, left_vy=-4.0, torso_lean=0.8)
        controls = self.composer.controls(features)
        self.assertEqual(controls['bend'], [0.0] * 4)
        self.assertEqual(controls['cutoff'], [13500.0] * 4)
        self.assertEqual(controls['sidechain'], 0.0)

        def play(start_y):
            self.composer.limbs_mode.reset_direct_gestures()
            setup = self.composer.update(features, 0, 0, pose=replace(
                pose, hands=((0, start_y), (0, start_y))))
            hit = self.composer.update(features, 1600, 1/30, pose=replace(
                pose, timestamp=1/30, hands=((0, 0.9), (0, 0.9))))
            return setup, [e.note for e in hit if e.kind == 0]

        setup, high = play(0.0)
        _, low = play(0.6)
        self.assertTrue(any(e.kind == 4 and e.limb == 0 and e.note == PRESET_MARIMBA for e in setup))
        self.assertGreater(high[0], low[0])
        self.assertEqual([high[1], low[1]], [51, 45])

    def test_edit_during_playing_only_resets_changed_limb(self):
        from dataclasses import replace
        from composer.features import Features
        from composer.modes.air_instruments import AirPose, demo_landmarks

        payload = dict(brazo_der='PIANO', brazo_izq=None, pierna_der=None, pierna_izq=None)
        self.apply('extremidades', payload)
        pose = AirPose.from_landmarks(demo_landmarks(0), 0, 1)
        features = Features(right_vy=-3.0)
        self.composer.update(features, 0, 0, pose=replace(pose, hands=(None, (0, 0))))
        self.apply('extremidades', dict(payload, pierna_izq='MARIMBA'))
        self.assertEqual(self.menu.changed_limbs, {2})
        hit = replace(pose, timestamp=1/30, hands=(None, (0, .24)))
        self.assertTrue(any(e.kind == 0 and e.limb == 1
                            for e in self.composer.update(features, 1600, 1/30, pose=hit)))
        self.apply('extremidades', dict(payload, pierna_izq='SYNTHE'))
        self.assertTrue(any(e.kind == 1 and e.limb == 1
                            for e in self.composer.update(features, 60000, 1.25, pose=hit)))

    def test_multidirectional_strokes_survive_brief_blur(self):
        from composer.modes.limb_mapper import ArmStroke
        for dx, dy in [(1, 0), (-1, 0), (0, -1), (0, 1)]:
            stroke = ArmStroke()
            self.assertIsNone(stroke.update((0, 0), 0))
            self.assertIsNone(stroke.update((.07*dx, .07*dy), .033))
            self.assertIsNone(stroke.update(None, .066))
            self.assertIsNotNone(stroke.update((.15*dx, .15*dy), .10))
            self.assertIsNone(stroke.update((.18*dx, .18*dy), .133))
            self.assertIsNone(stroke.update((.55*dx, .55*dy), .40))

    def test_light_steps_do_not_require_peak_speed_at_peak_lift(self):
        from dataclasses import replace
        from composer.features import Features
        from composer.modes.air_instruments import AirPose, demo_landmarks
        self.apply('extremidades', dict(brazo_der=None, brazo_izq=None,
                                       pierna_der='BATERIA', pierna_izq=None))
        pose = AirPose.from_landmarks(demo_landmarks(0), 0, 1)
        hits = []
        for i, (height, speed) in enumerate([(0,0),(.09,.6),(.15,0),(.18,0),(.05,0),(.14,.1)]):
            f = Features(legs_visible=True, right_leg_lift=height, right_leg_speed=speed)
            events = self.composer.update(f, 1600*i, i/30, pose=replace(pose, timestamp=i/30))
            hits.extend(i for e in events if e.kind == 0 and e.limb == 3)
        self.assertEqual(hits, [2,5])

    def test_each_dance_card_plays_its_light_footwork_pattern(self):
        from composer.features import Features
        for genre in ('rock', 'disco', 'techno', 'afrobeat', 'lofi'):
            self.apply('modo_baile', genre)
            self.assertEqual(self.composer.genre_key, genre)
            c = self.composer
            c.band.tick = 0
            c.band.tempo_lock = True
            f = Features(legs_visible=True, leg_energy=.23, energy=.18)
            kicks = []
            hats = []
            for slot in range(16):
                frame = int(slot * 48000 * 15 / c.bpm)
                evs = c.update(f, frame, slot*15/c.bpm, lookahead=640)
                kicks.extend(slot for e in evs if (e.limb,e.kind,e.note) == (3,0,36))
                hats.extend(slot for e in evs if (e.limb,e.kind,e.note) == (3,0,42))
            self.assertEqual(tuple(kicks), c.band.profile.drums.kick_groove, genre)
            self.assertEqual(tuple(hats), c.band.profile.drums.hat_groove, genre)
