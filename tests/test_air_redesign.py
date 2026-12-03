"""Synthetic landmarks exercise the shared Air instrument controllers."""
import unittest

from composer.features import Features
from composer.modes.air_instruments import AirInstrumentMode, AirPose, AirSettings
from composer.styles import get_style


def landmarks(left=(-0.35, 0.0), right=(0.35, 0.0), feet=(1.1, 1.1)):
    points = [(0.5, 0.5, 0.0, 0.0)] * 33
    for index, xy in (
        (0, (0, -0.5)), (11, (-0.25, 0)), (12, (0.25, 0)),
        (23, (-0.2, 1)), (24, (0.2, 1)), (15, left), (16, right),
        (27, (-0.2, 1 + feet[0]) if feet[0] is not None else None),
        (28, (0.2, 1 + feet[1]) if feet[1] is not None else None),
    ):
        if xy is not None:
            points[index] = (0.5 + xy[0] * 0.24, 0.35 + xy[1] * 0.24, 0.0, 1.0)
    return points


class AirRedesignTests(unittest.TestCase):
    def play(self, mode, timestamp, points, features=Features()):
        pose = AirPose.from_landmarks(points, timestamp, 1.0)
        return mode.update(features, round(timestamp * 48000), timestamp, 100, pose=pose)

    def hits(self, mode, timestamp, points, features=Features()):
        return [event for event in self.play(mode, timestamp, points, features) if event.kind == 0]

    def test_guitar_down_up_individual_and_jitter(self):
        mode = AirInstrumentMode(get_style('lofi'), 'guitar')
        self.hits(mode, 0, landmarks(left=(-0.35, 0.13), right=(0.40, 0.02)))
        down = self.hits(mode, 0.09, landmarks(left=(-0.35, 0.13), right=(0.40, 1.14)))
        up = self.hits(mode, 0.18, landmarks(left=(-0.35, 0.13), right=(0.40, 0.02)))
        self.assertEqual([hit.note for hit in down], list(mode.guitar_notes))
        self.assertEqual([hit.note for hit in up], list(reversed(mode.guitar_notes)))
        self.assertEqual(mode.current_chord_name, 'G')
        self.assertEqual({hit.note % 12 for hit in down}, {7, 11, 2})
        mode.reset_tracking()
        self.hits(mode, 0.21, landmarks(left=(-0.35, 0.13), right=(0.40, 0.22)))
        one = self.hits(mode, 0.24, landmarks(left=(-0.35, 0.13), right=(0.40, 0.34)))
        self.assertEqual([hit.note for hit in one], [mode.guitar_notes[1]])
        for i in range(10):
            self.assertFalse(self.hits(mode, 0.25 + i * 0.013, landmarks(left=(-0.35, 0.13), right=(0.40, 0.30 + (-1)**i * 0.012))))
        self.hits(mode, 0.40, landmarks(right=(1.15, 0.35)))
        self.assertFalse(self.hits(mode, 0.45, landmarks(right=(1.15, 0.25))))

    def test_fretting_and_posture_preserve_pitch(self):
        for style in ('lofi', 'techno', 'rock', 'disco', 'afrobeat'):
            guitar = AirInstrumentMode(get_style(style), 'guitar')
            for i in range(20):
                self.play(guitar, i / 30, landmarks(left=(-.35, 1.1 - i * .09)))
                root, fifth = guitar.guitar_notes[:2]
                self.assertEqual(fifth - root, 7)
                self.assertEqual(guitar.controls(Features(torso_lean=.5), 100)['bend'], [0.] * 4)

    def test_piano_crossing_preserves_shared_key_mapping_and_sustain(self):
        mode = AirInstrumentMode(get_style('lofi'), 'piano', AirSettings(2.0, 2))
        self.hits(mode, 0.0, landmarks(left=(-0.70, 0), right=(0.70, 0)))
        first = self.hits(mode, 0.05, landmarks(left=(-0.70, 0.12), right=(0.70, 0.12)))
        self.assertEqual(len(first), 2)
        self.assertLess(first[0].note, first[1].note)
        self.assertFalse(self.hits(mode, 0.09, landmarks(left=(-0.7, 0.22), right=(0.7, 0.22))))
        self.hits(mode, 0.14, landmarks(left=(0.70, 0), right=(-0.70, 0)))
        events = self.play(mode, 0.21, landmarks(left=(0.70, 0.12), right=(-0.70, 0.12)),
                           Features(arms_crossed=True, squat_depth=0.5))
        on = [event for event in events if event.kind == 0]
        self.assertEqual([event.note for event in on], [event.note for event in first[::-1]])
        self.assertTrue(all(event.limb == 1 for event in on))
        self.assertTrue(all(mode.playing_notes[event.note] - event.frame > 2 * 48000 for event in on))
        early = mode.update(Features(), 40000, 40000 / 48000, 100, pose=mode.pose)
        self.assertFalse(any(event.kind == 1 for event in early))
        after = mode.update(Features(), 150000, 150000 / 48000, 100, pose=mode.pose)
        self.assertEqual({event.note for event in after if event.kind == 1}, {event.note for event in on})
        self.assertEqual(mode.piano_key(1) - mode.piano_key(-1), 24)

    def strike(self, side, end, peak=0.13):
        mode = AirInstrumentMode(get_style('lofi'), 'drums')
        def points(height):
            # Arm identity is kept even when the hands are on opposite sides.
            return landmarks(left=(0.55, height if side == 0 else 0.0),
                             right=(-0.55, height if side == 1 else 0.0))
        self.assertFalse(self.hits(mode, 0, points(end - peak)))
        self.assertFalse(self.hits(mode, 0.04, points(end)))
        hit = self.hits(mode, 0.08, points(end + 0.008))
        self.assertEqual(len(hit), 1)
        self.assertFalse(self.hits(mode, 0.10, points(end + 0.09)))
        self.assertFalse(self.hits(mode, 0.12, points(end - 0.07)))
        self.assertFalse(self.hits(mode, 0.14, points(end + 0.01)))
        self.assertFalse(self.hits(mode, 0.16, points(end + 0.012)))
        self.assertFalse(self.hits(mode, 0.17, None))
        self.assertFalse(self.hits(mode, 0.18, points(end + 0.20)))
        return hit[0]

    def test_all_six_drum_zones(self):
        for side, notes in enumerate(((49, 48, 38), (51, 45, 41))):
            for height, note in zip((-0.54, 0.0, 0.58), notes):
                with self.subTest(side=side, note=note):
                    self.assertEqual(self.strike(side, height).note, note)

    def test_velocity_sensitivity_and_zone_hysteresis(self):
        self.assertGreater(self.strike(0, 0.6, 0.18).value, self.strike(0, 0.6, 0.06).value)
        zone = AirInstrumentMode.drum_zone
        self.assertEqual(zone(-0.2, -0.5, 0), 0)
        self.assertEqual(zone(-0.27, -0.5, 1), 1)
        self.assertEqual(zone(0.32, -0.5, 1), 1)
        self.assertEqual(zone(0.28, -0.5, 2), 2)

    def test_foot_lifts_and_occlusion(self):
        mode = AirInstrumentMode(get_style('lofi'), 'drums')
        self.hits(mode, 0, landmarks())
        both = self.hits(mode, 0.05, landmarks(feet=(0.90, 0.89)))
        self.assertEqual([event.note for event in both], [42, 36])
        self.assertFalse(self.hits(mode, 0.08, landmarks(feet=(0.90, 0.89))))
        self.assertFalse(self.hits(mode, 0.12, landmarks(feet=(None, None))))
        self.assertFalse(self.hits(mode, 0.16, landmarks(feet=(0.90, 0.89))))
        self.hits(mode, 0.20, landmarks())
        self.assertEqual([event.note for event in self.hits(mode, 0.28, landmarks(feet=(0.9, 0.89)))], [42, 36])
