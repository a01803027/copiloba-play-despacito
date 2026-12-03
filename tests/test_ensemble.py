import unittest

from composer.modes.ensemble import Ensemble
from composer.styles import get_style


def pose(x, hand_y=0.47):
    points = [(x, 0.5, 0, 0)] * 33
    for i, dx, y in ((11, -0.04, 0.32), (12, 0.04, 0.32),
                     (23, -0.04, 0.55), (24, 0.04, 0.55),
                     (15, -0.06, 0.47), (16, 0.06, hand_y)):
        points[i] = (x + dx, y, 0, 1)
    return points


class EnsembleTests(unittest.TestCase):
    def test_four_players_keep_their_instruments_when_detection_order_changes(self):
        ensemble = Ensemble(get_style('house'), 120)
        positions = (0.8, 0.6, 0.4, 0.2)
        ensemble.observe([pose(x) for x in positions], 0.0, 1.0)
        self.assertEqual(len(ensemble.events(0)), 4)
        ensemble.observe([pose(x, 0.53) for x in reversed(positions)], 0.05, 1.0)
        hits = [e for e in ensemble.events(2400) if e.kind == 0]
        self.assertEqual({e.limb for e in hits}, {0, 2, 3})
        self.assertEqual(sorted(e.note for e in hits if e.limb == 3), [38, 70])
        self.assertEqual(len([e for e in hits if e.limb == 2]), 1)
        self.assertEqual(len([e for e in hits if e.limb == 0]), 4)
        self.assertEqual(ensemble.events(2450), [])

    def test_gap_disarms_gesture_and_reserves_role(self):
        ensemble = Ensemble(get_style('house'), 120)
        ensemble.observe([pose(0.8), pose(0.6)], 0.0, 1.0)
        ensemble.events(0)
        ensemble.observe([pose(0.6)], 0.05, 1.0)
        ensemble.observe([pose(0.6), pose(0.8, 0.55)], 0.10, 1.0)
        self.assertEqual({slot for slot, _ in ensemble.visible}, {0, 1})
        self.assertEqual(ensemble.events(4800), [])

    def test_eight_instruments_and_live_swap(self):
        ensemble = Ensemble(get_style('house'), 120, 8)
        seen = set()
        for tick in range(60):
            ensemble.demo(tick / 30)
            seen.update((e.limb, e.note) for e in ensemble.events(tick * 1600) if e.kind == 0)
        self.assertEqual(len(ensemble.visible), 8)
        self.assertEqual({bus for bus, _ in seen}, {0, 1, 2, 3})
        self.assertTrue({(3, n) for n in (70, 56, 83)} <= seen)
        ensemble.handle_key(ord('2'))
        ensemble.handle_key(ord('i'))
        self.assertEqual(ensemble.roles[1:3], ['Maracas', 'Bateria'])
        self.assertEqual(len(set(ensemble.roles)), 8)
        self.assertEqual(ensemble.events(96000), [])

    def test_tracks_crossing_centers_with_reversed_detection_order(self):
        ensemble = Ensemble(get_style('house'), 120)
        for tick in range(8):
            first = 0.68 - tick * 0.05
            second = 0.31 + tick * 0.05
            ensemble.observe([pose(second), pose(first)], tick * 0.08, 1.0)
            self.assertAlmostEqual(ensemble.players[0].center[0], first)
            self.assertAlmostEqual(ensemble.players[1].center[0], second)
