"""Frame-to-audio coverage for 2D hip drops and personalized Tier 2 moves."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from composer.app import _clear_one_shots
from composer.brain import Composer, MOVE_HIT_CUSHION_FRAMES
from composer.features import FeatureExtractor, Features
from composer.moves import MoveArbiter, MoveEvent, StreamingDtwMatcher, TemporalMoveClassifier, move_priority
from composer.moves.arbiter import HIP_DROPS
from composer.moves.custom_fx import DEFAULT, load_profiles
from composer.moves.dtw import biomechanical_complexity
from tests.test_moves import _pose


def pelvis(dx=0.0, dy=0.0, left=0.0, right=0.0):
    return _pose(l_hip=(0.44 + dx, 0.65 + dy + left, 0),
                 r_hip=(0.56 + dx, 0.65 + dy + right, 0))


class CustomMoveFxTests(unittest.TestCase):
    def test_four_corners_sound_on_first_drop_frame_without_a_model(self):
        for fps in (24, 30, 60):
            with self.subTest(fps=fps):
                ext, brain = FeatureExtractor(), Composer()
                ext.update(pelvis(), 0)
                index = 0
                quadrants = set()
                for side, dx, dy in (('left', -0.045, -0.045), ('right', 0.045, -0.045),
                                     ('right', 0.045, 0.045), ('left', -0.045, 0.045)):
                    for step in range(5):
                        index += 1
                        drop = 0.048 if step in (1, 2, 3) else 0.0
                        points = pelvis(dx, dy, **{side: drop})
                        # Cropped knees and a missing depth channel match the 2D deployment.
                        for j in (25, 26, 27, 28):
                            points[j] = (0, 0, 0, 0)
                        points[23] = (*points[23][:2], math.nan, 1)
                        f = ext.update(points, index / fps)
                        frame = round(48000 * index / fps)
                        events = brain.update(f, frame, index / fps)
                        hits = [m.side for m in f.moves if m.kind in HIP_DROPS]
                        self.assertEqual(hits, [side] if step == 1 else [])
                        if hits:
                            quadrants.add((f.pelvis_phase > 0, f.pelvis_lateral > 0))
                            immediate = [(e.limb, e.note) for e in events if e.kind == 0
                                         and e.frame == frame + MOVE_HIT_CUSHION_FRAMES]
                            self.assertIn((3, 64 if side == 'left' else 56), immediate)
                            self.assertIn((3, 62), immediate)
                            self.assertTrue(any(bus == 2 for bus, _ in immediate))
                            self.assertFalse(_clear_one_shots(f).moves)
                self.assertEqual(len(quadrants), 4)
                self.assertFalse(brain.custom_groove_active)

    def test_same_side_rearms_after_partial_lift_and_ignores_duplicate_frame(self):
        ext = FeatureExtractor()
        hits = []
        for i, depth in enumerate((0, 0.065, 0.065, 0.040, 0.040, 0.065)):
            points = pelvis(left=depth)
            features = ext.update(points, i / 30)
            hits.extend((i, m.side) for m in features.moves if m.kind in HIP_DROPS)
            self.assertFalse(ext.update(points, i / 30).moves)
        self.assertEqual(hits, [(1, 'left'), (5, 'left')])

    def test_translation_roll_jitter_occlusion_and_reacquisition_are_quiet(self):
        ext = FeatureExtractor()
        for i in range(25):
            p = pelvis(0.05 * math.sin(i), 0.04 * math.cos(i), left=0.003 * math.sin(i))
            # Rigid in-plane roll of shoulders and hips.
            p = [(x, y + 0.4 * math.sin(i) * (x - 0.5), z, v) for x, y, z, v in p]
            self.assertFalse(any(m.kind in HIP_DROPS for m in ext.update(p, i / 30).moves))
        occluded = pelvis(left=0.1)
        occluded[23] = (*occluded[23][:3], 0.1)
        self.assertFalse(ext.update(occluded, 1).moves)
        self.assertFalse(any(m.kind in HIP_DROPS for m in ext.update(pelvis(right=0.06), 1.04).moves))
        self.assertFalse(ext.missing(1.07).moves)
        self.assertFalse(any(m.kind in HIP_DROPS for m in ext.update(pelvis(left=0.06), 1.10).moves))

    def test_custom_dataset_profile_reaches_audio_and_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'kakaka'
            directory.mkdir()
            data = dict(riff=[2, 0], percussion=61, mood='drop', bars=2,
                        filter_hz=2400, reverb=0.4, sidechain=0.35)
            path = directory / 'profile.json'
            path.write_text(json.dumps(data))
            ext, brain = FeatureExtractor(dtw_dir=tmp), Composer()
            sound = ext.sound_profiles['KAKAKA']
            self.assertEqual(sound.riff, (2, 0))
            classifier = Mock(last_probs={'kakaka': 0.58}, label_complexities={'kakaka': 0.75})
            classifier.update.return_value = []
            ext.tcn_classifier = classifier
            plain = brain.controls(Features())
            fluency = []
            with patch.object(Path, 'read_text', side_effect=AssertionError('live profile I/O')):
                for i in range(7):
                    f = ext.update(pelvis(), i / 30)
                    brain.update(f, i * 1600, i / 30)
                    fluency.append(f.custom_move_fluency)
                self.assertTrue(all(0 < a < b < 1 for a, b in zip(fluency, fluency[1:])))
                for key in ('cutoff', 'reverb'):
                    self.assertGreater(brain.controls(f)[key][0], plain[key][0])
                self.assertGreater(brain.controls(f)['sidechain'], plain['sidechain'])
                classifier.update.return_value = [MoveEvent('KAKAKA', complexity=0.75)]
                f = ext.update(pelvis(), 7 / 30)
                events = brain.update(f, 7 * 1600, 7 / 30, lookahead=0)
                self.assertEqual(f.moves[0].sound_profile, sound)
                self.assertEqual(brain.custom_groove_flavor, 2)
                self.assertGreater(brain.custom_groove_bars_remaining, 1.8)
                self.assertLessEqual(brain.custom_groove_bars_remaining, 2)
                self.assertIn(61, [e.note for e in events if e.limb == 3])
                riff = [e for e in events if e.limb == 1 and e.kind == 0]
                self.assertEqual(len(riff), 2)
                self.assertLess(riff[0].frame, riff[1].frame)
                self.assertGreater(riff[0].note, riff[1].note)
                self.assertEqual(len([e for e in events if e.limb == 1 and e.kind == 1]), 2)
            self.assertEqual(brain.custom_fx.profile('UNKNOWN'), DEFAULT)
            self.assertEqual(brain.custom_fx.profile('KAKAKA').percussion, 39)
            path.write_text('{"riff": [1000]}')
            with self.assertWarns(UserWarning):
                self.assertEqual(load_profiles(Path(tmp)), {})

    def test_complexity_reaches_both_recognizers_and_protects_footwork(self):
        wave = np.sin(np.linspace(0, 4 * np.pi, 24)).astype(np.float32)
        full = np.repeat(wave[:, None], 24, axis=1)
        simple = np.zeros_like(full)
        simple[:, 8] = wave
        low, high = biomechanical_complexity(simple), biomechanical_complexity(full)
        self.assertEqual(move_priority('CUSTOM', low), 91)
        self.assertEqual(move_priority('CUSTOM', high), 96)
        self.assertEqual(biomechanical_complexity(simple * 0), 0)

        dtw = StreamingDtwMatcher({'custom': [full]}, eval_stride=1, window_seconds=0.75)
        model = Mock(window_frames=24, window_seconds=0.75, classes=('idle', 'custom'))
        model.predict_proba.return_value = np.array([0.01, 0.99])
        tcn = TemporalMoveClassifier(model, eval_stride=1, ema_alpha=1.0)
        for recognizer in (dtw, tcn):
            events = []
            for i, row in enumerate(full):
                events.extend(recognizer.update(i / 30, tuple(row)))
            self.assertTrue(events)
            self.assertGreater(events[0].complexity, low)

        arb = MoveArbiter()
        custom = MoveEvent('CUSTOM', intensity=0.75, complexity=high)
        step = MoveEvent('FOOT_STEP', 'right')
        conflict = [step, MoveEvent('HARD_PUNCH'), MoveEvent('ARMS_CROSS_CUT'),
                    MoveEvent('SIMPLE', complexity=low), custom]
        self.assertEqual(arb.arbitrate(conflict, timestamp=1), [custom])
        self.assertEqual(arb.arbitrate([step, MoveEvent('OPEN_BURST')], timestamp=1.80), [])
        self.assertEqual(arb.arbitrate([step], timestamp=2.01), [step])
        self.assertEqual(arb.arbitrate([step], timestamp=3, tier2_confidence=0.6, tier2_complexity=high), [])
        self.assertEqual(arb.arbitrate([step], timestamp=4, tier2_confidence=0.6, tier2_complexity=low), [step])

    def test_embedded_runtime_imports(self):
        script = """
import sys
for name in ('tensorflow', 'keras', 'mediapipe', 'bleak', 'serial', 'stai_mpu'):
    sys.modules[name] = None
from composer.brain import Composer
from composer.features import FeatureExtractor
Composer().controls(FeatureExtractor().missing())
"""
        subprocess.run([sys.executable, '-c', script], check=True)
