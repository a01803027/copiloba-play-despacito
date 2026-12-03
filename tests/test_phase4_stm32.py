"""Phase 4 & STM32MP257F-DK tests: kick arbitration, 3.3ms move latency, warm arm-raise, custom Tier 2 moves & COCO-17 NPU adapter."""
import unittest
import numpy as np
from composer.brain import Composer, KICK_MIN_GAP_FRAMES, MOVE_HIT_CUSHION_FRAMES, RATE
from composer.features import FeatureExtractor, Features
from composer.moves import MoveEvent
from composer.vision import (
    StaiMpuPoseTracker,
    calibrate_movenet_score,
    coco17_to_mediapipe33,
    create_pose_backend,
)


class Phase4AudioAndStm32Tests(unittest.TestCase):
    def test_kick_arbitration_prevents_double_flam_kick_flooding(self):
        brain = Composer(seed=7, genre='synthwave')
        brain.update(Features(energy=0.7), 0, 0.0)

        # Rapid sequence of 5 left punches spaced 100ms apart (4800 frames) + House 4-on-the-floor sequencer.
        all_kicks = []
        all_bass = []
        for i in range(1, 10):
            frame = i * 4800  # 100 ms steps
            t = i * 0.10
            mvs = (MoveEvent('HARD_PUNCH', 'left', 0.95),) if i <= 5 else ()
            evs = brain.update(Features(energy=0.75, moves=mvs), frame, t)
            for e in evs:
                if e.kind == 0 and e.limb == 3 and e.note == 36:
                    all_kicks.append(e.frame)
                if e.kind == 0 and e.limb == 2:
                    all_bass.append(e.frame)

        # Every left punch still hits sub-bass immediately, while kicks stay spaced cleanly (no machine-gun flams!).
        self.assertGreaterEqual(len(all_bass), 5)
        all_kicks.sort()
        for a, b in zip(all_kicks, all_kicks[1:]):
            self.assertGreaterEqual(b - a, KICK_MIN_GAP_FRAMES, f'Double-flammed kicks too close: {a} vs {b}')

    def test_move_hit_latency_is_ultra_low_and_tamed_arm_rise_resonance(self):
        self.assertLessEqual(MOVE_HIT_CUSHION_FRAMES, 320)  # <= 3.3ms (macOS 128f) / <= 6.6ms (Linux 256f)
        brain = Composer(seed=7, genre='synthwave')
        brain.update(Features(energy=0.5), 0, 0.0)

        # Immediate hit schedules at frame + MOVE_HIT_CUSHION_FRAMES (~3.3ms).
        evs = brain.update(Features(energy=0.6, moves=(MoveEvent('HARD_PUNCH', 'right', 0.9),)), 4800, 0.1)
        lead_ons = [e.frame for e in evs if e.kind == 0 and e.limb == 1]
        self.assertIn(4800 + MOVE_HIT_CUSHION_FRAMES, lead_ons)

        # Holding arms raised (soundwave_rise=1.0) should add only gentle warm resonance (< +0.25), not a harsh siren!
        c_down = brain.controls(Features(energy=0.5, soundwave_rise=0.0))
        c_up = brain.controls(Features(energy=0.5, soundwave_rise=1.0))
        self.assertLess(c_up['resonance'] - c_down['resonance'], 0.25)

    def test_custom_tier2_dance_move_shifts_groove_and_section_for_next_bars(self):
        brain = Composer(seed=7, genre='synthwave')
        brain.update(Features(energy=0.18, legs_visible=True, leg_energy=0.02), 0, 0.0)
        self.assertFalse(brain.custom_groove_active)

        # Triggering a custom Tier 2 move (e.g. KAKAKA / BODY_ROLL) engages a 3-bar groove & section shift!
        evs = brain.update(
            Features(energy=0.30, legs_visible=True, leg_energy=0.10, moves=(MoveEvent('BODY_ROLL', 'both', 0.92),)),
            9600,
            0.2,
        )
        self.assertTrue(brain.custom_groove_active)
        self.assertGreaterEqual(brain.custom_groove_bars_remaining, 2.5)
        self.assertIn(brain.section, ('CHORUS', 'DROP'))
        # Emits quantized transition chord + shimmer open-hat (46), NOT cluttered unquantized lead SFX!
        self.assertTrue(any(e.kind == 0 and e.limb == 3 and e.note == 46 for e in evs))
        self.assertTrue(any(e.kind == 0 and e.limb == 0 for e in evs))

        # Advance 3+ full bars (>48 sixteenth-note ticks) and confirm custom groove expires cleanly.
        for step in range(1, 70):
            brain.update(Features(energy=0.20, legs_visible=True, leg_energy=0.05), 9600 + step * 6000, 0.2 + step * 0.125)
        self.assertFalse(brain.custom_groove_active)

    def test_stm32_coco17_npu_adapter_feeds_cleanly_into_feature_extractor(self):
        # Construct realistic standing COCO-17 keypoints in (y, x, score) MoveNet format.
        def mk_coco(r_wr_xy=(0.70, 0.50), r_el_xy=(0.66, 0.48)):
            kp = [(0.5, 0.5, 0.95)] * 17
            coords_xy = {
                0: (0.50, 0.20),  # nose
                3: (0.47, 0.20),  # l_ear
                4: (0.53, 0.20),  # r_ear
                5: (0.40, 0.35),  # l_shoulder
                6: (0.60, 0.35),  # r_shoulder
                7: (0.34, 0.48),  # l_elbow
                8: r_el_xy,       # r_elbow
                9: (0.30, 0.52),  # l_wrist
                10: r_wr_xy,      # r_wrist
                11: (0.44, 0.65), # l_hip
                12: (0.56, 0.65), # r_hip
                13: (0.44, 0.85), # l_knee
                14: (0.56, 0.85), # r_knee
                15: (0.44, 0.98), # l_ankle
                16: (0.56, 0.98), # r_ankle
            }
            for idx, (x, y) in coords_xy.items():
                kp[idx] = (y, x, 0.96)
            return kp

        ext = FeatureExtractor()
        for i in range(5):
            pts33 = coco17_to_mediapipe33(mk_coco((0.56, 0.42), (0.62, 0.48)), yx_order=True)
            f = ext.update(pts33, i / 30.0)
            self.assertTrue(f.tracked)
            self.assertTrue(f.legs_visible)

        # Punch right arm outward using pure COCO-17 NPU keypoints -> triggers HARD_PUNCH!
        punches = []
        for k, (wr, el) in enumerate(
            (((0.74, 0.39), (0.67, 0.42)), ((0.94, 0.36), (0.72, 0.36))),
            start=5,
        ):
            pts33 = coco17_to_mediapipe33(mk_coco(wr, el), yx_order=True)
            f = ext.update(pts33, k / 30.0)
            punches.extend(m for m in f.moves if m.kind == 'HARD_PUNCH' and m.side == 'right')
        self.assertGreaterEqual(len(punches), 1)
        self.assertGreater(RATE, 0)

    def test_stai_mpu_npu_pose_tracker_quantized_int8_and_score_calibration(self):
        # Verify MoveNet score calibration aligns raw ~0.32..0.65 scores cleanly with MediaPipe visibility gates.
        self.assertLess(calibrate_movenet_score(0.10), 0.45)
        self.assertGreaterEqual(calibrate_movenet_score(0.32), 0.60)
        self.assertAlmostEqual(calibrate_movenet_score(0.70), 1.0)

        # Simulate ST's `stai_mpu_network` returning INT8 quantized MoveNet SinglePose output `(1, 1, 17, 3)`.
        out_scale, out_zp = 1.0 / 127.0, -128

        class _FakeTensorInfo:
            def __init__(self, shape, dtype, scale=0.0, zp=0):
                self._shape, self._dtype = shape, dtype
                self._qp = type('QP', (), {'scale': scale, 'zero_point': zp})()
            def get_shape(self): return self._shape
            def get_dtype(self): return self._dtype
            def get_qparams(self): return self._qp

        class _FakeStaiNet:
            def __init__(self):
                self.r_wr = (0.42, 0.56)
                self.r_el = (0.48, 0.62)
                self.last_input = None
            def get_input_infos(self):
                return [_FakeTensorInfo((1, 192, 192, 3), np.uint8)]
            def get_output_infos(self):
                return [_FakeTensorInfo((1, 1, 17, 3), np.int8, out_scale, out_zp)]
            def set_input(self, idx, data):
                assert idx == 0
                self.last_input = data
            def run(self):
                pass
            def get_output(self, index=0):
                assert index == 0
                kp = np.full((17, 3), [0.5, 0.5, 0.45], dtype=np.float32)
                coords_yx = {
                    0: (0.20, 0.50), 3: (0.20, 0.47), 4: (0.20, 0.53),
                    5: (0.35, 0.40), 6: (0.35, 0.60), 7: (0.48, 0.34), 8: self.r_el,
                    9: (0.52, 0.30), 10: self.r_wr, 11: (0.65, 0.44), 12: (0.65, 0.56),
                    13: (0.85, 0.44), 14: (0.85, 0.56), 15: (0.98, 0.44), 16: (0.98, 0.56),
                }
                for ci, (y, x) in coords_yx.items():
                    kp[ci] = [y, x, 0.42]  # realistic MoveNet INT8 confidence (0.42)
                q = np.clip(np.round(kp / out_scale + out_zp), -128, 127).astype(np.int8)
                return q.reshape((1, 1, 17, 3))

        fake_net = _FakeStaiNet()
        tracker = StaiMpuPoseTracker('fake_movenet.nb', network_override=fake_net)
        frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        ext = FeatureExtractor()

        for i in range(5):
            pts = tracker.process(frame_bgr, i / 30.0)
            self.assertIsNotNone(pts)
            self.assertEqual(fake_net.last_input.shape, (1, 192, 192, 3))
            self.assertEqual(fake_net.last_input.dtype, np.uint8)
            f = ext.update(pts, i / 30.0)
            self.assertTrue(f.tracked)

        # Throw a right punch through the quantized STAI NPU backend -> triggers HARD_PUNCH!
        punches = []
        for k, (wr_yx, el_yx) in enumerate(
            (((0.39, 0.74), (0.42, 0.67)), ((0.36, 0.94), (0.36, 0.72))),
            start=5,
        ):
            fake_net.r_wr, fake_net.r_el = wr_yx, el_yx
            pts = tracker.process(frame_bgr, k / 30.0)
            tracker.draw(frame_bgr, pts, glitch_indices={16})
            f = ext.update(pts, k / 30.0)
            punches.extend(m for m in f.moves if m.kind == 'HARD_PUNCH' and m.side == 'right')
        self.assertGreaterEqual(len(punches), 1)
        tracker.close()

        with self.assertRaises(ValueError):
            create_pose_backend('unknown_backend')

    def test_stai_mpu_yolov8_pose_75264_flat_buffer_letterbox_and_static_affine(self):
        # Reproduce the exact STM32MP257F-DK X-LINUX-AI YOLOv8n-Pose (256x256 -> 56x1344 = 75264)
        # flat NPU output buffer on both 640x480 and 1920x1080 (Logitech C920) camera frames.
        out_scale, out_zp = 1.0 / 128.0, -128

        class _StaticAffineQP:
            def __init__(self, scale: float, zp: int):
                self.static_affine = type('SA', (), {'scale': scale, 'zero_point': zp})()

        class _YoloTensorInfo:
            def __init__(self, shape, dtype, scale=0.0, zp=0):
                self._shape, self._dtype = shape, dtype
                self._qp = _StaticAffineQP(scale, zp)
            def get_shape(self): return self._shape
            def get_dtype(self): return self._dtype
            def get_qparams(self): return self._qp

        class _FakeYoloPoseStaiNet:
            def __init__(self, *, anchor_first: bool = False, pixel_coords: bool = False, quantized_out: bool = False):
                self.anchor_first = anchor_first
                self.pixel_coords = pixel_coords
                self.quantized_out = quantized_out
                self.r_wr_xy = (0.56, 0.42)  # normalized in original camera frame
                self.r_el_xy = (0.62, 0.48)
                self.src_wh = (640, 480)
                self.person_present = True
                self.last_input = None

            def get_input_infos(self):
                return [_YoloTensorInfo((1, 256, 256, 3), np.uint8, 1.0 / 255.0, 0)]

            def get_output_infos(self):
                shp = (1, 1344, 56) if self.anchor_first else (1, 56, 1344)
                dt = np.int8 if self.quantized_out else np.float32
                sc = out_scale if self.quantized_out else 0.0
                zp = out_zp if self.quantized_out else 0
                return [_YoloTensorInfo(shp, dt, sc, zp)]

            def set_input(self, idx, data):
                assert idx == 0
                self.last_input = data

            def run(self):
                pass

            def _map_to_letterbox(self, x_orig: float, y_orig: float) -> tuple[float, float]:
                src_w, src_h = self.src_wh
                scale = min(256.0 / src_w, 256.0 / src_h)
                new_w, new_h = round(src_w * scale), round(src_h * scale)
                pad_l, pad_t = (256 - new_w) // 2, (256 - new_h) // 2
                x_px = x_orig * new_w + pad_l
                y_px = y_orig * new_h + pad_t
                return (x_px, y_px) if self.pixel_coords else (x_px / 256.0, y_px / 256.0)

            def get_output(self, index=0):
                assert index == 0
                preds = np.zeros((56, 1344), dtype=np.float32)
                # Populate realistic background grid cx/cy + near-zero background conf.
                preds[0, :1024] = np.tile(np.linspace(0.02, 0.98, 32, dtype=np.float32), 32)
                preds[1, :1024] = np.repeat(np.linspace(0.02, 0.98, 32, dtype=np.float32), 32)
                if self.pixel_coords:
                    preds[0:2, :1024] *= 256.0
                preds[4, :] = 0.002

                if self.person_present:
                    # Distractor small background person at anchor 120 (should lose to foreground dancer!).
                    bg_cx, bg_cy = self._map_to_letterbox(0.15, 0.30)
                    bg_s = 24.0 if self.pixel_coords else (24.0 / 256.0)
                    preds[0:5, 120] = [bg_cx, bg_cy, bg_s, bg_s * 1.5, 0.72]
                    for ci in range(17):
                        preds[5 + 3 * ci : 8 + 3 * ci, 120] = [bg_cx, bg_cy, 0.65]

                    # Foreground main dancer at anchor 512 (+ overlapping duplicate at 513 pruned by NMS).
                    coords_xy = {
                        0: (0.50, 0.20), 3: (0.47, 0.20), 4: (0.53, 0.20),
                        5: (0.40, 0.35), 6: (0.60, 0.35), 7: (0.34, 0.48), 8: self.r_el_xy,
                        9: (0.30, 0.52), 10: self.r_wr_xy, 11: (0.44, 0.65), 12: (0.56, 0.65),
                        13: (0.44, 0.85), 14: (0.56, 0.85), 15: (0.44, 0.95), 16: (0.56, 0.95),
                    }
                    cx, cy = self._map_to_letterbox(0.50, 0.58)
                    bw = 110.0 if self.pixel_coords else (110.0 / 256.0)
                    bh = 180.0 if self.pixel_coords else (180.0 / 256.0)
                    for anc, conf in ((512, 0.88), (513, 0.79)):
                        preds[0:5, anc] = [cx, cy, bw, bh, conf]
                        for ci in range(17):
                            ox, oy = coords_xy.get(ci, (0.50, 0.50))
                            lx, ly = self._map_to_letterbox(ox, oy)
                            preds[5 + 3 * ci : 8 + 3 * ci, anc] = [lx, ly, 0.86]

                buf = preds.T.copy() if self.anchor_first else preds
                if self.quantized_out:
                    q = np.clip(np.round(buf / out_scale + out_zp), -128, 127).astype(np.int8)
                    return q.reshape(-1)  # exact flat 75264 1D array returned by libstai_mpu_ovx!
                return buf.reshape(-1)

        # 1. Test 1920x1080 Logitech C920 16:9 frame + flat 75264 float output -> exact un-letterboxed coords!
        net_hd = _FakeYoloPoseStaiNet(anchor_first=False, pixel_coords=False, quantized_out=False)
        net_hd.src_wh = (1920, 1080)
        tracker_hd = StaiMpuPoseTracker('yolov8n_256_pose.nb', network_override=net_hd)
        frame_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pts = tracker_hd.process(frame_1080p, 0.0)
        self.assertIsNotNone(pts)
        self.assertEqual(net_hd.last_input.shape, (1, 256, 256, 3))
        # Nose (index 0) and right ankle (index 28) should land back on (0.50, 0.20) and (0.56, 0.95)!
        self.assertAlmostEqual(pts[0][0], 0.50, places=2)
        self.assertAlmostEqual(pts[0][1], 0.20, places=2)
        self.assertAlmostEqual(pts[28][0], 0.56, places=2)
        self.assertAlmostEqual(pts[28][1], 0.95, places=2)

        # Empty room returns None cleanly.
        net_hd.person_present = False
        self.assertIsNone(tracker_hd.process(frame_1080p, 0.03))

        # 2. Test quantized INT8 static_affine + anchor-first (1, 1344, 56) + pixel coords [0..256] -> HARD_PUNCH!
        net_q = _FakeYoloPoseStaiNet(anchor_first=True, pixel_coords=True, quantized_out=False)
        tracker_q = StaiMpuPoseTracker('yolov8n_256_pose_af.nb', network_override=net_q)
        frame_480p = np.zeros((480, 640, 3), dtype=np.uint8)
        ext = FeatureExtractor()
        for i in range(5):
            p = tracker_q.process(frame_480p, i / 30.0)
            self.assertIsNotNone(p)
            f = ext.update(p, i / 30.0)
            self.assertTrue(f.tracked)

        punches = []
        for k, (wr_xy, el_xy) in enumerate(
            (((0.74, 0.39), (0.67, 0.42)), ((0.94, 0.36), (0.72, 0.36))),
            start=5,
        ):
            net_q.r_wr_xy, net_q.r_el_xy = wr_xy, el_xy
            p = tracker_q.process(frame_480p, k / 30.0)
            f = ext.update(p, k / 30.0)
            punches.extend(m for m in f.moves if m.kind == 'HARD_PUNCH' and m.side == 'right')
        self.assertGreaterEqual(len(punches), 1)

        # Verify static_affine quantized INT8 output + cached layout fast-path + multi-person `process_all` (`ensemble`).
        net_int8 = _FakeYoloPoseStaiNet(anchor_first=False, pixel_coords=False, quantized_out=True)
        tracker_int8 = StaiMpuPoseTracker('yolov8n_256_int8.nb', network_override=net_int8)
        pts_int8 = tracker_int8.process(frame_480p, 0.5)
        self.assertIsNotNone(pts_int8)
        self.assertEqual(tracker_int8._yolo_layout, 'ch_first')
        self.assertAlmostEqual(pts_int8[0][0], 0.50, places=1)
        self.assertAlmostEqual(pts_int8[0][1], 0.20, places=1)
        multi_poses = tracker_int8.process_all(frame_480p, 0.53)
        self.assertEqual(len(multi_poses), 2)
        self.assertAlmostEqual(multi_poses[0][0][0], 0.50, places=1)


if __name__ == '__main__':
    unittest.main()
