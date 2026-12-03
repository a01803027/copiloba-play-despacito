"""Unit tests for the modular BLE Low Energy / Serial ESP32 Wearable LED Shirt (`composer/wearable/`)."""
from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from composer.app import _build_parser
from composer.features import Features
from composer.moves import MoveEvent
from composer.wearable import (
    DEFAULT_DEVICE_MAC,
    DEFAULT_DEVICE_NAME,
    LedShirtOrchestrator,
    MAX_STRIP_LEDS,
    MockWearableTransport,
    NUS_RX_CHAR_UUID,
    NUS_SERVICE_UUID,
    STYLE_PALETTE_IDS,
    StripConfig,
    create_shirt_orchestrator,
    encode_all_on,
    encode_cal_probe,
    encode_config,
    encode_fx,
    encode_left_arm,
    encode_off,
    encode_right_arm,
    encode_segments,
    encode_show_segments,
    encode_state_frame,
    encode_test_pattern,
    encode_total_leds,
)
from composer.wearable.cli import run_interactive_calibration


class WearableProtocolTests(unittest.TestCase):
    def test_single_ble_packet_budget_and_newline_framing(self):
        cfg = StripConfig.parse('60,30,60')
        cfg300 = StripConfig.parse('15,115,35,115,20')
        cfg_worst = StripConfig.from_segments(waist_leds=100, right_leds=100, chest_leds=99, left_leds=1, total_leds=300)
        samples = [
            encode_left_arm(0),
            encode_left_arm(999, max_leds=MAX_STRIP_LEDS),
            encode_right_arm(-5),
            encode_right_arm(300, max_leds=MAX_STRIP_LEDS),
            encode_off(),
            encode_all_on(99),
            encode_total_leds(300),
            encode_cal_probe(299),
            encode_show_segments(),
            encode_test_pattern(),
            encode_config(cfg),
            encode_segments(cfg300),
            encode_segments(cfg_worst),
            encode_state_frame(
                left_fill=300,
                right_fill=300,
                energy_0_99=99,
                palette_id=9,
                beat_pulse=True,
            ),
            encode_fx('PL', 1.0),
            encode_fx('WR', 0.0),
            encode_fx('CU', 0.85),
        ]
        for cmd in samples:
            raw = cmd.encode('ascii')
            self.assertTrue(cmd.endswith('\n'), f'Missing newline in {cmd!r}')
            self.assertLessEqual(
                len(raw),
                20,
                f'BLE GATT base-MTU payload exceeded (got {len(raw)} > 20 bytes): {cmd!r}',
            )

    def test_strip_config_defaults_to_symmetric_shoulder_to_wrist_indexing(self):
        cfg = StripConfig.parse('25,10,25')
        self.assertEqual((cfg.left_leds, cfg.chest_leds, cfg.right_leds), (25, 10, 25))
        self.assertEqual(cfg.total_leds, 60)
        self.assertTrue(cfg.reverse_left)
        self.assertEqual(encode_config(cfg), 'CFG 25,10,25,1\n')

        cfg_no_rev = StripConfig.parse('20,8,20', reverse_left=False)
        self.assertEqual(encode_config(cfg_no_rev), 'CFG 20,8,20,0\n')

        with self.assertRaises(ValueError):
            StripConfig.parse('25,10')
        with self.assertRaises(ValueError):
            StripConfig.parse('0,10,25')
        with self.assertRaises(ValueError):
            StripConfig.parse('301,10,25')

    def test_300_led_shirt_segments_boundaries_and_json_roundtrip(self):
        cfg = StripConfig.parse('15,115,35,115')
        self.assertTrue(cfg.right_first)
        self.assertEqual(cfg.total_leds, 300)
        self.assertEqual(cfg.tail_leds, 20)
        self.assertEqual(cfg.boundaries, {
            'waist': (0, 15),
            'right_arm': (15, 130),
            'chest': (130, 165),
            'left_arm': (165, 280),
            'tail': (280, 300),
        })
        self.assertEqual(encode_segments(cfg), 'SEG 15,115,35,115\n')
        self.assertEqual(encode_total_leds(cfg.total_leds), 'TOT 300\n')

        with tempfile.TemporaryDirectory() as td:
            p = cfg.save_json(Path(td) / 'segments.json')
            loaded = StripConfig.load_json(p)
            self.assertEqual(loaded, cfg)

        # Full-protocol orchestrator sends TOT + SEG (not legacy CFG) for right-first 300-LED shirt!
        mock_tx = MockWearableTransport()
        shirt = LedShirtOrchestrator(mock_tx, config=cfg, protocol='full', light_mode='music')
        self.assertEqual(mock_tx.events, ['TOT 300\n', 'SEG 15,115,35,115\n'])
        shirt.close()

    def test_interactive_calibration_wizard_marks_segments_and_saves(self):
        mock_tx = MockWearableTransport()
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / 'shirt_segments.json'
            # Scripted user walk along 300 LEDs: mark Waist=18, Right=138 (len 120), Chest=170 (len 32), Left=285 (len 115)
            scripted = iter(['18', '1', '138', '2', '170', '3', '285', '4', 'show', 'all 60', 'save', 'off', 'q'])
            with patch('builtins.input', side_effect=lambda _prompt='': next(scripted)):
                cfg = run_interactive_calibration(mock_tx, StripConfig.default_300(), out_json)

            self.assertEqual((cfg.waist_leds, cfg.right_leds, cfg.chest_leds, cfg.left_leds, cfg.tail_leds),
                             (18, 120, 32, 115, 15))
            self.assertTrue(out_json.is_file())
            self.assertEqual(StripConfig.load_json(out_json), cfg)
            self.assertIn('CAL 18\n', mock_tx.events)
            self.assertIn('SEG 18,120,32,115\n', mock_tx.events)
            self.assertIn('SHOW\n', mock_tx.events)
            self.assertIn('ALL 60\n', mock_tx.events)
            self.assertIn('OFF\n', mock_tx.events)
            for cmd in mock_tx.events:
                self.assertLessEqual(len(cmd.encode('ascii')), 20)

    def test_nus_uuid_constants_and_legacy_commands(self):
        self.assertEqual(DEFAULT_DEVICE_NAME, 'Playera_LED_ESP32')
        self.assertEqual(DEFAULT_DEVICE_MAC, '38:18:2B:8A:F6:AA')
        self.assertTrue(NUS_SERVICE_UUID.startswith('6e400001-'))
        self.assertEqual(NUS_RX_CHAR_UUID, '6e400002-b5a3-f393-e0a9-e50e24dcca9e')
        self.assertEqual(encode_left_arm(12), 'L12\n')
        self.assertEqual(encode_right_arm(8), 'R8\n')
        self.assertEqual(encode_off(), 'OFF\n')


class WearableOrchestratorTests(unittest.TestCase):
    def test_initial_config_beat_sync_and_style_palettes(self):
        mock_tx = MockWearableTransport()
        cfg = StripConfig(left_leds=25, chest_leds=10, right_leds=25, reverse_left=True)
        shirt = LedShirtOrchestrator(mock_tx, config=cfg, state_hz=25.0)

        # Immediately queues initial strip configuration on creation.
        self.assertEqual(mock_tx.events, ['CFG 25,10,25,1\n'])

        comp = SimpleNamespace(genre_key='synthwave', tick=0, beat_active=True)
        feat = Features(tracked=True, left_height=0.80, right_height=0.40, energy=0.65)

        shirt.update(feat, comp, now=1.000)
        self.assertEqual(len(mock_tx.states), 1)
        # First observation initializes beat index (no false beat_pulse=1 on frame 0).
        self.assertEqual(mock_tx.states[-1], f'S20,10,64,{STYLE_PALETTE_IDS["synthwave"]},0\n')

        # Sub-interval frame (10 ms later < 40 ms @ 25 Hz) without beat change is coalesced/skipped.
        comp.tick = 3
        shirt.update(feat, comp, now=1.010)
        self.assertEqual(len(mock_tx.states), 1)

        # Quarter-note boundary (tick=4 -> beat_idx=1) bypasses rate-limit and fires B=1 immediately!
        comp.tick = 4
        shirt.update(feat, comp, now=1.016)
        self.assertEqual(len(mock_tx.states), 2)
        self.assertEqual(mock_tx.states[-1], f'S20,10,64,{STYLE_PALETTE_IDS["synthwave"]},1\n')

    def test_discrete_tier1_and_custom_tier2_moves_never_dropped(self):
        mock_tx = MockWearableTransport()
        shirt = LedShirtOrchestrator(mock_tx, state_hz=20.0)
        mock_tx.events.clear()

        # Rapid sequence inside 20 ms (< 50 ms state interval): discrete FX must ALL be delivered.
        f1 = Features(
            tracked=True,
            moves=(MoveEvent(kind='HARD_PUNCH', side='right', intensity=0.92),),
        )
        f2 = Features(
            tracked=True,
            moves=(MoveEvent(kind='ARM_WAVE', side='lr', intensity=0.88),),
        )
        f3 = Features(
            tracked=True,
            moves=(MoveEvent(kind='KAKAKA', side='both', intensity=0.95),),  # Custom Tier 2 move!
        )
        f4 = Features(
            tracked=True,
            moves=(MoveEvent(kind='LIGHT_PUNCH', side='right', intensity=0.65),),  # Subtle jab -> capped KR!
        )
        shirt.update(f1, None, now=2.000)
        shirt.update(f2, None, now=2.010)
        shirt.update(f3, None, now=2.020)
        shirt.update(f4, None, now=2.030)

        self.assertEqual(
            mock_tx.events,
            ['FX PR,91\n', 'FX WL,87\n', 'FX CU,94\n', 'FX KR,42\n'],
        )

    def test_xcross_freeze_and_tracking_loss_transitions(self):
        mock_tx = MockWearableTransport()
        shirt = LedShirtOrchestrator(mock_tx, state_hz=25.0)
        mock_tx.events.clear()
        comp = SimpleNamespace(genre_key='lofi', tick=0, beat_active=True)

        # Enter X-Cross DJ breakdown: triggers FX XC once and dims arm fills to 20%.
        f_cross = Features(tracked=True, left_height=1.0, right_height=1.0, energy=0.5, arms_crossed=True)
        shirt.update(f_cross, comp, now=5.00)
        self.assertIn('FX XC,89\n', mock_tx.events)
        self.assertEqual(mock_tx.states[-1], 'S5,5,50,2,0\n')

        # Beat ticks while crossed do NOT fire beat flashes.
        comp.tick = 4
        shirt.update(f_cross, comp, now=5.10)
        self.assertTrue(mock_tx.states[-1].endswith(',0\n'))

        # Tracking lost -> sends OFF\n exactly once until re-tracked.
        f_lost = Features(tracked=False)
        shirt.update(f_lost, comp, now=5.20)
        shirt.update(f_lost, comp, now=5.30)
        self.assertEqual(mock_tx.events.count('OFF\n'), 1)

        shirt.close()
        self.assertFalse(mock_tx.connected)

    def test_lr_music_sync_protocol_pulses_with_beats_events_and_stems(self):
        mock_tx = MockWearableTransport()
        cfg = StripConfig(left_leds=25, chest_leds=10, right_leds=25, reverse_left=True)
        shirt = LedShirtOrchestrator(
            mock_tx,
            config=cfg,
            state_hz=25.0,
            protocol='lr',
            light_mode='music',
        )

        # Compact `'lr'` protocol must NEVER send unsupported CFG/S/FX packets to Playera_LED_ESP32!
        self.assertEqual(mock_tx.events, [])

        comp = SimpleNamespace(genre_key='house', tick=0, bpm=124.0, beat_active=True)
        feat = Features(tracked=True, energy=0.30)

        # Frame 0: gentle ambient floor (no beat hit yet).
        shirt.update(feat, comp, now=1.000)
        self.assertEqual(len(mock_tx.states), 2)
        l0 = int(mock_tx.states[0].strip()[1:])
        r0 = int(mock_tx.states[1].strip()[1:])
        self.assertTrue(0 <= l0 <= 24 and 0 <= r0 <= 24)

        # Quarter-note downbeat (tick=16 -> beat_idx=4, downbeat!) slams full strip to index 24!
        comp.tick = 16
        shirt.update(feat, comp, now=1.050)
        self.assertEqual([mock_tx.states[-2], mock_tx.states[-1]], ['L24\n', 'R24\n'])

        # Envelope decays smoothly between beats (0.30 s later -> noticeably lower than peak 24).
        comp.tick = 17
        shirt.update(feat, comp, now=1.350)
        l_decay = int(mock_tx.states[-2].strip()[1:])
        r_decay = int(mock_tx.states[-1].strip()[1:])
        self.assertLess(l_decay, 20)
        self.assertLess(r_decay, 20)

        # Direct audio NOTE_ON kick event (limb=3, note=36) pops strip immediately even off-beat!
        kick_ev = SimpleNamespace(kind=0, limb=3, note=36, value=0.95)
        shirt.update(feat, comp, now=1.360, events=(kick_ev,))
        l_kick = int(mock_tx.states[-2].strip()[1:])
        r_kick = int(mock_tx.states[-1].strip()[1:])
        self.assertGreaterEqual(l_kick, 22)
        self.assertGreaterEqual(r_kick, 22)

        # Song Remix stem volumes: muted drums/bass + active vocals keeps a melodic floor.
        shirt.update(
            feat,
            comp,
            now=2.200,
            controls={'stem_volumes': (0.0, 0.0, 1.0, 1.0)},
        )
        l_stem = int(mock_tx.states[-2].strip()[1:])
        self.assertGreaterEqual(l_stem, 8)

        # X-Cross breakdown compresses strip to dim heartbeat.
        f_cross = Features(tracked=True, energy=0.9, arms_crossed=True)
        shirt.update(f_cross, comp, now=2.300)
        l_cross = int(mock_tx.states[-2].strip()[1:])
        self.assertLessEqual(l_cross, 7)

        # Every emitted state/event stays strictly L/R/OFF, indices 0..24, and <= 20 ASCII bytes.
        shirt.update(Features(tracked=False), comp, now=2.400)
        self.assertEqual(mock_tx.events, ['OFF\n'])
        for pkt in mock_tx.states:
            self.assertLessEqual(len(pkt.encode('ascii')), 20)
            self.assertTrue(pkt.startswith(('L', 'R')), f'Unexpected lr packet: {pkt!r}')
            idx = int(pkt.strip()[1:])
            self.assertTrue(0 <= idx <= 24, f'Index out of 0..24 bounds: {pkt!r}')

        # Verify BleNusTransport wire framing matches Playera_LED_ESP32 (`L12`, `R12`, `OFF` without `\n`).
        from composer.wearable.ble_transport import BleNusTransport
        dummy_lr = SimpleNamespace(strip_newline=True)
        dummy_full = SimpleNamespace(strip_newline=False)
        self.assertEqual(BleNusTransport._encode_wire(dummy_lr, 'L12\n'), b'L12')
        self.assertEqual(BleNusTransport._encode_wire(dummy_lr, 'OFF\n'), b'OFF')
        self.assertEqual(BleNusTransport._encode_wire(dummy_full, 'L12\n'), b'L12\n')

    def test_full_protocol_with_music_light_mode_combines_envelopes_and_fx(self):
        mock_tx = MockWearableTransport()
        cfg = StripConfig(left_leds=25, chest_leds=10, right_leds=25)
        shirt = LedShirtOrchestrator(
            mock_tx,
            config=cfg,
            state_hz=25.0,
            protocol='full',
            light_mode='music',
        )
        self.assertEqual(mock_tx.events, ['CFG 25,10,25,1\n'])
        comp = SimpleNamespace(genre_key='dnb', tick=0, bpm=170.0, beat_active=True)
        feat = Features(
            tracked=True,
            left_height=0.0,
            right_height=0.0,
            energy=0.2,
            moves=(MoveEvent(kind='OVERHEAD_DROP', side='both', intensity=0.95),),
        )
        shirt.update(feat, comp, now=1.000)
        self.assertIn('FX DR,94\n', mock_tx.events)
        # Even with arms down (left_height=0), OVERHEAD_DROP in music mode fills full 25/25!
        self.assertTrue(mock_tx.states[-1].startswith('S25,25,'))

    def test_hybrid_mode_tracks_arms_in_limb_mode_and_chest_with_music_rhythm(self):
        mock_tx = MockWearableTransport()
        cfg = StripConfig.parse('26,110,20,143,1')
        shirt = LedShirtOrchestrator(
            mock_tx,
            config=cfg,
            state_hz=25.0,
            protocol='full',
            light_mode='hybrid',
        )
        self.assertEqual(mock_tx.events, ['TOT 300\n', 'SEG 26,110,20,143\n'])

        comp = SimpleNamespace(genre_key='disco', tick=0, bpm=122.0, beat_active=True)
        # Left arm raised 50% (72/143), Right arm raised 100% (110/110), low body energy=0.05.
        feat = Features(tracked=True, left_height=0.50, right_height=1.00, energy=0.05)
        shirt.update(feat, comp, now=1.000)
        self.assertTrue(mock_tx.states[-1].startswith('S72,110,'))

        # Kick drum NOTE_ON event arrives -> Arms STILL follow limb heights (72, 110),
        # while Chest energy surges into the sharp non-white range AND beat pulse fires (`...,1\n`)!
        kick_ev = SimpleNamespace(kind=0, limb=3, note=36, value=0.95)
        shirt.update(feat, comp, now=1.020, events=(kick_ev,))
        pkt = mock_tx.states[-1]
        self.assertLessEqual(len(pkt.encode('ascii')), 20)
        parts = pkt[1:].strip().split(',')
        self.assertEqual((int(parts[0]), int(parts[1])), (72, 110))
        self.assertGreaterEqual(int(parts[2]), 24)
        self.assertLessEqual(int(parts[2]), 36)  # Razor-sharp saturation (no additive RGB white clip!)
        self.assertIn(int(parts[3]), (1, 3, 4, 5))
        self.assertEqual(int(parts[4]), 1)

        # Discrete move FX still fire in hybrid mode!
        f_punch = Features(
            tracked=True,
            left_height=0.20,
            right_height=0.80,
            moves=(MoveEvent(kind='HARD_PUNCH', side='right', intensity=0.90),),
        )
        shirt.update(f_punch, comp, now=1.080)
        self.assertIn('FX PR,89\n', mock_tx.events)

        # Body Freeze smoothly fades arms + chest down over ~1.1s, then sends OFF\n to black out ALL LEDs!
        f_freeze = Features(tracked=True, left_height=0.80, right_height=0.80, energy=0.10, body_frozen=True)
        shirt.update(f_freeze, comp, now=1.200)
        mid_pkt = mock_tx.states[-1]
        mid_parts = [int(x) for x in mid_pkt[1:].strip().split(',')]
        self.assertLess(mid_parts[0], 114)  # Fading down smoothly (not instant cut)
        self.assertEqual(mid_parts[4], 0)   # No beat flashes while frozen
        self.assertNotIn('OFF\n', mock_tx.events)

        # Continue frozen past 1.1s -> sends OFF\n exactly once (turns chest + arms completely off!)
        for step in range(1, 14):
            shirt.update(f_freeze, comp, now=1.200 + step * 0.12)
        self.assertEqual(mock_tx.events.count('OFF\n'), 1)

        # Unfreeze -> wakes cleanly back up!
        shirt.update(feat, comp, now=3.000)
        wake_parts = [int(x) for x in mock_tx.states[-1][1:].strip().split(',')]
        self.assertEqual((wake_parts[0], wake_parts[1]), (72, 110))

    def test_factory_off_and_app_cli_flags(self):
        self.assertIsNone(create_shirt_orchestrator('off'))
        mock_shirt = create_shirt_orchestrator('mock', leds_spec='30,12,30', verbose_mock=False)
        self.assertIsNotNone(mock_shirt)
        assert mock_shirt is not None
        self.assertEqual(mock_shirt.config.total_leds, 72)
        self.assertEqual(mock_shirt.protocol, 'lr')
        self.assertEqual(mock_shirt.light_mode, 'music')
        mock_shirt.close()

        parser = _build_parser()
        args = parser.parse_args(['--wearable', 'ble', '--wearable-leds', '24,8,24'])
        self.assertEqual(args.wearable, 'ble')
        self.assertEqual(args.wearable_leds, '24,8,24')
        self.assertEqual(args.wearable_name, 'Playera_LED_ESP32')
        self.assertEqual(args.wearable_addr, '38:18:2B:8A:F6:AA')
        self.assertEqual(args.wearable_protocol, 'lr')
        self.assertEqual(args.wearable_mode, 'music')
        self.assertFalse(args.wearable_no_reverse_left)


if __name__ == '__main__':
    unittest.main()
