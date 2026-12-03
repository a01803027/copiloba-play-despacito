"""Pruebas unitarias del backend que conecta la interfaz GTK con CV-DAW (sin GTK ni camara)."""
from __future__ import annotations

import sys
import unittest

from composer.brain import Event
from composer.features import Features
from interfaz.backend import (
    BAILE_STYLE_MAP,
    CvDawGtkBackend,
    EXTREMIDAD_INST_MAP,
    FIESTA_ROLE_MAP,
    INSTRUMENTO_AIR_MAP,
    _build_fiesta_roles,
    _build_limbs_config,
    detect_chord_name,
    parse_ui_args,
)


class InterfazBackendTests(unittest.TestCase):
    def _make_backend(self) -> CvDawGtkBackend:
        args = parse_ui_args(['--ui-only', '--mode', 'mock'])
        return CvDawGtkBackend(args)

    def test_zero_heavy_imports_on_backend_import(self):
        # STM32MP257F-DK compatibility: importing backend must not pull mediapipe/tensorflow/gtk.
        self.assertNotIn('mediapipe', sys.modules)
        self.assertNotIn('tensorflow', sys.modules)

    def test_modo_baile_maps_all_five_ui_genres(self):
        backend = self._make_backend()
        for ui_id, expected_style in BAILE_STYLE_MAP.items():
            backend.apply_command('modo_baile', ui_id)
            self.assertEqual(backend._active_kind, 'modo_baile')
            self.assertEqual(backend._composer.play_mode, 'band')
            self.assertEqual(backend._composer.genre_key, expected_style)

    def test_modo_instrumento_maps_guitar_piano_drums(self):
        backend = self._make_backend()
        for ui_id, expected_air in INSTRUMENTO_AIR_MAP.items():
            backend.apply_command('modo_instrumento', ui_id)
            self.assertEqual(backend._active_kind, 'modo_instrumento')
            self.assertEqual(backend._composer.play_mode, 'air')
            self.assertEqual(backend._composer.air_mode.instrument, expected_air)

    def test_extremidades_preset_overrides_and_unassigned_muting(self):
        backend = self._make_backend()
        # Selecciona solo brazo derecho = PIANO (18) y pierna izquierda = MARIMBA (14)
        backend.apply_command('extremidades', {
            'brazo_der': 'PIANO',
            'brazo_izq': None,
            'pierna_der': None,
            'pierna_izq': 'MARIMBA',
        })
        self.assertEqual(backend._active_kind, 'extremidades')
        self.assertEqual(backend._composer.play_mode, 'limbs')
        self.assertEqual(backend._active_limbs, {1, 2})

        raw_events = [
            Event(0, 4, 9, 0.0, 0),
            Event(1, 4, 9, 0.0, 0),
            Event(2, 4, 19, 0.0, 0),
            Event(3, 4, 13, 0.0, 0),
            Event(0, 0, 60, 0.8, 100),  # brazo_izq (inactivo -> debe filtrarse)
            Event(1, 0, 64, 0.8, 100),  # brazo_der (activo)
            Event(2, 0, 55, 0.8, 100),  # pierna_izq (activo)
            Event(3, 0, 36, 0.8, 100),  # pierna_der (inactivo -> debe filtrarse)
        ]
        raw_ctrl = {'gain': [0.8, 0.8, 0.8, 0.8]}
        evs, ctrl = backend._transform_events_and_controls(raw_events, raw_ctrl)

        presets = {e.limb: e.note for e in evs if e.kind == 4}
        self.assertEqual(presets[1], 18)  # Studio Grand Piano
        self.assertEqual(presets[2], 14)  # Organic Marimba

        note_limbs = [e.limb for e in evs if e.kind == 0]
        self.assertEqual(note_limbs, [1, 2])
        self.assertEqual(ctrl['gain'], [0.0, 0.8, 0.8, 0.0])

    def test_extremidades_all_five_instruments_supported(self):
        for ui_inst, (base_key, expected_pid) in EXTREMIDAD_INST_MAP.items():
            limb_keys, overrides, active = _build_limbs_config({'brazo_der': ui_inst})
            self.assertEqual(limb_keys[1], base_key)
            self.assertEqual(overrides[1], expected_pid)
            self.assertEqual(active, {1})

    def test_fiesta_role_mapping_and_active_bus_gating(self):
        backend = self._make_backend()
        backend.apply_command('fiesta', {1: 'GUITARRA', 2: 'PIANO', 3: None, 4: None})
        self.assertEqual(backend._active_kind, 'fiesta')
        self.assertEqual(backend._ensemble.roles[0], 'guitar')
        self.assertEqual(backend._ensemble.roles[1], 'piano')
        self.assertEqual(len(set(backend._ensemble.roles)), 4)
        self.assertEqual(backend._fiesta_active_buses, {0, 1})

        # Solo buses 0 (guitar) y 1 (piano) pueden disparar NOTE_ON
        raw_events = [
            Event(0, 0, 60, 0.8, 100),
            Event(1, 0, 64, 0.8, 100),
            Event(2, 0, 61, 0.8, 100),  # congas no asignado
            Event(3, 0, 36, 0.8, 100),  # bateria no asignado
        ]
        evs, ctrl = backend._transform_events_and_controls(raw_events, {'gain': [0.8, 0.8, 0.8, 0.8]})
        self.assertEqual([e.limb for e in evs], [0, 1])
        self.assertEqual(ctrl['gain'], [0.8, 0.8, 0.0, 0.0])

        # Detener limpia estado y genera eventos de silencio
        backend.apply_command('detener', None)
        self.assertEqual(backend._active_kind, 'detener')
        self.assertTrue(any(e.kind == 2 for e in backend._pending_direct_events))

    def test_build_fiesta_roles_all_four_instruments(self):
        roles, buses = _build_fiesta_roles({1: 'CONGAS', 2: 'BATERIA', 3: 'PIANO', 4: 'GUITARRA'})
        self.assertEqual(roles, ['congas', 'drums', 'piano', 'guitar'])
        self.assertEqual(buses, {0, 1, 2, 3})

    def test_detect_chord_name_identifies_triads_sevenths_and_notes(self):
        self.assertEqual(detect_chord_name([]), '--')
        self.assertEqual(detect_chord_name([60]), 'C4')
        self.assertEqual(detect_chord_name([60, 64, 67]), 'C')
        self.assertEqual(detect_chord_name([64, 67, 71]), 'Em')
        self.assertEqual(detect_chord_name([62, 65, 69, 72]), 'Dm7')
        self.assertEqual(detect_chord_name([67, 71, 74, 77]), 'G7')
        self.assertEqual(detect_chord_name([52, 59]), 'E5')

    def test_live_instrument_telemetry_snapshots(self):
        backend = self._make_backend()

        # Guitarra: registra cuerda tocada y acorde actual
        backend.apply_command('modo_instrumento', 'guitarra')
        g_notes = backend._composer.air_mode.guitar_notes
        backend._update_instrument_telemetry(
            Features(tracked=True),
            [Event(backend._composer.air_mode.output_bus, 0, g_notes[2], 0.85, 100)],
            now=10.0,
        )
        snap = backend.get_ui_snapshot()
        self.assertEqual(snap['instrument'], 'guitar')
        self.assertTrue(snap['tracked'])
        self.assertEqual(snap['guitar_string_hits'][2], 10.0)
        self.assertNotEqual(snap['chord'], '--')

        # Piano: registra teclas activas y detecta acorde C
        backend.apply_command('modo_instrumento', 'piano')
        bus_p = backend._composer.air_mode.output_bus
        backend._update_instrument_telemetry(
            Features(tracked=True, squat_depth=0.35),
            [
                Event(bus_p, 0, 60, 0.8, 100),
                Event(bus_p, 0, 64, 0.8, 100),
                Event(bus_p, 0, 67, 0.8, 100),
            ],
            now=20.0,
        )
        snap = backend.get_ui_snapshot()
        self.assertEqual(snap['instrument'], 'piano')
        self.assertEqual(snap['chord'], 'C')
        self.assertTrue(snap['piano_sustain'])
        self.assertIn(60, snap['piano_active_notes'])

        # Bateria: registra pieza golpeada (Tarola = 38)
        backend.apply_command('modo_instrumento', 'bateria')
        bus_d = backend._composer.air_mode.output_bus
        backend._update_instrument_telemetry(
            Features(tracked=True),
            [Event(bus_d, 0, 38, 0.9, 100)],
            now=30.0,
        )
        snap = backend.get_ui_snapshot()
        self.assertEqual(snap['instrument'], 'drums')
        self.assertEqual(snap['drum_last_label'], 'TAROLA')
        self.assertIn(38, snap['drum_hits'])


if __name__ == '__main__':
    unittest.main()
