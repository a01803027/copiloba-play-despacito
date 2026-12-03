"""Backend de tiempo real que conecta la interfaz GTK (`interfaz/interfaz.py`) con CV-DAW.

Ejecuta un solo motor DSP C++20 (`cv-daw-engine`), una sola camara/pose (MediaPipe o
STM32MP257F-DK NPU `stai_mpu`) y la playera BLE opcional en un hilo dedicado a 60 Hz,
permitiendo cambiar al instante entre:
  - `modo_baile`       -> PerformanceController (`band` con estilos lofi/latin/synthwave/dnb/unplugged)
  - `modo_instrumento` -> PerformanceController (`air`: guitar / piano / drums)
  - `extremidades`     -> PerformanceController (`limbs` con presets C++ autenticos y muteo por extremidad)
  - `fiesta`           -> Ensemble multi-persona (1 a 4 personas en vivo con deteccion automatica)
  - `detener`          -> Silencio limpio sin cerrar el motor ni la camara

Compatible con STM32MP257F-DK (cero imports de mediapipe/tensorflow/bleak al importar).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from composer.app import add_linux_audio_options, default_build_dir, start_engine
from composer.brain import Event
from composer.cameras import resolve_camera
from composer.features import FeatureExtractor, Features, mock_features
from composer.ipc import Bridge
from composer.modes import PerformanceController
from composer.modes.air_instruments import (
    AirPose,
    AirSettings,
    PITCH_NAMES,
    demo_landmarks,
    note_name,
)
from composer.modes.ensemble import BUSES as ENSEMBLE_BUSES, Ensemble, ROLES as ENSEMBLE_ROLES
from composer.moves import CANONICAL_JOINTS
from composer.ui import draw_hud
from composer.vision import AsyncPoseWorker, LatestCamera, create_pose_backend
from composer.wearable import DEFAULT_DEVICE_MAC, DEFAULT_DEVICE_NAME, create_shirt_orchestrator

# --- Mapas UI -> Backend real de CV-DAW ---
BAILE_STYLE_MAP: dict[str, str] = {
    'lofi': 'lofi',
    'afrobeat': 'latin',
    'disco': 'synthwave',
    'techno': 'dnb',
    'rock': 'unplugged',
}

INSTRUMENTO_AIR_MAP: dict[str, str] = {
    'guitarra': 'guitar',
    'piano': 'piano',
    'bateria': 'drums',
}

# (limb_index en CV-DAW): 0=L_ARM, 1=R_ARM, 2=L_LEG, 3=R_LEG
EXTREMIDAD_LIMB_INDEX: dict[str, int] = {
    'brazo_izq': 0,
    'brazo_der': 1,
    'pierna_izq': 2,
    'pierna_der': 3,
}

# UI ID -> (instrumento base en LimbMapperMode, preset C++20 autentico en dsp_primitives.hpp)
EXTREMIDAD_INST_MAP: dict[str, tuple[str, int]] = {
    'PIANO': ('rhodes', 18),           # Studio Grand Piano
    'MARIMBA': ('nylon_guitar', 14),   # Organic Marimba / Bell-Pluck
    'BATERIA': ('drums', 13),          # Studio Acoustic Drums
    'SYNTHE': ('synth', 10),           # Prophet Synth Lead
    'ELECTRICA': ('electric_guitar', 21),  # Electric Tube Guitar
}

FIESTA_ROLE_MAP: dict[str, str] = {
    'GUITARRA': 'guitar',
    'BATERIA': 'drums',
    'CONGAS': 'congas',
    'PIANO': 'piano',
}

DRUM_NOTE_LABELS: dict[int, str] = {
    36: 'BOMBO',
    38: 'TAROLA',
    41: 'TOM DE PISO',
    42: 'HI-HAT',
    45: 'TOM MEDIO',
    46: 'HI-HAT ABIERTO',
    48: 'TOM ALTO',
    49: 'CRASH',
    51: 'RIDE',
}

_CHORD_TEMPLATES: tuple[tuple[frozenset[int], str], ...] = (
    (frozenset({0, 4, 7, 11}), 'maj7'),
    (frozenset({0, 3, 7, 10}), 'm7'),
    (frozenset({0, 4, 7, 10}), '7'),
    (frozenset({0, 4, 7, 14 % 12}), 'add9'),
    (frozenset({0, 3, 7, 14 % 12}), 'm9'),
    (frozenset({0, 4, 7}), ''),
    (frozenset({0, 3, 7}), 'm'),
    (frozenset({0, 3, 6}), 'dim'),
    (frozenset({0, 4, 8}), 'aug'),
    (frozenset({0, 5, 7}), 'sus4'),
    (frozenset({0, 2, 7}), 'sus2'),
    (frozenset({0, 7}), '5'),
)


def detect_chord_name(midi_notes: list[int] | tuple[int, ...] | set[int]) -> str:
    """Detecta un nombre de acorde legible a partir de las notas MIDI activas."""
    unique = sorted({int(n) for n in midi_notes if 0 <= int(n) <= 127})
    if not unique:
        return '--'
    if len(unique) == 1:
        return note_name(unique[0])
    pcs = {n % 12 for n in unique}
    if len(pcs) == 1:
        return note_name(unique[0])

    # Prioriza la nota mas grave como posible fundamental del acorde
    bass_pc = unique[0] % 12
    candidate_roots = [bass_pc] + [pc for pc in sorted(pcs) if pc != bass_pc]

    for root in candidate_roots:
        intervals = frozenset((pc - root) % 12 for pc in pcs)
        for template, suffix in _CHORD_TEMPLATES:
            if intervals == template:
                return f'{PITCH_NAMES[root]}{suffix}'

    for root in candidate_roots:
        intervals = frozenset((pc - root) % 12 for pc in pcs)
        for template, suffix in _CHORD_TEMPLATES:
            if len(template) >= 3 and template.issubset(intervals):
                return f'{PITCH_NAMES[root]}{suffix}'

    return ' + '.join(note_name(n) for n in unique[:3])


IDLE_CONTROLS: dict = {
    'bpm': 100.0,
    'energy': 0.0,
    'cutoff': [1200.0, 1200.0, 1200.0, 2000.0],
    'gain': [0.0, 0.0, 0.0, 0.0],
    'reverb': [0.0, 0.0, 0.0, 0.0],
    'bend': [0.0, 0.0, 0.0, 0.0],
    'pan': [0.0, 0.0, 0.0, 0.0],
    'delay_send': 0.0,
    'resonance': 0.71,
    'sidechain': 0.0,
}


def build_ui_parser() -> argparse.ArgumentParser:
    """Construye los argumentos CLI para lanzar la interfaz GTK conectada a CV-DAW."""
    p = argparse.ArgumentParser(description='Copiloba Play Despacito — Interfaz GTK conectada a CV-DAW')
    p.add_argument('--ui-only', action='store_true',
                   help='Solo abre la interfaz GTK sin iniciar camara ni motor de audio')
    p.add_argument('--mode', choices=('camera', 'mock', 'video'), default='camera',
                   help='Fuente de entrada de pose (camera, mock o video)')
    p.add_argument('--video', type=Path, default=None, help='Archivo de video cuando --mode video')
    p.add_argument('--camera', type=int, default=None, help='Indice de camara OpenCV')
    p.add_argument('--gstreamer', type=str, default=None,
                   help='Pipeline GStreamer opcional (e.g. STM32MP257F-DK V4L2/CSI)')
    p.add_argument('--pose-backend', choices=('auto', 'mediapipe', 'stai-npu', 'movenet-tflite'), default='auto',
                   help='Backend de pose (auto usa MediaPipe en PC/Mac o STAI NPU en STM32)')
    p.add_argument('--npu-model', type=Path, default=None,
                   help='Ruta explicita al modelo NPU/TFLite (.nb/.tflite)')
    p.add_argument('--pose-model', choices=('lite', 'full'), default='lite',
                   help='Modelo MediaPipe Pose (.task)')
    p.add_argument('--inference-width', type=int, default=320,
                   help='Ancho de inferencia para MediaPipe (320 por defecto, 0 = nativo)')
    p.add_argument('--tcn-model', type=Path, default=None, help='Modelo Tier 2 TCN (.npz)')
    p.add_argument('--dtw-dir', type=Path, default=None, help='Carpeta de plantillas DTW')
    p.add_argument('--no-mirror', action='store_true', help='Desactiva espejo horizontal de camara')
    p.add_argument('--show-camera', action='store_true',
                   help='Muestra ademas la ventana de depuracion de camara OpenCV')
    p.add_argument('--tempo-lock', action='store_true', help='Bloquea el BPM automatico')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--piano-width', type=float, default=2.4)
    p.add_argument('--piano-octaves', type=int, choices=range(1, 5), default=3)
    p.add_argument('--air-sensitivity', type=float, default=1.0)
    p.add_argument('--air-diagnostics', action='store_true')

    build_dir = default_build_dir()
    suffix = 'dylib' if sys.platform == 'darwin' else 'so'
    p.add_argument('--no-launch-engine', action='store_true',
                   help='No lanza cv-daw-engine automaticamente (se conecta a uno ya abierto)')
    p.add_argument('--engine', default=str(build_dir / 'cv-daw-engine'))
    p.add_argument('--library', default=str(build_dir / f'libcv_daw_ipc.{suffix}'))
    p.add_argument('--offline-audio', action='store_true', help='Modo audio offline (pruebas sin bocina)')
    p.add_argument('--alsa-device', type=str, default=None, help='Dispositivo ALSA Linux/STM32')
    p.add_argument('--period-frames', type=int, default=None, help='Frames por callback ALSA')
    p.add_argument('--alsa-periods', type=int, default=None, help='Periodos ALSA')
    p.add_argument('--strict-alsa', action='store_true')
    p.add_argument('--strict-rt', action='store_true')

    p.add_argument('--wearable', choices=('off', 'ble', 'serial', 'mock'), default='off')
    p.add_argument('--wearable-name', default=DEFAULT_DEVICE_NAME)
    p.add_argument('--wearable-addr', default=DEFAULT_DEVICE_MAC)
    p.add_argument('--wearable-protocol', choices=('lr', 'full'), default='lr')
    p.add_argument('--wearable-mode', choices=('music', 'limb'), default='music')
    p.add_argument('--wearable-port', default=None)
    p.add_argument('--wearable-leds', default='25,10,25')
    p.add_argument('--wearable-no-reverse-left', action='store_true')
    add_linux_audio_options(p)
    return p


def parse_ui_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_ui_parser().parse_args(argv)
    # Campos esperados por `composer.app.start_engine`
    args.seconds = 0
    args.record = None
    args.live_record = None
    args.song_pack = None
    args.no_stretch_stems = False
    return args


def _clear_one_shots(features: Features) -> Features:
    if features.moves or features.shoulder_drop:
        data = features.to_dict()
        data['moves'] = ()
        data['shoulder_drop'] = False
        return features.__class__(**data)
    return features


def _silence_events() -> list[Event]:
    """Apaga voces activas en los 4 buses del motor C++ sin dejar ningun bus muteado."""
    evs: list[Event] = []
    for limb in range(4):
        evs.append(Event(limb, 2, 0, 0.0, 0))
        evs.append(Event(limb, 2, 0, 0.0, 0))
    return evs


def _build_fiesta_roles(selecciones: dict[int, str | None]) -> tuple[list[str], set[int]]:
    """Convierte `{1: 'GUITARRA', 2: None, ...}` en permutacion valida de 4 roles y buses activos."""
    assigned_by_slot: dict[int, str] = {}
    used_roles: set[str] = set()
    active_buses: set[int] = set()

    for persona in sorted(selecciones):
        slot = int(persona) - 1
        if not 0 <= slot < len(ENSEMBLE_ROLES):
            continue
        raw = selecciones[persona]
        if not raw:
            continue
        role = FIESTA_ROLE_MAP.get(str(raw).strip().upper())
        if role and role not in used_roles:
            assigned_by_slot[slot] = role
            used_roles.add(role)
            active_buses.add(ENSEMBLE_BUSES[role])

    remaining = [r for r in ENSEMBLE_ROLES if r not in used_roles]
    rem_iter = iter(remaining)
    roles = [
        assigned_by_slot[slot] if slot in assigned_by_slot else next(rem_iter)
        for slot in range(len(ENSEMBLE_ROLES))
    ]
    return roles, active_buses


def _sync_ensemble_roles(ensemble: Ensemble, new_roles: list[str]) -> list[Event]:
    """Actualiza roles de Ensemble en caliente liberando notas de los puestos que cambiaron."""
    changed_slots = [i for i, (old, new) in enumerate(zip(ensemble.roles, new_roles)) if old != new]
    if not changed_slots:
        return []
    ensemble.roles[:] = new_roles
    releases: list[Event] = []
    for slot in changed_slots:
        if slot < len(ensemble.players) and ensemble.players[slot] is not None:
            player = ensemble.players[slot]
            if player.controller is not None:
                releases.extend(
                    Event(player.controller.output_bus, 1, note, 0.0, 0)
                    for note in player.controller.playing_notes
                )
            player.hands = (None, None)
            player.controller = None
            player.pose = None
    ensemble.pending = [hit for hit in ensemble.pending if hit[0] not in changed_slots]
    return releases


def _build_limbs_config(selecciones: dict[str, str | None]) -> tuple[list[str], dict[int, int], set[int]]:
    """Convierte `{brazo_der: 'PIANO', ...}` en claves de LimbMapperMode, presets C++ y extremidades activas."""
    limb_keys = ['rhodes', 'electric_guitar', 'synth', 'drums']
    preset_overrides: dict[int, int] = {}
    active_limbs: set[int] = set()

    for ext_id, limb_idx in EXTREMIDAD_LIMB_INDEX.items():
        raw = selecciones.get(ext_id)
        if not raw:
            continue
        mapped = EXTREMIDAD_INST_MAP.get(str(raw).strip().upper())
        if mapped is not None:
            inst_key, preset_id = mapped
            limb_keys[limb_idx] = inst_key
            preset_overrides[limb_idx] = preset_id
            active_limbs.add(limb_idx)
    return limb_keys, preset_overrides, active_limbs


class CvDawGtkBackend:
    """Controlador en hilo separado que conecta la interfaz GTK con CV-DAW en tiempo real."""

    def __init__(
        self,
        args: argparse.Namespace,
        *,
        on_personas_changed: Callable[[int], None] | None = None,
    ):
        self.args = args
        self._on_personas_changed = on_personas_changed
        self._commands: queue.Queue[tuple[str, object]] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        # Estado musical actual (solo mutado dentro del hilo worker)
        self._active_kind: str = 'detener'
        self._active_limbs: set[int] = set()
        self._limb_preset_overrides: dict[int, int] = {}
        self._fiesta_active_buses: set[int] = set()
        self._pending_direct_events: list[Event] = []

        # Suavizado de conteo de personas en Fiesta (evita parpadeo por oclusiones de 1 frame)
        self._last_reported_personas: int = 1
        self._candidate_personas: int = 1
        self._candidate_since: float = 0.0
        self._manual_personas_until: float = 0.0

        # Objetos de runtime
        self._composer: PerformanceController | None = None
        self._ensemble: Ensemble | None = None

        # Telemetria en vivo para los visualizadores interactivos de instrumentos
        self._ui_lock = threading.Lock()
        self._last_guitar_hit_ts: list[float] = [-10.0] * 6
        self._guitar_ui_hits: list[float] = [-10.0] * 6
        self._piano_ui_hits: dict[int, float] = {}
        self._drum_ui_hits: dict[int, tuple[float, float]] = {}
        self._ui_state: dict = self._make_default_ui_state('guitar')

    def _make_default_ui_state(self, instrument: str) -> dict:
        octaves = int(getattr(self.args, 'piano_octaves', 3))
        base_midi = 60 - (octaves // 2) * 12
        return {
            'instrument': instrument,
            'tracked': False,
            'chord': 'Em' if instrument == 'guitar' else '--',
            'guitar_notes': (40, 47, 52, 55, 59, 64),
            'guitar_string_hits': [-10.0] * 6,
            'guitar_electric': False,
            'piano_base_midi': base_midi,
            'piano_num_keys': octaves * 12 + 1,
            'piano_active_notes': {},
            'piano_sustain': False,
            'drum_hits': {},
            'drum_last_label': '--',
            'drum_hihat_open': False,
        }

    def get_ui_snapshot(self) -> dict:
        """Devuelve una copia ligera del estado en vivo del instrumento para el hilo GTK."""
        with self._ui_lock:
            snap = dict(self._ui_state)
            snap['guitar_notes'] = tuple(snap['guitar_notes'])
            snap['guitar_string_hits'] = list(snap['guitar_string_hits'])
            snap['piano_active_notes'] = dict(snap['piano_active_notes'])
            snap['drum_hits'] = dict(snap['drum_hits'])
            return snap

    def _reset_ui_telemetry(self, instrument: str, chord: str = '--', guitar_notes: tuple[int, ...] | None = None) -> None:
        self._last_guitar_hit_ts = [-10.0] * 6
        self._guitar_ui_hits = [-10.0] * 6
        self._piano_ui_hits.clear()
        self._drum_ui_hits.clear()
        fresh = self._make_default_ui_state(instrument)
        fresh['chord'] = chord
        if guitar_notes is not None:
            fresh['guitar_notes'] = tuple(guitar_notes)
        with self._ui_lock:
            self._ui_state = fresh

    def _update_instrument_telemetry(self, features: Features, events: list[Event], now: float) -> None:
        """Actualiza el snapshot visual (cuerdas, teclas, tambores y acorde) a 60 Hz."""
        if self._active_kind != 'modo_instrumento' or self._composer is None:
            return
        air = self._composer.air_mode
        inst = air.instrument

        if inst == 'guitar':
            for i in range(6):
                if air.last_string_hit[i] > self._last_guitar_hit_ts[i]:
                    self._last_guitar_hit_ts[i] = air.last_string_hit[i]
                    self._guitar_ui_hits[i] = now
            # Tambien refleja notas NOTE_ON directas sobre las cuerdas
            g_notes = tuple(getattr(air, 'guitar_notes', (40, 47, 52, 55, 59, 64)))
            for ev in events:
                if ev.kind == 0 and ev.limb == air.output_bus and ev.note in g_notes:
                    idx = g_notes.index(ev.note)
                    self._guitar_ui_hits[idx] = now
            chord_label = getattr(air, 'current_chord_name', '--') or '--'
            with self._ui_lock:
                self._ui_state.update({
                    'instrument': 'guitar',
                    'tracked': bool(features.tracked),
                    'chord': chord_label,
                    'guitar_notes': g_notes,
                    'guitar_string_hits': list(self._guitar_ui_hits),
                    'guitar_electric': bool(getattr(air, 'electric', False)),
                })
            return

        if inst == 'piano':
            for ev in events:
                if ev.kind == 0 and ev.limb == air.output_bus:
                    self._piano_ui_hits[int(ev.note)] = now
            # Mantiene encendidas las notas sostenidas actualmente en AirInstrumentMode
            for note_midi in air.playing_notes:
                self._piano_ui_hits[int(note_midi)] = now
            # Apaga notas que ya terminaron hace > 0.55 s
            expired = [
                n for n, ts in self._piano_ui_hits.items()
                if n not in air.playing_notes and (now - ts) > 0.55
            ]
            for n in expired:
                del self._piano_ui_hits[n]

            recent_notes = [n for n, ts in self._piano_ui_hits.items() if (now - ts) <= 0.45]
            chord_label = detect_chord_name(recent_notes)
            octaves = int(air.settings.piano_octaves)
            base_midi = 60 - (octaves // 2) * 12
            with self._ui_lock:
                self._ui_state.update({
                    'instrument': 'piano',
                    'tracked': bool(features.tracked),
                    'chord': chord_label,
                    'piano_base_midi': base_midi,
                    'piano_num_keys': octaves * 12 + 1,
                    'piano_active_notes': dict(self._piano_ui_hits),
                    'piano_sustain': bool(features.squat_depth >= 0.22),
                })
            return

        # Bateria ('drums')
        last_label = self._ui_state.get('drum_last_label', '--')
        for ev in events:
            if ev.kind == 0 and ev.limb == air.output_bus:
                note_id = int(ev.note)
                vel = max(0.35, min(1.0, float(ev.value)))
                self._drum_ui_hits[note_id] = (now, vel)
                if note_id in DRUM_NOTE_LABELS:
                    last_label = DRUM_NOTE_LABELS[note_id]
        expired = [n for n, (ts, _v) in self._drum_ui_hits.items() if (now - ts) > 0.55]
        for n in expired:
            del self._drum_ui_hits[n]
        with self._ui_lock:
            self._ui_state.update({
                'instrument': 'drums',
                'tracked': bool(features.tracked),
                'chord': last_label,
                'drum_hits': dict(self._drum_ui_hits),
                'drum_last_label': last_label,
                'drum_hihat_open': bool(getattr(air, 'hihat_open', False)),
            })

    def start(self) -> None:
        if self.args.ui_only:
            print('[BACKEND] Modo --ui-only activo (solo interfaz visual, sin audio ni camara).', flush=True)
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name='cv-daw-gtk-backend', daemon=True)
        self._thread.start()

    def send_command(self, tipo: str, payload: object) -> None:
        """Recibe comandos desde la interfaz GTK sin bloquear el hilo visual."""
        if self.args.ui_only and tipo == 'modo_instrumento':
            air_inst = INSTRUMENTO_AIR_MAP.get(str(payload or '').strip().lower(), 'guitar')
            self._reset_ui_telemetry(air_inst, chord='Em' if air_inst == 'guitar' else '--')
            return
        self._commands.put((tipo, payload))

    def notify_manual_personas(self, cantidad: int) -> None:
        """Pausa brevemente la autodeteccion si el usuario cambio personas manualmente con teclas 1-4."""
        n = max(1, min(4, int(cantidad)))
        self._last_reported_personas = n
        self._candidate_personas = n
        self._manual_personas_until = time.monotonic() + 4.0

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=6.0)
            self._thread = None

    # --- Aplicacion de comandos en el hilo worker (tambien testeable sin hardware) ---
    def _init_musical_controllers(self) -> None:
        settings = AirSettings(
            piano_width=self.args.piano_width,
            piano_octaves=self.args.piano_octaves,
            sensitivity=self.args.air_sensitivity,
            diagnostics=self.args.air_diagnostics,
        )
        self._composer = PerformanceController(
            self.args.seed,
            genre='lofi',
            tempo_lock=self.args.tempo_lock,
            play_mode='band',
            air_instrument='guitar',
            air_settings=settings,
        )
        self._ensemble = Ensemble(
            self._composer.band.profile,
            self._composer.bpm,
            capacity=4,
            settings=settings,
        )

    def apply_command(self, tipo: str, payload: object) -> None:
        """Aplica un comando de la interfaz GTK al compositor/ensamble activo."""
        if self._composer is None or self._ensemble is None:
            self._init_musical_controllers()
        assert self._composer is not None and self._ensemble is not None

        if tipo == 'detener':
            if self._active_kind != 'detener':
                self._pending_direct_events.extend(_silence_events())
            self._active_kind = 'detener'
            self._active_limbs.clear()
            self._fiesta_active_buses.clear()
            print('[BACKEND] Silenciado (menu activo).', flush=True)
            return

        if tipo == 'modo_baile':
            style_key = BAILE_STYLE_MAP.get(str(payload or '').strip().lower(), 'lofi')
            self._pending_direct_events.extend(_silence_events())
            self._composer.set_genre(style_key)
            self._composer.set_play_mode('band')
            self._composer.band.presets_dirty = True
            self._composer.band.next_frame = None
            self._active_kind = 'modo_baile'
            print(f'[BACKEND] MODO BAILE activo -> estilo "{style_key}" (UI: {payload})', flush=True)
            return

        if tipo == 'modo_instrumento':
            air_inst = INSTRUMENTO_AIR_MAP.get(str(payload or '').strip().lower(), 'guitar')
            self._pending_direct_events.extend(_silence_events())
            self._composer.set_genre('unplugged')
            self._composer.air_mode.set_instrument(air_inst)
            self._composer.set_play_mode('air')
            self._composer.air_mode.presets_dirty = True
            self._composer.air_mode.next_frame = None
            self._active_kind = 'modo_instrumento'
            self._reset_ui_telemetry(
                air_inst,
                chord=getattr(self._composer.air_mode, 'current_chord_name', '--') if air_inst == 'guitar' else '--',
                guitar_notes=getattr(self._composer.air_mode, 'guitar_notes', None),
            )
            print(f'[BACKEND] MODO INSTRUMENTO activo -> air "{air_inst}" (UI: {payload})', flush=True)
            return

        if tipo == 'extremidades':
            selecciones = payload if isinstance(payload, dict) else {}
            limb_keys, preset_overrides, active_limbs = _build_limbs_config(selecciones)
            prev_active = set(self._active_limbs)
            was_limbs = self._active_kind == 'extremidades'

            if not was_limbs:
                self._pending_direct_events.extend(_silence_events())
                self._composer.set_genre('unplugged')
                self._composer.set_play_mode('limbs')

            # Silencia extremidades que se acaban de desactivar o cambiar de instrumento
            for idx in range(4):
                changed = (
                    (idx in prev_active and idx not in active_limbs)
                    or self._composer.limbs_mode.limb_keys[idx] != limb_keys[idx]
                    or self._limb_preset_overrides.get(idx) != preset_overrides.get(idx)
                )
                if changed:
                    self._pending_direct_events.append(Event(idx, 2, 0, 0.0, 0))
                    self._pending_direct_events.append(Event(idx, 2, 0, 0.0, 0))

            self._composer.limbs_mode.limb_keys = limb_keys
            self._composer.limbs_mode.presets_dirty = True
            self._composer.limbs_mode.next_frame = None
            self._limb_preset_overrides = preset_overrides
            self._active_limbs = active_limbs
            self._active_kind = 'extremidades'
            print(f'[BACKEND] EXTREMIDADES -> {selecciones} (activas={sorted(active_limbs)})', flush=True)
            return

        if tipo == 'fiesta':
            selecciones = payload if isinstance(payload, dict) else {}
            was_fiesta = self._active_kind == 'fiesta'
            if not was_fiesta:
                self._pending_direct_events.extend(_silence_events())
                self._ensemble.presets_dirty = True

            new_roles, active_buses = _build_fiesta_roles(selecciones)
            releases = _sync_ensemble_roles(self._ensemble, new_roles)
            self._pending_direct_events.extend(releases)

            # Silencia buses que se deseleccionaron
            for bus in self._fiesta_active_buses - active_buses:
                self._pending_direct_events.append(Event(bus, 2, 0, 0.0, 0))
                self._pending_direct_events.append(Event(bus, 2, 0, 0.0, 0))

            self._fiesta_active_buses = active_buses
            self._active_kind = 'fiesta'
            print(f'[BACKEND] FIESTA -> {selecciones} (roles={self._ensemble.roles}, buses={sorted(active_buses)})', flush=True)
            return

        print(f'[BACKEND] Comando desconocido ignorado: {tipo!r} ({payload!r})', flush=True)

    def _transform_events_and_controls(
        self, events: list[Event], ctrl: dict
    ) -> tuple[list[Event], dict]:
        """Aplica overrides de presets C++ y silencio de extremidades/puestos sin asignar."""
        if self._active_kind == 'extremidades':
            filtered: list[Event] = []
            for ev in events:
                if ev.kind == 4 and ev.limb in self._limb_preset_overrides:
                    ev = Event(ev.limb, ev.kind, self._limb_preset_overrides[ev.limb], ev.value, ev.frame)
                if ev.kind == 0 and ev.limb not in self._active_limbs:
                    continue
                filtered.append(ev)
            gains = list(ctrl.get('gain', [0.0, 0.0, 0.0, 0.0]))
            for idx in range(4):
                if idx not in self._active_limbs:
                    gains[idx] = 0.0
            ctrl = dict(ctrl, gain=gains)
            return filtered, ctrl

        if self._active_kind == 'fiesta':
            filtered = [
                ev for ev in events
                if not (ev.kind == 0 and ev.limb not in self._fiesta_active_buses)
            ]
            gains = list(ctrl.get('gain', [0.0, 0.0, 0.0, 0.0]))
            for bus in range(4):
                if bus not in self._fiesta_active_buses:
                    gains[bus] = 0.0
            ctrl = dict(ctrl, gain=gains)
            return filtered, ctrl

        return events, ctrl

    def _create_detector(self):
        """Crea el detector de pose con soporte multi-persona (MediaPipe num_poses=4 o STM32 NPU)."""
        backend = self.args.pose_backend
        if backend in ('stai-npu', 'movenet-tflite') or self.args.npu_model is not None:
            return create_pose_backend(
                backend,
                pose_model=self.args.pose_model,
                inference_width=self.args.inference_width,
                npu_model=self.args.npu_model,
            )
        if backend in ('auto', 'mediapipe'):
            try:
                from composer.tracker import PoseTracker
                return PoseTracker(
                    model=self.args.pose_model,
                    inference_width=self.args.inference_width,
                    num_poses=4,
                )
            except ImportError:
                if backend == 'mediapipe':
                    raise
        return create_pose_backend(
            'auto',
            pose_model=self.args.pose_model,
            inference_width=self.args.inference_width,
            npu_model=self.args.npu_model,
        )

    def _maybe_update_fiesta_count(self, now: float) -> None:
        if self._active_kind != 'fiesta' or self._ensemble is None or self._on_personas_changed is None:
            return
        if now < self._manual_personas_until:
            return
        tracked_count = sum(1 for p in self._ensemble.players if p is not None)
        desired = max(1, min(4, tracked_count))
        if desired != self._candidate_personas:
            self._candidate_personas = desired
            self._candidate_since = now
            return
        if desired != self._last_reported_personas and (now - self._candidate_since) >= 0.45:
            self._last_reported_personas = desired
            self._on_personas_changed(desired)

    def _run(self) -> None:
        engine_path = Path(self.args.engine).resolve()
        lib_path = Path(self.args.library).resolve()
        if not self.args.no_launch_engine and not engine_path.is_file():
            print(
                f'[BACKEND] Motor DSP no encontrado en {engine_path}. '
                'Ejecutando interfaz en modo vista previa (compila `realtime/` o pasa --engine/--library).',
                flush=True,
            )
            return
        if not lib_path.is_file():
            print(
                f'[BACKEND] Libreria IPC no encontrada en {lib_path}. '
                'Ejecutando interfaz en modo vista previa.',
                flush=True,
            )
            return

        self._init_musical_controllers()
        assert self._composer is not None and self._ensemble is not None

        tcn_path = self.args.tcn_model
        if tcn_path is None:
            default_tcn = ROOT / 'models/dance_tcn.npz'
            if default_tcn.is_file():
                tcn_path = default_tcn
        extractor = FeatureExtractor(tcn_model_path=tcn_path, dtw_dir=self.args.dtw_dir)

        process = bridge = capture = detector = pose_worker = shirt = cv2 = None
        try:
            if self.args.mode != 'mock':
                import cv2 as _cv2
                cv2 = _cv2
                detector = self._create_detector()
                if self.args.mode == 'camera':
                    if self.args.gstreamer:
                        print(f'[BACKEND] Camara GStreamer: {self.args.gstreamer}', flush=True)
                        capture = LatestCamera(cv2, 0, pipeline=self.args.gstreamer)
                    else:
                        camera_index, camera_name = resolve_camera(self.args.camera)
                        print(f'[BACKEND] Camara: {camera_name} (indice {camera_index})', flush=True)
                        capture = LatestCamera(cv2, camera_index)
                    pose_worker = AsyncPoseWorker(capture, detector, multiple=True)
                else:
                    if not self.args.video:
                        raise RuntimeError('--mode video requiere --video archivo.mp4')
                    capture = cv2.VideoCapture(str(self.args.video))
                    if not capture.isOpened():
                        raise RuntimeError(f'No se puede leer el video: {self.args.video}')
                video_fps = capture.get(cv2.CAP_PROP_FPS) if self.args.mode == 'video' else 60
                if not video_fps or video_fps < 1:
                    video_fps = 30
            else:
                video_fps = 30

            if self.args.wearable != 'off':
                shirt = create_shirt_orchestrator(
                    self.args.wearable,
                    leds_spec=self.args.wearable_leds,
                    reverse_left=not self.args.wearable_no_reverse_left,
                    device_name=self.args.wearable_name,
                    address=self.args.wearable_addr,
                    serial_port=self.args.wearable_port,
                    protocol=self.args.wearable_protocol,
                    light_mode=self.args.wearable_mode,
                )
                print(f'[BACKEND] Playera LED activa ({self.args.wearable.upper()})', flush=True)

            if not self.args.no_launch_engine:
                process = start_engine(self.args)
            bridge = Bridge(str(lib_path))
            bridge.controls(IDLE_CONTROLS)
            print('[BACKEND] Listo! Motor de audio y vision conectados a la interfaz.', flush=True)

            show_camera = bool(self.args.show_camera)
            if show_camera and sys.platform == 'darwin':
                print('[BACKEND] Aviso: --show-camera desactivado en macOS (OpenCV GUI requiere hilo principal).', flush=True)
                show_camera = False

            if cv2 is not None and show_camera:
                cv2.namedWindow('CV-DAW Camara', cv2.WINDOW_NORMAL)
                cv2.resizeWindow('CV-DAW Camara', 640, 480)

            started = time.monotonic()
            last_pose_seq = 0
            last_features = extractor.missing()
            air_pose = None
            flash_state = {'move': ('', 0.0)}
            mirror = self.args.mode == 'camera' and not self.args.no_mirror

            while not self._stop_event.is_set():
                begin = time.monotonic()
                if process is not None and process.poll() is not None:
                    print('[BACKEND] El motor de audio se detuvo inesperadamente.', flush=True)
                    break

                # 1. Procesar todos los comandos pendientes de la interfaz GTK
                while True:
                    try:
                        cmd_tipo, cmd_payload = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    self.apply_command(cmd_tipo, cmd_payload)

                elapsed = begin - started
                is_new_pose = False
                image = None
                poses: list = []

                # 2. Capturar/consultar pose
                if self.args.mode == 'mock':
                    is_new_pose = True
                    if self._active_kind == 'fiesta':
                        features = self._ensemble.demo(elapsed)
                    elif self._active_kind == 'detener':
                        features = Features(tracked=False)
                    else:
                        features = mock_features(elapsed)
                        if self._composer.play_mode == 'air':
                            air_pose = AirPose.from_landmarks(demo_landmarks(elapsed), elapsed, 1.0, mirror=True)
                else:
                    if self.args.mode == 'camera':
                        packet = pose_worker.poll(last_pose_seq)
                        if packet is not None:
                            last_pose_seq, timestamp, image, poses = packet
                            is_new_pose = True
                    else:
                        ok, image = capture.read()
                        if not ok:
                            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, image = capture.read()
                        if ok:
                            timestamp = time.monotonic()
                            poses = detector.process_all(image, timestamp)
                            is_new_pose = True

                    if is_new_pose and image is not None:
                        aspect = image.shape[0] / image.shape[1]
                        if self._active_kind == 'fiesta':
                            features = self._ensemble.observe(poses, timestamp, aspect, mirror=mirror)
                            self._maybe_update_fiesta_count(begin)
                        elif self._active_kind == 'detener':
                            features = Features(tracked=bool(poses))
                        else:
                            points = poses[0] if poses else None
                            air_pose = AirPose.from_landmarks(points, timestamp, aspect, mirror=mirror)
                            torso_visible = points and all(points[i][3] > 0.5 for i in (11, 12, 23, 24))
                            if torso_visible and (
                                self._composer.play_mode == 'air' or any(points[i][3] > 0.5 for i in (15, 16))
                            ):
                                features = extractor.update(
                                    points, timestamp, aspect, bpm_range=self._composer.bpm_sync_range(),
                                )
                                features = self._composer.calibrate_features(features, points, timestamp)
                            else:
                                features = extractor.missing(timestamp)
                                self._composer.calibrate_features(features, None, timestamp)
                            if features.moves and features.active_move_label:
                                flash_state['move'] = (features.active_move_label, time.monotonic() + 0.70)
                        last_features = features
                    else:
                        features = _clear_one_shots(last_features)

                # 3. Generar eventos musicales y controles DSP
                frame = bridge.metric(0)
                events: list[Event] = []
                if self._pending_direct_events:
                    events.extend(self._pending_direct_events)
                    self._pending_direct_events.clear()

                if self._active_kind == 'detener':
                    ctrl = IDLE_CONTROLS
                    active_obj = self._composer
                elif self._active_kind == 'fiesta':
                    raw_events = self._ensemble.events(frame)
                    raw_ctrl = self._ensemble.controls()
                    f_events, ctrl = self._transform_events_and_controls(raw_events, raw_ctrl)
                    events.extend(f_events)
                    active_obj = self._ensemble
                else:
                    raw_events = self._composer.update(features, frame, elapsed, pose=air_pose)
                    raw_ctrl = self._composer.controls(features)
                    f_events, ctrl = self._transform_events_and_controls(raw_events, raw_ctrl)
                    events.extend(f_events)
                    active_obj = self._composer
                    self._update_instrument_telemetry(features, f_events, begin)

                for ev in events:
                    bridge.send(ev)
                bridge.controls(ctrl)

                if shirt is not None:
                    shirt.update(features, active_obj, events=events, controls=ctrl)

                if cv2 is not None and show_camera and is_new_pose and image is not None:
                    if self._active_kind == 'fiesta':
                        display = self._ensemble.draw(cv2, detector, image, mirror)
                    else:
                        points = poses[0] if poses else None
                        glitch_idxs = {idx for idx, name in CANONICAL_JOINTS if name in features.glitch_joints}
                        detector.draw(image, points, glitch_indices=glitch_idxs)
                        display = cv2.flip(image, 1) if mirror else image
                        draw_hud(cv2, display, features, self._composer, flash_state, None)
                    cv2.imshow('CV-DAW Camara', display)
                    cv2.waitKey(1)

                rate = video_fps if self.args.mode == 'video' else (60 if self.args.mode == 'camera' else 30)
                delay = (1.0 / rate) - (time.monotonic() - begin)
                if delay > 0:
                    self._stop_event.wait(delay)
        except Exception as exc:
            print(f'[BACKEND] Error en ejecucion: {exc}', flush=True)
        finally:
            if bridge is not None:
                try:
                    for ev in _silence_events():
                        bridge.send(ev)
                    bridge.controls(IDLE_CONTROLS)
                except Exception:
                    pass
                bridge.close()
            if shirt is not None:
                try:
                    shirt.close()
                except Exception:
                    pass
            if process is not None:
                try:
                    if process.poll() is None:
                        process.terminate()
                    process.communicate(timeout=5)
                except Exception:
                    try:
                        process.kill()
                    except Exception:
                        pass
            if pose_worker is not None:
                try:
                    pose_worker.close()
                except Exception:
                    pass
            if isinstance(capture, LatestCamera):
                try:
                    capture.close()
                except Exception:
                    pass
            elif capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
            if cv2 is not None and show_camera:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass
            print('[BACKEND] Cerrado limpiamente.', flush=True)
