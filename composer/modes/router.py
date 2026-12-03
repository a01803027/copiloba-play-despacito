"""Route the band, limb mapper and Air instruments to the common audio engine."""
from __future__ import annotations

from pathlib import Path
from ..brain import Composer, Event
from ..features import Features
from ..remix import SongPack, SongRemixerMode
from ..styles import REGISTRY, StyleBlueprint, load_style_json
from .air_instruments import AIR_INSTRUMENTS, AirInstrumentMode
from .calibrator import BodyExpressionCalibrator
from .core_conductor import CoreBodyConductor
from .limb_mapper import LimbMapperMode

PLAY_MODES: tuple[str, ...] = ('band', 'limbs', 'air')
ALL_PLAY_MODES: tuple[str, ...] = ('band', 'limbs', 'air', 'remix')
PLAY_MODE_LABELS: dict[str, str] = {
    'band': 'FULL-BODY BAND',
    'limbs': '4-LIMB MAPPER',
    'air': 'AIR INSTRUMENT',
    'remix': 'SONG REMIX DJ',
}

BAND_PRESETS_DIR = Path(__file__).resolve().parent / 'band_presets'


def load_extended_styles() -> dict[str, StyleBlueprint]:
    """Discover core styles and additional band blueprints."""
    merged = dict(REGISTRY.styles)
    if BAND_PRESETS_DIR.is_dir():
        for p in sorted(BAND_PRESETS_DIR.glob('*.json')):
            if not p.name.startswith('.'):
                bp = load_style_json(p)
                merged[bp.key] = bp
    return dict(sorted(merged.items(), key=lambda kv: (kv[1].order, kv[0])))


EXTENDED_STYLES: dict[str, StyleBlueprint] = load_extended_styles()
EXTENDED_STYLE_ORDER: tuple[str, ...] = tuple(EXTENDED_STYLES.keys())


class PerformanceController:
    """Unified multi-mode studio controller matching `Composer`'s exact runtime & HUD interface."""

    def __init__(
        self,
        seed: int = 7,
        *,
        genre: str | None = None,
        tempo_lock: bool = False,
        play_mode: str = 'band',
        limb_presets: str | None = None,
        air_instrument: str = 'guitar',
        air_settings=None,
        song_pack: SongPack | None = None,
    ):
        key = (genre or EXTENDED_STYLE_ORDER[0]).strip().lower()
        if key not in EXTENDED_STYLES:
            raise ValueError(f'Unknown style {genre!r}; choose from {EXTENDED_STYLE_ORDER}')

        init_core_key = key if key in REGISTRY.styles else REGISTRY.get(None).key
        self.band = Composer(seed=seed, genre=init_core_key, tempo_lock=tempo_lock)
        if key not in REGISTRY.styles:
            self._apply_blueprint_to_band(EXTENDED_STYLES[key])

        self.song_pack: SongPack | None = song_pack
        self.remix_mode: SongRemixerMode | None = SongRemixerMode(song_pack) if song_pack is not None else None
        if self.remix_mode is not None:
            self._apply_blueprint_to_band(self.remix_mode.style)

        self.limbs_mode = LimbMapperMode(self.band.profile, limb_spec=limb_presets)
        self.air_mode = AirInstrumentMode(self.band.profile, instrument=air_instrument, settings=air_settings)
        self.calibrator = BodyExpressionCalibrator()
        self.core_conductor = CoreBodyConductor()

        self.active_modes: tuple[str, ...] = ('remix', 'air', 'limbs', 'band') if self.remix_mode is not None else PLAY_MODES
        mode_clean = (play_mode or ('remix' if self.remix_mode is not None else 'band')).strip().lower()
        if mode_clean not in self.active_modes:
            raise ValueError(f'Unknown play mode {play_mode!r}; choose from {self.active_modes}')
        self.play_mode = mode_clean
        self._pending_mode_events: list[Event] = []
        self._last_call_frame_forwarded = -1
        if self.remix_mode is not None:
            self._sync_song_stem_mutes()

    def _sync_song_stem_mutes(self) -> None:
        """Apply 'Join the Band' stem replacement when switching modes or instruments with a song loaded."""
        if self.remix_mode is None:
            return
        self._pending_mode_events.extend(self.remix_mode.release_fx_events())
        if self.play_mode == 'air':
            if self.air_mode.instrument == 'drums':
                muted = (True, False, False, False)   # Mute song drums -> you play Air Drums!
            else:
                muted = (False, False, False, True)   # Mute song guitar/chords -> you play Air Guitar/Piano!
        elif self.play_mode == 'limbs':
            has_drums = 'drums' in self.limbs_mode.limb_keys
            muted = (has_drums, False, False, True)
        else:
            muted = (False, False, False, False)
        self._pending_mode_events.extend(self.remix_mode.apply_stem_mutes(muted))

    @property
    def song_loaded(self) -> bool:
        return self.remix_mode is not None

    def toggle_stem_mute(self, stem_idx: int) -> str:
        if self.remix_mode is None:
            return 'No hay canción cargada (--song)'
        return self.remix_mode.toggle_stem_mute(stem_idx)

    def restart_song(self) -> str:
        if self.remix_mode is None:
            return 'No hay canción cargada (--song)'
        return self.remix_mode.restart_song()

    def toggle_tape_stop(self) -> str:
        if self.remix_mode is None:
            return 'No hay canción cargada (--song)'
        return self.remix_mode.toggle_tape_stop()

    def _apply_blueprint_to_band(self, bp: StyleBlueprint) -> None:
        self.band.profile = bp
        self.band.genre_key = bp.key
        self.band.preset = bp.label
        if not self.band.tempo_lock:
            self.band.bpm = bp.bpm_default
        self.band.current_chord = bp.progression[0]
        self.band.chord_degree = self.band.current_chord.degree
        self.band.current_chord_name = self.band.current_chord.name
        self.band.prev_chord_notes = ()
        self.band.phrase_number = None
        self.band.presets_dirty = True

    def _silence_all_notes(self) -> None:
        # Rapid MUTE_TOGGLE x2 on all 4 buses cleanly silences active voices inside C++ AudioEngine!
        for limb in range(4):
            self._pending_mode_events.append(Event(limb, 2, 0, 0.0, 0))
            self._pending_mode_events.append(Event(limb, 2, 0, 0.0, 0))

    # --- Forwarded `Composer` properties for HUD, SessionRecorder, and LedShirtOrchestrator ---
    @property
    def genre_key(self) -> str:
        return self.band.genre_key

    @property
    def style_order(self) -> tuple[str, ...]:
        return EXTENDED_STYLE_ORDER

    @property
    def preset(self) -> str:
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return f'REMIX: {self.remix_mode.label}'
        if self.play_mode == 'limbs':
            return f'LIMBS: {self.limbs_mode.summary_label}'
        if self.play_mode == 'air':
            return f'AIR: {self.air_mode.label}'
        return self.band.preset

    @property
    def mode_badge(self) -> str:
        return PLAY_MODE_LABELS[self.play_mode]

    @property
    def bpm(self) -> float:
        return self.band.bpm

    @property
    def tempo_lock(self) -> bool:
        return self.band.tempo_lock

    @property
    def bpm_synced(self) -> bool:
        return self.band.bpm_synced

    @property
    def bpm_sync_source(self) -> str:
        return self.band.bpm_sync_source

    @property
    def section(self) -> str:
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return self.remix_mode.dj_state_label
        if self.play_mode == 'air':
            return self.air_mode.instrument.upper()
        if self.play_mode == 'limbs':
            return 'LIVE RIG'
        return self.band.section

    @property
    def bar_in_cycle(self) -> int:
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return self.remix_mode.bar_in_cycle
        if self.play_mode == 'limbs':
            return self.limbs_mode.bar_in_cycle
        if self.play_mode == 'air':
            return self.air_mode.bar_in_cycle
        return self.band.bar_in_cycle

    @property
    def current_chord_name(self) -> str:
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return self.remix_mode.current_chord_name
        if self.play_mode == 'limbs':
            return self.limbs_mode.current_chord_name
        if self.play_mode == 'air':
            return self.air_mode.current_chord_name
        return self.band.current_chord_name

    @property
    def beat_active(self) -> bool:
        return self.band.beat_active

    @property
    def head_harmony_active(self) -> bool:
        return self.band.head_harmony_active if self.play_mode == 'band' else False

    @property
    def shoulder_groove_active(self) -> bool:
        return self.band.shoulder_groove_active if self.play_mode == 'band' else False

    @property
    def dj_choke_active(self) -> bool:
        return self.band.dj_choke_active

    @property
    def tick(self) -> int:
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return self.remix_mode.tick
        if self.play_mode == 'limbs':
            return self.limbs_mode.tick
        if self.play_mode == 'air':
            return self.air_mode.tick
        return self.band.tick

    @property
    def skipped_ticks(self) -> int:
        return self.band.skipped_ticks

    def bpm_sync_range(self) -> tuple[float, float]:
        return self.band.bpm_sync_range()

    # --- Interactive Mode, Style, Instrument Controls ---
    def set_play_mode(self, mode: str) -> str:
        m = mode.strip().lower()
        if m not in self.active_modes:
            raise ValueError(f'Unknown mode {mode!r}')
        if m == self.play_mode:
            return self.mode_badge
        self._silence_all_notes()
        self.play_mode = m
        if m == 'remix' and self.remix_mode is not None:
            self.remix_mode.presets_dirty = True
            self.remix_mode.next_frame = None
        elif m == 'band':
            self.band.presets_dirty = True
            self.band.next_frame = None
        elif m == 'limbs':
            self.limbs_mode.presets_dirty = True
            self.limbs_mode.next_frame = None
        else:
            self.air_mode.presets_dirty = True
            self.air_mode.next_frame = None
            self.air_mode.reset_tracking()
            self.air_mode.playing_notes.clear()
        self._sync_song_stem_mutes()
        return f'{PLAY_MODE_LABELS[m]} -> {self.preset}'

    def set_air_instrument(self, instrument):
        self.set_play_mode('air')
        self.air_mode.set_instrument(instrument)
        self.air_mode.next_frame = None

    def set_limb_presets(self, keys, *, direct=False, changed_limbs=None):
        self.set_play_mode('limbs')
        self.limbs_mode.direct = direct
        if changed_limbs is None:
            self.limbs_mode.reset_direct_gestures()
        self.limbs_mode.reset_direct_limbs(range(4) if changed_limbs is None else changed_limbs)
        self.limbs_mode.limb_keys = list(keys)
        self.limbs_mode.presets_dirty = True
        self.limbs_mode.next_frame = None

    def cycle_play_mode(self, step: int = 1) -> str:
        idx = self.active_modes.index(self.play_mode)
        return self.set_play_mode(self.active_modes[(idx + step) % len(self.active_modes)])

    def cycle_sub_option(self, step: int = 1) -> str:
        """`[I]` key: cycles Limb Rig in `limbs`, Air Instrument in `air`, or Band Style in `band`/`remix`."""
        if self.play_mode == 'limbs':
            self._silence_all_notes()
            msg = self.limbs_mode.cycle_rig(step)
            self._sync_song_stem_mutes()
            return msg
        if self.play_mode == 'air':
            self._silence_all_notes()
            msg = self.air_mode.cycle_instrument(step)
            self._sync_song_stem_mutes()
            return msg
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return self.remix_mode.restart_song()
        self.cycle_genre(step)
        return self.preset

    def cycle_single_limb(self, limb_idx: int, step: int = 1) -> str:
        if self.play_mode != 'limbs':
            self.set_play_mode('limbs')
        msg = self.limbs_mode.cycle_single_limb(limb_idx, step)
        self._sync_song_stem_mutes()
        return msg

    def set_genre(self, genre_name: str) -> None:
        key = genre_name.strip().lower()
        if key not in EXTENDED_STYLES:
            raise ValueError(f'Unknown style {genre_name!r}')
        bp = EXTENDED_STYLES[key]
        if key in REGISTRY.styles:
            self.band.set_genre(key)
        else:
            self._apply_blueprint_to_band(bp)
        self.limbs_mode.set_style(bp)
        self.air_mode.set_style(bp)

    def cycle_genre(self, step: int = 1) -> str:
        cur = self.band.genre_key
        idx = EXTENDED_STYLE_ORDER.index(cur) if cur in EXTENDED_STYLE_ORDER else 0
        nxt = EXTENDED_STYLE_ORDER[(idx + step) % len(EXTENDED_STYLE_ORDER)]
        self.set_genre(nxt)
        return nxt

    def toggle_tempo_lock(self) -> bool:
        return self.band.toggle_tempo_lock()

    def toggle_beat(self) -> bool:
        return self.band.toggle_beat()

    def calibrate_features(
        self,
        features: Features,
        points: list[tuple[float, float, float, float]] | None,
        timestamp: float,
    ) -> Features:
        """Eliminate monocular torso-foreshortening leg illusions using screen-space floor tracking."""
        return self.calibrator.calibrate(features, points, timestamp)

    def update(self, features: Features, frame: int, seconds: float, lookahead: int = 2400, *, pose=None) -> list[Event]:
        events: list[Event] = []
        if self._pending_mode_events:
            events.extend(self._pending_mode_events)
            self._pending_mode_events.clear()

        if self.play_mode == 'remix' and self.remix_mode is not None:
            if features.tracked and features.body_bpm_confidence >= 0.48 and not self.band.tempo_lock:
                self.band._peak_bpm_conf = features.body_bpm_confidence
                self.band._peak_bpm = features.body_bpm
                self.band._peak_bpm_source = features.body_bpm_source
                self.band._update_bpm(features, seconds)
            events.extend(
                self.remix_mode.update(
                    features, frame, seconds, self.band.bpm, self.band.beat_active, lookahead=lookahead,
                )
            )
            return events

        if self.play_mode == 'band':
            raw_band_evs = self.band.update(features, frame, seconds, lookahead=lookahead)

            # Gate idle automatic drum-sequencer spam ("beat, beat, beat") when standing still without groove intent!
            intent = self.core_conductor.rhythm_intent(features)
            has_explicit_move = bool(features.moves) or features.shoulder_drop
            cg_active = getattr(self.band, 'custom_groove_active', False)
            if intent < 0.22 and not has_explicit_move and not cg_active and self.band.section != 'BUILDUP':
                # Strip automatic limb-3 drum sequencer hits while keeping lush chords, melodies & bass alive!
                raw_band_evs = [e for e in raw_band_evs if not (e.limb == 3 and e.kind == 0)]
            elif intent < 0.44 and not has_explicit_move and not cg_active and self.band.section not in ('BUILDUP', 'DROP'):
                # Gentle sway: strip busy closed hi-hats (42), keeping only clean pocket kicks/rims/maracas.
                raw_band_evs = [e for e in raw_band_evs if not (e.limb == 3 and e.kind == 0 and e.note == 42)]

            events.extend(raw_band_evs)
            chord_spec = self.core_conductor.active_chord_from_torso(self.band.profile, features, self.band.current_chord)
            drum_limb: int | None = 3
            bass_limb: int | None = 2
            lead_limb: int | None = 1
            chord_limb: int | None = 0
        elif self.play_mode == 'limbs':
            if self.limbs_mode.direct:
                events.extend(self.limbs_mode.direct_events(features, frame, pose))
                return events
            if features.tracked and features.body_bpm_confidence >= 0.48 and not self.band.tempo_lock:
                self.band._peak_bpm_conf = features.body_bpm_confidence
                self.band._peak_bpm = features.body_bpm
                self.band._peak_bpm_source = features.body_bpm_source
                self.band._update_bpm(features, seconds)
            events.extend(
                self.limbs_mode.update(
                    features, frame, seconds, self.band.bpm, self.band.beat_active,
                    lookahead=lookahead,
                )
            )
            chord_spec = self.limbs_mode.current_chord
            drum_limb = next((i for i, k in enumerate(self.limbs_mode.limb_keys) if k == 'drums'), None)
            bass_limb = None
            lead_limb = 1 if self.limbs_mode.limb_keys[1] != 'drums' else None
            chord_limb = 0 if self.limbs_mode.limb_keys[0] != 'drums' else None
        else:
            events.extend(self.air_mode.update(features, frame, seconds, self.band.bpm, lookahead, pose=pose))
            return events

        # Head, Shoulders, Torso & Hips actively contribute notes & groove across ALL modes!
        core_evs = self.core_conductor.update(
            features=features,
            style=self.band.profile,
            chord_spec=chord_spec,
            frame=frame,
            seconds=seconds,
            play_mode=self.play_mode,
            drum_limb=drum_limb,
            bass_limb=bass_limb,
            lead_limb=lead_limb,
            chord_limb=chord_limb,
        )
        events.extend(core_evs)
        if (
            self.play_mode == 'band'
            and self.core_conductor.last_call_degrees
            and self.core_conductor.last_call_frame > self._last_call_frame_forwarded
        ):
            self._last_call_frame_forwarded = self.core_conductor.last_call_frame
            self.band.register_performer_call(self.core_conductor.last_call_degrees, self.core_conductor.last_call_frame)

        return events

    def controls(self, features: Features) -> dict:
        if self.play_mode == 'remix' and self.remix_mode is not None:
            return self.remix_mode.controls(features, self.band.bpm, self.band.beat_active)
        if self.play_mode == 'limbs':
            base_ctrl = self.limbs_mode.controls(features, self.band.bpm)
            out = base_ctrl if self.limbs_mode.direct else self.core_conductor.enrich_controls(
                base_ctrl, features, drum_boost=True)
        elif self.play_mode == 'air':
            base_ctrl = self.air_mode.controls(features, self.band.bpm)
            out = self.core_conductor.enrich_controls(base_ctrl, features, drum_boost=True)
        else:
            base_ctrl = self.band.controls(features)
            intent = self.core_conductor.rhythm_intent(features)
            out = self.core_conductor.enrich_controls(base_ctrl, features, drum_boost=(intent >= 0.22))
            if intent < 0.22 and not getattr(self.band, 'custom_groove_active', False):
                # Keep drum bus tucked solely for intentional one-shot nods/shimmies when standing without groove intent.
                out['gain'][3] = min(out['gain'][3], 0.75)

        if self.remix_mode is not None:
            backing = 0.80 if self.play_mode in ('air', 'limbs') else 0.68
            self.remix_mode.stem_levels = [0.0 if m else backing for m in self.remix_mode.stem_muted]
            out['stem_volumes'] = list(self.remix_mode.stem_levels)
        return out


__all__ = [
    'AIR_INSTRUMENTS',
    'EXTENDED_STYLES',
    'EXTENDED_STYLE_ORDER',
    'PLAY_MODES',
    'PLAY_MODE_LABELS',
    'PerformanceController',
]
