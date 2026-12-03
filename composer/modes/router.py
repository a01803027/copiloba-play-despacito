"""Top-level Multi-Mode Performance Router (`band`, `limbs`, `air` + Christmas Bell Easter Egg).

Wraps `Composer` (Mode D — Full-Body Band) without modifying `composer/brain.py` so Agent 1 and
Agent 2 merge cleanly, while adding:
  - Mode D (`band`):  Full-Body Band Conductor across 8 styles (6 core + `unplugged` & `funk_band`)
  - Mode A (`limbs`): 4-Limb Instrument Mapper (`L_ARM, R_ARM, L_LEG, R_LEG`)
  - Mode B (`air`):   Physical Air Guitar (6-string strummer), Air Grand Piano, & Spatial Air Drums
  - Optional `--christmas` / `[J]` Christmas Sleigh Bells & Celesta Easter Egg!
"""
from __future__ import annotations

from pathlib import Path
from ..brain import Composer, Event
from ..features import Features
from ..styles import REGISTRY, StyleBlueprint, load_style_json
from .air_instruments import AIR_INSTRUMENTS, AirInstrumentMode
from .calibrator import BodyExpressionCalibrator
from .christmas import ChristmasBellOverlay, PRESET_CHRISTMAS_BELLS
from .core_conductor import CoreBodyConductor
from .limb_mapper import LimbMapperMode

PLAY_MODES: tuple[str, ...] = ('band', 'limbs', 'air')
PLAY_MODE_LABELS: dict[str, str] = {
    'band': 'FULL-BODY BAND',
    'limbs': '4-LIMB MAPPER',
    'air': 'AIR INSTRUMENT',
}

BAND_PRESETS_DIR = Path(__file__).resolve().parent / 'band_presets'


def load_extended_styles() -> dict[str, StyleBlueprint]:
    """Return the 6 core styles + new Acoustic Unplugged & Live Funk/Rock Band blueprints."""
    merged = dict(REGISTRY.styles)
    if BAND_PRESETS_DIR.is_dir():
        for p in sorted(BAND_PRESETS_DIR.glob('*.json')):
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
        genre: str = 'house',
        tempo_lock: bool = False,
        play_mode: str = 'band',
        limb_presets: str | None = None,
        air_instrument: str = 'guitar',
        christmas: bool = False,
    ):
        key = (genre or 'house').strip().lower()
        if key not in EXTENDED_STYLES:
            raise ValueError(f'Unknown style {genre!r}; choose from {EXTENDED_STYLE_ORDER}')

        init_core_key = key if key in REGISTRY.styles else 'house'
        self.band = Composer(seed=seed, genre=init_core_key, tempo_lock=tempo_lock)
        if key not in REGISTRY.styles:
            self._apply_blueprint_to_band(EXTENDED_STYLES[key])

        self.limbs_mode = LimbMapperMode(self.band.profile, limb_spec=limb_presets)
        self.air_mode = AirInstrumentMode(self.band.profile, instrument=air_instrument)
        self.christmas = ChristmasBellOverlay(enabled=christmas)
        self.calibrator = BodyExpressionCalibrator()
        self.core_conductor = CoreBodyConductor()

        mode_clean = (play_mode or 'band').strip().lower()
        if mode_clean not in PLAY_MODES:
            raise ValueError(f'Unknown play mode {play_mode!r}; choose from {PLAY_MODES}')
        self.play_mode = mode_clean
        self._pending_mode_events: list[Event] = []
        if self.christmas.enabled and self.play_mode == 'band':
            self._queue_christmas_band_preset()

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

    def _queue_christmas_band_preset(self) -> None:
        pid = PRESET_CHRISTMAS_BELLS if self.christmas.enabled else self.band.profile.presets[1]
        self._pending_mode_events.append(Event(1, 4, pid, 0.0, 0))

    # --- Forwarded `Composer` properties for HUD, SessionRecorder, and LedShirtOrchestrator ---
    @property
    def genre_key(self) -> str:
        return self.band.genre_key

    @property
    def style_order(self) -> tuple[str, ...]:
        return EXTENDED_STYLE_ORDER

    @property
    def preset(self) -> str:
        if self.play_mode == 'limbs':
            return f'LIMBS: {self.limbs_mode.summary_label}'
        if self.play_mode == 'air':
            return f'AIR: {self.air_mode.label}'
        return self.band.preset

    @property
    def mode_badge(self) -> str:
        base = PLAY_MODE_LABELS[self.play_mode]
        return f'{base} + XMAS BELLS' if self.christmas.enabled else base

    @property
    def christmas_active(self) -> bool:
        return self.christmas.enabled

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
        if self.play_mode == 'air':
            return self.air_mode.instrument.upper()
        if self.play_mode == 'limbs':
            return 'LIVE RIG'
        return self.band.section

    @property
    def bar_in_cycle(self) -> int:
        if self.play_mode == 'limbs':
            return self.limbs_mode.bar_in_cycle
        if self.play_mode == 'air':
            return self.air_mode.bar_in_cycle
        return self.band.bar_in_cycle

    @property
    def current_chord_name(self) -> str:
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

    # --- Interactive Mode, Style, Instrument & Christmas Controls ---
    def set_play_mode(self, mode: str) -> str:
        m = mode.strip().lower()
        if m not in PLAY_MODES:
            raise ValueError(f'Unknown mode {mode!r}')
        if m == self.play_mode:
            return self.mode_badge
        self._silence_all_notes()
        self.play_mode = m
        self.christmas.reset_tracking()
        if m == 'band':
            self.band.presets_dirty = True
            self.band.next_frame = None
            if self.christmas.enabled:
                self._queue_christmas_band_preset()
        elif m == 'limbs':
            self.limbs_mode.presets_dirty = True
            self.limbs_mode.next_frame = None
        else:
            self.air_mode.presets_dirty = True
            self.air_mode.next_frame = None
        return f'{PLAY_MODE_LABELS[m]} -> {self.preset}'

    def cycle_play_mode(self, step: int = 1) -> str:
        idx = PLAY_MODES.index(self.play_mode)
        return self.set_play_mode(PLAY_MODES[(idx + step) % len(PLAY_MODES)])

    def cycle_sub_option(self, step: int = 1) -> str:
        """`[I]` key: cycles Limb Rig in `limbs` mode, Air Instrument in `air` mode, or Band Style in `band` mode."""
        if self.play_mode == 'limbs':
            self._silence_all_notes()
            return self.limbs_mode.cycle_rig(step)
        if self.play_mode == 'air':
            self._silence_all_notes()
            return self.air_mode.cycle_instrument(step)
        self.cycle_genre(step)
        return self.preset

    def cycle_single_limb(self, limb_idx: int, step: int = 1) -> str:
        if self.play_mode != 'limbs':
            self.set_play_mode('limbs')
        return self.limbs_mode.cycle_single_limb(limb_idx, step)

    def toggle_christmas(self) -> bool:
        self.christmas.enabled = not self.christmas.enabled
        self.christmas.reset_tracking()
        if self.play_mode == 'band':
            self._queue_christmas_band_preset()
        elif self.play_mode == 'limbs':
            self.limbs_mode.presets_dirty = True
        else:
            self.air_mode.presets_dirty = True
        return self.christmas.enabled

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
        if self.christmas.enabled and self.play_mode == 'band':
            self._queue_christmas_band_preset()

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

    def update(self, features: Features, frame: int, seconds: float, lookahead: int = 2400) -> list[Event]:
        events: list[Event] = []
        if self._pending_mode_events:
            events.extend(self._pending_mode_events)
            self._pending_mode_events.clear()

        if self.play_mode == 'band':
            was_dirty = self.band.presets_dirty
            raw_band_evs = self.band.update(features, frame, seconds, lookahead=lookahead)

            # Gate idle automatic drum-sequencer spam ("beat, beat, beat") when standing still without groove intent!
            intent = self.core_conductor.rhythm_intent(features)
            has_explicit_move = bool(features.moves) or features.shoulder_drop
            cg_active = getattr(self.band, 'custom_groove_active', False)
            if intent < 0.22 and not has_explicit_move and not cg_active and self.band.section != 'BUILDUP':
                # Strip automatic limb-3 drum sequencer hits while keeping lush chords, melodies & bass alive!
                raw_band_evs = [e for e in raw_band_evs if not (e.limb == 3 and e.kind == 0)]
            elif intent < 0.40 and not has_explicit_move and not cg_active and self.band.section not in ('BUILDUP', 'DROP'):
                # Gentle sway: strip busy closed hi-hats (42), keeping only clean pocket kicks/rims.
                raw_band_evs = [e for e in raw_band_evs if not (e.limb == 3 and e.kind == 0 and e.note == 42)]

            events.extend(raw_band_evs)
            if was_dirty and self.christmas.enabled:
                events.append(Event(1, 4, PRESET_CHRISTMAS_BELLS, 0.0, 0))
            chord_spec = self.core_conductor.active_chord_from_torso(self.band.profile, features, self.band.current_chord)
            chord_deg = chord_spec.degree
            drum_limb: int | None = 3
            bass_limb: int | None = 2
            lead_limb: int | None = 1
            chord_limb: int | None = 0
        elif self.play_mode == 'limbs':
            if features.tracked and features.body_bpm_confidence >= 0.48 and not self.band.tempo_lock:
                self.band._peak_bpm_conf = features.body_bpm_confidence
                self.band._peak_bpm = features.body_bpm
                self.band._peak_bpm_source = features.body_bpm_source
                self.band._update_bpm(features, seconds)
            events.extend(
                self.limbs_mode.update(
                    features, frame, seconds, self.band.bpm, self.band.beat_active,
                    christmas_active=self.christmas.enabled, lookahead=lookahead,
                )
            )
            chord_spec = self.limbs_mode.current_chord
            chord_deg = chord_spec.degree
            drum_limb = next((i for i, k in enumerate(self.limbs_mode.limb_keys) if k in ('drums', 'latin_perc')), None)
            bass_limb = next((i for i, k in enumerate(self.limbs_mode.limb_keys) if k in ('electric_bass', 'upright_bass')), None)
            lead_limb = 1 if self.limbs_mode.limb_keys[1] not in ('drums', 'latin_perc', 'electric_bass', 'upright_bass') else None
            chord_limb = 0 if self.limbs_mode.limb_keys[0] not in ('drums', 'latin_perc', 'electric_bass', 'upright_bass') else None
        else:
            if features.tracked and features.body_bpm_confidence >= 0.48 and not self.band.tempo_lock:
                self.band._peak_bpm_conf = features.body_bpm_confidence
                self.band._peak_bpm = features.body_bpm
                self.band._peak_bpm_source = features.body_bpm_source
                self.band._update_bpm(features, seconds)
            events.extend(
                self.air_mode.update(
                    features, frame, seconds, self.band.bpm,
                    christmas_active=self.christmas.enabled, lookahead=lookahead,
                )
            )
            chord_spec = self.core_conductor.active_chord_from_torso(self.band.profile, features, self.band.profile.progression[0])
            chord_deg = self.air_mode.chord_degree
            drum_limb = 3
            bass_limb = 2 if self.air_mode.instrument != 'drums' else None
            lead_limb = 1 if self.air_mode.instrument != 'drums' else None
            chord_limb = 0 if self.air_mode.instrument != 'drums' else None

        # Head, Shoulders, Torso & Hips actively contribute notes & groove across ALL modes!
        events.extend(
            self.core_conductor.update(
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
        )

        if self.christmas.enabled:
            events.extend(
                self.christmas.update(
                    features=features,
                    frame=frame,
                    seconds=seconds,
                    tick=self.tick,
                    bpm=self.band.bpm,
                    base_midi=self.band.profile.base_midi,
                    scale=self.band.profile.scale,
                    chord_degree=chord_deg,
                    beat_active=self.band.beat_active,
                    drum_limb=drum_limb,
                    bell_limb=lead_limb,
                )
            )
        return events

    def controls(self, features: Features) -> dict:
        if self.play_mode == 'limbs':
            base_ctrl = self.limbs_mode.controls(features, self.band.bpm)
            return self.core_conductor.enrich_controls(base_ctrl, features, drum_boost=True)
        if self.play_mode == 'air':
            base_ctrl = self.air_mode.controls(features, self.band.bpm)
            return self.core_conductor.enrich_controls(base_ctrl, features, drum_boost=True)
        base_ctrl = self.band.controls(features)
        intent = self.core_conductor.rhythm_intent(features)
        enriched = self.core_conductor.enrich_controls(base_ctrl, features, drum_boost=(intent >= 0.22))
        if intent < 0.22 and not getattr(self.band, 'custom_groove_active', False):
            # Keep drum bus tucked solely for intentional one-shot nods/shimmies when standing without groove intent.
            enriched['gain'][3] = min(enriched['gain'][3], 0.75)
        return enriched


__all__ = [
    'AIR_INSTRUMENTS',
    'EXTENDED_STYLES',
    'EXTENDED_STYLE_ORDER',
    'PLAY_MODES',
    'PLAY_MODE_LABELS',
    'PerformanceController',
]
