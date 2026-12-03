"""Real-Time Song Playback, Body DJ Stem Conductor & "Join the Band" Stem-Replacement Engine.

Runs 100% in Python stdlib + NumPy (zero heavy ML/audio imports -> STM32MP257F-DK ready!).
Uses CV-DAW's frozen IPC ABI v3 (`4544` bytes):
  - `controls['stem_volumes']` (`[drums, bass, vocals, other]`, 0..1)
  - `Event(4, 5, 0..3, 0.0, 0)`    : Toggle mute on stem 0..3
  - `Event(4, 5, 20..23, 0/1, 0)`  : Deterministic set mute on stem 0..3
  - `Event(4, 5, 16, beats, 0)`    : DJ Beat-Repeat / Stutter Roll (`0.0` releases)
  - `Event(4, 5, 17, 0..1, 0)`     : Vinyl Tape-Stop brake (`0.0` spins back up)
  - `Event(4, 5, 18, beats, 0)`    : Restart from Bar 1 (`0.0`) or relative beat jump
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from .arrangement import strum_chord_schedule
from .brain import Event, KICK_MIN_GAP_FRAMES, MOVE_HIT_CUSHION_FRAMES, RATE, RISER_MIDI
from .features import Features, clamp
from .moves import is_custom_move
from .moves.arbiter import HIP_DROPS
from .moves.custom_fx import CustomMoveDirector
from .procedural import degree_to_midi, voice_lead
from .styles import ChordSpec, DrumPatterns, PhraseNote, StyleBlueprint

STEM_NAMES: tuple[str, ...] = ('DRUMS', 'BASS', 'VOCALS', 'OTHER')
EVENT_STEM_CMD = 5
LIMB_MASTER = 4
CMD_STUTTER_ROLL = 16
CMD_TAPE_STOP = 17
CMD_SONG_SEEK = 18
CMD_STEM_SET_MUTE_BASE = 20


@dataclass(frozen=True)
class SongPack:
    """Validated 4-stem song bundle ready for C++20 `StemWorker` & key-locked body remixing."""

    root: Path
    title: str
    bpm: float
    base_midi: int
    scale: tuple[int, ...]
    key_name: str
    duration_s: float
    progression: tuple[ChordSpec, ...]
    bright_chord: ChordSpec
    tension_chord: ChordSpec
    drums: Path
    bass: Path
    vocals: Path
    other: Path

    def stem_paths(self) -> tuple[Path, Path, Path, Path]:
        return (self.drums, self.bass, self.vocals, self.other)

    def to_style_blueprint(self) -> StyleBlueprint:
        """Build a StyleBlueprint harmonically locked to the song's exact BPM, key, scale & chords."""
        return StyleBlueprint(
            key='remix',
            label=f'REMIX: {self.title}',
            order=0,
            base_midi=self.base_midi,
            scale=self.scale,
            bpm_default=self.bpm,
            bpm_min=max(64.0, round(self.bpm * 0.78, 1)),
            bpm_max=min(185.0, round(self.bpm * 1.25, 1)),
            swing=0.08,
            presets=(9, 10, 11, 12),
            strum_ms=18.0,
            progression=self.progression,
            bright_chord=self.bright_chord,
            tension_chord=self.tension_chord,
            comping_steps=(0, 6, 10),
            chord_duration_s=1.4,
            motif_a=(
                PhraseNote(0, 0, 3),
                PhraseNote(4, 2, 3),
                PhraseNote(8, 4, 4),
                PhraseNote(14, 2, 2),
            ),
            motif_b=(
                PhraseNote(0, 4, 3),
                PhraseNote(6, 2, 3),
                PhraseNote(10, 0, 4),
                PhraseNote(14, 4, 2),
            ),
            bass_pattern=(
                PhraseNote(0, 0, 4),
                PhraseNote(6, 0, 2),
                PhraseNote(10, 4, 4),
            ),
            drums=DrumPatterns(
                kick_groove=(0, 8),
                kick_full=(0, 4, 8, 12),
                snare=(4, 12),
                hat_groove=(2, 6, 10, 14),
                hat_full=(0, 2, 4, 6, 8, 10, 12, 14),
                open_hat=(14,),
                ghost_snare=(7, 15),
                fill_bar4=((12, 38), (13, 38), (14, 45), (15, 41)),
            ),
            cutoff_pad_range=(1200.0, 9600.0),
            cutoff_lead_range=(1600.0, 11800.0),
            reverb_pad_range=(0.18, 0.48),
            reverb_lead_range=(0.16, 0.52),
            delay_send=0.18,
            resonance=0.80,
            sidechain=0.36,
        )


def _parse_chord(raw: dict) -> ChordSpec:
    return ChordSpec(
        degree=int(raw['degree']),
        name=str(raw['name']),
        voicing=tuple(int(v) for v in raw['voicing']),
    )


def load_song_pack(path_or_audio: Path | str, *, cache_root: Path | None = None, fast_split: bool = False) -> SongPack:
    """Load a prepared Song Pack directory, OR automatically prepare a single `.wav`/`.mp3` file once."""
    p = Path(path_or_audio)
    if p.is_file():
        from .remix_prep import prepare_song_pack

        base_cache = cache_root or (Path(__file__).resolve().parents[1] / 'artifacts' / 'song_cache')
        stat = p.stat()
        key = hashlib.sha1(f'{p.resolve()}:{stat.st_size}:{int(stat.st_mtime)}'.encode('utf-8')).hexdigest()[:10]
        pack_dir = base_cache / f'{p.stem}_{key}'
        if not (pack_dir / 'song.json').is_file():
            print(f'[SongPack] Preparando 4 stems para "{p.name}" -> {pack_dir} ...', flush=True)
            prepare_song_pack(p, pack_dir, fast=fast_split)
        p = pack_dir

    if not p.is_dir():
        raise FileNotFoundError(f'Song Pack no encontrado: {p}')

    stems = {name: p / f'{name}.wav' for name in ('drums', 'bass', 'vocals', 'other')}
    missing = [name for name, sp in stems.items() if not sp.is_file()]
    if missing:
        raise FileNotFoundError(f'Faltan stems WAV en {p}: {", ".join(missing)}')

    meta_path = p / 'song.json'
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
    else:
        meta = {}

    bpm = float(meta.get('bpm', 112.0))
    base_midi = int(meta.get('base_midi', 57))
    scale = tuple(int(x) for x in meta.get('scale', (0, 2, 3, 5, 7, 8, 10)))
    key_name = str(meta.get('key_name', 'Am'))
    title = str(meta.get('title', p.name))
    duration_s = float(meta.get('duration_s', 0.0))

    raw_prog = meta.get('progression') or [
        {'degree': 0, 'name': key_name, 'voicing': [0, 2, 4, 6]},
        {'degree': 5, 'name': 'VI', 'voicing': [0, 2, 4, 6]},
        {'degree': 2, 'name': 'III', 'voicing': [0, 2, 4, 6]},
        {'degree': 6, 'name': 'VII', 'voicing': [0, 2, 4, 6]},
    ]
    progression = tuple(_parse_chord(c) for c in raw_prog)
    bright = _parse_chord(meta['bright_chord']) if 'bright_chord' in meta else progression[min(2, len(progression) - 1)]
    tension = _parse_chord(meta['tension_chord']) if 'tension_chord' in meta else progression[-1]

    return SongPack(
        root=p.resolve(),
        title=title,
        bpm=clamp(bpm, 60.0, 200.0),
        base_midi=base_midi,
        scale=scale,
        key_name=key_name,
        duration_s=duration_s,
        progression=progression,
        bright_chord=bright,
        tension_chord=tension,
        drums=stems['drums'].resolve(),
        bass=stems['bass'].resolve(),
        vocals=stems['vocals'].resolve(),
        other=stems['other'].resolve(),
    )


class SongRemixerMode:
    """Body DJ & 4-Stem Conductor driving live song stems + key-locked C++20 synth/percussion FX."""

    def __init__(self, song: SongPack):
        self.song = song
        self.style: StyleBlueprint = song.to_style_blueprint()
        self.bpm = song.bpm
        self.tick = 0
        self.bar_in_cycle = 0
        self.next_frame: float | None = None
        self.presets_dirty = True

        self.current_chord: ChordSpec = self.style.progression[0]
        self.chord_degree: int = self.current_chord.degree
        self.current_chord_name: str = self.current_chord.name
        self.prev_chord_notes: tuple[int, ...] = ()

        self.stem_muted: list[bool] = [False, False, False, False]  # [drums, bass, vocals, other]
        self.stem_levels: list[float] = [0.85, 0.85, 0.90, 0.85]
        self.stutter_beats: float = 0.0
        self.tape_stopped: bool = False
        self.dj_state_label: str = 'FULL MIX'

        self._pending_deck_events: list[Event] = []
        self._riser_playing = False
        self._last_kick_frame = -RATE
        self._strike_punch = 0.0
        self._strike_punch_at = -1e9
        self._last_seconds = 0.0
        self._wave_dir = 0
        self._wave_start = -1e9
        self.custom_fx = CustomMoveDirector()
        self.custom_flavor = -1
        self.custom_until_tick = -1

    @property
    def label(self) -> str:
        return f'{self.song.title} ({self.song.key_name})'

    def preset_events(self, frame: int = 0) -> list[Event]:
        self.presets_dirty = False
        return [Event(limb, 4, pid, 0.0, frame) for limb, pid in enumerate(self.style.presets)]

    def toggle_stem_mute(self, stem_idx: int) -> str:
        idx = stem_idx % 4
        self.stem_muted[idx] = not self.stem_muted[idx]
        self._pending_deck_events.append(
            Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_STEM_SET_MUTE_BASE + idx, 1.0 if self.stem_muted[idx] else 0.0, 0)
        )
        state = 'MUTED' if self.stem_muted[idx] else 'ON'
        return f'Stem {STEM_NAMES[idx]}: {state}'

    def apply_stem_mutes(self, muted: tuple[bool, bool, bool, bool]) -> list[Event]:
        """Deterministically set all 4 stem mutes (used when switching between Remix and Join-the-Band modes)."""
        evs: list[Event] = []
        for idx, is_muted in enumerate(muted):
            self.stem_muted[idx] = bool(is_muted)
            evs.append(Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_STEM_SET_MUTE_BASE + idx, 1.0 if is_muted else 0.0, 0))
        return evs

    def restart_song(self) -> str:
        self._pending_deck_events.append(Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_SONG_SEEK, 0.0, 0))
        self.tick = 0
        self.bar_in_cycle = 0
        return f'Restart: {self.song.title}'

    def toggle_tape_stop(self) -> str:
        self.tape_stopped = not self.tape_stopped
        self._pending_deck_events.append(
            Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_TAPE_STOP, 1.0 if self.tape_stopped else 0.0, 0)
        )
        return 'Vinyl Tape-Stop: ON' if self.tape_stopped else 'Vinyl Tape-Stop: OFF'

    def release_fx_events(self) -> list[Event]:
        evs: list[Event] = []
        if self.stutter_beats > 0.0:
            self.stutter_beats = 0.0
            evs.append(Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_STUTTER_ROLL, 0.0, 0))
        if self.tape_stopped:
            self.tape_stopped = False
            evs.append(Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_TAPE_STOP, 0.0, 0))
        return evs

    def _set_stutter(self, beats: float, events: list[Event]) -> None:
        if abs(beats - self.stutter_beats) > 1e-3:
            self.stutter_beats = beats
            events.append(Event(LIMB_MASTER, EVENT_STEM_CMD, CMD_STUTTER_ROLL, beats, 0))

    def update(
        self,
        features: Features,
        frame: int,
        seconds: float,
        bpm: float,
        beat_active: bool,
        lookahead: int = 2400,
    ) -> list[Event]:
        events: list[Event] = []
        self._last_seconds = seconds
        self.bpm = clamp(bpm, 60.0, 200.0)

        if self.presets_dirty:
            events.extend(self.preset_events())
        if self._pending_deck_events:
            events.extend(self._pending_deck_events)
            self._pending_deck_events.clear()

        if self.next_frame is None:
            self.next_frame = frame + 512
        interval = RATE * 15.0 / self.bpm
        if self.next_frame < frame:
            missed = int((frame - self.next_frame) // interval) + 1
            self.next_frame += missed * interval
            self.tick += missed
        while self.next_frame <= frame + lookahead:
            bar_idx = self.tick // 16
            self.bar_in_cycle = bar_idx % 4
            chord = self.style.progression[bar_idx % len(self.style.progression)]
            self.current_chord = chord
            self.chord_degree = chord.degree
            self.current_chord_name = chord.name
            self.tick += 1
            self.next_frame += interval

        if not features.tracked:
            self._set_stutter(0.0, events)
            return events

        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        p = self.style

        # 1) Progressive DJ Beat-Repeat Stutter Roll during DOUBLE_ARM_RISE!
        rise = features.soundwave_rise
        if rise >= 0.74:
            self._set_stutter(0.125, events)  # 32nd-note buzz roll!
        elif rise >= 0.48:
            self._set_stutter(0.25, events)   # 16th-note build roll
        elif rise >= 0.22:
            self._set_stutter(0.50, events)   # 8th-note roll
        elif self.stutter_beats > 0.0 and rise < 0.12:
            self._set_stutter(0.0, events)

        if self._riser_playing and rise < 0.08:
            events.append(Event(1, 1, RISER_MIDI, 0.0, hit_frame))
            self._riser_playing = False

        # 2) Translate Full-Body Moves into Key-Locked Remix Layers & Drops!
        for mv in features.moves:
            if mv.kind == 'DOUBLE_ARM_RISE':
                self._riser_playing = True
                events.append(Event(1, 0, RISER_MIDI, clamp(0.55 + 0.25 * mv.intensity), hit_frame))
            elif mv.kind in ('OVERHEAD_DROP', 'SQUAT_RISE', 'JUMP_HIT'):
                self._set_stutter(0.0, events)
                if self._riser_playing:
                    events.append(Event(1, 1, RISER_MIDI, 0.0, hit_frame))
                    self._riser_playing = False
                self._strike_punch = 1.0
                self._strike_punch_at = seconds
                sub = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                if abs(hit_frame - self._last_kick_frame) >= KICK_MIN_GAP_FRAMES:
                    self._last_kick_frame = hit_frame
                    events.append(Event(3, 0, 36, 0.96, hit_frame))
                events.extend((
                    Event(3, 0, 49, 0.72, hit_frame),
                    Event(2, 0, sub, 0.88, hit_frame),
                    Event(2, 1, sub, 0.0, hit_frame + int(RATE * 0.55)),
                ))
                chord_notes = voice_lead(self.prev_chord_notes, self.chord_degree, self.current_chord.voicing,
                                         p.base_midi, p.scale, left_height=0.75)
                self.prev_chord_notes = chord_notes
                for n, v, on_f, off_f in strum_chord_schedule(chord_notes, hit_frame, 18.0, int(RATE * 1.0), 0.72):
                    events.extend((Event(0, 0, n, v, on_f), Event(0, 1, n, 0.0, off_f)))
            elif mv.kind == 'HARD_PUNCH':
                self._strike_punch = max(self._strike_punch, mv.intensity)
                self._strike_punch_at = seconds
                if mv.side == 'right':
                    n1 = max(58, min(86, degree_to_midi(self.chord_degree + 4, p.base_midi, p.scale)))
                    events.extend((
                        Event(1, 0, n1, clamp(0.82 + 0.14 * mv.intensity), hit_frame),
                        Event(1, 1, n1, 0.0, hit_frame + int(RATE * 0.30)),
                        Event(3, 0, 38, clamp(0.78 + 0.16 * mv.intensity), hit_frame),
                    ))
                else:
                    sub = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                    events.extend((
                        Event(2, 0, sub, clamp(0.86 + 0.12 * mv.intensity), hit_frame),
                        Event(2, 1, sub, 0.0, hit_frame + int(RATE * 0.38)),
                    ))
            elif mv.kind == 'LIGHT_PUNCH':
                hat = 46 if features.right_height >= 0.65 else 42
                events.append(Event(3, 0, hat if mv.side == 'right' else 37, clamp(0.38 + 0.25 * mv.intensity), hit_frame))
            elif mv.kind == 'ARM_WAVE':
                self._wave_dir = 1 if mv.side == 'lr' else -1
                self._wave_start = seconds
                step = max(3200, int(interval * 0.45))
                degs = (0, 2, 4, 6, 8, 11) if mv.side == 'lr' else (11, 8, 6, 4, 2, 0)
                for idx, d_off in enumerate(degs):
                    m = max(55, min(91, degree_to_midi(self.chord_degree + d_off, p.base_midi, p.scale)))
                    on_f = hit_frame + idx * step
                    events.extend((Event(1, 0, m, 0.72, on_f), Event(1, 1, m, 0.0, on_f + int(RATE * 0.30))))
            elif mv.kind in ('KNEE_STOMP', 'FOOT_STEP'):
                if mv.side == 'right' and abs(hit_frame - self._last_kick_frame) >= KICK_MIN_GAP_FRAMES:
                    self._last_kick_frame = hit_frame
                    events.append(Event(3, 0, 36, clamp(0.65 + 0.30 * mv.intensity), hit_frame))
                elif mv.side == 'left':
                    events.append(Event(3, 0, 38 if mv.kind == 'KNEE_STOMP' else 42, clamp(0.55 + 0.30 * mv.intensity), hit_frame))
            elif mv.kind in HIP_DROPS:
                sound = mv.sound_profile or self.custom_fx.profile('QUADRADINHO')
                side_note = sound.left_hit if mv.side == 'left' else sound.right_hit
                for drum in dict.fromkeys((side_note, sound.layer_hit)):
                    events.append(Event(3, 0, drum, mv.intensity, hit_frame))
                self.custom_fx.strike(sound, mv.intensity, seconds)
            elif is_custom_move(mv.kind):
                sound = mv.sound_profile or self.custom_fx.profile(mv.kind, mv.side)
                self.custom_fx.strike(sound, mv.intensity, seconds)
                self.custom_flavor = sum(ord(c) for c in mv.kind) % 3
                self.custom_until_tick = self.tick + 16 * sound.bars
                events.append(Event(3, 0, sound.percussion, clamp(0.60 + 0.25 * mv.intensity), hit_frame))
                for step_i, deg_off in enumerate(sound.riff):
                    on_f = hit_frame + round(step_i * interval)
                    n = degree_to_midi(self.chord_degree + deg_off, p.base_midi + 12, p.scale)
                    events.extend((Event(1, 0, n, 0.72 * mv.intensity, on_f), Event(1, 1, n, 0.0, on_f + round(0.75 * interval))))

        return events

    def controls(self, features: Features, bpm: float, beat_active: bool = True) -> dict:
        """Compute live 4-stem DJ volumes, underwater squat filter, vocal freeze echo, and synth blend."""
        if not features.tracked:
            self.stem_levels = [0.45, 0.45, 0.65, 0.55]
            self.dj_state_label = 'STANDBY'
            return {
                'bpm': bpm,
                'energy': 0.25,
                'cutoff': [6500.0, 8500.0, 3200.0, 12000.0],
                'reverb': [0.22, 0.25, 0.02, 0.02],
                'gain': [0.0, 0.0, 0.0, 0.0],
                'bend': [0.0, 0.0, 0.0, 0.0],
                'pan': [0.0, 0.0, 0.0, 0.0],
                'stem_volumes': list(self.stem_levels),
                'delay_send': 0.12,
                'resonance': 0.80,
                'sidechain': 0.15,
            }

        choke = features.arms_crossed
        frozen = features.body_frozen
        squat = features.squat_depth
        rise = features.soundwave_rise
        lower_drive = clamp(0.76 * features.leg_energy + 0.24 * abs(features.hip_sway)) if features.legs_visible else features.energy
        planted_breakdown = features.legs_visible and lower_drive < 0.14 and self.tick >= self.custom_until_tick

        if choke:
            # Instant Vocal Acapella Isolation!
            sv = [0.0, 0.05, 0.96, 0.08]
            self.dj_state_label = 'VOCAL ACAPELLA'
        elif frozen:
            # Dramatic Echo Tail Freeze: cut beat, let vocals echo!
            sv = [0.0, 0.0, 0.88, 0.32]
            self.dj_state_label = 'FREEZE ECHO'
        elif self.stutter_beats > 0.0:
            sv = [0.88, 0.72, 0.94, 0.84]
            self.dj_state_label = f'STUTTER 1/{int(round(1.0 / self.stutter_beats))}'
        elif planted_breakdown:
            # Feet planted still -> intimate vocal + harmony breakdown!
            sv = [0.14, 0.24, 0.94, 0.82]
            self.dj_state_label = 'BREAKDOWN'
        else:
            beat_scale = 1.0 if beat_active else 0.08
            d_vol = clamp((0.52 + 0.45 * lower_drive) * beat_scale, 0.0, 0.98)
            b_vol = clamp((0.56 + 0.40 * lower_drive + 0.14 * squat) * beat_scale, 0.0, 0.98)
            v_vol = clamp(0.72 + 0.24 * features.right_height + 0.10 * features.expansion, 0.50, 0.98)
            o_vol = clamp(0.64 + 0.30 * features.left_height + 0.12 * features.expansion, 0.42, 0.96)
            if self.tick < self.custom_until_tick and self.custom_flavor == 1:
                # Dub breakdown custom groove flavor!
                d_vol *= 0.65
                o_vol *= 0.55
            sv = [d_vol, b_vol, v_vol, o_vol]
            self.dj_state_label = 'DROP MIX' if lower_drive >= 0.55 else 'GROOVE MIX'

        if not beat_active:
            sv[0] *= 0.08
            sv[1] *= 0.25
        self.stem_levels = [0.0 if self.stem_muted[i] else sv[i] for i in range(4)]

        # Filter dive on SQUAT_DIVE affects ALL 4 stems cleanly!
        squat_cut = 1.0 - 0.76 * squat
        base_cut = clamp(12800.0 * squat_cut, 380.0, 14000.0)
        if choke:
            other_cut = 1600.0
            vox_cut = 12500.0
        else:
            other_cut = clamp((3800.0 + 9000.0 * features.left_height) * squat_cut, 380.0, 13800.0)
            vox_cut = clamp((4800.0 + 8200.0 * features.right_height + 1600.0 * rise) * squat_cut, 480.0, 14000.0)
        bass_cut = clamp((2800.0 + 2200.0 * lower_drive) * (1.0 - 0.55 * squat), 320.0, 5200.0)
        drum_cut = clamp(13500.0 * (1.0 - 0.68 * squat), 650.0, 14000.0)

        delay_send = clamp(
            0.14 + 0.36 * abs(features.head_tilt) + 0.22 * rise
            + (0.68 if frozen else (0.28 if choke else 0.0)),
            0.0, 0.86,
        )
        vox_rev = clamp(0.18 + 0.32 * features.fluidity + (0.48 if (choke or frozen) else 0.0), 0.12, 0.85)
        other_rev = clamp(0.18 + 0.28 * features.expansion + (0.35 if choke else 0.0), 0.12, 0.75)

        wave_elapsed = self._last_seconds - self._wave_start
        lead_pan = 0.0
        if features.wave_active:
            lead_pan = clamp(features.wave_crest * 0.85, -0.85, 0.85)
        elif self._wave_dir != 0 and 0.0 <= wave_elapsed <= 0.75:
            lead_pan = self._wave_dir * (-0.85 + 1.70 * (wave_elapsed / 0.75))
        else:
            lead_pan = clamp(0.45 * features.head_tilt, -0.65, 0.65)

        return {
            'bpm': bpm,
            'energy': max(0.45, features.energy),
            'cutoff': [other_cut, vox_cut, bass_cut, drum_cut],
            'reverb': [other_rev, vox_rev, 0.02, 0.02],
            'gain': [0.76, 0.84, 0.78, 0.88],  # Live move synth/percussion accents layered on top of song
            'bend': [0.0, clamp((features.right_bend - 0.5) * 0.25, -0.35, 0.35), 0.0, 0.0],
            'pan': [clamp(-0.25 * features.torso_lean, -0.45, 0.45), lead_pan, 0.0, 0.0],
            'stem_volumes': list(self.stem_levels),
            'delay_send': delay_send,
            'resonance': clamp(0.80 + 0.95 * squat + 0.55 * rise + (0.45 if choke else 0.0), 0.70, 2.45),
            'sidechain': 0.0 if (choke or frozen or not beat_active) else clamp(0.28 + 0.24 * lower_drive, 0.0, 0.65),
        }
