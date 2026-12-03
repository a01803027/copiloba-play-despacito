"""Dynamic Backing Groove + 11-Move Full-Body Studio Translator (Pose-Only, Zero Fists).

Every recognized body & leg move maps cleanly to a genre-adapted studio musical signature:
  - HARD_PUNCH (R / L)   -> Octave Power Stab + Snare Crack (R) / Deep Sub-Bass Boom + Kick (L)
  - DOUBLE_ARM_RISE      -> C++ Sweeping Soundwave Riser (MIDI 120) + Ascending Shimmer Swell
  - OVERHEAD_DROP        -> Beat Drop (Kick + Crash + Deep Sub + Full Strummed Chord)
  - ARMS_CROSS_CUT       -> Clean DJ Breakdown Cut (drums & bass cut, chords sweep warm)
  - OPEN_BURST           -> Euphoric 3-Note Harmonic Fanfare + Chorus Bloom
  - ARM_WAVE (L->R/R->L) -> 6-Note Liquid Stereo-Panned Arpeggio Ripple
  - BODY_FREEZE          -> Dramatic Echo Tail Freeze (drums cut, dotted-8th delay rings out)
  - SIDE_STEP_GROOVE     -> Syncopated Groove Pocket & Tight BPM Lock
  - KNEE_STOMP (R / L)   -> Deep Kick + Sub Root (R) / Genre Snare + Bass 5th (L)
  - SQUAT_DIVE / RISE    -> Underwater Low-Pass Sub-Dive -> Spring-Up Filter Snap-Open Pop
  - JUMP_HIT             -> Uplifting Air Crash + Kick + High Sparkle Chord
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import random
import sys
from .arrangement import PhraseSequencer, SectionController, strum_chord_schedule, style_slot_offset
from .features import Features, clamp
from .moves import is_custom_move
from .moves.arbiter import HIP_DROPS
from .moves.custom_fx import CustomMoveDirector, MOODS
from .moves.dtw import _parse_label_side
from .procedural import degree_to_midi, quantize_gesture_frame, voice_lead
from .styles import REGISTRY, STYLE_ORDER, STYLES, StyleBlueprint, get_style

RATE = 48000
RISER_MIDI = 120  # Dedicated warm Atmospheric Shimmer Swell voice in C++20 DSP (limb 1)
KICK_MIN_GAP_FRAMES = int(RATE * 0.19)  # 190 ms arbitration prevents double-flammed kick flooding
# 3.3 ms on 128-frame macOS CoreAudio; 6.6 ms (320 samples > 256-frame ALSA period) on Linux/STM32 for zero late cmds.
MOVE_HIT_CUSHION_FRAMES = 320 if sys.platform.startswith('linux') else 160
SCALE = (0, 2, 3, 5, 7, 8, 10)
PROGRESSION = (0, 5, 3, 4)


@dataclass(frozen=True)
class Event:
    limb: int
    kind: int
    note: int
    value: float
    frame: int


def degree_note(degree, base=48, scale=SCALE):
    return degree_to_midi(degree, base, scale)


class Composer:

    def __init__(self, seed=7, genre=None, tempo_lock=False):
        self.random = random.Random(seed)
        self.profile: StyleBlueprint = get_style(genre)
        self.genre_key = self.profile.key
        self.preset = self.profile.label
        self.tempo_lock = tempo_lock
        self.bpm_synced = False
        self.bpm_sync_source = 'none'

        self.sections = SectionController()
        self.section = 'INTRO'
        self.bar_in_cycle = 0
        self.head_harmony_active = False
        self.shoulder_groove_active = False
        self.beat_active = True
        self.dj_choke_active = False
        self._register_zone = 0
        self._riser_playing = False
        self._wave_dir = 0          # +1 L->R, -1 R->L
        self._wave_start = -1e9
        self._lead_duck_until_frame = -1
        self._call_degrees: tuple[int, ...] = ()
        self._call_expires_tick = -1
        self._last_bpm_fast_at = -1e9
        self._last_phase_nudge_beat = -1
        self._last_antic_stage = 0
        self.custom_fx = CustomMoveDirector()
        self.hip_pocket_until_tick = -1
        self.custom_groove_until_tick = -1
        self.custom_groove_flavor = -1
        self.custom_groove_name = ''

        self.prev_chord_notes: tuple[int, ...] = ()
        self.next_frame = None
        self.tick = 0
        self.context = Features()
        self.fast_context = Features()
        self.window = deque(maxlen=90)
        self.fast_window = deque(maxlen=12)
        self.medium_at = 0.0
        self.bpm = self.profile.bpm_default
        self.chord_degree = self.profile.progression[0].degree
        self.current_chord = self.profile.progression[0]
        self.current_chord_name = self.current_chord.name
        self.phrase_number = None

        self.strike_punch = 0.0
        self.strike_punch_at = -1e9
        self._last_kick_frame = -RATE
        self._last_seconds = 0.0
        self._peak_bpm_conf = 0.0
        self._peak_bpm = self.profile.bpm_default
        self._peak_bpm_source = 'none'
        self._bpm_sync_until = -1e9
        self.presets_dirty = True
        self.skipped_ticks = 0

    def set_genre(self, genre_name: str):
        profile = get_style(genre_name)
        if profile.key == self.genre_key:
            return
        self.profile = profile
        self.genre_key = profile.key
        self.preset = profile.label
        if not self.tempo_lock:
            self.bpm = profile.bpm_default
        self.current_chord = profile.progression[0]
        self.chord_degree = self.current_chord.degree
        self.current_chord_name = self.current_chord.name
        self.prev_chord_notes = ()
        self.phrase_number = None
        self.presets_dirty = True

    def cycle_genre(self, step: int = 1) -> str:
        nxt = REGISTRY.next_key(self.genre_key, step)
        self.set_genre(nxt)
        return nxt

    def toggle_tempo_lock(self) -> bool:
        self.tempo_lock = not self.tempo_lock
        return self.tempo_lock

    def toggle_beat(self) -> bool:
        self.beat_active = not self.beat_active
        return self.beat_active

    def register_performer_call(self, degrees, frame: int) -> None:
        """Let the backing sequencer leave space for a player gesture and answer it on the next half-bar."""
        degs = tuple(int(d) for d in degrees)
        if not degs:
            return
        self._lead_duck_until_frame = max(self._lead_duck_until_frame, frame + int(RATE * 0.26))
        self._call_degrees = degs
        self._call_expires_tick = self.tick + 10

    def bpm_sync_range(self) -> tuple[float, float]:
        p = self.profile
        return (max(64.0, p.bpm_min - 8.0), min(180.0, p.bpm_max + 12.0))

    @property
    def custom_groove_active(self) -> bool:
        return self.tick < self.custom_groove_until_tick

    @property
    def custom_groove_bars_remaining(self) -> float:
        return max(0.0, (self.custom_groove_until_tick - self.tick) / 16.0)

    @staticmethod
    def _lower_body_drive(features: Features) -> float:
        """Lower-body rhythm drive (`0..1`): dominated by feet, knees, and hips when legs are visible."""
        if features.legs_visible:
            return clamp(
                0.76 * features.leg_energy
                + 0.24 * abs(features.hip_sway)
                + (0.28 if features.side_step_groove else 0.0)
            )
        return clamp(
            0.72 * features.energy
            + 0.28 * abs(features.hip_sway)
            + 0.18 * features.shoulder_bounce
            + (0.20 if features.side_step_groove else 0.0)
        )

    def _is_feet_planted_sparse(self, features: Features, lower_drive: float) -> bool:
        """True when full-body camera sees stationary legs/hips -> keep drums & bass minimal/sparse!"""
        return (
            features.legs_visible
            and lower_drive < 0.14
            and self.tick >= self.hip_pocket_until_tick
            and not self.custom_groove_active
            and self.section != 'DROP'
        )

    def controls(self, features: Features):
        """Continuous Studio Macro Automation sculpted by posture & continuous body move states."""
        p = self.profile
        if not features.tracked:
            return {
                'bpm': self.bpm,
                'energy': 0.0,
                'cutoff': [700.0, 900.0, 1000.0, 2500.0],
                'reverb': [0.45, 0.35, 0.03, 0.02],
                'gain': [0.0, 0.0, 0.0, 0.0],
                'bend': [0.0, 0.0, 0.0, 0.0],
                'pan': [0.0, 0.0, 0.0, 0.0],
                'delay_send': 0.2,
                'resonance': 0.8,
                'sidechain': 0.0,
            }

        in_buildup = self.section == 'BUILDUP'
        in_drop = self.section == 'DROP'
        choke = features.arms_crossed
        frozen = features.body_frozen
        rise = features.soundwave_rise
        squat = features.squat_depth
        antic = max(
            features.custom_move_fluency if features.custom_move_label else features.tier2_anticipation,
            0.75 * features.custom_move_progress if features.custom_move_label else 0.0,
        )
        cg_active = self.custom_groove_active

        punch = self.strike_punch * math.exp(-max(0.0, self._last_seconds - self.strike_punch_at) / 0.18)
        if punch < 0.01:
            punch = 0.0

        # Active stereo pan sweep during live traveling ARM_WAVE crest OR post-detect ripple.
        wave_elapsed = self._last_seconds - self._wave_start
        wave_pan_override = None
        if features.wave_active:
            wave_pan_override = clamp(features.wave_crest * 0.85, -0.85, 0.85)
        elif self._wave_dir != 0 and 0.0 <= wave_elapsed <= 0.75:
            frac = wave_elapsed / 0.75
            wave_pan_override = self._wave_dir * (-0.85 + 1.70 * frac)

        # Gentle breathing ambient pad stays alive in stillness; upper-body macros open chords & lead smoothly.
        pad_level = clamp(
            0.30 + 0.50 * features.energy + 0.12 * features.expansion + 0.12 * rise
            + 0.08 * antic + (0.10 if (in_drop or cg_active) else 0.0)
        )
        lead_level = clamp(
            (0.14 + 0.56 * clamp(features.energy * 0.80 + 0.35 * features.right_height)) * (0.55 + 0.45 * features.expansion)
            + 0.24 * punch + 0.24 * rise + 0.10 * antic
        )

        # Lower-Body Rhythm Engine: legs & feet carry 80% of drum/bass drive when visible!
        lower_drive = self._lower_body_drive(features)
        sparse_feet = self._is_feet_planted_sparse(features, lower_drive)
        if cg_active:
            groove_drive = clamp(max(0.72, 0.55 * lower_drive + 0.45 * features.energy))
        elif features.legs_visible:
            groove_drive = clamp(0.80 * lower_drive + 0.20 * features.energy)
        else:
            groove_drive = lower_drive

        groove_drive = clamp(groove_drive + 0.16 * features.custom_move_fluency)
        if self.tick < self.hip_pocket_until_tick:
            groove_drive = max(0.52, groove_drive)

        cut_mult = 0.08 if (choke or frozen) else (0.45 if in_buildup else (1.12 if in_drop else 1.0))
        beat_mult = 1.0 if self.beat_active else 0.08
        sparse_drum_mult = 0.42 if sparse_feet else 1.0
        sparse_bass_mult = 0.58 if sparse_feet else 1.0
        # During SQUAT_DIVE, bass rumbles warm & deep while upper frequencies dive underwater!
        bass_squat_boost = 1.0 + 0.24 * squat
        bass_level = clamp((0.14 + 0.68 * groove_drive + 0.14 * punch) * cut_mult * bass_squat_boost * sparse_bass_mult)
        drum_level = clamp((0.12 + 0.76 * groove_drive + 0.16 * punch) * (0.08 if (choke or frozen) else 1.0) * beat_mult * sparse_drum_mult)

        # Filter Macros: Left arm sculpts chords, Right arm sculpts lead, Tier 2 anticipation breathes upward!
        level_mod = clamp(0.50 + 0.75 * features.body_level, 0.50, 1.12)
        squat_filter = 1.0 - 0.68 * squat  # Deep squat -> warm underwater 32% filter dive!
        shrug_sweep = 1.0 + 0.55 * features.shoulder_lift
        cg_cut_boost = 550.0 if (cg_active and self.custom_groove_flavor == 0) else 0.0

        pad_bright = clamp(0.32 + 0.38 * features.left_height + 0.22 * features.expansion + 0.12 * features.head_pitch)
        pad_cut = (
            (p.cutoff_pad_range[0] + (p.cutoff_pad_range[1] - p.cutoff_pad_range[0]) * pad_bright)
            * level_mod * shrug_sweep * squat_filter
            + 1400.0 * punch + 950.0 * rise + 650.0 * antic + cg_cut_boost + self.custom_fx.cutoff
        )
        if choke:
            pad_cut = min(pad_cut, 1300.0)
        pad_cut = clamp(pad_cut, 380.0, 10500.0)

        lead_bright = clamp(0.35 + 0.42 * features.right_height + 0.15 * features.head_pitch + 0.12 * features.expansion)
        lead_cut = (
            (p.cutoff_lead_range[0] + (p.cutoff_lead_range[1] - p.cutoff_lead_range[0]) * lead_bright)
            * level_mod * shrug_sweep * squat_filter
            + 3200.0 * punch + 1100.0 * rise + 850.0 * antic + cg_cut_boost + self.custom_fx.cutoff
        )
        if choke:
            lead_cut = min(lead_cut, 1700.0)
        lead_cut = clamp(lead_cut, 650.0, 13200.0)

        rev_lift = clamp(0.52 * features.fluidity + 0.32 * features.torso_twist + 0.28 * rise + 0.15 * antic + (0.35 if (choke or frozen) else 0.0))
        pad_rev = p.reverb_pad_range[0] + (p.reverb_pad_range[1] - p.reverb_pad_range[0]) * rev_lift
        lead_rev = p.reverb_lead_range[0] + (p.reverb_lead_range[1] - p.reverb_lead_range[0]) * rev_lift

        tilt_mag = abs(features.head_tilt)
        lead_pan = wave_pan_override if wave_pan_override is not None else clamp(
            0.60 * features.head_tilt + 0.30 * features.lateral_balance, -0.82, 0.82
        )
        pad_pan = clamp(-0.30 * features.torso_lean - 0.20 * features.head_tilt, -0.45, 0.45)
        cg_delay = 0.18 if (cg_active and self.custom_groove_flavor == 2) else 0.0
        delay_send = clamp(
            p.delay_send * (0.50 + 0.35 * features.fluidity) + 0.44 * tilt_mag + 0.18 * rise + 0.12 * antic + cg_delay + (0.38 if frozen else (0.18 if choke else 0.0)),
            0.0, 0.86,
        )

        cg_res = 0.24 if (cg_active and self.custom_groove_flavor == 1) else 0.0
        resonance = clamp(
            p.resonance + 0.90 * features.shoulder_lift + 0.40 * abs(features.torso_lean) + 0.16 * rise + 0.20 * antic + cg_res + 0.45 * squat + (0.40 if choke else 0.0),
            0.65, 2.55,
        )
        lead_bend = clamp((features.right_bend - 0.5) * 0.30 + (1.0 - features.symmetry) * 0.08, -0.35, 0.35)

        sc_drive = clamp(0.35 + 0.55 * groove_drive + (0.20 if in_drop else 0.0))
        stance_boost = max(0.0, features.stance_width - 0.30) if features.legs_visible else 0.0
        bass_cut = clamp((580.0 + 1750.0 * clamp(groove_drive + 0.55 * stance_boost)) * (1.0 - 0.35 * squat), 300.0, 2900.0)
        drum_cut = clamp((8200.0 + 1800.0 * features.body_level + 800.0 * punch) * (1.0 - 0.55 * squat), 2200.0, 10800.0)

        return {
            'bpm': self.bpm,
            'energy': features.energy,
            'cutoff': [pad_cut, lead_cut, bass_cut, drum_cut],
            'reverb': [clamp(pad_rev + self.custom_fx.reverb), clamp(lead_rev + self.custom_fx.reverb), 0.03, 0.02],
            'gain': [pad_level * 0.96, lead_level * 0.96, bass_level * 0.72, drum_level * 0.82],
            'bend': [0.0, lead_bend, 0.0, 0.0],
            'pan': [pad_pan, lead_pan, 0.0, clamp(0.14 * features.shoulder_tilt, -0.25, 0.25)],
            'delay_send': delay_send,
            'resonance': resonance,
            'sidechain': clamp((p.sidechain * sc_drive + self.custom_fx.sidechain) * (0.0 if (choke or frozen or in_buildup or not self.beat_active) else 1.0), 0.0, 0.78),
        }

    @staticmethod
    def _average(window, tracked):
        keys = (
            'energy', 'fluidity', 'expansion', 'stillness',
            'velocity', 'acceleration', 'periodicity', 'symmetry',
            'left_height', 'right_height', 'left_speed', 'right_speed',
            'head_pitch', 'head_tilt', 'shoulder_lift', 'shoulder_tilt', 'shoulder_bounce',
            'torso_lean', 'torso_twist', 'hip_sway', 'body_level', 'lateral_balance',
            'leg_energy', 'stance_width',
        )
        values = {key: sum(getattr(f, key) for f in window) / len(window) for key in keys}
        return Features(**values, tracked=tracked)

    def _update_bpm(self, features: Features, seconds: float):
        p = self.profile
        if self.tempo_lock:
            self.bpm_synced = False
            self.bpm_sync_source = 'locked'
            self._peak_bpm_conf = 0.0
            return
        peak_conf = max(self._peak_bpm_conf, features.body_bpm_confidence if features.tracked else 0.0)
        peak_bpm = self._peak_bpm if self._peak_bpm_conf >= features.body_bpm_confidence else features.body_bpm
        peak_src = self._peak_bpm_source if self._peak_bpm_conf >= features.body_bpm_confidence else features.body_bpm_source
        self._peak_bpm_conf = 0.0

        lo_bpm, hi_bpm = p.bpm_min, p.bpm_max
        max_step = 2.0
        if features.tracked and peak_conf >= 0.48:
            target = clamp(peak_bpm, lo_bpm, hi_bpm)
            delta = clamp(target - self.bpm, -max_step, max_step)
            self.bpm = clamp(self.bpm + delta, lo_bpm, hi_bpm)
            self.bpm_synced = True
            self.bpm_sync_source = peak_src or 'body'
            self._bpm_sync_until = seconds + 2.0
        elif features.tracked and seconds < self._bpm_sync_until:
            self.bpm_synced = True
        else:
            bpm_span = p.bpm_max - p.bpm_min
            target = p.bpm_min + bpm_span * clamp(0.50 * self.context.energy + 0.30 * self.context.periodicity + 0.20 * self.context.shoulder_bounce)
            delta = clamp(target - self.bpm, -max_step * 0.5, max_step * 0.5)
            self.bpm = clamp(self.bpm + delta, lo_bpm, hi_bpm)
            self.bpm_synced = False
            self.bpm_sync_source = 'auto'

    def _choose_chord(self, phrase_index: int):
        p = self.profile
        if self.custom_groove_active:
            if self.custom_groove_flavor == 0:
                return p.bright_chord if phrase_index % 2 == 0 else p.progression[(phrase_index + 1) % len(p.progression)]
            if self.custom_groove_flavor == 1:
                return p.tension_chord if phrase_index % 2 == 0 else p.bright_chord
            return p.progression[(phrase_index + 2) % len(p.progression)]
        if self.context.energy < 0.14:
            return p.progression[0]
        if (self.context.energy > 0.72 and self.context.fluidity < 0.35) or self.context.torso_twist > 0.78:
            return p.tension_chord
        if self.context.head_pitch > 0.72 and self.context.expansion > 0.55 and phrase_index % 2 == 1:
            return p.bright_chord
        return p.progression[phrase_index % len(p.progression)]

    def _try_emit_kick(self, events: list[Event], target_frame: int, vel: float, *, force: bool = False) -> bool:
        """Emit a studio Kick (MIDI 36) with 190 ms arbitration so moves and sequencer never double-flam."""
        if not force and abs(target_frame - self._last_kick_frame) < KICK_MIN_GAP_FRAMES:
            return False
        self._last_kick_frame = target_frame
        events.append(Event(3, 0, 36, vel, target_frame))
        return True

    def _custom_drum(self, events: list[Event], note: int, velocity: float, frame: int):
        if note == 36:
            self._try_emit_kick(events, frame, velocity)
        else:
            events.append(Event(3, 0, note, velocity, frame))

    def _emit_drop_impact(self, q_frame: int, features: Features, events: list[Event]):
        p = self.profile
        if self._riser_playing:
            events.append(Event(1, 1, RISER_MIDI, 0.0, q_frame))
            self._riser_playing = False
        sub_root = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
        self._try_emit_kick(events, q_frame, 0.96, force=True)
        events.extend((
            Event(3, 0, 49, 0.72, q_frame),
            Event(2, 0, sub_root, 0.90, q_frame),
            Event(2, 1, sub_root, 0.0, q_frame + int(RATE * 0.60)),
        ))
        drop_chord = voice_lead(
            self.prev_chord_notes, self.chord_degree, self.current_chord.voicing,
            p.base_midi, p.scale, left_height=max(0.65, features.left_height),
        )
        for note, vel, on_f, off_f in strum_chord_schedule(drop_chord, q_frame, p.strum_ms, int(RATE * 1.4), 0.76):
            events.extend((Event(0, 0, note, vel, on_f), Event(0, 1, note, 0.0, off_f)))

    def _translate_moves(self, features: Features, frame: int, seconds: float, interval: float, events: list[Event]) -> bool:
        """Translate all recognized Tier 1 & Tier 2 MoveEvents into genre-authentic studio sounds."""
        p = self.profile
        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES  # 3.3 ms immediate feel (zero late_commands!)
        drop_fired = False

        # Release atmospheric shimmer swell cleanly if arms drop back down below chest.
        if self._riser_playing and features.soundwave_rise < 0.08:
            events.append(Event(1, 1, RISER_MIDI, 0.0, hit_frame))
            self._riser_playing = False

        for mv in features.moves:
            if mv.kind == 'LIGHT_PUNCH':
                # Non-exaggerated Jab -> immediate pocket percussion accent (zero grid-wait lag, no loud synth stab!).
                if mv.side == 'right':
                    hat_midi = 46 if features.right_height >= 0.65 else 42
                    events.append(Event(3, 0, hat_midi, clamp(0.34 + 0.24 * mv.intensity, 0.32, 0.56), hit_frame))
                else:
                    sub_tap = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                    events.extend((
                        Event(3, 0, 38, clamp(0.26 + 0.18 * mv.intensity, 0.24, 0.42), hit_frame),
                        Event(2, 0, sub_tap, clamp(0.38 + 0.20 * mv.intensity, 0.36, 0.56), hit_frame),
                        Event(2, 1, sub_tap, 0.0, hit_frame + int(RATE * 0.15)),
                    ))

            elif mv.kind == 'HARD_PUNCH':
                # Exaggerated Power Punch -> Full Octave Power Stab + Snare Crack (R) / 808 Sub Boom + Chord (L)!
                self.strike_punch = max(self.strike_punch, mv.intensity)
                self.strike_punch_at = seconds
                if mv.side == 'right':
                    oct_deg = self._register_zone * len(p.scale)
                    n_root = max(58, min(84, degree_to_midi(self.chord_degree + 4 + oct_deg, p.base_midi, p.scale)))
                    n_oct = min(92, n_root + 12)
                    events.extend((
                        Event(1, 0, n_root, clamp(0.88 + 0.12 * mv.intensity), hit_frame),
                        Event(1, 1, n_root, 0.0, hit_frame + int(RATE * 0.30)),
                        Event(1, 0, n_oct, clamp(0.84 + 0.14 * mv.intensity), hit_frame),
                        Event(1, 1, n_oct, 0.0, hit_frame + int(RATE * 0.34)),
                        Event(3, 0, 38, clamp(0.80 + 0.16 * mv.intensity), hit_frame),
                    ))
                else:
                    sub_note = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                    chord_hit = max(52, min(78, degree_to_midi(self.chord_degree + 2, p.base_midi, p.scale)))
                    self._try_emit_kick(events, hit_frame, clamp(0.86 + 0.12 * mv.intensity))
                    events.extend((
                        Event(2, 0, sub_note, clamp(0.90 + 0.10 * mv.intensity), hit_frame),
                        Event(2, 1, sub_note, 0.0, hit_frame + int(RATE * 0.42)),
                        Event(0, 0, chord_hit, clamp(0.76 + 0.18 * mv.intensity), hit_frame),
                        Event(0, 1, chord_hit, 0.0, hit_frame + int(RATE * 0.48)),
                    ))

            elif mv.kind == 'DOUBLE_ARM_RISE':
                # Launch Warm Studio Atmospheric Shimmer Swell (MIDI 120) + gentle fifth pad glow (zero siren!).
                self._riser_playing = True
                events.append(Event(1, 0, RISER_MIDI, clamp(0.58 + 0.22 * mv.intensity), hit_frame))
                step = int(interval * 0.5)
                for i, deg_off in enumerate((4, 7)):
                    note = max(58, min(86, degree_to_midi(self.chord_degree + deg_off, p.base_midi, p.scale)))
                    on_f = hit_frame + i * step
                    events.extend((
                        Event(0, 0, note, clamp(0.44 + 0.08 * i), on_f),
                        Event(0, 1, note, 0.0, on_f + int(RATE * 1.10)),
                    ))

            elif mv.kind == 'OVERHEAD_DROP':
                self.beat_active = True
                self.strike_punch = 1.0
                self.strike_punch_at = seconds
                self._emit_drop_impact(hit_frame, features, events)
                drop_fired = True

            elif mv.kind == 'OPEN_BURST':
                q_hit = quantize_gesture_frame(frame, self.next_frame, interval)
                self.beat_active = True
                self.strike_punch = max(self.strike_punch, 0.90)
                self.strike_punch_at = seconds
                fanfare = tuple(
                    max(55, min(91, degree_to_midi(self.chord_degree + d, p.base_midi, p.scale)))
                    for d in (0, 4, 8)
                )
                for note, vel, on_f, off_f in strum_chord_schedule(fanfare, q_hit, 35.0, int(RATE * 1.1), 0.84):
                    events.extend((Event(0, 0, note, vel, on_f), Event(0, 1, note, 0.0, off_f)))
                events.append(Event(3, 0, 46, 0.72, q_hit))
                drop_fired = True

            elif mv.kind == 'ARM_WAVE':
                self._wave_dir = 1 if mv.side == 'lr' else -1
                self._wave_start = seconds
                step = max(3600, int(interval * 0.45))
                # Duck background sequencer melody while the 6-note wave ripple takes the lead spotlight!
                self._lead_duck_until_frame = max(self._lead_duck_until_frame, hit_frame + 6 * step)
                degrees = (0, 2, 4, 6, 8, 11) if mv.side == 'lr' else (11, 8, 6, 4, 2, 0)
                for idx, deg_off in enumerate(degrees):
                    midi = max(55, min(91, degree_to_midi(self.chord_degree + deg_off, p.base_midi, p.scale)))
                    on_f = hit_frame + idx * step
                    vel = clamp(0.68 + 0.24 * math.sin(math.pi * (idx + 0.5) / len(degrees)))
                    events.extend((
                        Event(1, 0, midi, vel, on_f),
                        Event(1, 1, midi, 0.0, on_f + int(RATE * 0.34)),
                    ))

            elif mv.kind == 'BODY_FREEZE':
                ring = max(60, min(88, degree_to_midi(self.chord_degree + 8, p.base_midi, p.scale)))
                events.extend((
                    Event(1, 0, ring, 0.78, hit_frame),
                    Event(1, 1, ring, 0.0, hit_frame + int(RATE * 0.55)),
                ))

            elif mv.kind == 'FOOT_STEP':
                # Sensitive Dance Step -> beat-quantized pocket kick/hat + walking bass pulse!
                q_step = quantize_gesture_frame(frame, self.next_frame, interval, early_window_ms=80.0)
                if mv.side == 'right':
                    sub_walk = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                    self._try_emit_kick(events, q_step, clamp(0.56 + 0.24 * mv.intensity, 0.52, 0.80))
                    events.extend((
                        Event(2, 0, sub_walk, clamp(0.52 + 0.22 * mv.intensity, 0.48, 0.76), q_step),
                        Event(2, 1, sub_walk, 0.0, q_step + int(RATE * 0.22)),
                    ))
                else:
                    hat_note = 46 if features.stance_width >= 0.55 else 42
                    bass_walk = max(31, min(57, degree_to_midi(self.chord_degree + 4, max(28, p.base_midi - 12), p.scale)))
                    events.extend((
                        Event(3, 0, hat_note, clamp(0.38 + 0.24 * mv.intensity, 0.36, 0.62), q_step),
                        Event(2, 0, bass_walk, clamp(0.46 + 0.22 * mv.intensity, 0.42, 0.70), q_step),
                        Event(2, 1, bass_walk, 0.0, q_step + int(RATE * 0.20)),
                    ))

            elif mv.kind == 'KNEE_STOMP':
                self.strike_punch = max(self.strike_punch, 0.80)
                self.strike_punch_at = seconds
                if mv.side == 'right':
                    sub_root = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                    self._try_emit_kick(events, hit_frame, 0.96, force=True)
                    events.extend((
                        Event(2, 0, sub_root, 0.92, hit_frame),
                        Event(2, 1, sub_root, 0.0, hit_frame + int(RATE * 0.36)),
                    ))
                else:
                    bass_fifth = max(31, min(57, degree_to_midi(self.chord_degree + 4, max(28, p.base_midi - 12), p.scale)))
                    events.extend((
                        Event(3, 0, 38, 0.90, hit_frame),
                        Event(2, 0, bass_fifth, 0.84, hit_frame),
                        Event(2, 1, bass_fifth, 0.0, hit_frame + int(RATE * 0.30)),
                    ))

            elif mv.kind == 'SQUAT_RISE':
                self.strike_punch = 0.98
                self.strike_punch_at = seconds
                sub_root = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                self._try_emit_kick(events, hit_frame, 0.94, force=True)
                events.extend((
                    Event(2, 0, sub_root, 0.90, hit_frame),
                    Event(2, 1, sub_root, 0.0, hit_frame + int(RATE * 0.40)),
                ))
                pop_chord = voice_lead(self.prev_chord_notes, self.chord_degree, self.current_chord.voicing, p.base_midi, p.scale, left_height=0.85)
                for note, vel, on_f, off_f in strum_chord_schedule(pop_chord, hit_frame, p.strum_ms, int(RATE * 0.90), 0.82):
                    events.extend((Event(0, 0, note, vel, on_f), Event(0, 1, note, 0.0, off_f)))
                drop_fired = True

            elif mv.kind == 'JUMP_HIT':
                self.strike_punch = 0.95
                self.strike_punch_at = seconds
                hi_note = max(67, min(93, degree_to_midi(self.chord_degree + 11, p.base_midi, p.scale)))
                self._try_emit_kick(events, hit_frame, 0.96, force=True)
                events.extend((
                    Event(3, 0, 49, 0.72, hit_frame),
                    Event(1, 0, hi_note, 0.88, hit_frame),
                    Event(1, 1, hi_note, 0.0, hit_frame + int(RATE * 0.45)),
                ))
                drop_fired = True

            elif mv.kind in HIP_DROPS:
                sound = mv.sound_profile or self.custom_fx.profile('QUADRADINHO')
                side_note = sound.left_hit if mv.side == 'left' else sound.right_hit
                for drum in dict.fromkeys((side_note, sound.layer_hit)):
                    self._custom_drum(events, drum, mv.intensity, hit_frame)
                if sound.sub:
                    root = max(28, min(52, degree_to_midi(self.chord_degree, p.base_midi - 12, p.scale)))
                    events.extend((Event(2, 0, root, 0.72 * mv.intensity, hit_frame),
                                   Event(2, 1, root, 0.0, hit_frame + int(0.10 * RATE))))
                self.hip_pocket_until_tick = self.tick + 6
                self.custom_fx.strike(sound, mv.intensity, seconds)

            elif is_custom_move(mv.kind):
                # Custom Tier 2 (DTW / Keras TCN) Move -> Shifts the Groove & Section for the next 3 full bars!
                base_flavor = sum(ord(c) for c in mv.kind) % 3
                sound = mv.sound_profile or self.custom_fx.profile(mv.kind, mv.side)
                self.custom_fx.strike(sound, mv.intensity, seconds)
                if sound.mood in MOODS:
                    self.custom_groove_flavor = MOODS.index(sound.mood)
                elif self.custom_groove_active and self.custom_groove_flavor == base_flavor:
                    self.custom_groove_flavor = (self.custom_groove_flavor + 1) % 3
                else:
                    self.custom_groove_flavor = base_flavor
                self.custom_groove_name = mv.kind
                self.custom_groove_until_tick = self.tick + 16 * sound.bars
                self.phrase_number = None  # Force immediate harmonic transition onto the new groove's chord!
                self.beat_active = True

                # Clean beat-quantized transition accent (shimmer hat + new chord strum, zero cluttered SFX!).
                q_trans = quantize_gesture_frame(frame, self.next_frame, interval, early_window_ms=90.0)
                new_chord = self._choose_chord(self.tick // 16)
                self.current_chord = new_chord
                self.chord_degree = new_chord.degree
                self.current_chord_name = new_chord.name
                trans_notes = voice_lead(
                    self.prev_chord_notes, self.chord_degree, new_chord.voicing,
                    p.base_midi, p.scale, left_height=max(0.55, features.left_height),
                )
                self.prev_chord_notes = trans_notes
                for note, vel, on_f, off_f in strum_chord_schedule(trans_notes, q_trans, p.strum_ms, int(RATE * 1.1), 0.68):
                    events.extend((Event(0, 0, note, vel, on_f), Event(0, 1, note, 0.0, off_f)))
                self._custom_drum(events, sound.percussion, clamp(0.58 + 0.20 * mv.intensity), q_trans)
                for step, degree in enumerate(sound.riff):
                    on = q_trans + round(step * interval)
                    off = on + round(0.72 * interval)
                    note = degree_to_midi(self.chord_degree + degree, p.base_midi + 12, p.scale)
                    events.extend((Event(1, 0, note, 0.70 * mv.intensity, on), Event(1, 1, note, 0.0, off)))
                if sound.riff:
                    self._lead_duck_until_frame = max(self._lead_duck_until_frame, q_trans + round(len(sound.riff) * interval))
                if self.custom_groove_flavor == 2:
                    drop_fired = True

        return drop_fired

    def update(self, features: Features, frame: int, seconds: float, lookahead: int = 2400):
        events: list[Event] = []
        p = self.profile
        self._last_seconds = seconds
        if self.presets_dirty:
            for limb, preset_id in enumerate(p.presets):
                events.append(Event(limb, 4, preset_id, 0.0, 0))
            self.presets_dirty = False

        if features.tracked and features.body_bpm_confidence >= self._peak_bpm_conf:
            self._peak_bpm_conf = features.body_bpm_confidence
            self._peak_bpm = features.body_bpm
            self._peak_bpm_source = features.body_bpm_source

        self.window.append(features)
        self.fast_window.append(features)
        self.fast_context = self._average(self.fast_window, features.tracked)

        if seconds >= self.medium_at:
            self.context = self._average(self.window, features.tracked)
            self._update_bpm(features, seconds)
            self.medium_at = seconds + 0.50
            self._last_bpm_fast_at = seconds
        elif (
            features.tracked
            and not self.tempo_lock
            and features.body_bpm_confidence >= 0.48
            and (seconds - self._last_bpm_fast_at) >= 0.20
        ):
            self._update_bpm(features, seconds)
            self._last_bpm_fast_at = seconds

        if self.next_frame is None:
            self.next_frame = frame + 512

        interval = RATE * 15 / self.bpm
        if self.next_frame < frame:
            missed = int((frame - self.next_frame) // interval) + 1
            self.next_frame += missed * interval
            self.tick += missed
            self.skipped_ticks += missed

        if not features.tracked:
            self.head_harmony_active = False
            self.shoulder_groove_active = False
            self.dj_choke_active = False
            while self.next_frame <= frame + lookahead:
                self.next_frame += interval
                self.tick += 1
            return events

        live_energy = clamp(0.65 * self.fast_context.energy + 0.35 * self.context.energy)
        self.head_harmony_active = abs(features.head_tilt) > 0.28
        self.shoulder_groove_active = features.shoulder_bounce > 0.55 or abs(features.shoulder_tilt) > 0.45
        self.dj_choke_active = features.arms_crossed or features.body_frozen

        # Translate recognized Upper & Lower body moves cleanly!
        drop_fired = self._translate_moves(features, frame, seconds, interval, events)
        kind, side = _parse_label_side(features.custom_move_label)
        sound = features.custom_move_profile or self.custom_fx.profile(kind, side)
        self.custom_fx.shape(sound, features.custom_move_fluency, seconds)

        # Intra-move progressive riff anticipation during live DTW prefix formation (0.40 & 0.72 progress).
        prog = features.custom_move_progress
        if features.custom_move_label and features.custom_move_fluency >= 0.35 and prog >= 0.40 and sound.riff:
            stage = 2 if prog >= 0.72 else 1
            if stage > self._last_antic_stage:
                self._last_antic_stage = stage
                riff_deg = sound.riff[min(stage - 1, len(sound.riff) - 1)]
                note = max(55, min(91, degree_to_midi(self.chord_degree + riff_deg, p.base_midi + 12, p.scale)))
                hit_f = frame + MOVE_HIT_CUSHION_FRAMES
                events.extend((
                    Event(1, 0, note, clamp(0.36 + 0.18 * stage), hit_f),
                    Event(1, 1, note, 0.0, hit_f + int(RATE * 0.22)),
                ))
        elif prog < 0.18:
            self._last_antic_stage = 0
        lower_drive = self._lower_body_drive(features)
        section_energy = clamp(0.68 * lower_drive + 0.32 * live_energy) if features.legs_visible else live_energy
        self.section = self.sections.update(section_energy, features, seconds, drop_trigger=drop_fired)
        if self.custom_groove_active and self.section not in ('BUILDUP', 'DROP'):
            self.section = 'DROP' if self.custom_groove_flavor == 2 else 'CHORUS'

        if features.shoulder_drop:
            q_drop = quantize_gesture_frame(frame, self.next_frame, interval)
            self.beat_active = True
            self.strike_punch = 1.0
            self.strike_punch_at = seconds
            self._emit_drop_impact(q_drop, features, events)

        # --- SEQUENCER CLOCK (Lower-Body Driven Backing Groove + Custom Multi-Bar Groove Director) ---
        while self.next_frame <= frame + lookahead:
            target = max(round(self.next_frame), frame + MOVE_HIT_CUSHION_FRAMES)
            slot = self.tick % 16
            bar_idx = self.tick // 16
            self.bar_in_cycle = bar_idx % 4
            chord_period = 16
            phrase_id = self.tick // chord_period
            cg_now = self.custom_groove_active
            cg_flavor = self.custom_groove_flavor if cg_now else -1
            sparse_feet = self._is_feet_planted_sparse(features, lower_drive)

            if self.phrase_number != phrase_id:
                self.phrase_number = phrase_id
                self.current_chord = self._choose_chord(phrase_id)
                self.chord_degree = self.current_chord.degree
                self.current_chord_name = self.current_chord.name

            if slot % 4 == 0:
                self._register_zone = PhraseSequencer.register_shift(features.right_height, self._register_zone)

            swing_amt = int(interval * p.swing * (1.0 + 0.30 * abs(self.fast_context.hip_sway))) if (slot % 2 == 1) else 0
            pocket_amt = style_slot_offset(self.genre_key, slot, interval, self.fast_context.fluidity)
            slot_offset = max(-int(interval * 0.08), swing_amt + pocket_amt)
            paused = self.dj_choke_active

            # Phase-Locked Beat Nudge: on quarter-note downbeats, smoothly align beat 1 to the
            # dancer's physical bounce/foot landing without ever skipping ticks or causing late cmds.
            beat_num = self.tick // 4
            if (
                slot % 4 == 0
                and not self.tempo_lock
                and features.body_bpm_confidence >= 0.52
                and beat_num != self._last_phase_nudge_beat
            ):
                self._last_phase_nudge_beat = beat_num
                phase_err = ((0.0 - features.beat_phase + 0.5) % 1.0) - 0.5
                nudge = clamp(phase_err * 0.25, -0.10, 0.10) * interval
                self.next_frame = max(float(frame + MOVE_HIT_CUSHION_FRAMES), self.next_frame + nudge)

            # Layer 0 — Voice-led Warm Chords / Pads with human strum (Flavor 2 adds deep syncopated comping!).
            extra_cg_comp = (cg_flavor == 2 and slot == 10)
            comp_active = (
                (slot == 0)
                if (self.section == 'INTRO' or chord_period == 32 or paused)
                else (slot in p.comping_steps or extra_cg_comp)
            )
            if comp_active and not features.body_frozen and (self.tick % chord_period == 0 or slot != 0):
                chord_notes = voice_lead(
                    self.prev_chord_notes, self.chord_degree, self.current_chord.voicing,
                    p.base_midi, p.scale, left_height=self.fast_context.left_height,
                )
                self.prev_chord_notes = chord_notes
                chord_dur = int(RATE * min(p.chord_duration_s, (interval * chord_period / RATE) * 0.94))
                chord_vel = 0.42 + 0.28 * max(live_energy, 0.65 if cg_now else 0.0)
                for note, vel, on_f, off_f in strum_chord_schedule(chord_notes, target + slot_offset, p.strum_ms, chord_dur, chord_vel):
                    events.extend((Event(0, 0, note, vel, on_f), Event(0, 1, note, 0.0, off_f)))

            # Layer 1 — Stable-Register 4-Bar Melody + Conversational Call-and-Response!
            melody_ducked = features.body_frozen or (target < self._lead_duck_until_frame)
            eff_bar_cycle = 2 if (cg_flavor == 1) else self.bar_in_cycle
            eff_reg_zone = min(1, self._register_zone + (1 if cg_flavor == 0 else 0))
            active_resp = self._call_degrees if self.tick <= self._call_expires_tick else ()
            melody_notes = [] if melody_ducked else PhraseSequencer.notes_at_slot(
                style=p,
                bar_in_cycle=eff_bar_cycle,
                slot=slot,
                chord_degree=self.chord_degree,
                right_height=features.right_height,
                section=self.section,
                head_tilt=features.head_tilt,
                register_zone=eff_reg_zone,
                bar_idx=bar_idx,
                fluidity=self.fast_context.fluidity,
                expansion=self.fast_context.expansion,
                response_degrees=active_resp,
            )
            for midi, length_steps, vel_scale in melody_notes:
                vel = clamp((0.32 + 0.34 * max(live_energy, features.right_height * 0.7)) * vel_scale, 0.24, 0.72)
                dur_frames = int(max(RATE * 0.16, interval * length_steps * 0.90))
                events.extend((
                    Event(1, 0, midi, vel, target + slot_offset),
                    Event(1, 1, midi, 0.0, target + slot_offset + dur_frames),
                ))

            # Layer 2 — Lower-Body-Driven Bassline (minimal root sustain when feet stay planted!).
            if (self.section in ('GROOVE', 'CHORUS', 'DROP') or cg_now) and not paused:
                if sparse_feet:
                    if slot == 0:
                        bass_root = max(28, min(52, degree_to_midi(self.chord_degree, max(28, p.base_midi - 12), p.scale)))
                        dur_frames = int(interval * 7.5)
                        events.extend((
                            Event(2, 0, bass_root, 0.36, target),
                            Event(2, 1, bass_root, 0.0, target + dur_frames),
                        ))
                else:
                    funk_octave = (
                        self.shoulder_groove_active
                        or features.side_step_groove
                        or lower_drive >= 0.45
                        or cg_flavor == 0
                    )
                    for b_note in p.bass_pattern:
                        if b_note.step == slot:
                            bass_base = max(28, p.base_midi - 12)
                            oct_lift = 12 if (funk_octave and slot >= 8 and slot % 4 != 0) else 0
                            midi = max(28, min(58, degree_to_midi(self.chord_degree + b_note.degree_offset, bass_base, p.scale) + oct_lift))
                            bass_e = clamp(0.75 * lower_drive + 0.25 * live_energy) if features.legs_visible else live_energy
                            if cg_now:
                                bass_e = max(0.68, bass_e)
                            vel = clamp(0.40 + 0.42 * bass_e, 0.30, 0.88)
                            dur_frames = int(max(RATE * 0.12, interval * b_note.length_steps * 0.85))
                            events.extend((
                                Event(2, 0, midi, vel, target + swing_amt),
                                Event(2, 1, midi, 0.0, target + swing_amt + dur_frames),
                            ))

            # Layer 3 — Lower-Body-Driven Drum Kit:
            #   * Feet planted still (`sparse_feet=True`) -> minimal sparse downbeat pulse ONLY (no hats/snares!).
            #   * Light footwork (`lower_drive 0.14..0.42`) -> groove kicks + closed hi-hats.
            #   * Active footwork (`lower_drive >= 0.42` or `cg_now`) -> full kicks, snares, open hats & ghost notes!
            drums = p.drums
            drums_playing = self.beat_active and not paused
            if self.section == 'BUILDUP' and drums_playing:
                if slot % 2 == 0:
                    roll_vel = clamp(0.28 + 0.44 * features.shoulder_lift, 0.26, 0.74)
                    events.append(Event(3, 0, 38, roll_vel, target))
            elif drums_playing and (self.tick < self.hip_pocket_until_tick or (cg_now and self.custom_groove_name == 'QUADRADINHO')):
                if slot in (0, 6, 10):
                    self._try_emit_kick(events, target, 0.68)
                if slot in (3, 7, 14):
                    events.append(Event(3, 0, 37, 0.46, target + swing_amt))
            elif sparse_feet and drums_playing:
                if slot == 0 and self.section in ('GROOVE', 'CHORUS'):
                    self._try_emit_kick(events, target, 0.38)
            elif (self.section in ('GROOVE', 'CHORUS', 'DROP') or cg_now) and drums_playing:
                # 5-stage continuous rhythmic density morph driven by lower_drive / energy:
                #   Stage 1 (<0.28): sparse downbeat kick pulse
                #   Stage 2 (0.28..0.42): pocket kick + woody rim/maraca whisper
                #   Stage 3 (0.42..0.58): groove kick + snare backbeat + quarter-note hats
                #   Stage 4 (0.58..0.76): full groove hats + open-hat lifts
                #   Stage 5 (>=0.76 or DROP/custom): ghost snares + dynamic bar-4 fills
                rhythm_e = clamp(0.75 * lower_drive + 0.25 * live_energy) if features.legs_visible else live_energy
                if cg_now:
                    rhythm_e = max(0.76, rhythm_e)
                drive_stage = max(rhythm_e, 0.70 if (features.side_step_groove or self.section == 'DROP') else 0.0)
                active_footwork = (not features.legs_visible) or drive_stage >= 0.42 or cg_now
                use_full = active_footwork and (self.section in ('CHORUS', 'DROP') or drive_stage >= 0.62 or cg_now)
                is_bar4_fill = (self.bar_in_cycle == 3 and slot >= 12 and use_full and drive_stage >= 0.70)

                if is_bar4_fill:
                    for f_step, f_note in drums.fill_bar4:
                        if f_step == slot:
                            events.append(Event(3, 0, f_note, clamp(0.48 + 0.34 * rhythm_e, 0.35, 0.88), target + slot_offset))
                elif features.legs_visible and drive_stage < 0.28 and not cg_now:
                    if slot == 0:
                        self._try_emit_kick(events, target, clamp(0.42 + 0.25 * rhythm_e, 0.38, 0.65))
                elif features.legs_visible and drive_stage < 0.42 and not cg_now:
                    if slot in drums.kick_groove:
                        self._try_emit_kick(events, target, clamp(0.46 + 0.30 * rhythm_e, 0.40, 0.74))
                    if slot in (4, 12):
                        events.append(Event(3, 0, 37, clamp(0.32 + 0.22 * rhythm_e, 0.28, 0.56), target + slot_offset))
                    elif slot in (2, 10):
                        events.append(Event(3, 0, 70, clamp(0.24 + 0.18 * rhythm_e, 0.20, 0.46), target + slot_offset))
                else:
                    kicks = drums.kick_full if use_full else drums.kick_groove
                    hats = drums.hat_full if use_full else drums.hat_groove
                    if slot in kicks:
                        self._try_emit_kick(events, target, clamp(0.50 + 0.40 * rhythm_e, 0.38, 0.92))
                    if active_footwork and slot in drums.snare and (use_full or drive_stage >= 0.32):
                        events.append(Event(3, 0, 38, clamp(0.38 + 0.38 * rhythm_e, 0.30, 0.84), target + slot_offset))
                    if slot in hats or (cg_flavor == 0 and slot % 4 == 2):
                        open_ok = (use_full and slot in drums.open_hat and features.expansion > 0.50) or (cg_flavor == 0 and slot % 4 == 2)
                        hat_note = 46 if open_ok else 42
                        hat_acc = 1.08 if (slot % 4 == 0) else (0.94 if (slot % 2 == 0) else 0.80)
                        events.append(Event(3, 0, hat_note, clamp((0.22 + 0.26 * rhythm_e) * hat_acc, 0.16, 0.68), target + slot_offset))
                    ghost_ok = (
                        (self.shoulder_groove_active or features.side_step_groove or drive_stage >= 0.54)
                        and use_full and slot in drums.ghost_snare
                    ) or (cg_flavor == 1 and slot in (3, 7, 11, 15))
                    if ghost_ok:
                        events.append(Event(3, 0, 38, clamp(0.22 + 0.18 * rhythm_e, 0.18, 0.42), target + slot_offset))

            self.tick += 1
            self.next_frame += interval

        return events
