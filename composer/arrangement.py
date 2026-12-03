"""Studio musical arrangement engine:
- Cohesive 4-bar Call & Response phrases (A -> A' -> B -> A'') in a STABLE singable register
- Hysteretic 3-zone octave/voicing expression (prevents frantic 3-octave pitch scrambling!)
- Clean musical sections (INTRO / GROOVE / CHORUS / BUILDUP / DROP) with DJ Choke & Hand Burst support
"""
from __future__ import annotations

from typing import Sequence
from .features import Features, clamp
from .procedural import degree_to_midi
from .styles import PhraseNote, StyleBlueprint

RATE = 48_000


def style_slot_offset(style_key: str, slot: int, interval: float, fluidity: float = 0.7) -> int:
    """Style-authentic micro-timing pocket (laid-back Lo-Fi snare, Latin clave push, tight DnB)."""
    if style_key == 'lofi':
        # J Dilla laid-back backbeat drag on snares/chords (slots 4, 12) and subtle fluidity rubato.
        if slot in (4, 12):
            return int(interval * (0.11 + 0.05 * clamp(fluidity)))
        if slot in (2, 10):
            return int(interval * 0.05)
    elif style_key == 'latin':
        # Forward clave anticipation on syncopated tumbao hits (slots 6, 10, 14).
        if slot in (6, 10, 14):
            return -int(interval * 0.04)
    elif style_key == 'unplugged':
        # Natural acoustic micro-push on downbeat pickups (slots 7, 15).
        if slot in (7, 15):
            return int(interval * 0.04)
    return 0


class SectionController:
    """Manages musical sections smoothly with hysteresis, hand bursts, and shoulder Build-up/Drop."""

    def __init__(self):
        self.section = 'INTRO'
        self.drop_until = -1e9

    def reset(self):
        self.section = 'INTRO'
        self.drop_until = -1e9

    def update(self, live_energy: float, features: Features, seconds: float, drop_trigger: bool = False) -> str:
        # Deliberate shoulder shrug enters clean BUILD-UP tension.
        if features.shoulder_lift >= 0.65:
            self.section = 'BUILDUP'
            return self.section

        # Releasing DJ Breakdown toggle or shoulder drop triggers clean DROP!
        if drop_trigger or features.shoulder_drop:
            self.drop_until = seconds + 4.0
            self.section = 'DROP'
            return self.section

        if seconds < self.drop_until and live_energy >= 0.12:
            self.section = 'DROP'
            return self.section

        # Smooth hysteresis between INTRO, GROOVE, and CHORUS based on body energy.
        if self.section == 'INTRO':
            if live_energy >= 0.18:
                self.section = 'GROOVE'
        elif self.section == 'GROOVE':
            if live_energy < 0.12:
                self.section = 'INTRO'
            elif live_energy >= 0.48:
                self.section = 'CHORUS'
        else:
            if live_energy < 0.12:
                self.section = 'INTRO'
            elif live_energy < 0.36:
                self.section = 'GROOVE'
            else:
                self.section = 'CHORUS'
        return self.section


class PhraseSequencer:
    """Executes memorable A - A' - B - A'' phrases in a cohesive, singable register."""

    @staticmethod
    def active_motif(style: StyleBlueprint, bar_in_cycle: int) -> tuple[PhraseNote, ...]:
        return style.motif_b if bar_in_cycle == 2 else style.motif_a

    @staticmethod
    def register_shift(right_height: float, prev_zone: int = 0) -> int:
        """Hysteretic 3-zone musical register (-1 = low octave, 0 = core register, +1 = high octave).

        Avoids frantic frame-by-frame pitch teleportation while keeping right-arm height
        cleanly musical and expressive!
        """
        h = clamp(right_height)
        if prev_zone == -1:
            return 0 if h > 0.32 else -1
        if prev_zone == 1:
            return 0 if h < 0.68 else 1
        if h < 0.24:
            return -1
        if h > 0.76:
            return 1
        return 0

    @staticmethod
    def notes_at_slot(
        style: StyleBlueprint,
        bar_in_cycle: int,
        slot: int,
        chord_degree: int,
        right_height: float,
        section: str,
        head_tilt: float,
        register_zone: int | None = None,
        *,
        bar_idx: int = 0,
        fluidity: float = 0.7,
        expansion: float = 0.4,
        response_degrees: Sequence[int] = (),
    ) -> list[tuple[int, int, float]]:
        """Return list of (midi_note, length_steps, velocity_scale) for this 16th-note slot."""
        if section == 'INTRO' and right_height < 0.20:
            return []

        zone = PhraseSequencer.register_shift(right_height) if register_zone is None else register_zone
        octave_deg = zone * len(style.scale)
        expr_vel = 0.76 + 0.24 * clamp(right_height)
        base_vel = (0.70 if section == 'INTRO' else (0.96 if section in ('CHORUS', 'DROP') else 0.85)) * expr_vel

        # Conversational Response: if the performer recently played a Call gesture, echo its
        # contour transposed by a consonant diatonic 3rd on off-beat answer slots!
        if response_degrees and slot in (2, 6, 10, 14) and section != 'INTRO':
            r_idx = (slot // 4) % len(response_degrees)
            deg = chord_degree + response_degrees[r_idx] + 2 + octave_deg
            midi = max(52, min(88, degree_to_midi(deg, style.base_midi, style.scale)))
            return [(midi, 2, base_vel * 0.78)]

        motif = PhraseSequencer.active_motif(style, bar_in_cycle)
        matching = [n for n in motif if n.step == slot]

        # Generative Motif Evolution across multi-bar cycles (A -> A' -> B -> A''):
        # adds scale-locked passing ornaments & turnaround steps without repeating flatly forever.
        if not matching:
            cycle_num = bar_idx // 4
            if section in ('GROOVE', 'CHORUS', 'DROP') and cycle_num >= 1:
                if bar_in_cycle == 1 and slot == 14 and fluidity >= 0.58:
                    # Smooth upper-neighbor passing tone leading into bar 2.
                    deg = chord_degree + 5 + octave_deg
                    midi = max(52, min(88, degree_to_midi(deg, style.base_midi, style.scale)))
                    return [(midi, 2, base_vel * 0.74)]
                if bar_in_cycle == 3 and slot == 14 and expansion >= 0.52:
                    # Expressive turnaround resolution step into the next chord root.
                    deg = chord_degree + 6 + octave_deg
                    midi = max(52, min(88, degree_to_midi(deg, style.base_midi, style.scale)))
                    return [(midi, 2, base_vel * 0.80)]
            return []

        if section == 'INTRO' and slot >= 8:
            return []

        cycle_num = bar_idx // 4
        out: list[tuple[int, int, float]] = []
        for idx, note_spec in enumerate(matching):
            evo_shift = 0
            if cycle_num % 2 == 1 and idx == 0:
                if bar_in_cycle == 1 and fluidity >= 0.62:
                    evo_shift = 2  # lift phrase answer a consonant diatonic 3rd
                elif bar_in_cycle == 2 and expansion >= 0.60:
                    evo_shift = 4  # open interval leap on B-bar climax
            deg = chord_degree + note_spec.degree_offset + evo_shift + octave_deg
            midi = max(52, min(88, degree_to_midi(deg, style.base_midi, style.scale)))
            vel_scale = base_vel
            out.append((midi, note_spec.length_steps, vel_scale))

            # Head tilt adds a lush parallel harmony voice (+3rd right, +5th left).
            if abs(head_tilt) > 0.28:
                harm_interval = 2 if head_tilt > 0 else 4
                harm_midi = max(55, min(91, degree_to_midi(deg + harm_interval, style.base_midi, style.scale)))
                if harm_midi != midi:
                    out.append((harm_midi, note_spec.length_steps, vel_scale * 0.75))
        return out


def strum_chord_schedule(
    notes: Sequence[int],
    target_frame: int,
    strum_ms: float,
    duration_frames: int,
    velocity: float,
) -> list[tuple[int, float, int, int]]:
    """Return list of (midi_note, velocity, on_frame, off_frame) with human strum timing."""
    step_frames = int(RATE * max(0.0, strum_ms) / 1000.0)
    scheduled = []
    for idx, note in enumerate(notes):
        on_frame = target_frame + idx * step_frames
        v_mod = 1.0 if idx in (0, len(notes) - 1) else 0.90
        scheduled.append((note, clamp(velocity * v_mod, 0.15, 0.92), on_frame, on_frame + duration_frames))
    return scheduled
