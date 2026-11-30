"""Mode B — Physical 'Air Instrument' Hero Mode (`guitar`, `piano`, `drums`).

Turns the player's body into a 1-to-1 physical instrument with interactive HUD zones:
  1. `guitar` (6-String Air Guitar):
     - Left Hand height selects 1 of 6 rich diatonic guitar chords along the virtual neck (`I..vi`).
     - Right Hand physically strums UP or DOWN across 6 virtual strings (`height 0.26..0.66`),
       firing each string sequentially at exact hand speed (or fingerpicking single strings)!
     - Torso lean bends lead strings & boosts electric tube crunch; feet play stomp-box Kick & Hat!
  2. `piano` (Concert Grand Air Piano):
     - Studio Grand Piano (`Preset 18`) across Left-Hand Bass/Chord shells + Right-Hand 2-octave arc;
       downward key flicks drive wooden hammer velocity, and Squat (`squat_depth`) holds the Sustain Pedal!
  3. `drums` (Spatial Air Drum & Percussion Kit):
     - 6 spatial drum pads around the body (`Crash`, `Ride Bell`, `Hi-Hat`, `Snare`, `High/Mid Tom`, `Floor Tom`)
       + `Right Foot = Kick`, `Left Foot = Handclap/Rimshot`!
"""
from __future__ import annotations

from ..brain import Event, KICK_MIN_GAP_FRAMES, MOVE_HIT_CUSHION_FRAMES, RATE
from ..features import Features, clamp
from ..procedural import degree_to_midi
from ..styles import ChordSpec, StyleBlueprint
from .instruments import (
    PRESET_CHRISTMAS_BELLS,
    PRESET_DRUMS_STUDIO,
    PRESET_ELECTRIC_BASS,
    PRESET_ELECTRIC_GUITAR,
    PRESET_GRAND_PIANO,
    PRESET_STEEL_GUITAR,
)

AIR_INSTRUMENTS: tuple[str, ...] = ('guitar', 'piano', 'drums')
AIR_LABELS: dict[str, str] = {
    'guitar': '6-String Air Guitar (Fret Left + Strum Right)',
    'piano': 'Concert Grand Air Piano (2-Hand Keys + Squat Sustain)',
    'drums': 'Spatial Air Drum Kit (6 Pads + 2 Foot Pedals)',
}

# 6 virtual horizontal guitar string heights in normalized `right_height` space (low E -> high e).
GUITAR_STRING_HEIGHTS: tuple[float, ...] = (0.64, 0.57, 0.50, 0.43, 0.36, 0.29)


class AirInstrumentMode:
    """1-to-1 physical Air Guitar, Air Grand Piano, and Spatial Air Drum Kit engine."""

    def __init__(self, style: StyleBlueprint, instrument: str = 'guitar'):
        self.style = style
        choice = (instrument or 'guitar').strip().lower()
        self.instrument = choice if choice in AIR_INSTRUMENTS else 'guitar'
        self.presets_dirty = True

        self._prev_rh: float | None = None
        self._prev_lh: float | None = None
        self._last_string_hit: list[float] = [-1e9] * 6
        self._piano_armed = [True, True]
        self._last_piano_hit = [-1e9, -1e9]
        self._drum_armed = [True, True]
        self._last_drum_hit = [-1e9, -1e9]
        self._last_leg_hit = [-1e9, -1e9]
        self._last_kick_frame = -RATE

        self.tick = 0
        self.next_frame: float | None = None
        self.bar_in_cycle = 0
        self.current_chord_name = style.progression[0].name
        self.chord_degree = style.progression[0].degree
        self.electric_lead_engaged = False
        self.last_strummed_strings: tuple[int, float] = (-1, -1e9)  # (string_idx, timestamp) for HUD ripple!
        self.last_pad_hit: tuple[str, float] = ('', -1e9)

    @property
    def label(self) -> str:
        if self.instrument == 'guitar' and self.electric_lead_engaged:
            return 'Electric Tube Air Guitar (Rock Crunch!)'
        return AIR_LABELS[self.instrument]

    def set_style(self, style: StyleBlueprint) -> None:
        self.style = style
        self.current_chord_name = style.progression[0].name
        self.chord_degree = style.progression[0].degree

    def set_instrument(self, name: str) -> str:
        choice = (name or 'guitar').strip().lower()
        if choice not in AIR_INSTRUMENTS:
            raise ValueError(f'Unknown air instrument {name!r}; choose from {AIR_INSTRUMENTS}')
        self.instrument = choice
        self.presets_dirty = True
        self._prev_rh = None
        return self.label

    def cycle_instrument(self, step: int = 1) -> str:
        idx = AIR_INSTRUMENTS.index(self.instrument)
        return self.set_instrument(AIR_INSTRUMENTS[(idx + step) % len(AIR_INSTRUMENTS)])

    def preset_events(self, frame: int = 0, christmas_override: bool = False) -> list[Event]:
        self.presets_dirty = False
        if self.instrument == 'guitar':
            gtr_p = PRESET_ELECTRIC_GUITAR if self.electric_lead_engaged else PRESET_STEEL_GUITAR
            lead_p = PRESET_CHRISTMAS_BELLS if christmas_override else PRESET_ELECTRIC_GUITAR
            return [
                Event(0, 4, gtr_p, 0.0, frame),
                Event(1, 4, lead_p, 0.0, frame),
                Event(2, 4, PRESET_ELECTRIC_BASS, 0.0, frame),
                Event(3, 4, PRESET_DRUMS_STUDIO, 0.0, frame),
            ]
        if self.instrument == 'piano':
            rh_p = PRESET_CHRISTMAS_BELLS if christmas_override else PRESET_GRAND_PIANO
            return [
                Event(0, 4, PRESET_GRAND_PIANO, 0.0, frame),
                Event(1, 4, rh_p, 0.0, frame),
                Event(2, 4, PRESET_ELECTRIC_BASS, 0.0, frame),
                Event(3, 4, PRESET_DRUMS_STUDIO, 0.0, frame),
            ]
        # 'drums': All 4 buses armed with Studio Acoustic Drum & Percussion Kit!
        return [Event(l, 4, PRESET_DRUMS_STUDIO, 0.0, frame) for l in range(4)]

    def _guitar_neck_chord(self, left_height: float) -> tuple[ChordSpec, tuple[int, ...]]:
        """Map Left-Hand neck height (`0..1`) to 6 idiomatic open/barre guitar voicings in the active key."""
        p = self.style
        neck_chords = list(p.progression) + [p.bright_chord, p.tension_chord]
        idx = min(len(neck_chords) - 1, int(clamp(left_height) * len(neck_chords)))
        spec = neck_chords[idx]
        root_base = max(40, p.base_midi - 12)
        # 6-string guitar voicing: Root, 5th, Octave, 10th (3rd), 12th (5th), Upper Root/9th!
        offsets = (0, 4, 7, 9, 11, 14)
        notes = tuple(
            max(40, min(86, degree_to_midi(spec.degree + off, root_base, p.scale)))
            for off in offsets
        )
        return spec, notes

    def _update_guitar(self, features: Features, frame: int, seconds: float, events: list[Event]) -> None:
        # Lean torso significantly (> 0.42) or high energy engages Electric Tube Guitar crunch!
        want_electric = abs(features.torso_lean) >= 0.42 or features.energy >= 0.72
        if want_electric != self.electric_lead_engaged:
            self.electric_lead_engaged = want_electric
            events.append(Event(0, 4, PRESET_ELECTRIC_GUITAR if want_electric else PRESET_STEEL_GUITAR, 0.0, frame))

        chord_spec, six_strings = self._guitar_neck_chord(features.left_height)
        self.current_chord_name = chord_spec.name
        self.chord_degree = chord_spec.degree

        rh = features.right_height
        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        if self._prev_rh is not None:
            lo_h, hi_h = min(self._prev_rh, rh), max(self._prev_rh, rh)
            crossed: list[int] = []
            if abs(rh - self._prev_rh) >= 0.018 and features.right_speed >= 0.85:
                for s_idx, s_h in enumerate(GUITAR_STRING_HEIGHTS):
                    if lo_h <= s_h <= hi_h and (seconds - self._last_string_hit[s_idx]) >= 0.065:
                        crossed.append(s_idx)

            if crossed:
                # Preserve exact physical strum direction: downward hand (`rh < _prev_rh`) plays string 0 -> 5!
                if rh > self._prev_rh:
                    crossed.reverse()
                vel = clamp(0.42 + features.right_speed / 5.8, 0.40, 0.96)
                spacing_frames = int(RATE * clamp(0.022 - 0.0025 * features.right_speed, 0.008, 0.022))
                dur = int(RATE * (1.35 if features.squat_depth < 0.30 else 0.35))  # Squat = funky palm-mute!
                for order_i, s_idx in enumerate(crossed):
                    self._last_string_hit[s_idx] = seconds
                    on_f = hit_frame + order_i * spacing_frames
                    midi = six_strings[s_idx]
                    events.extend((
                        Event(0, 0, midi, vel, on_f),
                        Event(0, 1, midi, 0.0, on_f + dur),
                    ))
                self.last_strummed_strings = (crossed[-1], seconds)
                # Bass string 0 simultaneously reinforces warm root on electric bass bus on strong down-strums!
                if 0 in crossed and vel >= 0.68:
                    sub_midi = max(28, six_strings[0] - 12)
                    events.extend((
                        Event(2, 0, sub_midi, vel * 0.72, hit_frame),
                        Event(2, 1, sub_midi, 0.0, hit_frame + int(RATE * 0.55)),
                    ))
        self._prev_rh = rh

        # Foot stomp-box pedals (`Right Foot = Kick`, `Left Foot = Tambourine/Hi-Hat`)!
        for mv in features.moves:
            if mv.kind in ('FOOT_STEP', 'KNEE_STOMP'):
                if mv.side == 'right' and abs(hit_frame - self._last_kick_frame) >= KICK_MIN_GAP_FRAMES:
                    self._last_kick_frame = hit_frame
                    events.append(Event(3, 0, 36, 0.82 if mv.kind == 'KNEE_STOMP' else 0.62, hit_frame))
                elif mv.side == 'left':
                    events.append(Event(3, 0, 42, 0.58, hit_frame))

    def _update_piano(self, features: Features, frame: int, seconds: float, events: list[Event]) -> None:
        p = self.style
        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        # Squat acts as the Grand Piano Damper Sustain Pedal!
        sustain_s = 2.60 if features.squat_depth >= 0.22 else 0.58
        dur = int(RATE * sustain_s)

        # Left Hand (`limb 0`): Rich Grand Piano bass octave + 5th shell in lower register.
        prog = p.progression
        c_idx = min(len(prog) - 1, int(clamp(features.left_height) * len(prog)))
        chord_spec = prog[c_idx]
        self.current_chord_name = chord_spec.name
        self.chord_degree = chord_spec.degree

        for idx, h_val, spd, vy in (
            (0, features.left_height, features.left_speed, features.left_vy),
            (1, features.right_height, features.right_speed, features.right_vy),
        ):
            if not self._piano_armed[idx] and (vy >= 0.15 or spd < 1.1 or (seconds - self._last_piano_hit[idx]) >= 0.24):
                self._piano_armed[idx] = True

            key_strike = vy <= -1.15 and spd >= 1.65
            if key_strike and self._piano_armed[idx] and (seconds - self._last_piano_hit[idx]) >= 0.12:
                self._piano_armed[idx] = False
                self._last_piano_hit[idx] = seconds
                vel = clamp(0.36 + spd / 5.5, 0.35, 0.98)
                if idx == 0:
                    bass_root = max(36, min(58, degree_to_midi(chord_spec.degree, max(36, p.base_midi - 12), p.scale)))
                    fifth = bass_root + 7
                    events.extend((
                        Event(0, 0, bass_root, vel * 0.88, hit_frame),
                        Event(0, 1, bass_root, 0.0, hit_frame + dur),
                        Event(0, 0, fifth, vel * 0.76, hit_frame + 320),
                        Event(0, 1, fifth, 0.0, hit_frame + dur),
                    ))
                else:
                    # Right Hand plays 2-octave Grand Piano melody mapped across height + lateral reach!
                    deg = int(round(clamp(0.65 * h_val + 0.35 * (0.5 + 0.5 * features.lateral_balance)) * 14.0))
                    midi = max(55, min(93, degree_to_midi(chord_spec.degree + deg, max(60, p.base_midi + 12), p.scale)))
                    events.extend((
                        Event(1, 0, midi, vel, hit_frame),
                        Event(1, 1, midi, 0.0, hit_frame + dur),
                    ))

    def _update_drums(self, features: Features, frame: int, seconds: float, events: list[Event]) -> None:
        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        self.current_chord_name = 'DRUM KIT'

        # Spatial 6-Pad Upper Kit: height + lateral balance selects Crash, Ride, Hi-Hat, Snare, Toms!
        for idx, side_name, h_val, spd, vy in (
            (0, 'left', features.left_height, features.left_speed, features.left_vy),
            (1, 'right', features.right_height, features.right_speed, features.right_vy),
        ):
            if not self._drum_armed[idx] and (vy >= 0.20 or spd < 1.3 or (seconds - self._last_drum_hit[idx]) >= 0.22):
                self._drum_armed[idx] = True

            punch_mv = next(
                (m for m in features.moves if m.kind in ('HARD_PUNCH', 'LIGHT_PUNCH') and m.side == side_name),
                None,
            )
            stick_strike = (vy <= -1.45 and spd >= 2.05) or (punch_mv is not None)
            if stick_strike and self._drum_armed[idx] and (seconds - self._last_drum_hit[idx]) >= 0.11:
                self._drum_armed[idx] = False
                self._last_drum_hit[idx] = seconds
                vel = punch_mv.intensity if punch_mv is not None else clamp(0.42 + spd / 6.0, 0.40, 0.98)
                if idx == 0:  # Left Stick: Crash (high) | Hi-Hat (mid-high) | Snare (low-mid)
                    note, pad_name = (49, 'CRASH') if h_val >= 0.74 else ((46, 'OPEN HAT') if h_val >= 0.54 else (38, 'SNARE'))
                else:         # Right Stick: Ride Bell (high) | High Tom (mid) | Floor Tom (low)
                    note, pad_name = (51, 'RIDE BELL') if h_val >= 0.74 else ((48, 'HIGH TOM') if h_val >= 0.48 else (41, 'FLOOR TOM'))
                events.append(Event(idx, 0, note, vel, hit_frame))
                self.last_pad_hit = (pad_name, seconds)

        # Foot Pedals: Right Leg = Kick (36), Left Leg = Handclap / Hi-Hat Chick (39 / 42)!
        for mv in features.moves:
            if mv.kind in ('FOOT_STEP', 'KNEE_STOMP', 'JUMP_HIT'):
                vel = 0.95 if mv.kind in ('KNEE_STOMP', 'JUMP_HIT') else 0.72
                if mv.side in ('right', 'both') and abs(hit_frame - self._last_kick_frame) >= KICK_MIN_GAP_FRAMES:
                    self._last_kick_frame = hit_frame
                    events.append(Event(3, 0, 36, vel, hit_frame))
                    self.last_pad_hit = ('KICK', seconds)
                elif mv.side == 'left':
                    events.append(Event(2, 0, 39 if mv.kind == 'KNEE_STOMP' else 42, vel, hit_frame))
                    self.last_pad_hit = ('CLAP/HAT', seconds)

    def update(
        self,
        features: Features,
        frame: int,
        seconds: float,
        bpm: float,
        christmas_active: bool = False,
        lookahead: int = 2400,
    ) -> list[Event]:
        events: list[Event] = []
        if self.presets_dirty:
            events.extend(self.preset_events(0, christmas_override=christmas_active))

        if self.next_frame is None:
            self.next_frame = frame + 512
        interval = RATE * 15.0 / max(60.0, min(200.0, bpm))
        while self.next_frame <= frame + lookahead:
            self.bar_in_cycle = (self.tick // 16) % 4
            self.tick += 1
            self.next_frame += interval

        if not features.tracked or features.arms_crossed or features.body_frozen:
            self._prev_rh = None
            return events

        if self.instrument == 'guitar':
            self._update_guitar(features, frame, seconds, events)
        elif self.instrument == 'piano':
            self._update_piano(features, frame, seconds, events)
        else:
            self._update_drums(features, frame, seconds, events)
        return events

    def controls(self, features: Features, bpm: float) -> dict:
        if not features.tracked:
            return {
                'bpm': bpm, 'energy': 0.0,
                'cutoff': [900.0, 900.0, 900.0, 2500.0],
                'reverb': [0.25, 0.25, 0.04, 0.03],
                'gain': [0.0, 0.0, 0.0, 0.0],
                'bend': [0.0, 0.0, 0.0, 0.0],
                'pan': [0.0, 0.0, 0.0, 0.0],
                'delay_send': 0.15, 'resonance': 0.80, 'sidechain': 0.0,
            }
        choke = features.arms_crossed or features.body_frozen
        g_mult = 0.05 if choke else 1.0
        # Torso lean bends guitar strings up to +2 semitones like a real blues/rock string bend!
        gtr_bend = clamp(features.torso_lean * 1.6, -1.5, 2.0) if self.instrument == 'guitar' else 0.0
        sustain_rev = 0.42 if (self.instrument == 'piano' and features.squat_depth >= 0.22) else 0.24
        return {
            'bpm': bpm,
            'energy': max(0.45, features.energy),
            'cutoff': [9800.0, 10800.0, 2600.0, 10200.0],
            'reverb': [sustain_rev, sustain_rev, 0.04, 0.06 if self.instrument == 'drums' else 0.03],
            'gain': [0.95 * g_mult, 0.95 * g_mult, 0.85 * g_mult, 0.92 * g_mult],
            'bend': [gtr_bend, gtr_bend, 0.0, 0.0],
            'pan': [-0.22 if self.instrument == 'piano' else 0.0, 0.22 if self.instrument == 'piano' else 0.0, 0.0, 0.0],
            'delay_send': 0.26 if (self.instrument == 'guitar' and self.electric_lead_engaged) else 0.14,
            'resonance': 0.85,
            'sidechain': 0.0,
        }
