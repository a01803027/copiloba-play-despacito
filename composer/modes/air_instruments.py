"""Shared geometric controllers for Air and Ensemble instruments."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

from ..brain import Event, KICK_MIN_GAP_FRAMES, MOVE_HIT_CUSHION_FRAMES, RATE
from ..features import Features, clamp
from ..procedural import degree_to_midi
from .instruments import PRESET_DRUMS_STUDIO, PRESET_ELECTRIC_GUITAR, PRESET_GRAND_PIANO, PRESET_STEEL_GUITAR

AIR_INSTRUMENTS = ('guitar', 'piano', 'drums')
AIR_LABELS = dict(guitar='Guitarra de seis cuerdas', piano='Piano compartido', drums='Bateria vertical')
AIR_PRESETS = dict(guitar=PRESET_STEEL_GUITAR, piano=PRESET_GRAND_PIANO, drums=PRESET_DRUMS_STUDIO)
GUITAR_STRING_HEIGHTS = (0.12, 0.30, 0.48, 0.66, 0.84, 1.02)
GUITAR_HALF_WIDTH = 0.95
DRUM_ZONES = (
    ((49, 'Crash'), (48, 'Tom alto'), (38, 'Tarola')),
    ((51, 'Ride'), (45, 'Tom medio'), (41, 'Tom de piso')),
)
DRUM_PEDALS = ((42, 'Hi-hat'), (36, 'Bombo'))
PITCH_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')


def note_name(midi):
    return f'{PITCH_NAMES[midi % 12]}{midi // 12 - 1}'


@dataclass(frozen=True)
class AirPose:
    timestamp: float
    origin: tuple[float, float]
    scale: tuple[float, float]
    hands: tuple
    feet: tuple
    face_height: float

    @classmethod
    def from_landmarks(cls, points, timestamp, aspect, *, mirror=False):
        if points is None:
            return None

        def point(index):
            x, y, _, confidence = points[index]
            if confidence >= 0.55 and isfinite(x) and isfinite(y):
                return (1 - x if mirror else x), y
            return None

        left, right, hip_l, hip_r = (point(i) for i in (11, 12, 23, 24))
        if any(p is None for p in (left, right, hip_l, hip_r)):
            return None
        cx, cy = ((a + b) * 0.5 for a, b in zip(left, right))
        hx, hy = ((a + b) * 0.5 for a, b in zip(hip_l, hip_r))
        scale = hypot((hx - cx) / aspect, hy - cy)
        if scale < 0.04:
            return None
        sx = scale * aspect
        hands = []
        for wrist, shoulder in zip((point(15), point(16)), (left, right)):
            # Offset from anatomical shoulder plus shoulder position in the shared frame.
            hands.append(None if wrist is None else (
                (wrist[0] - shoulder[0]) / sx + (shoulder[0] - cx) / sx,
                (wrist[1] - cy) / scale,
            ))
        feet = tuple(None if ankle is None else (ankle[1] - hy) / scale
                     for ankle in (point(27), point(28)))
        nose = point(0)
        face = clamp((nose[1] - cy) / scale, -1.10, -0.18) if nose else -0.48
        return cls(timestamp, (cx, cy), (sx, scale), tuple(hands), feet, face)

    def features(self, previous, points):
        heights = [clamp(0.75 - 0.55 * h[1]) if h else 0.0 for h in self.hands]
        speeds = [0.0, 0.0]
        vertical = [0.0, 0.0]
        if previous and 0 < (dt := self.timestamp - previous.timestamp) <= 0.25:
            for i, (hand, old) in enumerate(zip(self.hands, previous.hands)):
                if hand and old:
                    speed = hypot(hand[0] - old[0], hand[1] - old[1]) / dt
                    if speed <= 18.0:
                        speeds[i] = speed
                        vertical[i] = (old[1] - hand[1]) / dt
        hip_x = (points[23][0] + points[24][0]) * 0.5
        shoulder_x = (points[11][0] + points[12][0]) * 0.5
        lean = clamp((shoulder_x - hip_x) / (0.45 * self.scale[0]), -1, 1)
        return Features(tracked=True, energy=clamp(max(speeds) / 5), left_height=heights[0],
                        right_height=heights[1], left_speed=speeds[0], right_speed=speeds[1],
                        left_vy=vertical[0], right_vy=vertical[1], torso_lean=lean)


@dataclass(frozen=True)
class AirSettings:
    piano_width: float = 2.4
    piano_octaves: int = 3
    sensitivity: float = 1.0
    diagnostics: bool = False
    harmonic_magnet: bool = True


@dataclass
class Strike:
    y: float | None = None
    peak: float = 0.0
    zone: int | None = None
    last_hit: float = -10.0
    armed: bool = True

    def update(self, y, dt, now, threshold, *, braking):
        previous, self.y = self.y, y
        if previous is None or dt <= 0:
            return 0.0
        down = (y - previous) / dt
        if down < -0.35 or abs(down) > 18.0:
            self.armed, self.peak = True, 0.0
            return 0.0
        peak = max(self.peak, down)
        impact = (self.peak >= threshold and down <= self.peak * 0.62) if braking else down >= threshold
        self.peak = peak if down > 0.28 else 0.0
        if impact and self.armed and now - self.last_hit >= 0.11:
            self.armed, self.last_hit, self.peak = False, now, 0.0
            return peak
        return 0.0


class AirInstrumentMode:
    def __init__(self, style, instrument='guitar', settings=None, *, bus=None):
        self.style = style
        self.settings = settings or AirSettings()
        self.bus = bus
        self.tick = self.bar_in_cycle = 0
        self.next_frame = None
        self.set_instrument(instrument)
        self.set_style(style)

    @property
    def label(self):
        return AIR_LABELS[self.instrument]

    def set_style(self, style):
        self.style = style
        self._chord_y_anchor = None
        self._select_guitar_chord(1.10)

    def reset_tracking(self):
        self.pose = None
        self.strokes = [Strike(), Strike()]
        self.foot_ground = [None, None]
        self.foot_armed = [True, True]
        self.last_foot_hit = [-10.0, -10.0]
        self.last_string_hit = [-10.0] * 6
        self.string_sides = [0] * 6
        self.last_strummed_strings = (-1, -10.0)
        self.last_pad_hit = ('', -10.0)
        self.last_kick = -KICK_MIN_GAP_FRAMES
        self._chord_y_anchor = None
        self.guitar_vibrato = 0.0
        self.hihat_open = False
        self._hand_held_note = [None, None]

    def set_instrument(self, name):
        if name not in AIR_INSTRUMENTS:
            raise ValueError(f'Instrumento Air desconocido: {name}')
        self.instrument = name
        self.playing_notes = {}
        self.electric = False
        self.presets_dirty = True
        self.reset_tracking()
        return self.label

    def cycle_instrument(self, step=1):
        index = AIR_INSTRUMENTS.index(self.instrument)
        return self.set_instrument(AIR_INSTRUMENTS[(index + step) % len(AIR_INSTRUMENTS)])

    @property
    def output_bus(self):
        return self.bus if self.bus is not None else AIR_INSTRUMENTS.index(self.instrument) + (self.instrument == 'drums')

    def preset_events(self, frame=0):
        self.presets_dirty = False
        preset = PRESET_ELECTRIC_GUITAR if self.instrument == 'guitar' and self.electric else AIR_PRESETS[self.instrument]
        events = [Event(self.output_bus, 4, preset, 0.0, frame)]
        if self.instrument == 'guitar' and self.bus is None:
            events.append(Event(3, 4, PRESET_DRUMS_STUDIO, 0.0, frame))
        return events

    def _select_guitar_chord(self, hand_y):
        scale = self.style.scale
        zones = min(6, len(scale))
        pos = clamp((1.10 - hand_y) / 1.65) * zones
        degree = min(zones - 1, int(pos))
        # Schmitt-trigger hysteresis after initial chord lock prevents wrist tremor flickering.
        if self._chord_y_anchor is not None and hasattr(self, 'chord_degree') and degree != self.chord_degree:
            if abs(hand_y - self._chord_y_anchor) < 0.042:
                return
        self._chord_y_anchor = hand_y
        base = self.style.base_midi - 12
        if base < 40:
            base += 12 * ((51 - base) // 12)
        root = degree_to_midi(degree, base, scale)
        third = degree_to_midi(degree + 2, base, scale) - root
        fifth = degree_to_midi(degree + 4, base, scale) - root
        quality = {(4, 7): '', (3, 7): 'm', (3, 6): 'dim'}.get((third, fifth))
        if quality is None:
            # Custom scales may lack a conventional triad. Use a playable power chord.
            quality, third, fifth = '5', 7, 7
        self.current_chord_name = PITCH_NAMES[root % 12] + quality
        self.chord_degree = degree
        self.guitar_notes = (root, root + fifth, root + 12, root + 12 + third,
                             root + 12 + fifth, root + 24)

    def _note(self, events, note, speed, frame, duration=0):
        events.append(Event(self.output_bus, 0, note, clamp(0.23 + speed * 0.18, 0.27, 0.99), frame))
        if duration:
            self.playing_notes[note] = frame + duration

    def _guitar(self, pose, previous, dt, frame, features, events):
        if self.bus is None:
            electric = abs(features.torso_lean) >= (0.32 if self.electric else 0.45)
            if electric != self.electric:
                self.electric = electric
                preset = PRESET_ELECTRIC_GUITAR if electric else PRESET_STEEL_GUITAR
                events.append(Event(self.output_bus, 4, preset, 0.0, 0))
            for move in features.moves:
                if move.kind in ('FOOT_STEP', 'KNEE_STOMP'):
                    if move.side == 'right' and frame - self.last_kick >= KICK_MIN_GAP_FRAMES:
                        self.last_kick = frame
                        events.append(Event(3, 0, 36, move.intensity, frame))
                    elif move.side == 'left':
                        events.append(Event(3, 0, 42, move.intensity, frame))
        if pose.hands[0] is not None:
            self._select_guitar_chord(pose.hands[0][1])
            prev_l = previous.hands[0] if previous else None
            if prev_l is not None and dt > 0:
                l_vy = (pose.hands[0][1] - prev_l[1]) / dt
                # Fretting-hand micro-oscillation drives authentic string vibrato bend!
                self.guitar_vibrato = 0.65 * self.guitar_vibrato + 0.35 * clamp(l_vy * 0.22, -0.85, 0.85)
            else:
                self.guitar_vibrato *= 0.85
        else:
            self.guitar_vibrato *= 0.80
        hand = pose.hands[1]
        old = previous.hands[1] if previous else None
        if hand is None:
            self.string_sides[:] = [0] * 6
            return
        y = hand[1]
        speed = abs(y - old[1]) / dt if old is not None and dt else 0.0
        # Subtle neck tilt centered at x=0.40 so natural fretting height angles the virtual fretboard.
        neck_tilt = clamp((pose.hands[0][1] - 0.45) * 0.10, -0.045, 0.045) if pose.hands[0] is not None else 0.0
        strum_step = int(clamp(RATE * 0.011 / max(speed, 0.75), 96, 520))
        indices = range(6) if old is None or y >= old[1] else range(5, -1, -1)
        hit_count = 0
        for i in indices:
            height = GUITAR_STRING_HEIGHTS[i] + neck_tilt * (0.40 - hand[0])
            side = 1 if y > height + 0.023 else (-1 if y < height - 0.023 else 0)
            if not side:
                continue
            last_side = self.string_sides[i]
            self.string_sides[i] = side
            if not last_side or side == last_side or old is None or speed < 0.75 / self.settings.sensitivity:
                continue
            fraction = clamp((height - old[1]) / (y - old[1]))
            x = old[0] + fraction * (hand[0] - old[0])
            if abs(x) > GUITAR_HALF_WIDTH or pose.timestamp - self.last_string_hit[i] < 0.075:
                continue
            self.last_string_hit[i] = pose.timestamp
            self.last_strummed_strings = (i, pose.timestamp)
            # Bridge-zone palm mute or deep squat shortens string decay crisply.
            palm_mute = features.squat_depth >= 0.30 or (0.76 <= abs(x) <= GUITAR_HALF_WIDTH)
            self._note(events, self.guitar_notes[i], speed, frame + hit_count * strum_step,
                       int(RATE * (0.28 if palm_mute else 1.15)))
            hit_count += 1

    def piano_key(self, x):
        keys = self.settings.piano_octaves * 12
        return 60 - (self.settings.piano_octaves // 2) * 12 + min(
            keys, int(clamp(x / self.settings.piano_width + 0.5) * (keys + 1)))

    def piano_key_expressive(self, x, y):
        """Harmonic-magnet keybed: lower plane gently magnetizes near-miss keys into active scale;
        raising hands into the upper row (`y < -0.04`) plays full chromatic accidentals."""
        keys = self.settings.piano_octaves * 12
        base_c = 60 - (self.settings.piano_octaves // 2) * 12
        pos = clamp(x / self.settings.piano_width + 0.5) * (keys + 1)
        idx = min(keys, int(pos))
        midi = base_c + idx
        if not self.settings.harmonic_magnet or y < -0.04:
            return midi
        scale_pcs = {(self.style.base_midi + s) % 12 for s in self.style.scale}
        if (midi % 12) in scale_pcs:
            return midi
        frac = pos - idx
        # Gently pull borderline hits toward the nearest in-scale neighbor.
        if frac >= 0.5 and ((midi + 1) % 12) in scale_pcs and idx + 1 <= keys:
            return midi + 1
        if ((midi - 1) % 12) in scale_pcs and idx - 1 >= 0:
            return midi - 1
        return midi

    def _piano(self, pose, dt, frame, features, events):
        for side, hand in enumerate(pose.hands):
            if hand is None:
                self.strokes[side] = Strike()
                self._hand_held_note[side] = None
                continue
            held = self._hand_held_note[side]
            if held is not None:
                h_note, strike_y = held
                if h_note in self.playing_notes and hand[1] >= strike_y + 0.16:
                    # Pressing deeper into the invisible keybed sustains the note smoothly until lifted!
                    self.playing_notes[h_note] = max(self.playing_notes[h_note], frame + int(RATE * 0.18))
                elif hand[1] < strike_y - 0.04:
                    self._hand_held_note[side] = None
            speed = self.strokes[side].update(hand[1], dt, pose.timestamp, 0.95 / self.settings.sensitivity,
                                               braking=False)
            if speed and abs(hand[0]) <= self.settings.piano_width * 0.5:
                note = self.piano_key_expressive(hand[0], hand[1])
                duration = int(RATE * (2.6 if features.squat_depth >= 0.22 else 0.55))
                self._note(events, note, speed, frame, duration)
                self._hand_held_note[side] = (note, hand[1])

    @staticmethod
    def drum_zone(y, face, previous):
        high, low = face * 0.48, 0.30
        if previous is not None:
            high += 0.055 if previous == 0 else -0.055
            low += 0.055 if previous != 2 else -0.055
        return 0 if y < high else (1 if y < low else 2)

    def _drums(self, pose, dt, frame, events):
        for side, hand in enumerate(pose.hands):
            if hand is None:
                self.strokes[side] = Strike()
                continue
            stroke = self.strokes[side]
            stroke.zone = self.drum_zone(hand[1], pose.face_height, stroke.zone)
            speed = stroke.update(hand[1], dt, pose.timestamp, 1.05 / self.settings.sensitivity, braking=True)
            if speed:
                note, label = DRUM_ZONES[side][stroke.zone]
                self._note(events, note, speed, frame)
                self.last_pad_hit = (label, pose.timestamp)
        self.hihat_open = False
        for side, position in enumerate(pose.feet):
            if position is None or not dt or self.foot_ground[side] is None:
                self.foot_ground[side] = position
                self.foot_armed[side] = True
                continue
            ground = self.foot_ground[side]
            lift = ground - position
            if side == 0 and lift >= 0.14:
                self.hihat_open = True
            if lift < 0.045:
                self.foot_ground[side] = max(position, ground - dt * 0.10)
                self.foot_armed[side] = True
            gap = KICK_MIN_GAP_FRAMES / RATE if side == 1 else 0.12
            if lift >= 0.12 / self.settings.sensitivity and self.foot_armed[side] and pose.timestamp - self.last_foot_hit[side] >= gap:
                note, label = DRUM_PEDALS[side]
                self._note(events, note, lift / 0.055, frame)
                self.foot_armed[side], self.last_foot_hit[side] = False, pose.timestamp
                self.last_pad_hit = (label, pose.timestamp)

    def update(self, features, frame, seconds, bpm, lookahead=2400, *, pose=None):
        events = self.preset_events() if self.presets_dirty else []
        # A new strike of the same MIDI key extends the hold. Emit releases
        # only when due so an old queued release cannot cut off the new hit.
        for note, end in tuple(self.playing_notes.items()):
            if end <= frame:
                events.append(Event(self.output_bus, 1, note, 0.0, 0))
                del self.playing_notes[note]
        if self.next_frame is None:
            self.next_frame = frame + 512
        interval = RATE * 15.0 / clamp(bpm, 60.0, 200.0)
        while self.next_frame <= frame + lookahead:
            self.bar_in_cycle = (self.tick // 16) % 4
            self.tick += 1
            self.next_frame += interval

        if pose is None or not features.tracked:
            if self.pose is not None:
                self.reset_tracking()
            return events
        previous = self.pose
        if previous is not None and pose.timestamp <= previous.timestamp:
            return events
        dt = pose.timestamp - previous.timestamp if previous else 0.0
        if dt > 0.20:
            self.reset_tracking()
            previous, dt = None, 0.0
        self.pose = pose
        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        if self.instrument == 'guitar':
            self._guitar(pose, previous, dt, hit_frame, features, events)
        elif self.instrument == 'piano':
            self._piano(pose, dt, hit_frame, features, events)
        else:
            self._drums(pose, dt, hit_frame, events)
        return events

    def controls(self, features, bpm):
        bend = clamp(features.torso_lean * 1.6 + self.guitar_vibrato, -1.8, 2.0) if self.instrument == 'guitar' else 0.0
        squat_warm = 1.0 - 0.52 * features.squat_depth
        air_cut = clamp(12500.0 * squat_warm, 1400.0, 14000.0)
        pan_lead = clamp(features.lateral_balance * 0.35 + features.head_tilt * 0.25, -0.55, 0.55)
        rev_exp = 0.08 * features.expansion
        return dict(bpm=bpm, energy=max(0.35, features.energy), cutoff=[air_cut, air_cut, 12500.0, 13500.0],
                    gain=[0.87, 0.85, 0.78, 0.89], reverb=[0.11 + rev_exp, 0.16 + rev_exp, 0.05, 0.06],
                    bend=[bend, 0.0, 0.0, 0.0], pan=[pan_lead * 0.5, pan_lead, 0.0, 0.0],
                    delay_send=clamp(0.08 + 0.18 * abs(features.head_tilt), 0.0, 0.45),
                    resonance=clamp(0.75 + 0.35 * features.squat_depth, 0.70, 1.45), sidechain=0.0)


def demo_landmarks(seconds, center=0.5, phase=0.0, *, scale=0.25):
    """Synthetic landmark motion for camera-free audition of the same controllers."""
    from math import sin, tau
    beat = seconds * 1.8
    pose = [(center, 0.5, 0.0, 0.0)] * 33
    wrist_left = 0.18 + 0.65 * sin(tau * beat + phase)
    wrist_right = 0.48 + 0.78 * sin(tau * beat + phase + 0.6)
    for joint, dx, dy in (
        (0, 0.0, -0.50), (11, 0.27, 0.0), (12, -0.27, 0.0),
        (23, 0.20, 1.0), (24, -0.20, 1.0),
        (15, 0.52 + 0.35 * sin(beat), wrist_left),
        (16, -0.40 + 0.30 * sin(beat), wrist_right),
        (27, 0.20, 2.05 - 0.18 * max(0.0, sin(tau * beat * 0.5))),
        (28, -0.20, 2.05 - 0.19 * max(0.0, sin(tau * beat * 0.5 + 3.1))),
    ):
        pose[joint] = (center + dx * scale, 0.37 + dy * scale, 0.0, 1.0)
    return pose
