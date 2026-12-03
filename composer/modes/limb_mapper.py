"""Mode A — Harmonically Unified, High-Sensitivity 4-Limb Band (`limb_mapper.py`).

Designed from real live diagnostic telemetry so all 4 limbs (`L_ARM=0, R_ARM=1, L_LEG=2, R_LEG=3`)
sound lush, sensitive, and effortlessly musical together:
  - ZERO idle automatic drum spam: drums only hit when you actually move/step/stomp!
  - High-sensitivity 8-zone harmonic gliding: gentle arm motion (`speed >= 0.55`) smoothly plays
    arpeggios & sustained chords without needing violent jabs.
  - Shared Extended Harmony Engine: Left Arm plays warm 4-voice sustained chords, Right Arm plays
    consonant chord-pentatonic melodies + automatic 3rd/6th duet harmony, Left Leg anchors deep
    sustained Bass Root/5th, and Right Leg drives punchy Studio Kick + Snare/Hat!
"""
from __future__ import annotations

import math
from ..arrangement import strum_chord_schedule
from ..brain import Event, MOVE_HIT_CUSHION_FRAMES, RATE
from ..features import Features, clamp
from ..procedural import degree_to_midi, voice_lead
from ..styles import ChordSpec, StyleBlueprint
from .instruments import INSTRUMENTS, INSTRUMENT_ORDER, LIMB_RIGS, InstrumentSpec, parse_limb_assignment

# Consonant chord-pentatonic scale degree offsets (eliminates harsh half-step b9 rubs against chords!).
_CONSONANT_MELODY_DEGREES: tuple[int, ...] = (0, 2, 4, 6, 7, 9, 11, 14)
_DIRECT_HOLD_SECONDS = {'piano': 0.95, 'guitar': 1.2, 'synth': 0.55}
_ARM_DRUM_ZONES = ((38, 48, 49), (42, 45, 51))  # Low to high strike starts


class ArmStroke:
    """Measure a 2D wrist excursion, retaining its origin through short occlusions."""

    def __init__(self):
        self.anchor = self.previous = self.direction = None
        self.return_direction = None
        self.return_seen = -1.0
        self.seen = -1.0
        self.furthest = 0.0

    def update(self, hand, timestamp):
        if hand is None:
            return None
        dt = timestamp - self.seen
        self.seen = timestamp
        previous, self.previous = self.previous, hand
        if previous is None or not 0 < dt <= 0.14:
            self.anchor, self.direction, self.return_direction = hand, None, None
            return None
        dx, dy = hand[0] - self.anchor[0], hand[1] - self.anchor[1]
        if self.direction is not None:
            along = dx * self.direction[0] + dy * self.direction[1]
            self.furthest = max(along, self.furthest)
            if self.furthest - along >= 0.085:
                self.return_direction = self.direction
                self.return_seen = timestamp
                self.anchor, self.direction = hand, None
            return None
        if self.return_direction is not None:
            # Follow the rest of the return stroke so a small repeated tap has its full travel.
            if timestamp - self.return_seen > 0.15:
                self.return_direction = None
            elif dx * self.return_direction[0] + dy * self.return_direction[1] < -0.01:
                self.return_seen = timestamp
                self.anchor = hand
                return None
        travel = math.hypot(dx, dy)
        speed = math.dist(previous, hand) / dt
        if travel >= 0.135 and speed >= 0.58:
            self.direction = (dx / travel, dy / travel)
            self.return_direction = None
            self.furthest = travel
            return clamp(0.75 - 0.55 * self.anchor[1]), speed
        return None


class LimbMapperMode:
    """High-sensitivity, harmonically locked 4-limb band rig."""

    def __init__(self, style: StyleBlueprint, limb_spec: str | None = None):
        self.style = style
        self.rig_index = 0
        self.limb_keys: list[str] = list(parse_limb_assignment(limb_spec) if limb_spec else LIMB_RIGS[0].limbs)
        self.presets_dirty = True
        self.direct = False
        self._direct_releases = {}
        self.reset_direct_gestures()

        self._prev_zone: list[int] = [-1, -1]
        self._zone_anchor: list[float | None] = [None, None]
        self._active_arm_note: list[int] = [-1, -1]
        self._arm_rearmed = [True, True]
        self._last_arm_hit = [-1e9, -1e9]
        self._leg_armed = [True, True]
        self._last_leg_hit = [-1e9, -1e9]
        self._last_kick_frame = -RATE
        self._prev_chord_notes: tuple[int, ...] = ()

        self.tick = 0
        self.next_frame: float | None = None
        self.bar_in_cycle = 0
        self.chord_degree = style.progression[0].degree
        self.current_chord: ChordSpec = style.progression[0]
        self.current_chord_name = self.current_chord.name

    def reset_direct_gestures(self):
        self._arm_strokes = [ArmStroke(), ArmStroke()]
        self._foot_planted = [False, False]
        self._last_pose_time = None

    def reset_direct_limbs(self, limbs):
        for limb in limbs:
            if limb < 2:
                self._arm_strokes[limb] = ArmStroke()
            else:
                self._foot_planted[limb - 2] = False
        self._direct_releases = {key: due for key, due in self._direct_releases.items()
                                 if key[0] not in limbs}

    def direct_events(self, features, frame, pose):
        """One articulated note per deliberate touchscreen-assigned limb gesture."""
        events = self.preset_events() if self.presets_dirty else []
        for key, due in tuple(self._direct_releases.items()):
            if due <= frame:
                limb, note = key
                events.append(Event(limb, 1, note, 0.0, 0))
                del self._direct_releases[key]
        if pose is None or not features.tracked:
            self.reset_direct_gestures()
            return events
        if pose.timestamp == self._last_pose_time:
            return events
        if self._last_pose_time is not None and pose.timestamp - self._last_pose_time > 0.20:
            self.reset_direct_gestures()
        self._last_pose_time = pose.timestamp
        strikes = []
        for i, hand in enumerate(pose.hands):
            strike = self._arm_strokes[i].update(hand, pose.timestamp)
            if strike is not None:
                height, speed = strike
                strikes.append((i, height, speed))

        for i, (lift, speed) in enumerate(((features.left_leg_lift, features.left_leg_speed),
                                           (features.right_leg_lift, features.right_leg_speed))):
            if not features.legs_visible:
                self._foot_planted[i] = False
            elif lift <= 0.06:
                self._foot_planted[i] = True
            elif self._foot_planted[i] and lift >= 0.14:
                strikes.append((2 + i, lift, speed))
                self._foot_planted[i] = False

        hit = frame + MOVE_HIT_CUSHION_FRAMES
        for limb, height, speed in strikes:
            spec = INSTRUMENTS[self.limb_keys[limb]]
            if spec.role == 'drums':
                if limb < 2:
                    zone = min(2, int(height * 3))
                    note = _ARM_DRUM_ZONES[limb][zone]
                else:
                    note = 41 if limb == 2 else 36
            else:
                index = min(7, int(clamp(height) * 8))
                note = degree_to_midi(_CONSONANT_MELODY_DEGREES[index], spec.base_octave_midi, self.style.scale)
            events.append(Event(limb, 0, note, clamp(0.45 + 0.09 * speed, 0.5, 0.90), hit))
            hold = _DIRECT_HOLD_SECONDS.get(spec.role)
            if hold is not None:
                self._direct_releases[limb, note] = hit + int(hold * RATE)
        return events

    @property
    def summary_label(self) -> str:
        s = [INSTRUMENTS[k].short_label for k in self.limb_keys]
        return f'L:{s[0]} | R:{s[1]} | LL:{s[2]} | RL:{s[3]}'

    def set_style(self, style: StyleBlueprint) -> None:
        self.style = style
        self.current_chord = style.progression[0]
        self.chord_degree = self.current_chord.degree
        self.current_chord_name = self.current_chord.name
        self._prev_chord_notes = ()

    def cycle_rig(self, step: int = 1) -> str:
        self.rig_index = (self.rig_index + step) % len(LIMB_RIGS)
        rig = LIMB_RIGS[self.rig_index]
        self.limb_keys = list(rig.limbs)
        self.presets_dirty = True
        return f'{rig.label} ({self.summary_label})'

    def cycle_single_limb(self, limb_idx: int, step: int = 1) -> str:
        cur = self.limb_keys[limb_idx]
        idx = INSTRUMENT_ORDER.index(cur) if cur in INSTRUMENT_ORDER else 0
        nxt = INSTRUMENT_ORDER[(idx + step) % len(INSTRUMENT_ORDER)]
        self.limb_keys[limb_idx] = nxt
        self.presets_dirty = True
        limb_names = ('Brazo Izq', 'Brazo Der', 'Pierna Izq', 'Pierna Der')
        return f'{limb_names[limb_idx]} -> {INSTRUMENTS[nxt].label}'

    def preset_events(self, frame: int = 0) -> list[Event]:
        evs: list[Event] = []
        for limb_idx, key in enumerate(self.limb_keys):
            spec = INSTRUMENTS[key]
            pid = spec.preset_id
            evs.append(Event(limb_idx, 4, pid, 0.0, frame))
        self.presets_dirty = False
        return evs

    def _select_shared_chord(self, left_height: float, torso_lean: float) -> ChordSpec:
        p = self.style
        if torso_lean <= -0.26:
            chosen = p.progression[min(1, len(p.progression) - 1)]
        elif torso_lean >= 0.26:
            chosen = p.bright_chord
        else:
            prog = p.progression
            c_idx = min(len(prog) - 1, int(clamp(left_height) * len(prog)))
            chosen = prog[c_idx]
        self.current_chord = chosen
        self.chord_degree = chosen.degree
        self.current_chord_name = chosen.name
        return chosen

    def _emit_limb_hit(
        self,
        events: list[Event],
        *,
        limb_idx: int,
        spec: InstrumentSpec,
        height_0_1: float,
        velocity: float,
        hit_frame: int,
        features: Features,
    ) -> None:
        p = self.style
        vel = clamp(velocity, 0.40, 0.98)

        if spec.role == 'drums':
            if limb_idx == 3:  # Right Leg -> Heavy Studio Kick (+ Crisp Hat on lively steps, + Snare on hard stomps!)
                if abs(hit_frame - self._last_kick_frame) >= int(RATE * 0.04):
                    self._last_kick_frame = hit_frame
                    events.append(Event(limb_idx, 0, 36, max(0.76, vel), hit_frame))
                    if vel >= 0.86:
                        events.append(Event(limb_idx, 0, 38, vel * 0.85, hit_frame))
                    else:
                        events.append(Event(limb_idx, 0, 42, vel * 0.68, hit_frame))
            elif limb_idx == 2:  # Left Leg -> Punchy Snare + Clap on stomp, Crisp Open/Closed Hat on step
                note = 38 if vel >= 0.70 else 42
                events.append(Event(limb_idx, 0, note, max(0.68, vel), hit_frame))
                if vel >= 0.82:
                    events.append(Event(limb_idx, 0, 39, vel * 0.78, hit_frame))
            elif limb_idx == 0:
                note = 49 if height_0_1 >= 0.74 else (45 if height_0_1 >= 0.45 else 38)
                events.append(Event(limb_idx, 0, note, vel, hit_frame))
            else:
                note = 51 if height_0_1 >= 0.74 else (46 if height_0_1 >= 0.48 else 42)
                events.append(Event(limb_idx, 0, note, vel, hit_frame))
            return

        # Harmonic / Melodic Instruments (Grand Piano, Guitars, Rhodes, Synth):
        if limb_idx == 0 and spec.chordal_on_left:
            chosen = self._select_shared_chord(height_0_1, features.torso_lean)
            chord_notes = voice_lead(
                self._prev_chord_notes, chosen.degree, chosen.voicing,
                p.base_midi, p.scale, left_height=height_0_1,
            )
            self._prev_chord_notes = chord_notes
            strum_ms = 20.0 if spec.role == 'guitar' else 10.0
            dur = int(RATE * (1.45 if features.squat_depth < 0.25 else 2.20))
            for n_midi, n_vel, on_f, off_f in strum_chord_schedule(chord_notes, hit_frame, strum_ms, dur, vel * 0.90):
                events.extend((Event(limb_idx, 0, n_midi, n_vel, on_f), Event(limb_idx, 1, n_midi, 0.0, off_f)))
        else:
            # Consonant Chord-Pentatonic Melody + Automatic Duet Harmony (3rd / 6th)!
            z_idx = min(len(_CONSONANT_MELODY_DEGREES) - 1, int(clamp(height_0_1) * len(_CONSONANT_MELODY_DEGREES)))
            deg_off = _CONSONANT_MELODY_DEGREES[z_idx]
            midi = max(52, min(89, degree_to_midi(self.chord_degree + deg_off, spec.base_octave_midi, p.scale)))
            dur = int(RATE * (0.72 if features.squat_depth < 0.25 else 1.60))
            if limb_idx < 2:
                self._active_arm_note[limb_idx] = midi
            events.extend((
                Event(limb_idx, 0, midi, vel, hit_frame),
                Event(limb_idx, 1, midi, 0.0, hit_frame + dur),
            ))
            # Add lush parallel 3rd/6th harmony whenever Left Arm is raised, Head tilts, or Expansion is open!
            if features.left_height >= 0.30 or abs(features.head_tilt) >= 0.20 or features.expansion >= 0.42:
                harm_step = 2 if features.head_tilt >= 0 else 4
                harm = max(52, min(91, degree_to_midi(self.chord_degree + deg_off + harm_step, spec.base_octave_midi, p.scale)))
                if abs(harm - midi) >= 3:
                    events.extend((
                        Event(limb_idx, 0, harm, vel * 0.78, hit_frame + 240),
                        Event(limb_idx, 1, harm, 0.0, hit_frame + dur),
                    ))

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
        if self.presets_dirty:
            events.extend(self.preset_events())

        if self.next_frame is None:
            self.next_frame = frame + 512
        interval = RATE * 15.0 / max(60.0, min(200.0, bpm))
        if self.next_frame < frame:
            missed = int((frame - self.next_frame) // interval) + 1
            self.next_frame += missed * interval
            self.tick += missed

        while self.next_frame <= frame + lookahead:
            self.bar_in_cycle = (self.tick // 16) % 4
            self.tick += 1
            self.next_frame += interval

        if not features.tracked or features.arms_crossed or features.body_frozen:
            return events

        # Keep shared harmony continuously synced with Left Arm height & Torso Lean!
        self._select_shared_chord(features.left_height, features.torso_lean)

        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        move_sides = {(mv.kind, mv.side): mv for mv in features.moves}

        # 1) High-Sensitivity Arm Gliding & Strikes (`L_ARM = 0`, `R_ARM = 1`).
        arm_inputs = (
            (0, 'left', features.left_height, features.left_speed, features.left_vy),
            (1, 'right', features.right_height, features.right_speed, features.right_vy),
        )
        for limb_idx, side_name, h_val, spd, vy in arm_inputs:
            raw_zone = min(7, int(clamp(h_val) * 8))
            # Schmitt-trigger hysteresis prevents double-chatter when hovering near a zone border.
            if self._prev_zone[limb_idx] != -1 and raw_zone != self._prev_zone[limb_idx]:
                anchor = self._zone_anchor[limb_idx]
                if anchor is not None and abs(h_val - anchor) < 0.022:
                    zone = self._prev_zone[limb_idx]
                else:
                    zone = raw_zone
            else:
                zone = raw_zone
            zone_changed = (self._prev_zone[limb_idx] != -1 and zone != self._prev_zone[limb_idx])
            if zone != self._prev_zone[limb_idx] or self._zone_anchor[limb_idx] is None:
                self._zone_anchor[limb_idx] = h_val
            self._prev_zone[limb_idx] = zone

            # Sharp upward pullback physically damps/articulates the active sustained arm note early.
            if vy >= 2.4 and self._active_arm_note[limb_idx] >= 0 and (seconds - self._last_arm_hit[limb_idx]) >= 0.08:
                events.append(Event(limb_idx, 1, self._active_arm_note[limb_idx], 0.0, hit_frame))
                self._active_arm_note[limb_idx] = -1

            if not self._arm_rearmed[limb_idx] and (spd < 0.75 or vy > 0.15 or (seconds - self._last_arm_hit[limb_idx]) >= 0.22):
                self._arm_rearmed[limb_idx] = True

            explicit_mv = move_sides.get(('HARD_PUNCH', side_name)) or move_sides.get(('LIGHT_PUNCH', side_name))
            gentle_glide = zone_changed and spd >= 0.55
            wrist_pluck = (vy <= -0.75 and spd >= 1.05) and self._arm_rearmed[limb_idx]

            min_gap = 0.16 if limb_idx == 0 else 0.11
            if (explicit_mv is not None or gentle_glide or wrist_pluck) and (seconds - self._last_arm_hit[limb_idx]) >= min_gap:
                self._arm_rearmed[limb_idx] = False
                self._last_arm_hit[limb_idx] = seconds
                vel = explicit_mv.intensity if explicit_mv is not None else clamp(0.42 + spd / 4.5, 0.42, 0.96)
                spec = INSTRUMENTS[self.limb_keys[limb_idx]]
                self._emit_limb_hit(
                    events, limb_idx=limb_idx, spec=spec, height_0_1=h_val,
                    velocity=vel, hit_frame=hit_frame, features=features,
                )
                # When Left Arm strums a fresh chord and Bass is on Left Leg, gently anchor the bass root too!
                if limb_idx == 0 and spec.chordal_on_left and INSTRUMENTS[self.limb_keys[2]].role == 'bass' and (
                    seconds - self._last_leg_hit[0]
                ) >= 0.35:
                    self._last_leg_hit[0] = seconds
                    self._emit_limb_hit(
                        events, limb_idx=2, spec=INSTRUMENTS[self.limb_keys[2]],
                        height_0_1=0.1, velocity=vel * 0.72, hit_frame=hit_frame, features=features,
                    )

        # 2) Sensitive Leg Steps, Lifts & Stomps (`L_LEG = 2`, `R_LEG = 3`).
        leg_inputs = (
            (2, 'left', features.left_leg_lift, features.left_leg_speed),
            (3, 'right', features.right_leg_lift, features.right_leg_speed),
        )
        for limb_idx, side_name, lift, l_spd in leg_inputs:
            l_slot = limb_idx - 2
            if not self._leg_armed[l_slot] and lift < 0.06:
                self._leg_armed[l_slot] = True

            stomp_mv = move_sides.get(('KNEE_STOMP', side_name))
            step_mv = move_sides.get(('FOOT_STEP', side_name))
            jump_mv = move_sides.get(('JUMP_HIT', 'both')) if limb_idx == 3 else None
            chosen_mv = stomp_mv or jump_mv or step_mv
            direct_lift = self._leg_armed[l_slot] and lift >= 0.11 and l_spd >= 0.35

            if (chosen_mv is not None or direct_lift) and (seconds - self._last_leg_hit[l_slot]) >= 0.18:
                self._leg_armed[l_slot] = False
                self._last_leg_hit[l_slot] = seconds
                vel = 0.96 if (stomp_mv or jump_mv) else (
                    clamp(0.68 + 0.28 * chosen_mv.intensity, 0.68, 0.90) if chosen_mv else clamp(0.62 + 0.50 * lift, 0.62, 0.88)
                )
                self._emit_limb_hit(
                    events,
                    limb_idx=limb_idx,
                    spec=INSTRUMENTS[self.limb_keys[limb_idx]],
                    height_0_1=clamp(lift + 0.20 * l_spd),
                    velocity=vel,
                    hit_frame=hit_frame,
                    features=features,
                )

        return events

    def controls(self, features: Features, bpm: float) -> dict:
        if self.direct:
            return dict(bpm=bpm, energy=features.energy, cutoff=[13500.0] * 4,
                        reverb=[0.10] * 4, gain=[0.90 if features.tracked else 0.0] * 4,
                        bend=[0.0] * 4, pan=[-0.15, 0.15, -0.10, 0.10],
                        delay_send=0.0, resonance=0.71, sidechain=0.0)
        if not features.tracked:
            return {
                'bpm': bpm, 'energy': 0.0,
                'cutoff': [800.0, 900.0, 1000.0, 2500.0],
                'reverb': [0.30, 0.28, 0.04, 0.02],
                'gain': [0.0, 0.0, 0.0, 0.0],
                'bend': [0.0, 0.0, 0.0, 0.0],
                'pan': [0.0, 0.0, 0.0, 0.0],
                'delay_send': 0.16, 'resonance': 0.80, 'sidechain': 0.0,
            }
        choke = features.arms_crossed or features.body_frozen
        g_mult = 0.06 if choke else 1.0
        # Real physical wrist velocity vibrato (fallback shimmer if synthetic test sets speed without vy).
        vib_l = clamp(features.left_vy * 0.22, -1.0, 1.0) if abs(features.left_vy) > 0.05 else (
            0.32 * math.sin(self.tick * 1.4) if features.left_speed >= 2.0 else 0.0
        )
        vib_r_phys = clamp(features.right_vy * 0.24, -1.2, 1.2) if abs(features.right_vy) > 0.05 else (
            0.38 * math.sin(self.tick * 1.6) if features.right_speed >= 2.0 else 0.0
        )
        vib_r = vib_r_phys + 0.45 * features.torso_lean
        bends = [
            vib_l if INSTRUMENTS[self.limb_keys[0]].role in ('guitar', 'synth') else 0.0,
            clamp(vib_r, -1.5, 1.5) if INSTRUMENTS[self.limb_keys[1]].role in ('guitar', 'synth') else 0.0,
            0.0,
            0.0,
        ]
        # Arm extension (1 - elbow_bend) sweeps per-limb filter warmth like physical bow pressure!
        ext_l = 1.0 - clamp(features.left_bend)
        ext_r = 1.0 - clamp(features.right_bend)
        return {
            'bpm': bpm,
            'energy': max(0.50, features.energy),
            'cutoff': [
                clamp(3800.0 + 6400.0 * features.left_height + 1600.0 * ext_l + 1400.0 * features.torso_twist, 1800.0, 13000.0),
                clamp(4400.0 + 7200.0 * features.right_height + 1800.0 * ext_r + 1600.0 * features.head_pitch, 2200.0, 14500.0),
                clamp(2200.0 + 2400.0 * features.stance_width, 900.0, 5200.0),
                13500.0,
            ],
            'reverb': [0.24 + 0.22 * features.expansion, 0.22 + 0.24 * features.expansion, 0.04, 0.04],
            'gain': [0.92 * g_mult, 0.94 * g_mult, 0.94 * g_mult, 1.00 * g_mult],
            'bend': bends,
            'pan': [-0.24, clamp(0.24 + 0.45 * features.head_tilt, -0.75, 0.75), 0.0, 0.0],
            'delay_send': clamp(0.18 + 0.28 * abs(features.head_tilt) + 0.14 * features.torso_twist, 0.0, 0.68),
            'resonance': clamp(0.82 + 0.45 * features.shoulder_lift + 0.22 * max(ext_l, ext_r), 0.70, 2.05),
            'sidechain': 0.18,
        }
