"""Mode A — 4-Limb Instrument Mapper (`L_ARM=0, R_ARM=1, L_LEG=2, R_LEG=3`).

Lets the player assign any real instrument (`Grand Piano`, `Nylon/Steel/Electric Guitar`,
`Electric Slap / Upright Bass`, `Acoustic Drums`, `Latin Percussion`, `Synths`, `Christmas Bells`)
to each of their 4 limbs independently, with **Smart Harmonic Scale Lock** so every hit/strum
lands in-key and feels musical immediately.
"""
from __future__ import annotations

import math
from ..arrangement import strum_chord_schedule
from ..brain import Event, KICK_MIN_GAP_FRAMES, MOVE_HIT_CUSHION_FRAMES, RATE
from ..features import Features, clamp
from ..procedural import degree_to_midi, voice_lead
from ..styles import StyleBlueprint
from .instruments import INSTRUMENTS, INSTRUMENT_ORDER, LIMB_RIGS, InstrumentSpec, parse_limb_assignment


class LimbMapperMode:
    """Direct 4-limb playable instrument rig with velocity dynamics, vibrato & harmonic lock."""

    def __init__(self, style: StyleBlueprint, limb_spec: str | None = None):
        self.style = style
        self.rig_index = 0
        self.limb_keys: list[str] = list(parse_limb_assignment(limb_spec) if limb_spec else LIMB_RIGS[0].limbs)
        self.presets_dirty = True

        self._arm_rearmed = [True, True]
        self._last_arm_hit = [-1e9, -1e9]
        self._prev_heights = [0.5, 0.5]
        self._last_leg_hit = [-1e9, -1e9]
        self._leg_rearmed = [True, True]
        self._last_kick_frame = -RATE
        self._prev_chord_notes: tuple[int, ...] = ()

        self.tick = 0
        self.next_frame: float | None = None
        self.bar_in_cycle = 0
        self.chord_degree = style.progression[0].degree
        self.current_chord = style.progression[0]
        self.current_chord_name = self.current_chord.name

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

    def preset_events(self, frame: int = 0, christmas_override: bool = False) -> list[Event]:
        evs: list[Event] = []
        for limb_idx, key in enumerate(self.limb_keys):
            spec = INSTRUMENTS[key]
            pid = 24 if (christmas_override and limb_idx == 1 and spec.role not in ('drums', 'perc', 'bass')) else spec.preset_id
            evs.append(Event(limb_idx, 4, pid, 0.0, frame))
        self.presets_dirty = False
        return evs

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
        vel = clamp(velocity, 0.28, 0.98)

        if spec.role == 'drums':
            if limb_idx == 3:  # Right Leg -> Studio Kick (player stomp always takes priority over soft metronome!)
                if abs(hit_frame - self._last_kick_frame) >= int(RATE * 0.04):
                    self._last_kick_frame = hit_frame
                    events.append(Event(limb_idx, 0, 36, vel, hit_frame))
            elif limb_idx == 2:  # Left Leg -> Snare on hard stomp, Crisp Hat on light step
                note = 38 if vel >= 0.72 else 42
                events.append(Event(limb_idx, 0, note, vel, hit_frame))
            elif limb_idx == 0:  # Left Arm -> Zone-mapped Snare (low), Mid Tom (mid), Crash (high)
                note = 49 if height_0_1 >= 0.74 else (45 if height_0_1 >= 0.45 else 38)
                events.append(Event(limb_idx, 0, note, vel, hit_frame))
            else:  # Right Arm -> Closed Hat (low), Open Hat (mid), Ride Bell (high)
                note = 51 if height_0_1 >= 0.74 else (46 if height_0_1 >= 0.48 else 42)
                events.append(Event(limb_idx, 0, note, vel, hit_frame))
            return

        if spec.role == 'perc':
            # Latin & Funk Percussion: Conga (61), High Bongo (60), Handclap (39), 808 Cowbell (56)!
            if limb_idx >= 2:
                note = 62 if limb_idx == 3 else (39 if vel >= 0.72 else 61)
            else:
                note = 56 if height_0_1 >= 0.70 else (60 if height_0_1 >= 0.42 else 61)
            events.append(Event(limb_idx, 0, note, vel, hit_frame))
            return

        if spec.role == 'bass':
            # In-key bass guitar / upright bass: height or stomp selects Root, 5th, or Octave!
            deg_off = 7 if (height_0_1 >= 0.68 or vel >= 0.88) else (4 if height_0_1 >= 0.42 else 0)
            bass_base = max(28, p.base_midi - 12)
            midi = max(28, min(58, degree_to_midi(self.chord_degree + deg_off, bass_base, p.scale)))
            dur = int(RATE * (0.42 if spec.key == 'electric_bass' else 0.34))
            events.extend((
                Event(limb_idx, 0, midi, vel, hit_frame),
                Event(limb_idx, 1, midi, 0.0, hit_frame + dur),
            ))
            return

        # Harmonic / Melodic Instruments (Grand Piano, Guitars, Rhodes, Synth, Christmas Bells):
        if limb_idx == 0 and spec.chordal_on_left:
            # Left Arm plays rich voice-led chords; arm height selects chord progression degree I-IV-V-vi!
            prog = p.progression
            c_idx = min(len(prog) - 1, int(clamp(height_0_1) * len(prog)))
            chosen = prog[c_idx]
            self.current_chord = chosen
            self.chord_degree = chosen.degree
            self.current_chord_name = chosen.name
            chord_notes = voice_lead(
                self._prev_chord_notes, chosen.degree, chosen.voicing,
                p.base_midi, p.scale, left_height=height_0_1,
            )
            self._prev_chord_notes = chord_notes
            strum_ms = 22.0 if spec.role == 'guitar' else 9.0
            dur = int(RATE * (0.95 if features.squat_depth < 0.25 else 1.85))
            for n_midi, n_vel, on_f, off_f in strum_chord_schedule(chord_notes, hit_frame, strum_ms, dur, vel * 0.88):
                events.extend((Event(limb_idx, 0, n_midi, n_vel, on_f), Event(limb_idx, 1, n_midi, 0.0, off_f)))
        else:
            # Melodic single/dyad lead locked cleanly to active scale across 1.5 octaves!
            deg_span = int(round(clamp(height_0_1) * 10.0))
            midi = max(48, min(91, degree_to_midi(self.chord_degree + deg_span, spec.base_octave_midi, p.scale)))
            dur = int(RATE * (0.55 if features.squat_depth < 0.25 else 1.35))
            events.extend((
                Event(limb_idx, 0, midi, vel, hit_frame),
                Event(limb_idx, 1, midi, 0.0, hit_frame + dur),
            ))
            if abs(features.head_tilt) > 0.30:
                harm = max(52, min(93, degree_to_midi(self.chord_degree + deg_span + 2, spec.base_octave_midi, p.scale)))
                if harm != midi:
                    events.extend((
                        Event(limb_idx, 0, harm, vel * 0.74, hit_frame),
                        Event(limb_idx, 1, harm, 0.0, hit_frame + dur),
                    ))

    def update(
        self,
        features: Features,
        frame: int,
        seconds: float,
        bpm: float,
        beat_active: bool,
        christmas_active: bool = False,
        lookahead: int = 2400,
    ) -> list[Event]:
        events: list[Event] = []
        if self.presets_dirty:
            events.extend(self.preset_events(0, christmas_override=christmas_active))

        if self.next_frame is None:
            self.next_frame = frame + 512
        interval = RATE * 15.0 / max(60.0, min(200.0, bpm))
        if self.next_frame < frame:
            missed = int((frame - self.next_frame) // interval) + 1
            self.next_frame += missed * interval
            self.tick += missed

        # Advance musical clock + optional soft reference pulse when `beat_active` is ON.
        while self.next_frame <= frame + lookahead:
            target = round(self.next_frame)
            slot = self.tick % 16
            self.bar_in_cycle = (self.tick // 16) % 4
            if slot == 0 and self.limb_keys[0] and not INSTRUMENTS[self.limb_keys[0]].chordal_on_left:
                prog = self.style.progression
                chosen = prog[(self.tick // 16) % len(prog)]
                self.current_chord = chosen
                self.chord_degree = chosen.degree
                self.current_chord_name = chosen.name

            if features.tracked and beat_active and not (features.arms_crossed or features.body_frozen):
                # Subtle metronome pocket on whichever limb holds Drums (if any) on quarter-note beats.
                if slot in (0, 8):
                    for d_limb in (3, 2):
                        if INSTRUMENTS[self.limb_keys[d_limb]].role == 'drums':
                            if slot == 0 and abs(target - self._last_kick_frame) >= KICK_MIN_GAP_FRAMES:
                                self._last_kick_frame = target
                                events.append(Event(d_limb, 0, 36, 0.34, target))
                            break
            self.tick += 1
            self.next_frame += interval

        if not features.tracked or features.arms_crossed or features.body_frozen:
            return events

        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        move_sides = {(mv.kind, mv.side): mv for mv in features.moves}

        # 1) Arm Strikes / Strums (`L_ARM = 0`, `R_ARM = 1`).
        arm_inputs = (
            (0, 'left', features.left_height, features.left_speed, features.left_vy),
            (1, 'right', features.right_height, features.right_speed, features.right_vy),
        )
        for limb_idx, side_name, h_val, spd, vy in arm_inputs:
            if not self._arm_rearmed[limb_idx] and (spd < 1.35 or vy > 0.25 or (seconds - self._last_arm_hit[limb_idx]) >= 0.26):
                self._arm_rearmed[limb_idx] = True

            explicit_mv = move_sides.get(('HARD_PUNCH', side_name)) or move_sides.get(('LIGHT_PUNCH', side_name))
            zone_crossed = abs(h_val - self._prev_heights[limb_idx]) >= 0.11 and spd >= 1.85
            down_strike = vy <= -1.35 and spd >= 1.95
            self._prev_heights[limb_idx] = h_val

            if (explicit_mv is not None or ((down_strike or zone_crossed) and self._arm_rearmed[limb_idx])) and (
                seconds - self._last_arm_hit[limb_idx]
            ) >= 0.14:
                self._arm_rearmed[limb_idx] = False
                self._last_arm_hit[limb_idx] = seconds
                vel = explicit_mv.intensity if explicit_mv is not None else clamp(0.38 + spd / 6.2, 0.38, 0.96)
                spec = INSTRUMENTS[self.limb_keys[limb_idx]]
                if christmas_active and limb_idx == 1 and spec.role not in ('drums', 'perc', 'bass'):
                    spec = INSTRUMENTS['christmas_bells']
                self._emit_limb_hit(
                    events, limb_idx=limb_idx, spec=spec, height_0_1=h_val,
                    velocity=vel, hit_frame=hit_frame, features=features,
                )

        # 2) Leg Steps / Stomps (`L_LEG = 2`, `R_LEG = 3`).
        leg_inputs = (
            (2, 'left', features.left_leg_lift, features.left_leg_speed),
            (3, 'right', features.right_leg_lift, features.right_leg_speed),
        )
        for limb_idx, side_name, lift, l_spd in leg_inputs:
            stomp_mv = move_sides.get(('KNEE_STOMP', side_name))
            step_mv = move_sides.get(('FOOT_STEP', side_name))
            jump_mv = move_sides.get(('JUMP_HIT', 'both')) if limb_idx == 3 else None
            chosen_mv = stomp_mv or jump_mv or step_mv
            if chosen_mv is not None and (seconds - self._last_leg_hit[limb_idx - 2]) >= 0.16:
                self._last_leg_hit[limb_idx - 2] = seconds
                vel = 0.94 if (stomp_mv or jump_mv) else clamp(0.55 + 0.35 * chosen_mv.intensity, 0.52, 0.82)
                self._emit_limb_hit(
                    events,
                    limb_idx=limb_idx,
                    spec=INSTRUMENTS[self.limb_keys[limb_idx]],
                    height_0_1=clamp(lift + 0.25 * l_spd),
                    velocity=vel,
                    hit_frame=hit_frame,
                    features=features,
                )

        return events

    def controls(self, features: Features, bpm: float) -> dict:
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
        # Expressive wrist vibrato on melodic/guitar limbs when shaking hand!
        vib_l = 0.32 * math.sin(self.tick * 1.4) if features.left_speed >= 2.2 else 0.0
        vib_r = (0.38 * math.sin(self.tick * 1.6) if features.right_speed >= 2.2 else 0.0) + 0.35 * features.torso_lean
        bends = [
            vib_l if INSTRUMENTS[self.limb_keys[0]].role in ('guitar', 'synth') else 0.0,
            clamp(vib_r, -1.5, 1.5) if INSTRUMENTS[self.limb_keys[1]].role in ('guitar', 'synth') else 0.0,
            0.0,
            0.0,
        ]
        return {
            'bpm': bpm,
            'energy': max(0.35, features.energy),
            'cutoff': [
                clamp(2600.0 + 6800.0 * features.left_height, 900.0, 11000.0),
                clamp(2800.0 + 7600.0 * features.right_height, 1100.0, 12500.0),
                clamp(1600.0 + 2200.0 * features.stance_width, 600.0, 4800.0),
                9800.0,
            ],
            'reverb': [0.22 + 0.22 * features.expansion, 0.20 + 0.24 * features.expansion, 0.04, 0.03],
            'gain': [0.92 * g_mult, 0.94 * g_mult, 0.88 * g_mult, 0.90 * g_mult],
            'bend': bends,
            'pan': [-0.28, clamp(0.32 + 0.40 * features.head_tilt, -0.75, 0.75), 0.0, 0.0],
            'delay_send': clamp(0.16 + 0.28 * abs(features.head_tilt), 0.0, 0.65),
            'resonance': clamp(0.82 + 0.45 * features.shoulder_lift, 0.70, 1.85),
            'sidechain': 0.14,
        }
