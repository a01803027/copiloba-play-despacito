"""Core Body Musical Conductor — Head, Shoulders, Torso & Hips Sound Engine (`core_conductor.py`).

Runs across ALL play modes (`band`, `limbs`, `air`) so the player's entire body — not just wrists
and ankles — actively creates music:
  1. HEAD:
     - Nodding (`head_nod_vel`) plucks expressive in-key melodic grace notes + subtle ride/hat pulse.
     - Tilting (`head_tilt` zones) plays sweet stereo-panned 3rd/6th harmonic dyads!
  2. SHOULDERS:
     - Shoulder bounce / shimmy (`shoulder_bounce`) plays funky rhythmic chord chucks + claps/rimshots (`39`/`37`).
     - Natural shoulder shrugs (`shoulder_lift >= 0.28`, calibrated to real human range) build tension & release drops!
  3. TORSO:
     - Leaning Left / Center / Right (`torso_lean`) steers harmonic chord color (`IV <-> I <-> V`).
     - Twisting (`torso_twist`) blooms warm 9th chord swells and opens high-frequency studio air!
  4. HIPS:
     - Swaying hips Left / Right (`hip_sway`) plucks syncopated Groove Bass notes + Latin conga/shaker pocket hits!
     - Hip bounce (`hip_bounce_vel`) locks punchy Kick + Sub-Bass hits!
"""
from __future__ import annotations

from ..arrangement import strum_chord_schedule
from ..brain import Event, MOVE_HIT_CUSHION_FRAMES, RATE
from ..features import Features, clamp
from ..procedural import degree_to_midi, voice_lead
from ..styles import ChordSpec, StyleBlueprint


class CoreBodyConductor:
    """Translates Head, Shoulders, Torso, and Hip kinematics into musical harmony, bass & pocket."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last_nod_t = -1e9
        self._nod_armed = True
        self._prev_tilt_zone = 0
        self._last_tilt_t = -1e9

        self._last_shimmy_t = -1e9
        self._shimmy_armed = True
        self._shrug_armed = False
        self._last_shrug_drop_t = -1e9

        self._prev_lean_zone = 0
        self._last_lean_t = -1e9
        self._prev_twist = 0.0
        self._last_twist_t = -1e9

        self._prev_hip_sign = 0
        self._last_hip_t = -1e9
        self._last_bounce_t = -1e9
        self._prev_r_arm_zone = -1
        self._prev_l_arm_zone = -1
        self._last_r_arm_t = -1e9
        self._last_l_arm_t = -1e9
        self._prev_chord_notes: tuple[int, ...] = ()
        self.last_call_degrees: tuple[int, ...] = ()
        self.last_call_frame: int = -1

    @staticmethod
    def rhythm_intent(features: Features) -> float:
        """Measure genuine rhythmic groove intent (`0..1`) to gate unwanted idle drum-loop spam."""
        if not features.tracked:
            return 0.0
        foot_drive = features.leg_energy if features.legs_visible else (
            features.energy if features.energy >= 0.52 else 0.0
        )
        hip_drive = max(0.0, abs(features.hip_sway) - 0.20) * 1.15 + max(0.0, abs(features.hip_bounce_vel) - 0.45) * 0.55
        sh_drive = (features.shoulder_bounce * 0.70) if (features.shoulder_bounce >= 0.42 and features.periodicity >= 0.34) else 0.0
        groove_flag = 0.45 if features.side_step_groove else 0.0
        return clamp(max(foot_drive, hip_drive, sh_drive, groove_flag))

    def active_chord_from_torso(self, style: StyleBlueprint, features: Features, fallback: ChordSpec) -> ChordSpec:
        """Let deliberate Torso Lean (`<-0.24` Left or `>+0.24` Right) steer harmonic color across modes!"""
        if features.torso_lean <= -0.24:
            return style.progression[min(1, len(style.progression) - 1)]
        if features.torso_lean >= 0.24:
            return style.bright_chord
        if features.torso_twist >= 0.72:
            return style.tension_chord
        return fallback

    def update(
        self,
        *,
        features: Features,
        style: StyleBlueprint,
        chord_spec: ChordSpec,
        frame: int,
        seconds: float,
        play_mode: str,
        drum_limb: int | None = 3,
        bass_limb: int | None = 2,
        lead_limb: int | None = 1,
        chord_limb: int | None = 0,
    ) -> list[Event]:
        if not features.tracked or features.arms_crossed or features.body_frozen:
            return []

        events: list[Event] = []
        call_degs: list[int] = []
        hit_frame = frame + MOVE_HIT_CUSHION_FRAMES
        deg = chord_spec.degree
        scale = style.scale
        base = style.base_midi

        # --- 1) HEAD: Nod -> Melodic Bell/Piano/Guitar Pluck; Tilt -> Consonant 3rd/6th Dyad ---
        nod_v = features.head_nod_vel
        if not self._nod_armed and abs(nod_v) < 0.35:
            self._nod_armed = True
        if self._nod_armed and abs(nod_v) >= 0.72 and (seconds - self._last_nod_t) >= 0.24:
            self._nod_armed = False
            self._last_nod_t = seconds
            vel = clamp(0.40 + abs(nod_v) / 3.8, 0.38, 0.84)
            if lead_limb is not None:
                # Pitch follows head_pitch (looking up = sparkling upper octave, down = warm mid)!
                nod_off = 7 if features.head_pitch >= 0.36 else (4 if nod_v > 0 else 2)
                nod_deg = deg + nod_off
                call_degs.append(nod_off)
                midi = max(55, min(91, degree_to_midi(nod_deg, max(58, base + 12), scale)))
                dur = int(RATE * 0.38)
                events.extend((
                    Event(lead_limb, 0, midi, vel, hit_frame),
                    Event(lead_limb, 1, midi, 0.0, hit_frame + dur),
                ))

        tilt = features.head_tilt
        tilt_zone = -2 if tilt <= -0.48 else (-1 if tilt <= -0.22 else (2 if tilt >= 0.48 else (1 if tilt >= 0.22 else 0)))
        if tilt_zone != 0 and tilt_zone != self._prev_tilt_zone and (seconds - self._last_tilt_t) >= 0.30:
            self._last_tilt_t = seconds
            if lead_limb is not None:
                # Consonant chord-tone dyad (3rd + 5th on right tilt, 5th + Octave on left tilt)!
                d1 = 2 if tilt_zone > 0 else 4
                d2 = d1 + (2 if abs(tilt_zone) == 1 else 5)
                call_degs.extend((d1, d2))
                m1 = max(55, min(89, degree_to_midi(deg + d1, max(58, base + 12), scale)))
                m2 = max(58, min(92, degree_to_midi(deg + d2, max(58, base + 12), scale)))
                dur = int(RATE * 0.50)
                v_t = clamp(0.42 + 0.32 * abs(tilt), 0.40, 0.78)
                events.extend((
                    Event(lead_limb, 0, m1, v_t, hit_frame),
                    Event(lead_limb, 1, m1, 0.0, hit_frame + dur),
                    Event(lead_limb, 0, m2, v_t * 0.82, hit_frame + 420),
                    Event(lead_limb, 1, m2, 0.0, hit_frame + dur),
                ))
        self._prev_tilt_zone = tilt_zone

        # --- 2) SHOULDERS: Shimmy/Bounce -> Funky Chord Chuck + Clap/Rim; Calibrated Shrug Release -> Drop! ---
        sh_b = features.shoulder_bounce
        if not self._shimmy_armed and sh_b < 0.26:
            self._shimmy_armed = True
        if self._shimmy_armed and sh_b >= 0.42 and (seconds - self._last_shimmy_t) >= 0.28:
            self._shimmy_armed = False
            self._last_shimmy_t = seconds
            vel_s = clamp(0.42 + 0.45 * sh_b, 0.42, 0.86)
            if chord_limb is not None and play_mode != 'air':
                chuck = voice_lead(self._prev_chord_notes, deg, chord_spec.voicing[:3], base, scale, left_height=0.62)
                self._prev_chord_notes = chuck
                for n_m, n_v, on_f, off_f in strum_chord_schedule(chuck, hit_frame, 10.0, int(RATE * 0.22), vel_s * 0.78):
                    events.extend((Event(chord_limb, 0, n_m, n_v, on_f), Event(chord_limb, 1, n_m, 0.0, off_f)))
            if drum_limb is not None:
                perc_n = 39 if sh_b >= 0.68 else 37  # Handclap on big shimmy, crisp Rimshot on medium shimmy!
                events.append(Event(drum_limb, 0, perc_n, vel_s * 0.80, hit_frame))

        # Calibrated shrug threshold (`0.30` instead of `0.65` — matches real human camera posture!).
        if features.shoulder_lift >= 0.32:
            self._shrug_armed = True
        elif self._shrug_armed and features.shoulder_lift <= 0.14 and (seconds - self._last_shrug_drop_t) >= 0.90:
            self._shrug_armed = False
            self._last_shrug_drop_t = seconds
            if chord_limb is not None:
                bloom = voice_lead(self._prev_chord_notes, deg, chord_spec.voicing, base, scale, left_height=0.80)
                self._prev_chord_notes = bloom
                for n_m, n_v, on_f, off_f in strum_chord_schedule(bloom, hit_frame, 16.0, int(RATE * 1.10), 0.84):
                    events.extend((Event(chord_limb, 0, n_m, n_v, on_f), Event(chord_limb, 1, n_m, 0.0, off_f)))
            if drum_limb is not None:
                events.append(Event(drum_limb, 0, 49, 0.78, hit_frame))

        # --- 3) TORSO: Lean Zone -> Harmonic Chord Strum; Twist Surge -> Lush 9th Swell ---
        lean = features.torso_lean
        lean_zone = -1 if lean <= -0.24 else (1 if lean >= 0.24 else 0)
        if lean_zone != self._prev_lean_zone and lean_zone != 0 and (seconds - self._last_lean_t) >= 0.45:
            self._last_lean_t = seconds
            if chord_limb is not None:
                c_notes = voice_lead(self._prev_chord_notes, deg, chord_spec.voicing, base, scale, left_height=features.left_height)
                self._prev_chord_notes = c_notes
                for n_m, n_v, on_f, off_f in strum_chord_schedule(c_notes, hit_frame, 20.0, int(RATE * 1.15), 0.72):
                    events.extend((Event(chord_limb, 0, n_m, n_v, on_f), Event(chord_limb, 1, n_m, 0.0, off_f)))
        self._prev_lean_zone = lean_zone

        twist_delta = features.torso_twist - self._prev_twist
        self._prev_twist = features.torso_twist
        if features.torso_twist >= 0.52 and twist_delta >= 0.14 and (seconds - self._last_twist_t) >= 0.55:
            self._last_twist_t = seconds
            if chord_limb is not None:
                # Open 5th + 9th upper shimmer chord!
                shimmer = tuple(max(52, min(86, degree_to_midi(deg + d, base, scale))) for d in (0, 4, 8))
                for n_m, n_v, on_f, off_f in strum_chord_schedule(shimmer, hit_frame, 24.0, int(RATE * 0.95), 0.68):
                    events.extend((Event(chord_limb, 0, n_m, n_v, on_f), Event(chord_limb, 1, n_m, 0.0, off_f)))

        # --- 4) HIPS: Lateral Hip Sway -> Syncopated Groove Bass + Conga/Bongo; Hip Bounce -> Pocket Bass/Kick ---
        sway = features.hip_sway
        hip_sign = 1 if sway >= 0.24 else (-1 if sway <= -0.24 else 0)
        if hip_sign != 0 and hip_sign != self._prev_hip_sign and (seconds - self._last_hip_t) >= 0.26:
            self._prev_hip_sign = hip_sign
            self._last_hip_t = seconds
            vel_h = clamp(0.52 + 0.42 * abs(sway), 0.50, 0.90)
            if bass_limb is not None:
                bass_base = max(28, base - 12)
                b_deg = deg + (0 if hip_sign > 0 else 4)  # Sway Right = Root, Sway Left = 5th!
                b_midi = max(28, min(53, degree_to_midi(b_deg, bass_base, scale)))
                events.extend((
                    Event(bass_limb, 0, b_midi, vel_h, hit_frame),
                    Event(bass_limb, 1, b_midi, 0.0, hit_frame + int(RATE * 0.36)),
                ))
            if drum_limb is not None:
                # Sway Right = Low Conga (61), Sway Left = High Bongo (60)!
                events.append(Event(drum_limb, 0, 61 if hip_sign > 0 else 60, vel_h * 0.78, hit_frame))
        elif abs(sway) < 0.10:
            self._prev_hip_sign = 0

        if abs(features.hip_bounce_vel) >= 0.95 and (seconds - self._last_bounce_t) >= 0.30:
            self._last_bounce_t = seconds
            vel_b = clamp(0.58 + abs(features.hip_bounce_vel) / 3.2, 0.58, 0.92)
            if bass_limb is not None:
                b_root = max(28, min(50, degree_to_midi(deg, max(28, base - 12), scale)))
                events.extend((
                    Event(bass_limb, 0, b_root, vel_b, hit_frame),
                    Event(bass_limb, 1, b_root, 0.0, hit_frame + int(RATE * 0.30)),
                ))
            if drum_limb is not None and features.hip_bounce_vel < 0:
                events.append(Event(drum_limb, 0, 42, vel_b * 0.72, hit_frame))

        # --- 5) ARMS (Band Mode): Immediate 3.3 ms In-Key Limb Feedback on Brisk Arm Sweeps ---
        if play_mode == 'band' and not features.moves:
            r_zone = int(clamp(features.right_height, 0.0, 0.999) * 6)
            if self._prev_r_arm_zone >= 0 and r_zone != self._prev_r_arm_zone and features.right_speed >= 1.25 and (seconds - self._last_r_arm_t) >= 0.18:
                self._last_r_arm_t = seconds
                if lead_limb is not None:
                    pent = (0, 2, 4, 5, 7, 9)
                    call_degs.append(pent[r_zone])
                    m_lead = max(55, min(91, degree_to_midi(deg + pent[r_zone], max(58, base + 12), scale)))
                    v_r = clamp(0.46 + features.right_speed / 5.5, 0.46, 0.88)
                    dur_r = int(RATE * 0.32)
                    events.extend((
                        Event(lead_limb, 0, m_lead, v_r, hit_frame),
                        Event(lead_limb, 1, m_lead, 0.0, hit_frame + dur_r),
                    ))
            self._prev_r_arm_zone = r_zone

            l_zone = int(clamp(features.left_height, 0.0, 0.999) * 5)
            if self._prev_l_arm_zone >= 0 and l_zone != self._prev_l_arm_zone and features.left_speed >= 1.25 and (seconds - self._last_l_arm_t) >= 0.22:
                self._last_l_arm_t = seconds
                if chord_limb is not None:
                    c1 = max(48, min(82, degree_to_midi(deg + l_zone * 2, base, scale)))
                    c2 = max(52, min(86, degree_to_midi(deg + l_zone * 2 + 2, base, scale)))
                    v_l = clamp(0.42 + features.left_speed / 6.0, 0.42, 0.80)
                    dur_l = int(RATE * 0.40)
                    events.extend((
                        Event(chord_limb, 0, c1, v_l, hit_frame),
                        Event(chord_limb, 1, c1, 0.0, hit_frame + dur_l),
                        Event(chord_limb, 0, c2, v_l * 0.85, hit_frame + 360),
                        Event(chord_limb, 1, c2, 0.0, hit_frame + dur_l),
                    ))
            self._prev_l_arm_zone = l_zone

        if call_degs:
            self.last_call_degrees = tuple(call_degs)
            self.last_call_frame = hit_frame
        return events

    @staticmethod
    def enrich_controls(ctrl: dict, features: Features, *, drum_boost: bool = True) -> dict:
        """Open up studio high-frequency air (>2 kHz) & boost drum punch using torso, head & shoulder posture."""
        if not features.tracked:
            return ctrl
        out = dict(ctrl)
        cuts = list(out['cutoff'])
        gains = list(out['gain'])

        # Open up pad & lead filters with head_pitch, torso_twist & shoulder_lift so pianos/guitars/synths sparkle!
        air_lift = 1400.0 + 1800.0 * features.head_pitch + 1600.0 * features.torso_twist + 1800.0 * features.shoulder_lift
        if not features.arms_crossed and features.squat_depth < 0.35:
            cuts[0] = clamp(cuts[0] + air_lift, 600.0, 12000.0)
            cuts[1] = clamp(cuts[1] + air_lift * 1.15, 900.0, 14000.0)
            cuts[3] = max(cuts[3], 12500.0)
        out['cutoff'] = cuts

        # Boost Drum & Bass presence when active so the rhythm section hits with true live-band power!
        if drum_boost and not (features.arms_crossed or features.body_frozen):
            gains[2] = clamp(gains[2] * 1.18, 0.0, 0.96)
            gains[3] = clamp(gains[3] * 1.28, 0.0, 1.00)
        out['gain'] = gains
        return out
