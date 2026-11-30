"""Optional Christmas Bell Easter Egg (`--christmas` CLI flag or live `[J]` key).

Adds festive magic on top of ANY play mode (`band`, `limbs`, or `air`) without breaking real-time budgets:
  - Quarter-note Sleigh Jingle Bells (`MIDI 83`) locked to the beat clock (`tick % 4 == 0`).
  - Sparkling Celesta & Sleigh Chimes (`Preset 24`) harmonic sparkle & iconic 5-note festive chime quote
    (`3-3-3, 3-5-1-2-3` scale degrees in the active key!) when big celebration gestures fire.
"""
from __future__ import annotations

from ..brain import Event, RATE
from ..features import Features, clamp
from ..procedural import degree_to_midi
from .instruments import PRESET_CHRISTMAS_BELLS

MIDI_SLEIGH_BELLS = 83
# Iconic "Jingle Bells" hook intervals in diatonic scale degrees (3rd, 3rd, 3rd | 3rd, 5th, root, 2nd, 3rd).
_JINGLE_DEGREES: tuple[tuple[int, float, float], ...] = (
    (2, 0.0, 0.76),
    (2, 0.5, 0.72),
    (2, 1.0, 0.82),
    (2, 2.0, 0.76),
    (4, 2.5, 0.80),
    (0, 3.0, 0.78),
    (1, 3.5, 0.74),
    (2, 4.0, 0.88),
)


class ChristmasBellOverlay:
    """Stateless-safe holiday overlay emitting Sleigh Bells (`MIDI 83`) + Celesta (`Preset 24`) chimes."""

    def __init__(self, enabled: bool = False):
        self.enabled = bool(enabled)
        self._last_beat_idx: int | None = None
        self._last_chime_at: float = -1e9

    def reset_tracking(self) -> None:
        self._last_beat_idx = None

    def update(
        self,
        *,
        features: Features,
        frame: int,
        seconds: float,
        tick: int,
        bpm: float,
        base_midi: int,
        scale: tuple[int, ...],
        chord_degree: int,
        beat_active: bool,
        drum_limb: int | None = 3,
        bell_limb: int | None = 1,
    ) -> list[Event]:
        if not self.enabled or not features.tracked:
            self._last_beat_idx = None
            return []

        events: list[Event] = []
        quarter_frames = int(RATE * 60.0 / max(60.0, min(200.0, bpm)))
        hit_frame = frame + 160

        # 1) Rhythmic Sleigh Jingle Bells on quarter-note beats (plus eighth-note bounce at high energy!).
        if drum_limb is not None and beat_active and not (features.arms_crossed or features.body_frozen):
            beat_idx = tick // 2  # 8th-note resolution
            if self._last_beat_idx is None:
                self._last_beat_idx = beat_idx
            elif beat_idx != self._last_beat_idx:
                self._last_beat_idx = beat_idx
                is_quarter = (beat_idx % 2 == 0)
                if is_quarter:
                    vel = clamp(0.46 + 0.34 * features.energy, 0.42, 0.84)
                    events.append(Event(drum_limb, 0, MIDI_SLEIGH_BELLS, vel, hit_frame))
                elif features.energy >= 0.55 or features.side_step_groove:
                    events.append(Event(drum_limb, 0, MIDI_SLEIGH_BELLS, 0.34, hit_frame))

        # 2) Celebratory Celesta "Jingle" Riff on Open Burst, Double-Arm Rise, or Overhead Drop!
        celebratory = any(
            mv.kind in ('OPEN_BURST', 'DOUBLE_ARM_RISE', 'OVERHEAD_DROP', 'JUMP_HIT')
            for mv in features.moves
        )
        if celebratory and (seconds - self._last_chime_at) >= 2.2:
            self._last_chime_at = seconds
            if drum_limb is not None:
                events.append(Event(drum_limb, 0, MIDI_SLEIGH_BELLS, 0.88, hit_frame))
            if bell_limb is not None:
                high_base = max(60, min(72, base_midi + 12))
                for deg_off, beat_off, vel in _JINGLE_DEGREES:
                    midi = max(60, min(96, degree_to_midi(chord_degree + deg_off, high_base, scale)))
                    on_f = hit_frame + int(beat_off * quarter_frames * 0.5)
                    events.extend((
                        Event(bell_limb, 0, midi, vel, on_f),
                        Event(bell_limb, 1, midi, 0.0, on_f + int(RATE * 0.36)),
                    ))

        return events


__all__ = ['ChristmasBellOverlay', 'MIDI_SLEIGH_BELLS', 'PRESET_CHRISTMAS_BELLS']
