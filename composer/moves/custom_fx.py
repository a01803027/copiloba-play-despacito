"""Startup-loaded sound profiles and smooth continuous move automation."""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import NamedTuple

DATASET = Path(__file__).resolve().parents[2] / 'datasets' / 'moves'
DRUM_NOTES = {36, 37, 38, 39, 41, 42, 45, 46, 48, 49, 51, 56, 60, 61, 62, 64, 83}
MOODS = ('bright', 'tension', 'drop')


class SoundProfile(NamedTuple):
    riff: tuple[int, ...] = ()  # scale degrees relative to current chord
    percussion: int = 46
    mood: str = 'auto'
    bars: int = 3
    filter_hz: float = 800.0
    reverb: float = 0.14
    sidechain: float = 0.10
    left_hit: int = 64
    right_hit: int = 56
    layer_hit: int = 62
    sub: bool = True


DEFAULT = SoundProfile()


def _read_profile(path: Path) -> SoundProfile:
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.keys() - set(DEFAULT._fields):
        raise ValueError('expected a JSON object with supported profile fields')
    p = DEFAULT._replace(**data)
    if not isinstance(p.riff, (list, tuple)) or len(p.riff) > 8 or any(
        type(n) is not int or not -14 <= n <= 14 for n in p.riff
    ):
        raise ValueError('riff must contain up to eight scale degrees in -14..14')
    for n in (p.percussion, p.left_hit, p.right_hit, p.layer_hit):
        if type(n) is not int or n not in DRUM_NOTES:
            raise ValueError('unknown percussion note')
    if type(p.bars) is not int or not 1 <= p.bars <= 8 or p.mood not in (*MOODS, 'auto'):
        raise ValueError('invalid bars or mood')
    if type(p.sub) is not bool:
        raise ValueError('sub must be a boolean')
    for v, low, high in ((p.filter_hz, -3000, 3000), (p.reverb, 0, 1), (p.sidechain, 0, 0.78)):
        if type(v) not in (int, float) or not low <= v <= high:
            raise ValueError('invalid FX envelope depth')
    return p._replace(riff=tuple(p.riff))


def load_profiles(root: Path) -> dict[str, SoundProfile]:
    profiles = {}
    for path in sorted(root.glob('*/profile.json')):
        try:
            profiles[path.parent.name.upper()] = _read_profile(path)
        except (OSError, ValueError) as exc:
            warnings.warn(f'Ignoring move profile {path}: {exc}', stacklevel=2)
    return profiles


class CustomMoveDirector:
    def __init__(self, root: Path = DATASET):
        self.profiles = load_profiles(root)
        self.cutoff = self.reverb = self.sidechain = 0.0
        self.last_time = None
        self.hit_time = -1e9
        self.hit_profile = DEFAULT
        self.hit_strength = 0.0

    def profile(self, kind: str, side: str = 'both') -> SoundProfile:
        return self.profiles.get(f'{kind}_{side.upper()}', self.profiles.get(kind, DEFAULT))

    def strike(self, profile: SoundProfile, strength: float, seconds: float):
        self.hit_profile = profile
        self.hit_strength = strength
        self.hit_time = seconds

    def shape(self, profile: SoundProfile, strength: float, seconds: float):
        """Slew each send so switching between two confident labels stays continuous."""
        dt = 1 / 60 if self.last_time is None else max(0, seconds - self.last_time)
        self.last_time = seconds
        tail = self.hit_strength * math.exp(-max(0.0, seconds - self.hit_time) / 0.32)
        if tail > strength:
            profile, strength = self.hit_profile, tail
        alpha = -math.expm1(-dt / 0.12)
        self.cutoff += alpha * (profile.filter_hz * strength - self.cutoff)
        self.reverb += alpha * (profile.reverb * strength - self.reverb)
        self.sidechain += alpha * (profile.sidechain * strength - self.sidechain)
