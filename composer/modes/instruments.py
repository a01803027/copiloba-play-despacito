"""Playable Instrument Catalog, Curated 4-Limb Rigs & Smart Harmonic Scale Lock."""
from __future__ import annotations

from dataclasses import dataclass

# Frozen C++20 Preset IDs matching `realtime/dsp_primitives.hpp` and `docs/PARALLEL_AGENTS_PLAN.md`.
PRESET_ANALOG_PAD = 8
PRESET_RHODES_KEYS = 9
PRESET_SUPERSAW_LEAD = 10
PRESET_MOOG_SUB_BASS = 11
PRESET_DRUMS_HOUSE = 12
PRESET_DRUMS_STUDIO = 13
PRESET_DRUMS_LATIN = 14
PRESET_DRUMS_ORGANIC = 17
PRESET_GRAND_PIANO = 18
PRESET_NYLON_GUITAR = 19
PRESET_STEEL_GUITAR = 20
PRESET_ELECTRIC_GUITAR = 21
PRESET_ELECTRIC_BASS = 22
PRESET_UPRIGHT_BASS = 23
PRESET_MARIMBA = 25


@dataclass(frozen=True)
class InstrumentSpec:
    key: str
    label: str
    short_label: str
    preset_id: int
    role: str  # 'piano' | 'guitar' | 'bass' | 'drums' | 'perc' | 'synth' | 'bells'
    base_octave_midi: int
    chordal_on_left: bool = True


INSTRUMENTS: dict[str, InstrumentSpec] = {
    'nylon_guitar': InstrumentSpec('nylon_guitar', 'Acoustic Nylon Guitar', 'Nylon Gtr', PRESET_NYLON_GUITAR, 'guitar', 52, True),
    'electric_guitar': InstrumentSpec('electric_guitar', 'Electric Tube Guitar', 'Elec Gtr', PRESET_ELECTRIC_GUITAR, 'guitar', 55, True),
    'drums': InstrumentSpec('drums', 'Studio Acoustic Drums', 'Drums', PRESET_DRUMS_STUDIO, 'drums', 36, False),
    'rhodes': InstrumentSpec('rhodes', 'Studio Rhodes Keys', 'Rhodes', PRESET_RHODES_KEYS, 'piano', 55, True),
    'marimba': InstrumentSpec('marimba', 'Marimba', 'Marimba', PRESET_MARIMBA, 'mallet', 55, False),
    'synth': InstrumentSpec('synth', 'Prophet Synth Lead', 'Synth', PRESET_SUPERSAW_LEAD, 'synth', 60, False),
}

INSTRUMENT_ORDER: tuple[str, ...] = tuple(INSTRUMENTS.keys())


@dataclass(frozen=True)
class LimbRig:
    key: str
    label: str
    limbs: tuple[str, str, str, str]  # (L_ARM=0, R_ARM=1, L_LEG=2, R_LEG=3)


LIMB_RIGS: tuple[LimbRig, ...] = (
    LimbRig('guitars', 'Guitarras y bateria', ('nylon_guitar', 'electric_guitar', 'synth', 'drums')),
    LimbRig('keys', 'Rhodes y sintetizador', ('rhodes', 'synth', 'rhodes', 'drums')),
    LimbRig('acoustic', 'Nylon y Rhodes', ('nylon_guitar', 'rhodes', 'electric_guitar', 'drums')),
    LimbRig('full_drum_perc', 'Bateria en cuatro extremidades', ('drums', 'drums', 'drums', 'drums')),
)


def parse_limb_assignment(spec: str) -> tuple[str, str, str, str]:
    """Parse `'nylon_guitar,electric_guitar,synth,drums'` or a rig key into 4 validated instrument keys."""
    cleaned = (spec or '').strip().lower()
    for rig in LIMB_RIGS:
        if cleaned == rig.key:
            return rig.limbs
    parts = [p.strip().lower() for p in cleaned.split(',') if p.strip()]
    if len(parts) != 4:
        avail = ', '.join(INSTRUMENT_ORDER)
        raise ValueError(f'Expected 4 comma-separated instruments (L_ARM,R_ARM,L_LEG,R_LEG) from [{avail}], got {spec!r}')
    for p in parts:
        if p not in INSTRUMENTS:
            avail = ', '.join(INSTRUMENT_ORDER)
            raise ValueError(f'Unknown instrument {p!r}; choose from [{avail}]')
    return (parts[0], parts[1], parts[2], parts[3])
