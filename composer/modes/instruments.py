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
PRESET_CHRISTMAS_BELLS = 24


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
    'piano': InstrumentSpec('piano', 'Studio Grand Piano', 'Grand Piano', PRESET_GRAND_PIANO, 'piano', 60, True),
    'nylon_guitar': InstrumentSpec('nylon_guitar', 'Acoustic Nylon Guitar', 'Nylon Gtr', PRESET_NYLON_GUITAR, 'guitar', 52, True),
    'steel_guitar': InstrumentSpec('steel_guitar', 'Steel-String Guitar', 'Steel Gtr', PRESET_STEEL_GUITAR, 'guitar', 52, True),
    'electric_guitar': InstrumentSpec('electric_guitar', 'Electric Tube Guitar', 'Elec Gtr', PRESET_ELECTRIC_GUITAR, 'guitar', 55, True),
    'electric_bass': InstrumentSpec('electric_bass', 'Electric Slap Bass', 'Slap Bass', PRESET_ELECTRIC_BASS, 'bass', 36, False),
    'upright_bass': InstrumentSpec('upright_bass', 'Upright Acoustic Bass', 'Upright Bass', PRESET_UPRIGHT_BASS, 'bass', 36, False),
    'drums': InstrumentSpec('drums', 'Studio Acoustic Drums', 'Drums', PRESET_DRUMS_STUDIO, 'drums', 36, False),
    'latin_perc': InstrumentSpec('latin_perc', 'Latin & Funk Percussion', 'Latin Perc', PRESET_DRUMS_LATIN, 'perc', 36, False),
    'rhodes': InstrumentSpec('rhodes', 'Studio Rhodes Keys', 'Rhodes', PRESET_RHODES_KEYS, 'piano', 55, True),
    'synth': InstrumentSpec('synth', 'Prophet Synth Lead', 'Synth', PRESET_SUPERSAW_LEAD, 'synth', 60, False),
    'christmas_bells': InstrumentSpec('christmas_bells', 'Christmas Sleigh & Celesta', 'Xmas Bells', PRESET_CHRISTMAS_BELLS, 'bells', 64, True),
}

INSTRUMENT_ORDER: tuple[str, ...] = tuple(INSTRUMENTS.keys())


@dataclass(frozen=True)
class LimbRig:
    key: str
    label: str
    limbs: tuple[str, str, str, str]  # (L_ARM=0, R_ARM=1, L_LEG=2, R_LEG=3)


LIMB_RIGS: tuple[LimbRig, ...] = (
    LimbRig(
        key='rock_funk_band',
        label='Rock/Funk One-Person Band',
        limbs=('steel_guitar', 'electric_guitar', 'electric_bass', 'drums'),
    ),
    LimbRig(
        key='piano_jazz_trio',
        label='Grand Piano & Upright Trio',
        limbs=('piano', 'piano', 'upright_bass', 'drums'),
    ),
    LimbRig(
        key='acoustic_fiesta',
        label='Acoustic Guitar, Piano & Congas',
        limbs=('nylon_guitar', 'piano', 'latin_perc', 'electric_bass'),
    ),
    LimbRig(
        key='full_drum_perc',
        label='4-Limb Drum & Percussion Kit',
        limbs=('latin_perc', 'drums', 'drums', 'drums'),
    ),
)


def parse_limb_assignment(spec: str) -> tuple[str, str, str, str]:
    """Parse `'piano,electric_guitar,electric_bass,drums'` or a rig key into 4 validated instrument keys."""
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
