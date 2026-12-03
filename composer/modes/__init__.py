"""Selectable Play Modes (Band, 4-Limb Mapper, Air Instruments)."""
from .air_instruments import AIR_INSTRUMENTS, AIR_LABELS, GUITAR_STRING_HEIGHTS, AirInstrumentMode
from .calibrator import BodyExpressionCalibrator
from .core_conductor import CoreBodyConductor
from .instruments import (
    INSTRUMENTS,
    INSTRUMENT_ORDER,
    LIMB_RIGS,
    InstrumentSpec,
    LimbRig,
    parse_limb_assignment,
)
from .limb_mapper import LimbMapperMode
from .router import (
    EXTENDED_STYLES,
    EXTENDED_STYLE_ORDER,
    PLAY_MODES,
    PLAY_MODE_LABELS,
    PerformanceController,
)

__all__ = [
    'AIR_INSTRUMENTS',
    'AIR_LABELS',
    'AirInstrumentMode',
    'BodyExpressionCalibrator',
    'CoreBodyConductor',
    'EXTENDED_STYLES',
    'EXTENDED_STYLE_ORDER',
    'GUITAR_STRING_HEIGHTS',
    'INSTRUMENTS',
    'INSTRUMENT_ORDER',
    'InstrumentSpec',
    'LIMB_RIGS',
    'LimbMapperMode',
    'LimbRig',
    'PLAY_MODES',
    'PLAY_MODE_LABELS',
    'PerformanceController',
    'parse_limb_assignment',
]
