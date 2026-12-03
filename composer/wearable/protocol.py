"""Compact ASCII-over-BLE-NUS protocol & strip geometry for the 5m / 300-LED ESP32 WS2812 Shirt.

Every command is a single `\n`-terminated ASCII line guaranteed <= 20 bytes so it fits inside
a single unfragmented BLE 4.0+ GATT Write-Without-Response packet (default 23-byte ATT MTU ->
20-byte payload), while remaining 100% human-readable in a USB Serial Monitor and backward-
compatible with basic `L<idx>\n`, `R<idx>\n`, and `OFF\n` commands.

Physical 300-LED shirt strip layout (continuous 5m WS2812 on ESP32 GPIO 13, `right_first=True`):
    Waist Lead-In (0 .. w-1) -> Right Arm (.. +r) -> Chest Diagonal (.. +c) -> Left Arm (.. +l) -> Armpit Tail (.. total)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

# Standard Nordic UART Service (NUS) UUIDs — universally supported on BlueZ (STM32), CoreBluetooth (Mac), & ESP32.
NUS_SERVICE_UUID = '6e400001-b5a3-f393-e0a9-e50e24dcca9e'
NUS_RX_CHAR_UUID = '6e400002-b5a3-f393-e0a9-e50e24dcca9e'  # Host writes commands here (Write / WriteWithoutResponse)
NUS_TX_CHAR_UUID = '6e400003-b5a3-f393-e0a9-e50e24dcca9e'  # ESP32 optional telemetry notify

DEFAULT_DEVICE_NAME = 'Playera_LED_ESP32'
DEFAULT_DEVICE_MAC = '38:18:2B:8A:F6:AA'

MAX_STRIP_LEDS = 300
DEFAULT_SEGMENTS_PATH = Path(__file__).resolve().parent / 'segments.json'

# Palette IDs strictly in 0..5 so they work natively on the currently flashed ESP32 firmware
# without clamping into white-accented defaults:
#   0 = Warm Amber / Burnt Orange      1 = Magenta / Cyan / Gold
#   2 = Sunset Orange / Deep Rose      3 = Fiery Coral / Emerald Green / Yellow
#   4 = Neon Hot Pink / Cyber Blue     5 = Electric Lime / Cyan
STYLE_PALETTE_IDS: dict[str, int] = {
    'unplugged': 0,  # Warm Amber & Burnt Orange
    'rock': 0,       # Deep Amber / Fiery Orange
    'disco': 1,      # Hot Magenta, Cyan & Gold
    'remix': 1,      # Club Magenta, Cyan & Gold
    'lofi': 2,       # Sunset Tangerine & Rose
    'afrobeat': 3,   # Tropical Coral, Emerald Green & Yellow
    'latin': 3,      # Fiery Coral & Emerald Green
    'synthwave': 4,  # Outrun Neon Pink, Cyber Blue & Violet (most saturated!)
    'techno': 4,     # Neon Ultraviolet / Cyber Blue (alternates with Lime 5!)
    'air': 4,        # Vivid Neon Pink / Cyber Blue
    'limbs': 4,      # Vivid Neon Pink / Cyber Blue
    'ensemble': 1,   # Festival Magenta / Cyan / Gold
    'dnb': 5,        # Electric Lime & Cyan
}

# Multi-palette color cycles using the sharpest, most saturated RGB palettes (1, 3, 4, 5)
# on the already-flashed ESP32 — avoiding pale warm-white palettes 0 & 2 so colors look razor-sharp!
STYLE_PALETTE_CYCLES: dict[str, tuple[int, ...]] = {
    'disco': (4, 1, 3),        # Neon Pink/Blue -> Hot Magenta/Cyan/Gold -> Coral/Emerald
    'remix': (4, 3, 1, 5),     # Full vivid festival rotation
    'afrobeat': (3, 1, 4),     # Coral/Emerald -> Magenta/Gold -> Neon Pink/Blue
    'latin': (3, 1, 4),        # Coral/Emerald -> Magenta/Gold -> Neon Pink/Blue
    'techno': (4, 5, 1),       # Neon Pink/Blue -> Acid Lime/Cyan -> Magenta/Cyan
    'dnb': (5, 4, 3),          # Electric Lime -> Neon Pink/Blue -> Coral/Emerald
    'synthwave': (4, 1, 3),    # Outrun Pink/Blue -> Magenta/Cyan -> Coral/Emerald
    'rock': (3, 1, 4),         # Fiery Coral/Red -> Hot Magenta/Gold -> Neon Pink/Blue
    'lofi': (4, 2, 1),         # Neon Pink/Violet -> Sunset Rose -> Magenta/Cyan
    'unplugged': (3, 2, 1),    # Coral/Emerald -> Sunset Rose -> Gold/Magenta
    'air': (4, 3, 1),          # Neon Pink/Blue -> Coral/Emerald -> Magenta/Cyan
    'limbs': (3, 4, 1),        # Coral/Emerald -> Neon Pink/Blue -> Magenta/Gold
    'ensemble': (4, 3, 1, 5),  # Vibrant multi-player party cycle
}


@dataclass(frozen=True)
class StripConfig:
    """Configurable pixel counts for the continuous WS2812 shirt strip (up to 300 LEDs).

    Supports BOTH:
      1) Photo 5-zone shirt topology (`right_first=True`, 5m / 300 LEDs):
           Waist Lead-In -> Right Arm -> Chest Diagonal -> Left Arm -> Lower Left Armpit Tail
      2) Legacy 3-zone topology (`right_first=False`):
           Left Arm -> Chest -> Right Arm (with optional `reverse_left=True`)
    """

    left_leds: int = 25
    chest_leds: int = 10
    right_leds: int = 25
    reverse_left: bool = True
    waist_leds: int = 0
    tail_leds: int = 0
    right_first: bool = False

    @property
    def total_leds(self) -> int:
        return self.waist_leds + self.right_leds + self.chest_leds + self.left_leds + self.tail_leds

    @property
    def boundaries(self) -> dict[str, tuple[int, int]]:
        """Return `(start_inclusive, end_exclusive)` pixel index ranges for every zone."""
        if self.right_first:
            w0, w1 = 0, self.waist_leds
            r0, r1 = w1, w1 + self.right_leds
            c0, c1 = r1, r1 + self.chest_leds
            l0, l1 = c1, c1 + self.left_leds
            t0, t1 = l1, l1 + self.tail_leds
            return {
                'waist': (w0, w1),
                'right_arm': (r0, r1),
                'chest': (c0, c1),
                'left_arm': (l0, l1),
                'tail': (t0, t1),
            }
        l0, l1 = 0, self.left_leds
        c0, c1 = l1, l1 + self.chest_leds
        r0, r1 = c1, c1 + self.right_leds
        return {
            'waist': (0, 0),
            'left_arm': (l0, l1),
            'chest': (c0, c1),
            'right_arm': (r0, r1),
            'tail': (r1, r1),
        }

    @classmethod
    def default_300(cls) -> 'StripConfig':
        """Starting 5m / 300-LED estimate matching Waist -> Right Arm -> Chest -> Left Arm -> Tail."""
        return cls(
            waist_leds=15,
            right_leds=115,
            chest_leds=35,
            left_leds=115,
            tail_leds=20,
            reverse_left=False,
            right_first=True,
        )

    @classmethod
    def from_segments(
        cls,
        *,
        waist_leds: int,
        right_leds: int,
        chest_leds: int,
        left_leds: int,
        total_leds: int = MAX_STRIP_LEDS,
    ) -> 'StripConfig':
        """Build a validated 5-zone shirt config (Waist -> Right Arm -> Chest -> Left Arm -> Tail)."""
        if total_leds < 2 or total_leds > MAX_STRIP_LEDS:
            raise ValueError(f'total_leds must be in [2..{MAX_STRIP_LEDS}], got {total_leds}')
        if waist_leds < 0 or right_leds < 1 or chest_leds < 0 or left_leds < 1:
            raise ValueError(
                f'Invalid segment counts: waist={waist_leds}, right={right_leds}, chest={chest_leds}, left={left_leds}'
            )
        used = waist_leds + right_leds + chest_leds + left_leds
        if used > total_leds:
            raise ValueError(f'Segment sum ({used}) exceeds total_leds ({total_leds})')
        return cls(
            waist_leds=waist_leds,
            right_leds=right_leds,
            chest_leds=chest_leds,
            left_leds=left_leds,
            tail_leds=total_leds - used,
            reverse_left=False,
            right_first=True,
        )

    @classmethod
    def parse(cls, spec: str, reverse_left: bool = True) -> 'StripConfig':
        """Parse either:
          - 3-part legacy spec `'left,chest,right'` (e.g. `'25,10,25'` or `'115,35,115'`)
          - 4-part shirt spec `'waist,right,chest,left'` (remaining LEDs up to 300 become tail)
          - 5-part shirt spec `'waist,right,chest,left,tail'` (exact total = sum, <= 300)
        """
        parts = [int(p.strip()) for p in spec.split(',') if p.strip()]
        if len(parts) == 3:
            if any(p < 1 or p > MAX_STRIP_LEDS for p in parts) or sum(parts) > MAX_STRIP_LEDS:
                raise ValueError(
                    f'Expected 3 LED counts left,chest,right in [1..{MAX_STRIP_LEDS}] with sum <= {MAX_STRIP_LEDS}, got {spec!r}'
                )
            return cls(
                left_leds=parts[0],
                chest_leds=parts[1],
                right_leds=parts[2],
                reverse_left=reverse_left,
                right_first=False,
            )
        if len(parts) == 4:
            w, r, c, l = parts
            return cls.from_segments(waist_leds=w, right_leds=r, chest_leds=c, left_leds=l, total_leds=MAX_STRIP_LEDS)
        if len(parts) == 5:
            w, r, c, l, t = parts
            if t < 0:
                raise ValueError(f'tail_leds must be >= 0, got {t}')
            return cls.from_segments(
                waist_leds=w,
                right_leds=r,
                chest_leds=c,
                left_leds=l,
                total_leds=w + r + c + l + t,
            )
        raise ValueError(
            f'Expected 3 (left,chest,right) or 4/5 (waist,right,chest,left[,tail]) LED counts, got {spec!r}'
        )

    def to_dict(self) -> dict:
        return {
            'total_leds': self.total_leds,
            'right_first': self.right_first,
            'waist_leds': self.waist_leds,
            'right_leds': self.right_leds,
            'chest_leds': self.chest_leds,
            'left_leds': self.left_leds,
            'tail_leds': self.tail_leds,
            'reverse_left': self.reverse_left,
            'boundaries': {k: list(v) for k, v in self.boundaries.items()},
        }

    def save_json(self, path: Path | str = DEFAULT_SEGMENTS_PATH) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2) + '\n', encoding='utf-8')
        return out

    @classmethod
    def load_json(cls, path: Path | str = DEFAULT_SEGMENTS_PATH) -> 'StripConfig':
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        if data.get('right_first', True):
            return cls.from_segments(
                waist_leds=int(data.get('waist_leds', 0)),
                right_leds=int(data['right_leds']),
                chest_leds=int(data.get('chest_leds', 0)),
                left_leds=int(data['left_leds']),
                total_leds=int(data.get('total_leds', MAX_STRIP_LEDS)),
            )
        return cls(
            left_leds=int(data['left_leds']),
            chest_leds=int(data['chest_leds']),
            right_leds=int(data['right_leds']),
            reverse_left=bool(data.get('reverse_left', True)),
            right_first=False,
        )


def _clamp_int(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def encode_left_arm(index: int, max_leds: int = MAX_STRIP_LEDS) -> str:
    """Direct arm command: `L<0..max_leds>\\n`."""
    return f'L{_clamp_int(index, 0, max_leds)}\n'


def encode_right_arm(index: int, max_leds: int = MAX_STRIP_LEDS) -> str:
    """Direct arm command: `R<0..max_leds>\\n`."""
    return f'R{_clamp_int(index, 0, max_leds)}\n'


def encode_off() -> str:
    """Turn ALL 300 LEDs off cleanly: `OFF\\n`."""
    return 'OFF\n'


def encode_all_on(brightness_0_99: int = 75) -> str:
    """Light the ENTIRE active strip (`0..total-1`) at brightness `5..99`: `ALL <bri>\\n`."""
    return f'ALL {_clamp_int(brightness_0_99, 5, 99)}\n'


def encode_total_leds(total: int) -> str:
    """Set total active strip LED count (`1..300`): `TOT <N>\\n`."""
    return f'TOT {_clamp_int(total, 1, MAX_STRIP_LEDS)}\n'


def encode_cal_probe(index: int, max_led: int = MAX_STRIP_LEDS - 1) -> str:
    """Light calibration ruler beacon at exact LED index (`0..299`): `CAL <idx>\\n`."""
    return f'CAL {_clamp_int(index, 0, max_led)}\n'


def encode_show_segments() -> str:
    """Hold persistent color-coded segment preview (Yellow/Blue/Green/Red/Purple): `SHOW\\n`."""
    return 'SHOW\n'


def encode_test_pattern() -> str:
    """Trigger 4-second segment calibration preview: `TEST\\n`."""
    return 'TEST\n'


def encode_segments(cfg: StripConfig) -> str:
    """Live-configure 5-zone Waist->Right->Chest->Left->Tail geometry (<= 19 bytes): `SEG <w>,<r>,<c>,<l>\\n`."""
    return f'SEG {cfg.waist_leds},{cfg.right_leds},{cfg.chest_leds},{cfg.left_leds}\n'


def encode_config(cfg: StripConfig) -> str:
    """Legacy 3-segment config (Left->Chest->Right): `CFG <L>,<C>,<R>,<revL>\\n`."""
    return f'CFG {cfg.left_leds},{cfg.chest_leds},{cfg.right_leds},{1 if cfg.reverse_left else 0}\n'


def encode_state_frame(
    *,
    left_fill: int,
    right_fill: int,
    energy_0_99: int,
    palette_id: int,
    beat_pulse: bool,
) -> str:
    """Compact music-synced state frame (<= 16 bytes even at 300 LEDs): `S<L>,<R>,<E>,<P>,<B>\\n`."""
    l_v = _clamp_int(left_fill, 0, MAX_STRIP_LEDS)
    r_v = _clamp_int(right_fill, 0, MAX_STRIP_LEDS)
    e_v = _clamp_int(energy_0_99, 0, 99)
    p_v = _clamp_int(palette_id, 0, 9)
    b_v = 1 if beat_pulse else 0
    return f'S{l_v},{r_v},{e_v},{p_v},{b_v}\n'


def encode_fx(fx_code: str, intensity: float = 1.0) -> str:
    """Trigger a one-shot choreography effect on the ESP32: `FX <CODE>,<10..99>\\n`.

    Supported codes:
      - `PL` / `PR` : Left / Right Hard Punch shockwave
      - `WL` / `WR` : Arm Wave L->R / R->L across entire 300-LED strip
      - `UP`        : Double-Arm Rise warm aurora swell
      - `DR`        : Overhead Drop / Jump / Squat-Rise full-strip burst
      - `XC`        : X-Cross DJ Breakdown (arms dim, chest deep heartbeat)
      - `FR`        : Body Freeze crystal sparkle hold
      - `KL` / `KR` : Left / Right Knee Stomp / Hip Drop chest-to-shoulder bass pulse
      - `SD`        : Squat Dive underwater deep-ocean inward compression wave
      - `CU`        : Custom Tier 2 ML/DTW dance move prismatic spiral bloom
    """
    code = fx_code.strip().upper()[:2]
    lvl = _clamp_int(intensity * 99.0, 10, 99)
    return f'FX {code},{lvl}\n'
