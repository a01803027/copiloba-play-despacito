"""Music- & Move-Synchronized LED Shirt Orchestrator (STM32MP257F-DK & macOS).

Supports two wire protocols over BLE Low Energy (Nordic UART Service `6e400002-...`) or USB Serial:
  - `'lr'`   : Compact `L<0..24>` / `R<0..24>` / `OFF` protocol matching the flashed `Playera_LED_ESP32`
               (`38:18:2B:8A:F6:AA`) firmware directly with zero reflashing needed!
  - `'full'` : Extended `CFG ...`, `S<L>,<R>,<E>,<Pal>,<Beat>\\n`, `FX <CODE>,<lvl>\\n`, `OFF\\n` protocol
               for the 120 FPS choreography firmware (`wearable_esp32/playera_led_esp32/playera_led_esp32.ino`).

Supports three lighting modes:
  - `'music'` : Full-strip beat & audio-reactive mode (all LEDs pulse, breathe, and explode in sync with
                the live BPM clock, kicks/snares/chords/melody `events`, song stems, and body drops!).
  - `'limb'`  : Per-sleeve arm-height fill mode for when the strip is mounted along Left & Right sleeves.
  - `'hybrid'`: Best of both worlds — **Chest & Waist follow the rhythm/music** (`E` + `Beat` driven by
                live BPM & audio transients) while **Left & Right Arms track your physical arm heights**
                in limb mode, plus all choreography FX!
"""
from __future__ import annotations

import math

from .ble_transport import WearableTransport, create_wearable_transport
from .protocol import (
    DEFAULT_DEVICE_MAC,
    DEFAULT_DEVICE_NAME,
    DEFAULT_SEGMENTS_PATH,
    STYLE_PALETTE_CYCLES,
    STYLE_PALETTE_IDS,
    StripConfig,
    encode_config,
    encode_fx,
    encode_left_arm,
    encode_off,
    encode_right_arm,
    encode_segments,
    encode_state_frame,
    encode_total_leds,
)

# Map CV-DAW MoveEvent(kind, side) -> 2-char ESP32 choreography FX code.
_MOVE_TO_FX: dict[tuple[str, str], str] = {
    ('HARD_PUNCH', 'left'): 'PL',
    ('HARD_PUNCH', 'right'): 'PR',
    ('LIGHT_PUNCH', 'left'): 'KL',
    ('LIGHT_PUNCH', 'right'): 'KR',
    ('ARM_WAVE', 'lr'): 'WL',
    ('ARM_WAVE', 'rl'): 'WR',
    ('DOUBLE_ARM_RISE', 'both'): 'UP',
    ('OVERHEAD_DROP', 'both'): 'DR',
    ('OPEN_BURST', 'both'): 'DR',
    ('SQUAT_RISE', 'both'): 'DR',
    ('JUMP_HIT', 'both'): 'DR',
    ('ARMS_CROSS_CUT', 'both'): 'XC',
    ('BODY_FREEZE', 'both'): 'FR',
    ('KNEE_STOMP', 'left'): 'KL',
    ('KNEE_STOMP', 'right'): 'KR',
    ('FOOT_STEP', 'left'): 'KL',
    ('FOOT_STEP', 'right'): 'KR',
    ('HIP_DROP_LEFT', 'left'): 'KL',
    ('HIP_DROP_RIGHT', 'right'): 'KR',
}


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


class LedShirtOrchestrator:
    """Bridges `(Features, Composer, events, controls)` -> non-blocking `WearableTransport`."""

    def __init__(
        self,
        transport: WearableTransport,
        config: StripConfig | None = None,
        *,
        state_hz: float = 25.0,
        protocol: str = 'full',
        light_mode: str = 'limb',
    ):
        proto = (protocol or 'full').strip().lower()
        if proto not in ('lr', 'full'):
            raise ValueError(f'Unknown wearable protocol: {protocol!r} (choose lr or full)')
        lmode = (light_mode or 'limb').strip().lower()
        if lmode not in ('music', 'limb', 'hybrid'):
            raise ValueError(f'Unknown wearable light_mode: {light_mode!r} (choose music, limb, or hybrid)')

        self.transport = transport
        self.config = config or StripConfig()
        self.protocol = proto
        self.light_mode = lmode
        self.min_state_interval = 1.0 / max(5.0, min(60.0, state_hz))
        self._last_state_t = -1e9
        self._last_update_t: float | None = None
        self._last_beat_idx: int | None = None
        self._beat_toggle = False
        self._was_tracked = True
        self._was_crossed = False
        self._was_frozen = False
        self._was_squatting = False

        # Music-reactive beat & transient envelope state (0..1 per side).
        self._env_l = 0.0
        self._env_r = 0.0
        self._wave_dir = 0
        self._wave_until = -1e9
        self._last_sent_lr: tuple[int, int] | None = None
        self._last_beat_pulse_t = -1e9
        self._palette_step = 0
        # Smooth freeze fade-out state (arms + chest fade smoothly to 0, then send OFF\n!)
        self._freeze_fade = 1.0
        self._freeze_off_sent = False
        self._freeze_ts: float | None = None
        self._still_since: float | None = None
        self._prev_arm_h: tuple[float, float] | None = None

        # Push strip geometry on extended `'full'` firmware; simple `'lr'` firmware uses L/R/OFF only.
        if self.protocol == 'full':
            if self.config.right_first:
                self.transport.send_event(encode_total_leds(self.config.total_leds))
                self.transport.send_event(encode_segments(self.config))
            else:
                self.transport.send_event(encode_config(self.config))

    def _update_music_envelopes(
        self,
        *,
        ts: float,
        features,
        composer,
        events,
        controls,
        beat_hit: bool,
        beat_idx: int,
        crossed: bool,
        frozen: bool,
    ) -> bool:
        """Update smooth beat- & audio-event-reactive L/R strip envelopes; returns True on strong hit."""
        dt = 0.016 if self._last_update_t is None else max(0.0, min(0.15, ts - self._last_update_t))
        self._last_update_t = ts

        bpm = float(getattr(composer, 'bpm', 110.0) if composer is not None else 110.0)
        bpm = max(60.0, min(200.0, bpm))
        # Decay time adapts cleanly to tempo; slightly snappier in `hybrid` so the Chest beats HARD with big contrast!
        decay_factor = 0.28 if self.light_mode == 'hybrid' else 0.36
        tau = max(0.09, min(0.28, decay_factor * (60.0 / bpm)))
        decay = math.exp(-dt / tau)
        self._env_l *= decay
        self._env_r *= decay

        strong_transient = False

        # Stem activity awareness when a real song is playing (--song Remix or Join-the-Band).
        stem_vols = controls.get('stem_volumes') if isinstance(controls, dict) else None
        rhythm_scale = 1.0
        melodic_floor = 0.0
        if stem_vols and len(stem_vols) == 4:
            rhythm_scale = _clamp01(max(float(stem_vols[0]), float(stem_vols[1])))
            melodic_floor = 0.24 * _clamp01(max(float(stem_vols[2]), float(stem_vols[3])))

        # 1) Quarter-note beat pulse from live BPM clock!
        if beat_hit:
            self._beat_toggle = not self._beat_toggle
            is_downbeat = (beat_idx % 4 == 0)
            beat_power = (1.0 if is_downbeat else 0.88) * max(0.35, rhythm_scale)
            if is_downbeat:
                self._env_l = max(self._env_l, beat_power)
                self._env_r = max(self._env_r, beat_power)
            elif self._beat_toggle:
                self._env_l = max(self._env_l, beat_power)
                self._env_r = max(self._env_r, beat_power * 0.80)
            else:
                self._env_l = max(self._env_l, beat_power * 0.80)
                self._env_r = max(self._env_r, beat_power)
            strong_transient = True

        # 2) Direct musical NOTE_ON audio transients (works in Band, Air, Limbs, Ensemble & Remix!).
        for ev in events or ():
            if getattr(ev, 'kind', -1) != 0:
                continue
            limb = int(getattr(ev, 'limb', 0))
            note = int(getattr(ev, 'note', 60))
            vel = _clamp01(float(getattr(ev, 'value', 0.7)))
            if limb == 3 and note in (36, 49):
                # Kick drum or Crash cymbal -> full-strip slam!
                peak = max(0.85, vel)
                self._env_l = max(self._env_l, peak)
                self._env_r = max(self._env_r, peak)
                strong_transient = True
            elif limb == 3:
                # Snare, Clap, Hi-Hat, Conga, Tom -> crisp alternating shimmer!
                boost = 0.52 * vel
                if note in (38, 39, 60, 62):
                    strong_transient = True
                self._env_l = _clamp01(max(self._env_l, self._env_l + boost * (1.0 if self._beat_toggle else 0.72)))
                self._env_r = _clamp01(max(self._env_r, self._env_r + boost * (0.72 if self._beat_toggle else 1.0)))
            elif limb == 0:
                # Chords / Air Guitar -> warm left-weighted bloom across whole strip!
                self._env_l = _clamp01(max(self._env_l, 0.35 + 0.55 * vel))
                self._env_r = _clamp01(max(self._env_r, 0.25 + 0.38 * vel))
                if vel >= 0.65:
                    strong_transient = True
            elif limb == 1:
                # Lead / Melody / Air Piano -> bright right-weighted bloom!
                self._env_r = _clamp01(max(self._env_r, 0.38 + 0.56 * vel))
                self._env_l = _clamp01(max(self._env_l, 0.26 + 0.38 * vel))
                if vel >= 0.65:
                    strong_transient = True
            elif limb == 2:
                # Bass / Congas -> solid floor punch on both sides!
                b_lvl = 0.30 + 0.45 * vel
                self._env_l = max(self._env_l, b_lvl)
                self._env_r = max(self._env_r, b_lvl)

        # 3) Choreography move accents & continuous posture modulators!
        for mv in getattr(features, 'moves', ()):
            kind = getattr(mv, 'kind', '')
            side = getattr(mv, 'side', 'both')
            inten = _clamp01(float(getattr(mv, 'intensity', 0.9)))
            if kind in ('OVERHEAD_DROP', 'OPEN_BURST', 'SQUAT_RISE', 'JUMP_HIT'):
                self._env_l = 1.0
                self._env_r = 1.0
                strong_transient = True
            elif kind == 'HARD_PUNCH':
                if side == 'left':
                    self._env_l = 1.0
                    self._env_r = max(self._env_r, 0.62 * inten)
                else:
                    self._env_r = 1.0
                    self._env_l = max(self._env_l, 0.62 * inten)
                strong_transient = True
            elif kind == 'ARM_WAVE':
                self._wave_dir = 1 if side == 'lr' else -1
                self._wave_until = ts + 0.70
                strong_transient = True
            elif kind in ('KNEE_STOMP', 'HIP_DROP_LEFT', 'HIP_DROP_RIGHT'):
                self._env_l = max(self._env_l, 0.92 if side == 'left' else 0.72)
                self._env_r = max(self._env_r, 0.92 if side == 'right' else 0.72)
                strong_transient = True

        # Active stereo wave sweep across both sides during ARM_WAVE.
        if ts < self._wave_until and self._wave_dir != 0:
            prog = 1.0 - (self._wave_until - ts) / 0.70
            wave_l = math.sin(math.pi * _clamp01(prog * 1.4)) if self._wave_dir > 0 else math.sin(math.pi * _clamp01((prog - 0.3) * 1.4))
            wave_r = math.sin(math.pi * _clamp01((prog - 0.3) * 1.4)) if self._wave_dir > 0 else math.sin(math.pi * _clamp01(prog * 1.4))
            self._env_l = max(self._env_l, _clamp01(wave_l))
            self._env_r = max(self._env_r, _clamp01(wave_r))

        rise = _clamp01(float(getattr(features, 'soundwave_rise', 0.0)))
        if rise >= 0.15:
            self._env_l = max(self._env_l, 0.30 + 0.70 * rise)
            self._env_r = max(self._env_r, 0.30 + 0.70 * rise)

        energy = _clamp01(float(getattr(features, 'energy', 0.0)))
        squat = _clamp01(float(getattr(features, 'squat_depth', 0.0)))

        # Gentle breathing floor so the strip stays organically alive between beats
        # (lower floor in `hybrid` so Chest rhythm beats slam with maximum contrast!).
        if self.light_mode == 'hybrid':
            floor = min(0.22, 0.06 + 0.08 * energy + 0.5 * melodic_floor)
        else:
            breath = 0.12 + 0.06 * (0.5 + 0.5 * math.sin(ts * (bpm / 30.0) * math.pi))
            floor = min(0.45, breath + 0.18 * energy + melodic_floor)
        self._env_l = max(self._env_l, floor)
        self._env_r = max(self._env_r, floor)

        # Modulate dramatically during Squat Dive, X-Cross Breakdown, or Freeze!
        if crossed or frozen:
            hb = 0.16 + 0.10 * (0.5 + 0.5 * math.sin(ts * 5.0))
            self._env_l = min(self._env_l, hb)
            self._env_r = min(self._env_r, hb)
        elif squat >= 0.20:
            sq_scale = 1.0 - 0.62 * squat
            self._env_l *= sq_scale
            self._env_r *= sq_scale

        return strong_transient

    def update(
        self,
        features,
        composer=None,
        *,
        now: float | None = None,
        events=(),
        controls=None,
    ) -> None:
        """Send instant choreography FX triggers + rate-limited (~25 Hz) music-synced LED frames."""
        import time as _time

        ts = float(now if now is not None else _time.monotonic())

        if not getattr(features, 'tracked', False):
            if self._was_tracked:
                self.transport.send_event(encode_off())
                self._was_tracked = False
                self._last_sent_lr = None
                self._env_l = 0.0
                self._env_r = 0.0
            return
        self._was_tracked = True

        crossed = bool(getattr(features, 'arms_crossed', False))
        frozen = bool(getattr(features, 'body_frozen', False))
        squat_d = float(getattr(features, 'squat_depth', 0.0))
        squatting = squat_d >= 0.48

        # 1) Instant discrete choreography FX events (only sent on extended `'full'` protocol).
        if self.protocol == 'full':
            for mv in getattr(features, 'moves', ()):
                code = _MOVE_TO_FX.get((mv.kind, mv.side))
                if code is None:
                    code = _MOVE_TO_FX.get((mv.kind, 'both'), 'CU')  # Custom Tier 2 ML/DTW dance move -> 'CU'!
                raw_int = float(getattr(mv, 'intensity', 0.9))
                fx_int = min(0.42, raw_int) if mv.kind in ('LIGHT_PUNCH', 'FOOT_STEP') else raw_int
                self.transport.send_event(encode_fx(code, fx_int))

            if crossed and not self._was_crossed:
                self.transport.send_event(encode_fx('XC', 0.90))
            if squatting and not self._was_squatting:
                self.transport.send_event(encode_fx('SD', max(0.55, squat_d)))
        self._was_crossed = crossed
        self._was_frozen = frozen
        self._was_squatting = squatting

        # Smooth freeze detection: explicit `body_frozen` OR sustained physical stillness in hybrid/music mode!
        lh_raw = _clamp01(float(getattr(features, 'left_height', 0.0)))
        rh_raw = _clamp01(float(getattr(features, 'right_height', 0.0)))
        energy_raw = _clamp01(float(getattr(features, 'energy', 0.0)))
        arm_delta = (
            abs(lh_raw - self._prev_arm_h[0]) + abs(rh_raw - self._prev_arm_h[1])
            if self._prev_arm_h is not None else 1.0
        )
        self._prev_arm_h = (lh_raw, rh_raw)
        if self.light_mode in ('hybrid', 'music') and energy_raw < 0.05 and arm_delta < 0.025 and not events:
            if self._still_since is None:
                self._still_since = ts
        else:
            self._still_since = None
        still_frozen = self._still_since is not None and (ts - self._still_since) >= 1.25
        is_frozen = frozen or still_frozen

        f_dt = 0.016 if self._freeze_ts is None else max(0.0, min(0.20, ts - self._freeze_ts))
        self._freeze_ts = ts
        if is_frozen:
            # Smoothly fade arms + chest down over ~1.1s, then send OFF\n to black out all 300 LEDs!
            self._freeze_fade = max(0.0, self._freeze_fade - f_dt / 1.10)
            if self._freeze_fade <= 0.0:
                if not self._freeze_off_sent:
                    self.transport.send_event(encode_off())
                    self._freeze_off_sent = True
                    self._last_sent_lr = None
                return
        else:
            self._freeze_fade = 1.0
            self._freeze_off_sent = False

        # 2) Detect exact quarter-note beat boundary from Composer (4 sixteenth-note ticks = 1 beat!).
        beat_hit = False
        beat_idx = 0
        palette_id = 4
        style_key = 'lofi'
        if composer is not None:
            pm = str(getattr(composer, 'play_mode', '') or '').strip().lower()
            if pm in ('air', 'limbs', 'remix'):
                style_key = pm
            elif hasattr(composer, 'players') and not hasattr(composer, 'genre_key'):
                style_key = 'ensemble'
            else:
                style_key = str(getattr(composer, 'genre_key', 'lofi') or 'lofi').strip().lower()
            palette_id = STYLE_PALETTE_IDS.get(style_key, STYLE_PALETTE_IDS['lofi'])
            tick = int(getattr(composer, 'tick', 0))
            beat_idx = tick // 4
            if self._last_beat_idx is None:
                self._last_beat_idx = beat_idx
            elif beat_idx != self._last_beat_idx:
                self._last_beat_idx = beat_idx
                if getattr(composer, 'beat_active', True) and not (crossed or is_frozen):
                    beat_hit = True
                    # Rotate through the style's sharpest RGB palettes every 2 beats so colors stay vivid & dynamic!
                    if self.light_mode in ('hybrid', 'music') and (beat_idx % 2 == 0):
                        self._palette_step += 1
            if self.light_mode in ('hybrid', 'music'):
                cycle = STYLE_PALETTE_CYCLES.get(style_key)
                if cycle:
                    palette_id = cycle[self._palette_step % len(cycle)]

        # 3) Update real-time music beat/event envelopes when in `'music'` or `'hybrid'` mode.
        strong_hit = False
        if self.light_mode in ('music', 'hybrid'):
            strong_hit = self._update_music_envelopes(
                ts=ts,
                features=features,
                composer=composer,
                events=events,
                controls=controls,
                beat_hit=beat_hit,
                beat_idx=beat_idx,
                crossed=crossed,
                frozen=frozen,
            )

        # Always flush immediately on a beat tick or strong audio hit; otherwise rate-limit to `state_hz`.
        if not (beat_hit or strong_hit) and (ts - self._last_state_t) < self.min_state_interval:
            return
        self._last_state_t = ts

        lh = _clamp01(float(getattr(features, 'left_height', 0.0)))
        rh = _clamp01(float(getattr(features, 'right_height', 0.0)))
        energy = _clamp01(float(getattr(features, 'energy', 0.0)))

        if self.protocol == 'lr':
            # Matches `Playera_LED_ESP32` 0-based side indices `0..24` (`L<idx>`, `R<idx>`).
            max_l = max(0, self.config.left_leds - 1)
            max_r = max(0, self.config.right_leds - 1)
            if self.light_mode == 'music':
                l_idx = int(round(_clamp01(self._env_l) * max_l))
                r_idx = int(round(_clamp01(self._env_r) * max_r))
            else:
                arm_scale = 0.20 if crossed else 1.0
                l_idx = int(round(lh * arm_scale * max_l))
                r_idx = int(round(rh * arm_scale * max_r))
            if (l_idx, r_idx) == self._last_sent_lr and not beat_hit:
                return
            self._last_sent_lr = (l_idx, r_idx)
            self.transport.send_state_batch((
                encode_left_arm(l_idx, max_leds=max_l),
                encode_right_arm(r_idx, max_leds=max_r),
            ))
            return

        # Extended `'full'` protocol (`S<L>,<R>,<E>,<Pal>,<Beat>\n`).
        # On the flashed ESP32 (`fadeToBlackBy(..., 62)` + additive `+= c`, ~4x steady-state gain),
        # keeping E in [4..34] prevents secondary RGB channels from clipping to white so colors stay
        # razor-sharp like calibration mode while `beat_pulse=1` slams the chest cleanly on beats!
        fade = self._freeze_fade
        want_beat = (beat_hit or strong_hit) and not (crossed or is_frozen)
        if self.light_mode == 'music':
            left_fill = int(round(_clamp01(self._env_l) * fade * self.config.left_leds))
            right_fill = int(round(_clamp01(self._env_r) * fade * self.config.right_leds))
            env_avg = _clamp01(max(energy, 0.5 * (self._env_l + self._env_r)))
            energy_int = int(round((4.0 + (env_avg ** 1.6) * 30.0) * fade))
            chest_beat = want_beat and (ts - self._last_beat_pulse_t) >= 0.20
        elif self.light_mode == 'hybrid':
            # Arms follow physical limb heights; Chest & Waist sit deep & pure between beats (E=2..8)
            # and pop sharply (E=32 + Beat=1) on rhythm hits without EVER washing out to white!
            arm_scale = (0.20 if crossed else 1.0) * fade
            left_fill = int(round(lh * arm_scale * self.config.left_leds))
            right_fill = int(round(rh * arm_scale * self.config.right_leds))
            music_env = _clamp01(0.5 * (self._env_l + self._env_r))
            energy_int = int(round((2.0 + (music_env ** 1.8) * 32.0) * fade))
            chest_beat = want_beat and (ts - self._last_beat_pulse_t) >= 0.20
        else:
            arm_scale = (0.20 if crossed else 1.0) * fade
            left_fill = int(round(lh * arm_scale * self.config.left_leds))
            right_fill = int(round(rh * arm_scale * self.config.right_leds))
            energy_int = int(round(energy * 99.0 * fade))
            chest_beat = beat_hit and not is_frozen

        if chest_beat:
            self._last_beat_pulse_t = ts

        self.transport.send_state(
            encode_state_frame(
                left_fill=left_fill,
                right_fill=right_fill,
                energy_0_99=energy_int,
                palette_id=palette_id,
                beat_pulse=chest_beat,
            )
        )

    def standby(self):
        self.transport.send_state(encode_off())
        self._was_tracked = False
        self._last_sent_lr = None
        self._env_l = self._env_r = 0.0

    def close(self) -> None:
        self.transport.close()


def create_shirt_orchestrator(
    mode: str = 'off',
    *,
    leds_spec: str | None = '25,10,25',
    reverse_left: bool = True,
    device_name: str = DEFAULT_DEVICE_NAME,
    address: str | None = DEFAULT_DEVICE_MAC,
    serial_port: str | None = None,
    verbose_mock: bool = True,
    protocol: str = 'lr',
    light_mode: str = 'music',
    segments_file: str | None = None,
) -> LedShirtOrchestrator | None:
    """Build a ready-to-use `LedShirtOrchestrator` from CLI options (returns `None` when `mode == 'off'`)."""
    if segments_file:
        cfg = StripConfig.load_json(segments_file)
    elif leds_spec is None and DEFAULT_SEGMENTS_PATH.is_file():
        cfg = StripConfig.load_json(DEFAULT_SEGMENTS_PATH)
    elif leds_spec is None:
        cfg = StripConfig.default_300()
    else:
        cfg = StripConfig.parse(leds_spec, reverse_left=reverse_left)
    proto = (protocol or 'lr').strip().lower()
    transport = create_wearable_transport(
        mode,
        device_name=device_name,
        address=address,
        serial_port=serial_port,
        verbose_mock=verbose_mock,
        strip_newline=(proto == 'lr' and (mode or '').strip().lower() == 'ble'),
    )
    if transport is None:
        return None
    return LedShirtOrchestrator(transport, config=cfg, protocol=proto, light_mode=light_mode)
