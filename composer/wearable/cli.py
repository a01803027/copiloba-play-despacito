"""Standalone CLI for testing, turning on/off, and interactively calibrating the 300-LED ESP32 WS2812 Shirt.

Usage (works identically on STM32MP257F-DK and macOS):
  1) Turn ON the entire 300-LED strip to verify every LED & power bank headroom:
      python3 -m composer.wearable.cli --mode ble --protocol full --all-on

  2) Turn OFF all 300 LEDs immediately:
      python3 -m composer.wearable.cli --mode ble --protocol full --off

  3) Launch Interactive 300-LED Segment Calibration (walk a white beacon along the shirt
     from Right Waist -> Right Arm -> Chest -> Left Arm -> Lower Left Armpit & save boundaries!):
      python3 -m composer.wearable.cli --mode ble --protocol full --calibrate

  4) Preview your manual/calibrated segment lengths in 5 colors (Yellow/Blue/Green/Red/Purple):
      python3 -m composer.wearable.cli --mode ble --protocol full --leds 15,115,35,115,20 --show-segments

  5) Run a 15-second 124-BPM music-synced lightshow:
      python3 -m composer.wearable.cli --mode ble --protocol full --demo
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time
from .ble_transport import WearableTransport, create_wearable_transport
from .protocol import (
    DEFAULT_DEVICE_MAC,
    DEFAULT_DEVICE_NAME,
    DEFAULT_SEGMENTS_PATH,
    MAX_STRIP_LEDS,
    StripConfig,
    encode_all_on,
    encode_cal_probe,
    encode_config,
    encode_fx,
    encode_left_arm,
    encode_off,
    encode_right_arm,
    encode_segments,
    encode_show_segments,
    encode_state_frame,
    encode_test_pattern,
    encode_total_leds,
)


def _push_geometry(transport: WearableTransport, cfg: StripConfig) -> None:
    """Send full segment geometry to ESP32 (5-zone `TOT`+`SEG` for right-first 300-LED shirt, or legacy `CFG`)."""
    if cfg.right_first:
        transport.send_event(encode_total_leds(cfg.total_leds))
        transport.send_event(encode_segments(cfg))
    else:
        transport.send_event(encode_config(cfg))


def _format_summary(cfg: StripConfig, cursor: int) -> str:
    b = cfg.boundaries
    return (
        f'Beacon LED #{cursor:3d}/{cfg.total_leds - 1} | '
        f'Waist(Y)={cfg.waist_leds} [{b["waist"][0]}..{max(0, b["waist"][1] - 1)}]  '
        f'Right(B)={cfg.right_leds} [{b["right_arm"][0]}..{max(0, b["right_arm"][1] - 1)}]  '
        f'Chest(G)={cfg.chest_leds} [{b["chest"][0]}..{max(0, b["chest"][1] - 1)}]  '
        f'Left(R)={cfg.left_leds} [{b["left_arm"][0]}..{max(0, b["left_arm"][1] - 1)}]  '
        f'Tail(P)={cfg.tail_leds} [{b["tail"][0]}..{max(0, b["tail"][1] - 1)}]  '
        f'Total={cfg.total_leds}'
    )


def run_interactive_calibration(
    transport: WearableTransport,
    initial_cfg: StripConfig,
    save_path: Path,
) -> StripConfig:
    """Interactive terminal calibration wizard for the 5m / 300-LED WS2812 shirt."""
    cfg = initial_cfg if initial_cfg.right_first else StripConfig.default_300()
    total = cfg.total_leds
    # Boundary cut-points along 0..total:
    #   b_waist = end of Waist lead-in (start of Right Arm)
    #   b_right = end of Right Arm     (start of Chest)
    #   b_chest = end of Chest         (start of Left Arm)
    #   b_left  = end of Left Arm      (start of Armpit Tail)
    b_waist = cfg.waist_leds
    b_right = b_waist + cfg.right_leds
    b_chest = b_right + cfg.chest_leds
    b_left = b_chest + cfg.left_leds
    cursor = b_waist

    def rebuild_cfg() -> StripConfig:
        nonlocal b_waist, b_right, b_chest, b_left, total
        total = max(4, min(MAX_STRIP_LEDS, total))
        b_waist = max(0, min(total - 2, b_waist))
        b_right = max(b_waist + 1, min(total - 1, b_right))
        b_chest = max(b_right, min(total - 1, b_chest))
        b_left = max(b_chest + 1, min(total, b_left))
        return StripConfig.from_segments(
            waist_leds=b_waist,
            right_leds=b_right - b_waist,
            chest_leds=b_chest - b_right,
            left_leds=b_left - b_chest,
            total_leds=total,
        )

    cfg = rebuild_cfg()
    _push_geometry(transport, cfg)
    transport.send_event(encode_cal_probe(cursor))

    print('\n=== CV-DAW 300-LED Shirt Interactive Segment Calibrator ===')
    print('Physical order: ESP32 (Right Waist) -> Right Arm -> Chest -> Left Arm -> Lower Left Armpit')
    print('Commands:')
    print('  <num>              Jump white beacon to exact LED index (0..299), e.g. `120`')
    print('  + / +5 / +10 / -5  Step beacon forward/backward along the strip')
    print('  1 or w             Mark WAIST LEAD-IN end  (start of Right Arm) = current beacon')
    print('  2 or r             Mark RIGHT ARM end      (start of Chest)     = current beacon')
    print('  3 or c             Mark CHEST end          (start of Left Arm)  = current beacon')
    print('  4 or l             Mark LEFT ARM end       (start of Tail)      = current beacon')
    print('  5 or t             Mark TOTAL strip length = current beacon + 1 (default 300)')
    print('  seg w,r,c,l[,tail] Set all segment lengths manually at once (e.g. `seg 15,115,35,115,20`)')
    print('  show               Preview all 5 color-coded zones on shirt (Y / B / G / R / P)')
    print('  all [bri]          Light ALL active LEDs (default 75%)')
    print('  off                Turn ALL 300 LEDs completely OFF')
    print('  s or save          Save calibrated segments to JSON & print CLI flags')
    print('  q                  Turn LEDs OFF and quit\n')

    while True:
        print(_format_summary(cfg, cursor))
        try:
            raw = input('cal> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not raw:
            continue
        low = raw.lower()

        if low in ('q', 'quit', 'exit'):
            break
        if low == 'off':
            transport.send_event(encode_off())
            print('  -> Sent OFF (all 300 LEDs cleared).')
            continue
        if low == 'all' or low.startswith('all '):
            parts = low.split()
            bri = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 75
            transport.send_event(encode_total_leds(cfg.total_leds))
            transport.send_event(encode_all_on(bri))
            print(f'  -> Sent ALL {bri}% across all {cfg.total_leds} LEDs.')
            continue
        if low == 'show':
            _push_geometry(transport, cfg)
            transport.send_event(encode_show_segments())
            print('  -> Showing 5-zone color map: Yellow=Waist | Blue=RightArm | Green=Chest | Red=LeftArm | Purple=Tail')
            continue
        if low in ('s', 'save'):
            out = cfg.save_json(save_path)
            _push_geometry(transport, cfg)
            spec = f'{cfg.waist_leds},{cfg.right_leds},{cfg.chest_leds},{cfg.left_leds},{cfg.tail_leds}'
            print(f'  -> Saved calibrated 300-LED layout to: {out}')
            print(f'  -> Use with CLI: --wearable ble --wearable-protocol full --wearable-leds {spec}')
            continue
        if low.startswith('seg '):
            spec_str = raw[4:].strip()
            try:
                cfg = StripConfig.parse(spec_str)
                if not cfg.right_first:
                    raise ValueError('Use 4 or 5 comma-separated numbers: waist,right,chest,left[,tail]')
                total = cfg.total_leds
                b_waist = cfg.waist_leds
                b_right = b_waist + cfg.right_leds
                b_chest = b_right + cfg.chest_leds
                b_left = b_chest + cfg.left_leds
                _push_geometry(transport, cfg)
                transport.send_event(encode_show_segments())
                print(f'  -> Applied manual segments & showing color map!')
            except ValueError as exc:
                print(f'  ! {exc}')
            continue

        # Boundary marking shortcuts (1/w, 2/r, 3/c, 4/l, 5/t)
        if low in ('1', 'w', 'waist'):
            b_waist = cursor
            cfg = rebuild_cfg()
            _push_geometry(transport, cfg)
            print(f'  -> Marked Waist Lead-In = {cfg.waist_leds} LEDs (0..{max(0, b_waist - 1)}).')
            continue
        if low in ('2', 'r', 'right'):
            b_right = cursor
            cfg = rebuild_cfg()
            _push_geometry(transport, cfg)
            print(f'  -> Marked Right Arm = {cfg.right_leds} LEDs ({b_waist}..{b_right - 1}).')
            continue
        if low in ('3', 'c', 'chest'):
            b_chest = cursor
            cfg = rebuild_cfg()
            _push_geometry(transport, cfg)
            print(f'  -> Marked Chest Diagonal = {cfg.chest_leds} LEDs ({b_right}..{b_chest - 1}).')
            continue
        if low in ('4', 'l', 'left'):
            b_left = cursor
            cfg = rebuild_cfg()
            _push_geometry(transport, cfg)
            print(f'  -> Marked Left Arm = {cfg.left_leds} LEDs ({b_chest}..{b_left - 1}), Tail = {cfg.tail_leds} LEDs.')
            continue
        if low in ('5', 't', 'total'):
            total = max(4, min(MAX_STRIP_LEDS, cursor + 1))
            cfg = rebuild_cfg()
            _push_geometry(transport, cfg)
            print(f'  -> Marked Total Strip Length = {cfg.total_leds} LEDs (0..{cfg.total_leds - 1}).')
            continue

        # Beacon movement: +, -, +N, -N, or direct integer 0..299
        delta: int | None = None
        if raw == '+':
            delta = 1
        elif raw == '-':
            delta = -1
        elif (raw.startswith('+') or raw.startswith('-')) and raw[1:].isdigit():
            delta = int(raw)
        elif raw.isdigit():
            cursor = max(0, min(MAX_STRIP_LEDS - 1, int(raw)))
            transport.send_event(encode_cal_probe(cursor))
            continue

        if delta is not None:
            cursor = max(0, min(MAX_STRIP_LEDS - 1, cursor + delta))
            transport.send_event(encode_cal_probe(cursor))
            continue

        print(f'  ! Unknown command {raw!r}. Type a number (0..299), +5, -5, 1..5, seg w,r,c,l, show, all, off, save, or q.')

    transport.send_event(encode_off())
    time.sleep(0.25)
    return cfg


def main():
    p = argparse.ArgumentParser(description='CV-DAW 300-LED ESP32 Wearable Shirt Calibration & BLE Test Tool')
    p.add_argument('--mode', choices=('ble', 'serial', 'mock'), default='ble')
    p.add_argument('--name', default=DEFAULT_DEVICE_NAME, help=f'BLE peripheral name (default: {DEFAULT_DEVICE_NAME})')
    p.add_argument('--addr', default=DEFAULT_DEVICE_MAC, help=f'BLE MAC / UUID (default: {DEFAULT_DEVICE_MAC})')
    p.add_argument('--protocol', choices=('lr', 'full'), default='full',
                   help='Wire protocol: full = 300-LED SEG/CAL/ALL/SHOW/S/FX/OFF (default), lr = legacy L/R/OFF')
    p.add_argument('--port', default=None, help='USB Serial port when --mode serial')
    p.add_argument('--leds', default=None,
                   help='Segment lengths: 4/5-part waist,right,chest,left[,tail] (e.g. 15,115,35,115,20) or legacy left,chest,right')
    p.add_argument('--segments-file', type=Path, default=DEFAULT_SEGMENTS_PATH,
                   help=f'Path to save/load calibrated JSON segments (default: {DEFAULT_SEGMENTS_PATH})')
    p.add_argument('--no-reverse-left', action='store_true', help='Do not invert left-arm shoulder->wrist indexing (legacy CFG)')
    p.add_argument('--calibrate', action='store_true', help='Launch interactive 300-LED segment calibration wizard')
    p.add_argument('--all-on', nargs='?', const=75, type=int, default=None,
                   help='Light the ENTIRE 300-LED strip at brightness 5..99 (default 75) until Ctrl+C')
    p.add_argument('--probe', type=int, default=None, help='Jump calibration beacon directly to LED index 0..299')
    p.add_argument('--show-segments', action='store_true', help='Hold 5-color segment map on shirt until Ctrl+C')
    p.add_argument('--test-segments', action='store_true', help='Show 4s color-coded segment preview')
    p.add_argument('--demo', action='store_true', help='Run 15s 124-BPM music & dance FX showcase')
    p.add_argument('--off', action='store_true', help='Turn ALL 300 LEDs OFF and exit')
    args = p.parse_args()

    if args.leds is not None:
        cfg = StripConfig.parse(args.leds, reverse_left=not args.no_reverse_left)
    elif args.segments_file.is_file():
        cfg = StripConfig.load_json(args.segments_file)
    else:
        cfg = StripConfig.default_300()

    init_cmds: tuple[str, ...] = ()
    if args.protocol == 'full' and not args.off:
        init_cmds = (
            (encode_total_leds(cfg.total_leds), encode_segments(cfg))
            if cfg.right_first
            else (encode_config(cfg),)
        )

    transport = create_wearable_transport(
        args.mode,
        device_name=args.name,
        address=args.addr,
        serial_port=args.port,
        initial_commands=init_cmds,
        verbose_mock=(args.mode == 'mock'),
        strip_newline=(args.protocol == 'lr' and args.mode == 'ble'),
    )
    assert transport is not None

    try:
        if args.mode == 'ble':
            print(f'Scanning for BLE shirt "{args.name}" ({args.addr})...', flush=True)
            deadline = time.monotonic() + 10.0
            while not transport.connected and time.monotonic() < deadline:
                time.sleep(0.1)
            if not transport.connected:
                print('WARNING: BLE device not found within 10s (continuing in background auto-connect).', flush=True)

        if args.off:
            transport.send_event(encode_off())
            time.sleep(0.4)
            print('Sent OFF to turn all 300 LEDs off.', flush=True)
            return

        if args.calibrate:
            run_interactive_calibration(transport, cfg, args.segments_file)
            return

        if args.all_on is not None:
            print(f'Lighting ALL {cfg.total_leds} LEDs at {args.all_on}% brightness (Press Ctrl+C to turn OFF)...', flush=True)
            transport.send_event(encode_total_leds(cfg.total_leds))
            transport.send_event(encode_all_on(args.all_on))
            try:
                while True:
                    time.sleep(0.25)
            except KeyboardInterrupt:
                print('\nTurning all 300 LEDs OFF...', flush=True)
                transport.send_event(encode_off())
                time.sleep(0.3)
            return

        if args.probe is not None:
            idx = max(0, min(MAX_STRIP_LEDS - 1, args.probe))
            print(f'Lighting calibration beacon at LED #{idx} (Press Ctrl+C to turn OFF)...', flush=True)
            transport.send_event(encode_cal_probe(idx))
            try:
                while True:
                    time.sleep(0.25)
            except KeyboardInterrupt:
                transport.send_event(encode_off())
                time.sleep(0.3)
            return

        if args.show_segments:
            print(f'Showing 5-color segment map ({cfg.to_dict()}) — Press Ctrl+C to turn OFF...', flush=True)
            _push_geometry(transport, cfg)
            transport.send_event(encode_show_segments())
            try:
                while True:
                    time.sleep(0.25)
            except KeyboardInterrupt:
                transport.send_event(encode_off())
                time.sleep(0.3)
            return

        if args.test_segments:
            print(f'Sending segment geometry + 4s TEST preview ({cfg.total_leds} LEDs)...', flush=True)
            _push_geometry(transport, cfg)
            transport.send_event(encode_test_pattern())
            time.sleep(4.2)

        if args.demo:
            print(f'Running 15s 124-BPM music-synced LED showcase (protocol={args.protocol}, total={cfg.total_leds})...', flush=True)
            bpm = 124.0
            beat_period = 60.0 / bpm
            started = time.monotonic()
            last_beat = -1
            max_l = max(0, cfg.left_leds - 1)
            max_r = max(0, cfg.right_leds - 1)
            fx_schedule = [
                (2.0, 'PL'),
                (3.2, 'PR'),
                (5.0, 'WL'),
                (7.2, 'WR'),
                (9.2, 'UP'),
                (11.2, 'DR'),
                (13.0, 'CU'),
            ]
            fx_idx = 0
            while (time.monotonic() - started) < 15.0:
                t = time.monotonic() - started
                beat_num = int(t / beat_period)
                beat_hit = beat_num != last_beat
                last_beat = beat_num
                beat_frac = (t % beat_period) / beat_period

                if args.protocol == 'lr':
                    pulse = math.exp(-3.4 * beat_frac)
                    lvl = 0.18 + 0.82 * pulse
                    l_idx = int(round(lvl * max_l))
                    r_idx = int(round((lvl if beat_num % 2 == 0 else lvl * 0.88) * max_r))
                    transport.send_state_batch((
                        encode_left_arm(l_idx, max_leds=max_l),
                        encode_right_arm(r_idx, max_leds=max_r),
                    ))
                else:
                    while fx_idx < len(fx_schedule) and t >= fx_schedule[fx_idx][0]:
                        code = fx_schedule[fx_idx][1]
                        print(f'  t={t:4.1f}s -> FX {code}', flush=True)
                        transport.send_event(encode_fx(code, 0.95))
                        fx_idx += 1

                    lh = 0.5 + 0.45 * math.sin(t * 2.1)
                    rh = 0.5 + 0.45 * math.cos(t * 1.7)
                    energy = 0.15 + 0.45 * math.exp(-3.8 * beat_frac)
                    transport.send_state(
                        encode_state_frame(
                            left_fill=int(round(lh * cfg.left_leds)),
                            right_fill=int(round(rh * cfg.right_leds)),
                            energy_0_99=int(round(energy * 99)),
                            palette_id=(1, 4, 3, 2, 5, 0)[int(t // 2.5) % 6],
                            beat_pulse=beat_hit,
                        )
                    )
                time.sleep(0.04)
            transport.send_event(encode_off())
            time.sleep(0.3)
    finally:
        transport.close()


if __name__ == '__main__':
    main()
