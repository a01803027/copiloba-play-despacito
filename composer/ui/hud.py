"""Studio performance HUD, interactive AR instrument zones, and live keyboard controls for CV-DAW."""
from __future__ import annotations

import math
import time
from ..modes.air_instruments import DRUM_ZONES, GUITAR_HALF_WIDTH, GUITAR_STRING_HEIGHTS, note_name
from ..remix import STEM_NAMES
from ..styles import STYLE_ORDER


def _available_styles(composer) -> tuple[str, ...]:
    return getattr(composer, 'style_order', STYLE_ORDER)


def handle_window_key(key: int, composer) -> bool:
    """Handle live shortcuts for styles (1-8), play modes (M), instruments/rigs (I, Z/X/C/V), beat & BPM."""
    if key == ord('q'):
        return True

    styles = _available_styles(composer)
    song_loaded = bool(getattr(composer, 'song_loaded', False))
    if song_loaded and key in (ord('7'), ord('8'), ord('9'), ord('0')):
        idx = (ord('7'), ord('8'), ord('9'), ord('0')).index(key)
        print(composer.toggle_stem_mute(idx), flush=True)
        return False
    if song_loaded and key in (ord('r'), ord('R')):
        print(composer.restart_song(), flush=True)
        return False
    if song_loaded and key in (ord('u'), ord('U')):
        print(composer.toggle_tape_stop(), flush=True)
        return False

    direct_keys = (ord('1'), ord('2'), ord('3'), ord('4'), ord('5'), ord('6'), ord('7'), ord('8'))
    if key in direct_keys:
        idx = direct_keys.index(key)
        if idx < len(styles):
            composer.set_genre(styles[idx])
            print(f'Estilo [{idx + 1}/{len(styles)}]: {composer.preset} ({composer.bpm:.0f} BPM)', flush=True)
    elif key in (ord('n'), ord('N'), ord(']')):
        composer.cycle_genre(1)
        idx = styles.index(composer.genre_key) + 1 if composer.genre_key in styles else 1
        print(f'Estilo [{idx}/{len(styles)}]: {composer.preset} ({composer.bpm:.0f} BPM)', flush=True)
    elif key in (ord('p'), ord('P'), ord('[')):
        composer.cycle_genre(-1)
        idx = styles.index(composer.genre_key) + 1 if composer.genre_key in styles else 1
        print(f'Estilo [{idx}/{len(styles)}]: {composer.preset} ({composer.bpm:.0f} BPM)', flush=True)
    elif key in (ord('m'), ord('M')) and hasattr(composer, 'cycle_play_mode'):
        msg = composer.cycle_play_mode(1)
        print(f'Modo de juego: {msg}', flush=True)
    elif key in (ord('i'), ord('I')) and hasattr(composer, 'cycle_sub_option'):
        msg = composer.cycle_sub_option(1)
        print(f'Instrumento / Rig: {msg}', flush=True)
    elif key in (ord('z'), ord('Z')) and hasattr(composer, 'cycle_single_limb'):
        print(composer.cycle_single_limb(0, 1), flush=True)
    elif key in (ord('x'), ord('X')) and hasattr(composer, 'cycle_single_limb'):
        print(composer.cycle_single_limb(1, 1), flush=True)
    elif key in (ord('c'), ord('C')) and hasattr(composer, 'cycle_single_limb'):
        print(composer.cycle_single_limb(2, 1), flush=True)
    elif key in (ord('v'), ord('V')) and hasattr(composer, 'cycle_single_limb'):
        print(composer.cycle_single_limb(3, 1), flush=True)
    elif key in (ord('t'), ord('T')):
        locked = composer.toggle_tempo_lock()
        print(f'BPM {"bloqueado" if locked else "sincronizado con el cuerpo"} ({composer.bpm:.0f} BPM)', flush=True)
    elif key in (ord('b'), ord('B'), ord(' ')):
        active = composer.toggle_beat()
        print(f'Beat: {"ON" if active else "OFF"}', flush=True)
    return False


def _draw_air_overlay(cv2, image, air_mode) -> None:
    h, w = image.shape[:2]
    pose = air_mode.pose
    if pose is None:
        return
    cx, cy = pose.origin
    sx, sy = pose.scale
    white = (170, 230, 255)
    active = (90, 255, 175)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def pixel_x(x):
        return max(10, min(w - 10, int(w * (cx + sx * x))))

    def pixel_y(y):
        return max(30, min(h - 38, int(h * (cy + sy * y))))

    if air_mode.instrument == 'guitar':
        left, right = pixel_x(-GUITAR_HALF_WIDTH), pixel_x(GUITAR_HALF_WIDTH)
        neck_tilt = max(-0.045, min(0.045, (pose.hands[0][1] - 0.45) * 0.10)) if pose.hands[0] is not None else 0.0
        cv2.putText(image, air_mode.current_chord_name, (left, pixel_y(GUITAR_STRING_HEIGHTS[0]) - 10),
                    font, 0.95, white, 2, cv2.LINE_AA)
        for i, height in enumerate(GUITAR_STRING_HEIGHTS):
            dt_hit = pose.timestamp - air_mode.last_string_hit[i]
            lit = dt_hit < 0.22
            y_l = pixel_y(height + neck_tilt * (0.40 + GUITAR_HALF_WIDTH))
            y_r = pixel_y(height + neck_tilt * (0.40 - GUITAR_HALF_WIDTH))
            if lit:
                vib = int(round(5.0 * math.sin(dt_hit * 95.0) * max(0.0, 1.0 - dt_hit / 0.22)))
                mid_x = (left + right) // 2
                mid_y = (y_l + y_r) // 2 + vib
                cv2.line(image, (left, y_l), (mid_x, mid_y), active, 3, cv2.LINE_AA)
                cv2.line(image, (mid_x, mid_y), (right, y_r), active, 3, cv2.LINE_AA)
            else:
                cv2.line(image, (left, y_l), (right, y_r), white, 1, cv2.LINE_AA)
        if air_mode.settings.diagnostics:
            index, hit = air_mode.last_strummed_strings
            if index >= 0 and pose.timestamp - hit < 0.55:
                cv2.putText(image, f'Cuerda {index + 1}', (left, pixel_y(1.16)), font, 0.55, active, 2)
    elif air_mode.instrument == 'piano':
        # Translucent AR 2-hand keyboard bed showing in-scale keys, active notes & wrist cursors!
        half_w = air_mode.settings.piano_width * 0.5
        kb_l, kb_r = pixel_x(-half_w), pixel_x(half_w)
        kb_top, kb_bot = pixel_y(-0.04), pixel_y(0.42)
        keys_n = air_mode.settings.piano_octaves * 12
        base_c = 60 - (air_mode.settings.piano_octaves // 2) * 12
        scale_pcs = {(air_mode.style.base_midi + s) % 12 for s in air_mode.style.scale}
        key_w = max(4, (kb_r - kb_l) // max(1, keys_n))
        for k in range(keys_n):
            midi = base_c + k
            kx0 = kb_l + int((kb_r - kb_l) * k / keys_n)
            kx1 = kb_l + int((kb_r - kb_l) * (k + 1) / keys_n) - 1
            is_playing = midi in air_mode.playing_notes
            in_scale = (midi % 12) in scale_pcs
            col = active if is_playing else ((190, 225, 245) if in_scale else (65, 75, 95))
            thick = -1 if is_playing else 1
            cv2.rectangle(image, (kx0, kb_top), (max(kx0 + 1, kx1), kb_bot), col, thick)
        for hand in pose.hands:
            if hand is not None and abs(hand[0]) <= half_w:
                cv2.circle(image, (pixel_x(hand[0]), pixel_y(hand[1])), 8, (80, 245, 255), 2, cv2.LINE_AA)
        notes = '  '.join(map(note_name, sorted(air_mode.playing_notes))) or '-'
        cv2.putText(image, f'Piano  {notes}', (kb_l, max(158, kb_top - 8)), font, 0.65, white, 2, cv2.LINE_AA)
    else:
        hit, timestamp = air_mode.last_pad_hit
        levels = (pose.face_height, 0.0, 0.58)
        x_cols = (-0.72, 0.72)
        for side, column in enumerate(DRUM_ZONES):
            for height, (_, label) in zip(levels, column):
                dt_hit = pose.timestamp - timestamp
                is_hit = label == hit and dt_hit < 0.26
                color = active if is_hit else white
                px, py = pixel_x(x_cols[side]), pixel_y(height)
                rad = 32 if is_hit else 24
                cv2.circle(image, (px, py), rad, color, 2 if is_hit else 1, cv2.LINE_AA)
                if is_hit:
                    ripple_r = rad + int(dt_hit * 120)
                    cv2.circle(image, (px, py), ripple_r, active, 1, cv2.LINE_AA)
                cv2.putText(image, label, (max(8, px - 36), py + 5), font, 0.46, color, 2 if is_hit else 1, cv2.LINE_AA)
        hh_tag = 'Hi-hat OPEN (pie izq)' if getattr(air_mode, 'hihat_open', False) else 'Hi-hat (pie izquierdo)'
        for label, key_lbl, x in ((hh_tag, 'Hi-hat', 0.10), ('Bombo (pie derecho)', 'Bombo', 0.60)):
            color = active if hit == key_lbl and pose.timestamp - timestamp < 0.24 else white
            cv2.putText(image, label, (int(w * x), h - 42), font, 0.44, color, 1, cv2.LINE_AA)


def draw_hud(cv2, image, features, composer, flash_state=None, rec_status=None):
    """Draw translucent studio HUD with mode/instrument badges, AR strings/pads."""
    h, w = image.shape[:2]
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 144), (14, 16, 22), -1)
    cv2.rectangle(overlay, (0, h - 30), (w, h), (14, 16, 22), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)


    if not features.tracked:
        status_text, status_color = 'BUSCANDO POSE', (70, 90, 240)
    elif features.grace:
        status_text, status_color = 'GRACE', (40, 195, 255)
    else:
        status_text, status_color = 'BODY LIVE', (90, 235, 135)

    cv2.circle(image, (20, 22), 7, status_color, -1, cv2.LINE_AA)
    bpm_tag = 'LOCK' if getattr(composer, 'tempo_lock', False) else (
        f'SYNC:{getattr(composer, "bpm_sync_source", "").upper()}'
        if getattr(composer, 'bpm_synced', False)
        else 'AUTO'
    )
    styles = _available_styles(composer)
    style_idx = (styles.index(composer.genre_key) + 1) if getattr(composer, 'genre_key', '') in styles else 1
    section = getattr(composer, 'section', 'INTRO')
    bar_num = getattr(composer, 'bar_in_cycle', 0) + 1
    chord_name = getattr(composer, 'current_chord_name', '')
    mode_tag = getattr(composer, 'play_mode', 'band').upper()
    beat_tag = 'X-CUT' if features.arms_crossed else (
        'FREEZE' if features.body_frozen else ('BEAT:ON' if getattr(composer, 'beat_active', True) else 'BEAT:OFF')
    )
    title = (
        f'[{mode_tag}] [{style_idx}/{len(styles)}] {getattr(composer, "preset", "CV-DAW")} | '
        f'{composer.bpm:.0f} BPM ({bpm_tag}) | {chord_name} | {section} [{bar_num}/4] | {beat_tag}'
    )
    cv2.putText(image, title, (34, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 244, 248), 2, cv2.LINE_AA)
    if rec_status:
        cv2.circle(image, (w - 245, 22), 6, (40, 40, 250), -1, cv2.LINE_AA)
        cv2.putText(image, rec_status, (w - 232, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (80, 90, 255), 2, cv2.LINE_AA)
    cv2.putText(image, status_text, (w - 118, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_color, 1, cv2.LINE_AA)

    if getattr(composer, 'song_loaded', False):
        footer = '[M] Modo (Remix/Air/Limbs/Band)  [7/8/9/0] Mute Stems  [R] Restart  [U] Tape-Stop  [I] Inst  [Space] Beat  [q] Salir'
    else:
        footer = f'[1-{len(_available_styles(composer))}] Estilo  [M] Modo (Band/Limbs/Air)  [I] Inst/Rig  [Z/X/C/V] Extremidad  [Space] Beat  [T] BPM  [q] Salir'
    cv2.putText(image, footer, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 218, 230), 1, cv2.LINE_AA)

    # Peripheral Beat-Phase & 4-Bar Cycle Arc Ring (readable from 2.5m without reading text!)
    ring_cx, ring_cy = w - 42, 86
    tick_val = int(getattr(composer, 'tick', 0))
    cycle_deg = int(((tick_val % 64) / 64.0) * 360.0)
    beat_pulse = max(0.0, 1.0 - (tick_val % 4) * 0.30)
    antic = max(float(getattr(features, 'tier2_anticipation', 0.0)), float(getattr(features, 'custom_move_progress', 0.0)))
    ring_col = (240, 140, 255) if antic >= 0.35 else (95, 245, 170)
    cv2.circle(image, (ring_cx, ring_cy), 22, (55, 62, 74), 2, cv2.LINE_AA)
    cv2.ellipse(image, (ring_cx, ring_cy), (22, 22), -90, 0, max(8, cycle_deg), ring_col, 3, cv2.LINE_AA)
    inner_r = int(5 + 7 * beat_pulse)
    cv2.circle(image, (ring_cx, ring_cy), inner_r, ring_col, -1, cv2.LINE_AA)

    # 4-Stem Live Remix Deck Bar when a song is loaded!
    remix_mode = getattr(composer, 'remix_mode', None)
    if remix_mode is not None:
        sx0 = 16
        sw = max(80, (w - 120) // 4 - 10)
        for idx, name in enumerate(STEM_NAMES):
            bx = sx0 + idx * (sw + 10)
            by = 104
            muted = remix_mode.stem_muted[idx]
            lvl = 0.0 if muted else remix_mode.stem_levels[idx]
            col = (80, 80, 95) if muted else ((80, 220, 255), (255, 175, 60), (245, 120, 255), (95, 240, 165))[idx]
            lbl = f'[{7 + idx if idx < 3 else 0}] {name} {"MUTE" if muted else f"{int(lvl * 100)}%"}'
            cv2.putText(image, lbl, (bx, by - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)
            cv2.rectangle(image, (bx, by), (bx + sw, by + 8), (45, 50, 62), -1)
            if lvl > 0.01:
                cv2.rectangle(image, (bx, by), (bx + int(sw * min(1.0, lvl)), by + 8), col, -1)

    if not features.tracked:
        cv2.putText(
            image,
            'Necesito ver hombros, caderas y brazos (alejate un poco para incluir rodillas/piernas)',
            (18, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (180, 190, 210),
            1,
            cv2.LINE_AA,
        )
        return image

    if getattr(composer, 'play_mode', 'band') == 'air' and hasattr(composer, 'air_mode'):
        _draw_air_overlay(cv2, image, composer.air_mode)

    legs_label = f'Piernas ({features.legs_source[:3].upper()})' if features.legs_visible else 'Piernas (NO)'
    meters = (
        ('Energia', features.energy, (60, 210, 255)),
        ('Soundwave', features.soundwave_rise, (235, 130, 255)),
        ('Squat Dive', features.squat_depth, (80, 220, 255)),
        ('Espacio', features.expansion, (90, 230, 175)),
        (legs_label, features.leg_energy if features.legs_visible else 0.0, (255, 185, 70)),
    )
    bar_w = max(65, (w - 48) // len(meters) - 14)
    for idx, (label, val, color) in enumerate(meters):
        x0 = 16 + idx * (bar_w + 14)
        y0 = 56
        cv2.putText(image, f'{label} {val:.2f}', (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 216, 224), 1, cv2.LINE_AA)
        cv2.rectangle(image, (x0, y0), (x0 + bar_w, y0 + 10), (55, 60, 72), -1)
        fill = int(bar_w * max(0.0, min(1.0, val)))
        if fill > 0:
            cv2.rectangle(image, (x0, y0), (x0 + fill, y0 + 10), color, -1)

    body_line = (
        f'Izq:{features.left_height:.2f}  Der:{features.right_height:.2f}  |  '
        f'Cabeza:{features.head_tilt:+.2f}  |  Cadera:{features.hip_sway:+.2f}  |  '
        f'Stance:{features.stance_width:.2f}'
    )
    cv2.putText(image, body_line, (16, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (185, 205, 225), 1, cv2.LINE_AA)

    badges = []
    if getattr(composer, 'play_mode', 'band') == 'air' and getattr(composer, 'air_mode', None) is not None:
        if composer.air_mode.instrument == 'piano' and features.squat_depth >= 0.22:
            badges.append(('SUSTAIN PEDAL ON', (110, 230, 255)))
    if features.active_move_label:
        badges.append((features.active_move_label, (95, 255, 175)))
    if getattr(composer, 'head_harmony_active', False):
        badges.append(('HARMONY + ECHO', (235, 145, 255)))
    if flash_state:
        now = time.monotonic()
        txt, until = flash_state.get('move', ('', 0.0))
        if now < until and txt and txt != features.active_move_label:
            badges.append((txt, (80, 230, 255)))

    bx = 16
    for text, color in badges:
        cv2.putText(image, text, (bx, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2, cv2.LINE_AA)
        bx += max(135, len(text) * 10 + 16)
    return image
