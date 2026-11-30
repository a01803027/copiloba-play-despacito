"""Studio performance HUD, interactive AR instrument zones, and live keyboard controls for CV-DAW."""
from __future__ import annotations

import math
import time
from ..modes.air_instruments import GUITAR_STRING_HEIGHTS
from ..styles import STYLE_ORDER


def _available_styles(composer) -> tuple[str, ...]:
    return getattr(composer, 'style_order', STYLE_ORDER)


def handle_window_key(key: int, composer) -> bool:
    """Handle live shortcuts for styles (1-8), play modes (M), instruments/rigs (I, Z/X/C/V), Xmas (J), beat & BPM."""
    if key == ord('q'):
        return True

    styles = _available_styles(composer)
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
    elif key in (ord('j'), ord('J')) and hasattr(composer, 'toggle_christmas'):
        on = composer.toggle_christmas()
        print(f'Easter Egg Navideño (Jingle Bells & Celesta): {"ON" if on else "OFF"}', flush=True)
    elif key in (ord('t'), ord('T')):
        locked = composer.toggle_tempo_lock()
        print(f'BPM {"bloqueado" if locked else "sincronizado con el cuerpo"} ({composer.bpm:.0f} BPM)', flush=True)
    elif key in (ord('b'), ord('B'), ord(' ')):
        active = composer.toggle_beat()
        print(f'Beat: {"ON" if active else "OFF"}', flush=True)
    return False


def _draw_air_overlay(cv2, image, features, air_mode) -> None:
    h, w = image.shape[:2]
    now = time.monotonic()
    if air_mode.instrument == 'guitar':
        # Draw 6 glowing horizontal guitar strings across the strum zone.
        x0, x1 = int(w * 0.24), int(w * 0.76)
        last_idx, last_t = air_mode.last_strummed_strings
        for idx, s_h in enumerate(GUITAR_STRING_HEIGHTS):
            y = int(h * (0.86 - 0.56 * s_h))
            active_str = (idx == last_idx and (now - last_t) < 0.22)
            col = (90, 245, 255) if active_str else (110, 145, 180)
            thick = 3 if active_str else 1
            cv2.line(image, (x0, y), (x1, y), col, thick, cv2.LINE_AA)
        pick_y = int(h * (0.86 - 0.56 * features.right_height))
        cv2.circle(image, (int(w * 0.62), pick_y), 9, (80, 210, 255), 2, cv2.LINE_AA)
        cv2.putText(
            image,
            f'CHORD NECK (Left): {air_mode.current_chord_name}',
            (x0, int(h * 0.86 - 0.56 * GUITAR_STRING_HEIGHTS[0]) - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (120, 240, 255),
            2,
            cv2.LINE_AA,
        )
    elif air_mode.instrument == 'drums':
        pads = (
            ('CRASH', int(w * 0.20), int(h * 0.30)),
            ('HI-HAT', int(w * 0.16), int(h * 0.50)),
            ('SNARE', int(w * 0.34), int(h * 0.62)),
            ('RIDE', int(w * 0.80), int(h * 0.30)),
            ('HI TOM', int(w * 0.66), int(h * 0.50)),
            ('FLOOR TOM', int(w * 0.78), int(h * 0.66)),
        )
        hit_name, hit_t = air_mode.last_pad_hit
        for name, px, py in pads:
            lit = (hit_name.startswith(name[:4]) and (now - hit_t) < 0.22)
            col = (90, 255, 175) if lit else (140, 165, 195)
            cv2.circle(image, (px, py), 28, col, 3 if lit else 1, cv2.LINE_AA)
            cv2.putText(image, name, (px - 24, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)


def _draw_christmas_snow(cv2, image) -> None:
    h, w = image.shape[:2]
    t = time.monotonic()
    for i in range(18):
        sx = int(((i * 97 + t * (28 + (i % 5) * 9)) % max(1, w - 20)) + 10)
        sy = int(((i * 53 + t * (36 + (i % 4) * 12)) % max(1, min(h - 40, 220))) + 8)
        sx += int(6.0 * math.sin(t * 2.2 + i))
        cv2.circle(image, (sx, sy), 2 + (i % 2), (245, 250, 255), -1, cv2.LINE_AA)


def draw_hud(cv2, image, features, composer, flash_state=None, rec_status=None):
    """Draw translucent studio HUD with mode/instrument badges, AR strings/pads & Xmas snow."""
    h, w = image.shape[:2]
    overlay = image.copy()
    cv2.rectangle(overlay, (0, 0), (w, 144), (14, 16, 22), -1)
    cv2.rectangle(overlay, (0, h - 30), (w, h), (14, 16, 22), -1)
    cv2.addWeighted(overlay, 0.78, image, 0.22, 0, image)

    if getattr(composer, 'christmas_active', False):
        _draw_christmas_snow(cv2, image)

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

    footer = '[1-8] Estilo  [M] Modo (Band/Limbs/Air)  [I] Inst/Rig  [Z/X/C/V] Extremidad  [J] Xmas  [Space] Beat  [T] BPM  [q] Salir'
    cv2.putText(image, footer, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (210, 218, 230), 1, cv2.LINE_AA)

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
        _draw_air_overlay(cv2, image, features, composer.air_mode)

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
    if getattr(composer, 'christmas_active', False):
        badges.append(('JINGLE BELLS MODE!', (80, 215, 255)))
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
