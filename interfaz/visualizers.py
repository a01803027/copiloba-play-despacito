"""Visualizadores interactivos en vivo (GTK3 + Cairo) para Guitarra, Piano y Bateria.

Dibuja el instrumento en tiempo real iluminando cada cuerda, tecla o tambor al tocarse
y mostrando el acorde / nota / golpe activo en la parte superior de la tarjeta.
"""
from __future__ import annotations

import gi
gi.require_version('Gtk', '3.0')
gi.require_version('Gdk', '3.0')
from gi.repository import Gdk, Gtk
import cairo
import math
import time

PITCH_NAMES = ('C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B')
BLACK_PCS = {1, 3, 6, 8, 10}

# Colores vibrantes de impacto por pieza de bateria (RGB en 0..1)
DRUM_ACCENTS: dict[int, tuple[float, float, float]] = {
    36: (1.00, 0.24, 0.56),  # Bombo - rosa neon
    38: (0.14, 0.85, 0.96),  # Tarola - cyan electrico
    41: (0.68, 0.35, 1.00),  # Tom de piso - morado
    42: (0.98, 0.80, 0.16),  # Hi-hat - dorado
    45: (0.22, 0.88, 0.52),  # Tom medio - verde esmeralda
    46: (1.00, 0.88, 0.25),  # Hi-hat abierto - amarillo brillante
    48: (0.25, 0.65, 1.00),  # Tom alto - azul cielo
    49: (1.00, 0.58, 0.16),  # Crash - naranja dorado
    51: (0.98, 0.36, 0.85),  # Ride - magenta
}

DRUM_NAMES: dict[int, str] = {
    36: 'BOMBO',
    38: 'TAROLA',
    41: 'TOM PISO',
    42: 'HI-HAT',
    45: 'TOM MED',
    46: 'HI-HAT',
    48: 'TOM ALTO',
    49: 'CRASH',
    51: 'RIDE',
}


def midi_to_name(midi: int) -> str:
    return f'{PITCH_NAMES[midi % 12]}{midi // 12 - 1}'


def _rounded_rect(cr: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    r = max(0.0, min(r, w * 0.5, h * 0.5))
    cr.new_sub_path()
    cr.arc(x + w - r, y + r, r, -math.pi / 2.0, 0.0)
    cr.arc(x + w - r, y + h - r, r, 0.0, math.pi / 2.0)
    cr.arc(x + r, y + h - r, r, math.pi / 2.0, math.pi)
    cr.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    cr.close_path()


def _draw_centered_text(
    cr: cairo.Context,
    text: str,
    cx: float,
    cy: float,
    size: float,
    color: tuple[float, float, float, float],
    *,
    bold: bool = True,
) -> None:
    cr.select_font_face(
        'Ubuntu',
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    cr.set_font_size(size)
    ext = cr.text_extents(text)
    tx = cx - (ext.width / 2.0 + ext.x_bearing)
    ty = cy - (ext.height / 2.0 + ext.y_bearing)
    cr.set_source_rgba(*color)
    cr.move_to(tx, ty)
    cr.show_text(text)


class InstrumentVisualizer(Gtk.DrawingArea):
    """Lienzo Cairo interactivo para Guitarra (6 cuerdas), Piano (teclas) y Bateria (8 piezas)."""

    def __init__(self, instrument_id: str):
        super().__init__()
        self.instrument_id = instrument_id.strip().lower()
        self._snapshot: dict = {}

        # Pulsos locales al hacer clic/tocar directamente sobre el visualizador (util en vista previa)
        self._local_guitar_hits: list[float] = [-10.0] * 6
        self._local_piano_hits: dict[int, float] = {}
        self._local_drum_hits: dict[int, tuple[float, float]] = {}
        self._local_label: str = ''
        self._local_label_ts: float = -10.0

        # Geometrias cacheadas para deteccion de clics interactivos
        self._guitar_string_ys: list[float] = []
        self._piano_white_rects: list[tuple[int, float, float, float, float]] = []
        self._piano_black_rects: list[tuple[int, float, float, float, float]] = []
        self._drum_hit_areas: list[tuple[int, float, float, float, float]] = []

        self.set_hexpand(True)
        self.set_vexpand(True)
        self.add_events(Gdk.EventMask.BUTTON_PRESS_MASK)
        self.connect('draw', self._on_draw)
        self.connect('button-press-event', self._on_button_press)

    def set_snapshot(self, snapshot: dict) -> None:
        self._snapshot = snapshot or {}
        self.queue_draw()

    def _on_button_press(self, _widget, event) -> bool:
        now = time.monotonic()
        px, py = float(event.x), float(event.y)

        if self.instrument_id == 'guitarra' and self._guitar_string_ys:
            idx = min(range(len(self._guitar_string_ys)), key=lambda i: abs(self._guitar_string_ys[i] - py))
            if abs(self._guitar_string_ys[idx] - py) <= 28.0:
                self._local_guitar_hits[idx] = now
                self.queue_draw()
                return True

        if self.instrument_id == 'piano':
            # Revisa primero teclas negras (estan por encima)
            for midi, rx, ry, rw, rh in self._piano_black_rects:
                if rx <= px <= rx + rw and ry <= py <= ry + rh:
                    self._local_piano_hits[midi] = now
                    self._local_label = midi_to_name(midi)
                    self._local_label_ts = now
                    self.queue_draw()
                    return True
            for midi, rx, ry, rw, rh in self._piano_white_rects:
                if rx <= px <= rx + rw and ry <= py <= ry + rh:
                    self._local_piano_hits[midi] = now
                    self._local_label = midi_to_name(midi)
                    self._local_label_ts = now
                    self.queue_draw()
                    return True

        if self.instrument_id == 'bateria':
            for note_id, cx, cy, rx, ry in self._drum_hit_areas:
                if rx > 0 and ry > 0:
                    d = ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2
                    if d <= 1.15:
                        self._local_drum_hits[note_id] = (now, 0.92)
                        self._local_label = DRUM_NAMES.get(note_id, 'GOLPE')
                        self._local_label_ts = now
                        self.queue_draw()
                        return True
        return False

    def _on_draw(self, _widget, cr: cairo.Context) -> bool:
        alloc = self.get_allocation()
        w = max(100.0, float(alloc.width))
        h = max(100.0, float(alloc.height))
        now = time.monotonic()

        pad = max(10.0, min(w, h) * 0.03)
        bar_h = max(46.0, min(64.0, h * 0.16))

        self._draw_header_bar(cr, pad, pad * 0.6, w - 2.0 * pad, bar_h, now)

        stage_x = pad
        stage_y = pad * 0.6 + bar_h + pad * 0.7
        stage_w = w - 2.0 * pad
        stage_h = max(80.0, h - stage_y - pad * 0.8)

        if self.instrument_id == 'guitarra':
            self._draw_guitar(cr, stage_x, stage_y, stage_w, stage_h, now)
        elif self.instrument_id == 'piano':
            self._draw_piano(cr, stage_x, stage_y, stage_w, stage_h, now)
        else:
            self._draw_drums(cr, stage_x, stage_y, stage_w, stage_h, now)
        return False

    # =========================================================================
    # BARRA SUPERIOR DE ACORDE / NOTA / ESTADO
    # =========================================================================
    def _draw_header_bar(
        self, cr: cairo.Context, x: float, y: float, w: float, h: float, now: float
    ) -> None:
        snap = self._snapshot
        tracked = bool(snap.get('tracked', False))

        # Determina etiqueta principal (acorde o golpe)
        if self.instrument_id == 'guitarra':
            prefix = 'ACORDE'
            value = str(snap.get('chord') or 'Em')
            accent = (0.98, 0.42, 0.18) if snap.get('guitar_electric') else (0.94, 0.62, 0.12)
            extra_badge = 'ELECTRICA' if snap.get('guitar_electric') else 'ACUSTICA'
            extra_color = (0.96, 0.25, 0.35) if snap.get('guitar_electric') else (0.78, 0.50, 0.14)
        elif self.instrument_id == 'piano':
            prefix = 'ACORDE / NOTA'
            value = str(snap.get('chord') or '--')
            if value == '--' and (now - self._local_label_ts) <= 1.2:
                value = self._local_label
            accent = (0.12, 0.62, 0.94)
            sustain = bool(snap.get('piano_sustain', False))
            extra_badge = 'SUSTAIN ACTIVO' if sustain else '3 OCTAVAS'
            extra_color = (0.64, 0.32, 0.95) if sustain else (0.14, 0.36, 0.58)
        else:
            prefix = 'PIEZA'
            value = str(snap.get('drum_last_label') or snap.get('chord') or '--')
            if value == '--' and (now - self._local_label_ts) <= 1.2:
                value = self._local_label
            accent = (0.95, 0.26, 0.55)
            hh_open = bool(snap.get('drum_hihat_open', False))
            extra_badge = 'HI-HAT ABIERTO' if hh_open else 'KIT 8 PIEZAS'
            extra_color = (0.94, 0.72, 0.14) if hh_open else (0.24, 0.34, 0.72)

        # Pildora central de acorde / nota
        pill_w = min(w * 0.48, max(250.0, h * 5.6))
        pill_x = x + (w - pill_w) * 0.5
        _rounded_rect(cr, pill_x, y, pill_w, h, h * 0.5)
        grad = cairo.LinearGradient(pill_x, y, pill_x + pill_w, y + h)
        grad.add_color_stop_rgba(0.0, 0.10, 0.13, 0.20, 0.94)
        grad.add_color_stop_rgba(1.0, 0.16, 0.20, 0.29, 0.94)
        cr.set_source(grad)
        cr.fill_preserve()
        cr.set_source_rgba(accent[0], accent[1], accent[2], 0.95)
        cr.set_line_width(2.6)
        cr.stroke()

        # Texto prefijo + acorde grande
        _draw_centered_text(
            cr, prefix, pill_x + pill_w * 0.24, y + h * 0.50,
            max(11.0, h * 0.24), (0.76, 0.82, 0.92, 0.92), bold=True,
        )
        # Separador vertical sutil
        sep_x = pill_x + pill_w * 0.45
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.18)
        cr.set_line_width(1.5)
        cr.move_to(sep_x, y + h * 0.22)
        cr.line_to(sep_x, y + h * 0.78)
        cr.stroke()

        _draw_centered_text(
            cr, value, pill_x + pill_w * 0.72, y + h * 0.50,
            max(18.0, h * 0.50), (1.0, 1.0, 1.0, 1.0), bold=True,
        )

        # Indicador izquierdo de tracking en vivo
        badge_h = h * 0.66
        badge_y = y + (h - badge_h) * 0.5
        left_w = min(175.0, max(120.0, (pill_x - x) - 16.0))
        if left_w >= 100.0:
            _rounded_rect(cr, x, badge_y, left_w, badge_h, badge_h * 0.5)
            cr.set_source_rgba(0.12, 0.15, 0.22, 0.80)
            cr.fill()
            dot_r = badge_h * 0.18
            cr.arc(x + badge_h * 0.45, badge_y + badge_h * 0.5, dot_r, 0.0, math.tau)
            if tracked:
                cr.set_source_rgba(0.16, 0.92, 0.52, 1.0)
            else:
                cr.set_source_rgba(0.62, 0.68, 0.78, 0.85)
            cr.fill()
            status_txt = 'EN VIVO' if tracked else 'LISTO'
            _draw_centered_text(
                cr, status_txt, x + left_w * 0.58, badge_y + badge_h * 0.5,
                max(10.5, badge_h * 0.34), (0.95, 0.97, 1.0, 0.95), bold=True,
            )

        # Indicador derecho de modo extra (Electrica / Sustain / Hi-hat)
        right_x = pill_x + pill_w + 16.0
        right_w = min(185.0, max(115.0, (x + w) - right_x))
        if right_w >= 100.0:
            rx = (x + w) - right_w
            _rounded_rect(cr, rx, badge_y, right_w, badge_h, badge_h * 0.5)
            cr.set_source_rgba(extra_color[0], extra_color[1], extra_color[2], 0.92)
            cr.fill()
            _draw_centered_text(
                cr, extra_badge, rx + right_w * 0.5, badge_y + badge_h * 0.5,
                max(10.0, badge_h * 0.32), (1.0, 1.0, 1.0, 0.98), bold=True,
            )

    # =========================================================================
    # 1. VISUALIZADOR DE GUITARRA (6 CUERDAS VIBRANTES + BOCA + ACORDE)
    # =========================================================================
    def _draw_guitar(
        self, cr: cairo.Context, x: float, y: float, w: float, h: float, now: float
    ) -> None:
        snap = self._snapshot
        notes = tuple(snap.get('guitar_notes', (40, 47, 52, 55, 59, 64)))
        if len(notes) < 6:
            notes = (40, 47, 52, 55, 59, 64)
        snap_hits = list(snap.get('guitar_string_hits', [-10.0] * 6))
        electric = bool(snap.get('guitar_electric', False))

        # Combina golpes reales del backend + golpes locales de prueba
        intensities: list[float] = []
        ages: list[float] = []
        for i in range(6):
            ts = max(snap_hits[i] if i < len(snap_hits) else -10.0, self._local_guitar_hits[i])
            age = max(0.0, now - ts)
            ages.append(age)
            intensities.append(math.exp(-3.8 * age) if age < 0.85 else 0.0)
        max_glow = max(intensities, default=0.0)

        # Cuerpo de guitarra estilizado en paleta ambar/nogal (o rojo electrico)
        body_x = x + w * 0.04
        body_y = y + h * 0.04
        body_w = w * 0.92
        body_h = h * 0.92
        _rounded_rect(cr, body_x, body_y, body_w, body_h, min(body_h * 0.24, 52.0))
        body_grad = cairo.LinearGradient(body_x, body_y, body_x, body_y + body_h)
        if electric:
            body_grad.add_color_stop_rgba(0.0, 0.78, 0.14, 0.22, 0.96)
            body_grad.add_color_stop_rgba(0.5, 0.56, 0.09, 0.16, 0.96)
            body_grad.add_color_stop_rgba(1.0, 0.36, 0.06, 0.12, 0.96)
        else:
            body_grad.add_color_stop_rgba(0.0, 0.96, 0.70, 0.22, 0.96)
            body_grad.add_color_stop_rgba(0.5, 0.90, 0.56, 0.12, 0.96)
            body_grad.add_color_stop_rgba(1.0, 0.76, 0.42, 0.08, 0.96)
        cr.set_source(body_grad)
        cr.fill_preserve()
        cr.set_source_rgba(0.38, 0.20, 0.08, 0.55)
        cr.set_line_width(3.0)
        cr.stroke()

        # Diapason (izquierda) + boca acustica (centro-derecha) + puente (derecha)
        neck_x = body_x + body_w * 0.08
        neck_y = body_y + body_h * 0.12
        neck_h = body_h * 0.76
        neck_w = body_w * 0.44
        _rounded_rect(cr, neck_x, neck_y, neck_w, neck_h, 12.0)
        cr.set_source_rgba(0.24, 0.16, 0.13, 0.96)
        cr.fill()

        # Trastes metalicos y puntos guia
        num_frets = 6
        for f in range(1, num_frets):
            fx = neck_x + neck_w * (f / float(num_frets))
            cr.set_source_rgba(0.82, 0.85, 0.90, 0.42)
            cr.set_line_width(2.2)
            cr.move_to(fx, neck_y + 4.0)
            cr.line_to(fx, neck_y + neck_h - 4.0)
            cr.stroke()
            if f in (2, 4):
                cr.arc(fx - neck_w / (num_frets * 2.0), neck_y + neck_h * 0.5, 5.0, 0.0, math.tau)
                cr.set_source_rgba(0.95, 0.92, 0.84, 0.55)
                cr.fill()

        # Boca de la guitarra (con pulso luminoso cuando se rasguea)
        hole_cx = body_x + body_w * 0.67
        hole_cy = body_y + body_h * 0.50
        hole_r = min(body_h * 0.34, body_w * 0.13)
        if max_glow > 0.02:
            ring_r = hole_r * (1.14 + 0.18 * (1.0 - max_glow))
            cr.arc(hole_cx, hole_cy, ring_r, 0.0, math.tau)
            if electric:
                cr.set_source_rgba(1.0, 0.45, 0.25, 0.55 * max_glow)
            else:
                cr.set_source_rgba(0.20, 0.92, 1.0, 0.55 * max_glow)
            cr.set_line_width(5.0 * max_glow + 1.5)
            cr.stroke()

        # Roseta de madera
        cr.arc(hole_cx, hole_cy, hole_r * 1.12, 0.0, math.tau)
        cr.set_source_rgba(0.55, 0.28, 0.12, 0.92)
        cr.fill()
        cr.arc(hole_cx, hole_cy, hole_r, 0.0, math.tau)
        cr.set_source_rgba(0.16, 0.09, 0.06, 0.98)
        cr.fill()

        # Puente (derecha)
        bridge_x = body_x + body_w * 0.87
        bridge_w = body_w * 0.055
        _rounded_rect(cr, bridge_x, neck_y - 4.0, bridge_w, neck_h + 8.0, 8.0)
        cr.set_source_rgba(0.32, 0.17, 0.09, 0.98)
        cr.fill()
        # Cejilla marfil del puente
        _rounded_rect(cr, bridge_x + bridge_w * 0.22, neck_y + 4.0, bridge_w * 0.22, neck_h - 8.0, 3.0)
        cr.set_source_rgba(0.96, 0.93, 0.84, 0.95)
        cr.fill()

        # 6 cuerdas horizontales con vibracion y brillo
        str_x0 = neck_x + 6.0
        str_x1 = bridge_x + bridge_w * 0.32
        pad_y = neck_h * 0.10
        span_y = neck_h - 2.0 * pad_y
        self._guitar_string_ys = []

        for i in range(6):
            sy = neck_y + pad_y + span_y * (i / 5.0)
            self._guitar_string_ys.append(sy)
            glow = intensities[i]
            age = ages[i]
            base_thick = 4.2 - i * 0.48

            # Pildora de nota a la izquierda de cada cuerda
            pill_r = min(16.0, span_y / 11.5)
            pill_w = pill_r * 3.1
            pill_h = pill_r * 1.75
            px = body_x + body_w * 0.015
            py = sy - pill_h * 0.5
            _rounded_rect(cr, px, py, pill_w, pill_h, pill_h * 0.5)
            if glow > 0.08:
                if electric:
                    cr.set_source_rgba(1.0, 0.30, 0.28, 0.45 + 0.55 * glow)
                else:
                    cr.set_source_rgba(0.10, 0.82, 0.96, 0.45 + 0.55 * glow)
            else:
                cr.set_source_rgba(0.16, 0.19, 0.26, 0.84)
            cr.fill()
            _draw_centered_text(
                cr, midi_to_name(notes[i]), px + pill_w * 0.5, sy,
                max(10.0, pill_h * 0.54), (1.0, 1.0, 1.0, 0.96), bold=True,
            )

            # Construye curva sinusoidal de vibracion si la cuerda esta activa
            amp = glow * 9.5 * math.sin(age * 42.0 + i * 0.9)
            steps = 28

            def _trace_string() -> None:
                cr.move_to(str_x0, sy)
                if abs(amp) < 0.2:
                    cr.line_to(str_x1, sy)
                else:
                    for s in range(1, steps + 1):
                        t = s / float(steps)
                        sx = str_x0 + (str_x1 - str_x0) * t
                        offset = math.sin(math.pi * t) * amp
                        cr.line_to(sx, sy + offset)

            # Halo exterior neon al tocar
            if glow > 0.03:
                _trace_string()
                if electric:
                    cr.set_source_rgba(1.0, 0.42, 0.16, 0.45 * glow)
                else:
                    cr.set_source_rgba(0.18, 0.94, 1.0, 0.48 * glow)
                cr.set_line_width(base_thick + 11.0 * glow)
                cr.set_line_cap(cairo.LINE_CAP_ROUND)
                cr.stroke()

            # Cuerda principal
            _trace_string()
            if glow > 0.05:
                r = 0.86 + 0.14 * glow
                g = 0.90 + 0.10 * glow
                b = 0.92 + 0.08 * glow
                cr.set_source_rgba(r, g, b, 1.0)
            else:
                cr.set_source_rgba(0.92, 0.86, 0.74, 0.88)
            cr.set_line_width(base_thick + 1.2 * glow)
            cr.set_line_cap(cairo.LINE_CAP_ROUND)
            cr.stroke()

    # =========================================================================
    # 2. VISUALIZADOR DE PIANO (TECLADO CROMATICO + TECLAS ILUMINADAS + ACORDE)
    # =========================================================================
    def _draw_piano(
        self, cr: cairo.Context, x: float, y: float, w: float, h: float, now: float
    ) -> None:
        snap = self._snapshot
        base_midi = int(snap.get('piano_base_midi', 48))
        num_keys = max(13, int(snap.get('piano_num_keys', 37)))
        snap_notes = snap.get('piano_active_notes', {})
        sustain = bool(snap.get('piano_sustain', False))

        # Limpia notas locales expiradas
        self._local_piano_hits = {n: ts for n, ts in self._local_piano_hits.items() if (now - ts) <= 0.65}

        # Carcasa azul cobalto del piano (paleta de piano.png)
        _rounded_rect(cr, x, y, w, h, 22.0)
        cab_grad = cairo.LinearGradient(x, y, x, y + h)
        cab_grad.add_color_stop_rgba(0.0, 0.12, 0.30, 0.49, 0.98)
        cab_grad.add_color_stop_rgba(1.0, 0.07, 0.19, 0.33, 0.98)
        cr.set_source(cab_grad)
        cr.fill()

        # Barra superior decorativa (se ilumina con sustain)
        bezel_h = max(24.0, h * 0.13)
        trim_y = y + bezel_h - 4.0
        cr.set_line_width(3.0 if sustain else 2.0)
        if sustain:
            cr.set_source_rgba(0.68, 0.38, 1.0, 0.98)
        else:
            cr.set_source_rgba(0.95, 0.78, 0.32, 0.55)
        cr.move_to(x + 18.0, trim_y)
        cr.line_to(x + w - 18.0, trim_y)
        cr.stroke()

        # Area del teclado
        kb_x = x + 14.0
        kb_y = y + bezel_h + 2.0
        kb_w = w - 28.0
        kb_h = h - bezel_h - 16.0

        white_midis = [m for m in range(base_midi, base_midi + num_keys) if (m % 12) not in BLACK_PCS]
        n_white = max(1, len(white_midis))
        wk_w = kb_w / float(n_white)
        bk_w = wk_w * 0.62
        bk_h = kb_h * 0.60

        def _key_glow(midi: int) -> float:
            ts = max(float(snap_notes.get(midi, -10.0)), float(self._local_piano_hits.get(midi, -10.0)))
            age = max(0.0, now - ts)
            return math.exp(-3.5 * age) if age < 0.70 else 0.0

        # Dibuja teclas blancas
        self._piano_white_rects = []
        white_x_by_midi: dict[int, float] = {}
        for idx, midi in enumerate(white_midis):
            kx = kb_x + idx * wk_w
            white_x_by_midi[midi] = kx
            self._piano_white_rects.append((midi, kx, kb_y, wk_w, kb_h))
            glow = _key_glow(midi)

            _rounded_rect(cr, kx + 1.0, kb_y, wk_w - 2.0, kb_h, 7.0)
            if glow > 0.04:
                kgrad = cairo.LinearGradient(kx, kb_y, kx, kb_y + kb_h)
                kgrad.add_color_stop_rgba(0.0, 0.72 * glow + 0.97 * (1 - glow), 0.95 * glow + 0.96 * (1 - glow), 1.0, 1.0)
                kgrad.add_color_stop_rgba(1.0, 0.06 * glow + 0.92 * (1 - glow), 0.68 * glow + 0.91 * (1 - glow), 0.98 * glow + 0.89 * (1 - glow), 1.0)
                cr.set_source(kgrad)
            else:
                kgrad = cairo.LinearGradient(kx, kb_y, kx, kb_y + kb_h)
                kgrad.add_color_stop_rgba(0.0, 0.98, 0.97, 0.94, 1.0)
                kgrad.add_color_stop_rgba(1.0, 0.90, 0.89, 0.85, 1.0)
                cr.set_source(kgrad)
            cr.fill_preserve()
            cr.set_source_rgba(0.14, 0.18, 0.25, 0.42)
            cr.set_line_width(1.2)
            cr.stroke()

            # Etiqueta en cada Do (C) o cuando la tecla esta iluminada
            if glow > 0.15:
                _draw_centered_text(
                    cr, midi_to_name(midi), kx + wk_w * 0.5, kb_y + kb_h - 18.0,
                    max(10.0, min(14.0, wk_w * 0.34)), (0.04, 0.14, 0.26, 1.0), bold=True,
                )
            elif midi % 12 == 0:
                _draw_centered_text(
                    cr, midi_to_name(midi), kx + wk_w * 0.5, kb_y + kb_h - 16.0,
                    max(9.5, min(12.0, wk_w * 0.30)), (0.35, 0.40, 0.48, 0.85), bold=True,
                )

        # Dibuja teclas negras encima
        self._piano_black_rects = []
        for midi in range(base_midi, base_midi + num_keys):
            if (midi % 12) not in BLACK_PCS:
                continue
            prev_white = midi - 1
            if prev_white not in white_x_by_midi:
                continue
            kx = white_x_by_midi[prev_white] + wk_w - bk_w * 0.5
            self._piano_black_rects.append((midi, kx, kb_y, bk_w, bk_h))
            glow = _key_glow(midi)

            # Halo si esta iluminada
            if glow > 0.05:
                _rounded_rect(cr, kx - 3.0, kb_y - 1.0, bk_w + 6.0, bk_h + 5.0, 7.0)
                cr.set_source_rgba(0.92, 0.28, 0.78, 0.45 * glow)
                cr.fill()

            _rounded_rect(cr, kx, kb_y, bk_w, bk_h, 5.0)
            if glow > 0.04:
                bgrad = cairo.LinearGradient(kx, kb_y, kx, kb_y + bk_h)
                bgrad.add_color_stop_rgba(0.0, 0.96 * glow + 0.16 * (1 - glow), 0.36 * glow + 0.18 * (1 - glow), 0.84 * glow + 0.22 * (1 - glow), 1.0)
                bgrad.add_color_stop_rgba(1.0, 0.58 * glow + 0.08 * (1 - glow), 0.18 * glow + 0.09 * (1 - glow), 0.94 * glow + 0.12 * (1 - glow), 1.0)
                cr.set_source(bgrad)
            else:
                bgrad = cairo.LinearGradient(kx, kb_y, kx, kb_y + bk_h)
                bgrad.add_color_stop_rgba(0.0, 0.20, 0.22, 0.26, 1.0)
                bgrad.add_color_stop_rgba(1.0, 0.08, 0.09, 0.12, 1.0)
                cr.set_source(bgrad)
            cr.fill_preserve()
            cr.set_source_rgba(0.02, 0.03, 0.05, 0.85)
            cr.set_line_width(1.2)
            cr.stroke()

            if glow > 0.15:
                _draw_centered_text(
                    cr, PITCH_NAMES[midi % 12], kx + bk_w * 0.5, kb_y + bk_h - 14.0,
                    max(9.0, min(11.5, bk_w * 0.42)), (1.0, 1.0, 1.0, 0.98), bold=True,
                )

    # =========================================================================
    # 3. VISUALIZADOR DE BATERIA (8 PIEZAS ESTILO bateria.png + ONDAS DE IMPACTO)
    # =========================================================================
    def _draw_drums(
        self, cr: cairo.Context, x: float, y: float, w: float, h: float, now: float
    ) -> None:
        snap = self._snapshot
        snap_hits = snap.get('drum_hits', {})
        hh_open = bool(snap.get('drum_hihat_open', False))
        self._local_drum_hits = {n: v for n, v in self._local_drum_hits.items() if (now - v[0]) <= 0.60}

        # Fondo sutil oscuro redondeado para que brillen los impactos de cada tambor
        _rounded_rect(cr, x, y, w, h, 24.0)
        bg = cairo.LinearGradient(x, y, x, y + h)
        bg.add_color_stop_rgba(0.0, 0.14, 0.18, 0.26, 0.90)
        bg.add_color_stop_rgba(1.0, 0.09, 0.12, 0.19, 0.94)
        cr.set_source(bg)
        cr.fill()

        def _hit_state(note_id: int) -> tuple[float, float]:
            ts_b, vel_b = snap_hits.get(note_id, (-10.0, 0.0))
            if note_id == 42 and 46 in snap_hits and snap_hits[46][0] > ts_b:
                ts_b, vel_b = snap_hits[46]
            ts_l, vel_l = self._local_drum_hits.get(note_id, (-10.0, 0.0))
            if ts_l > ts_b:
                ts, vel = ts_l, vel_l
            else:
                ts, vel = ts_b, vel_b
            age = max(0.0, now - ts)
            if age >= 0.48:
                return 0.0, 0.0
            glow = math.exp(-5.2 * age) * max(0.55, vel)
            progress = min(1.0, age / 0.42)
            return glow, progress

        # Atriles metalicos sutiles
        cr.set_source_rgba(0.68, 0.72, 0.80, 0.45)
        cr.set_line_width(4.0)
        for sx, top_y in ((0.18, 0.24), (0.82, 0.24), (0.90, 0.46)):
            px = x + w * sx
            cr.move_to(px, y + h * top_y)
            cr.line_to(px, y + h * 0.90)
            cr.stroke()

        self._drum_hit_areas = []
        u = min(w * 0.125, h * 0.24)

        # Definicion espacial (coincide con AirDrums: Izq=Crash/TomAlto/Tarola, Der=Ride/TomMed/TomPiso/HiHat, Centro=Bombo)
        cymbals = [
            (49, 'CRASH',  x + w * 0.18, y + h * 0.22, u * 1.18, u * 0.42),
            (51, 'RIDE',   x + w * 0.80, y + h * 0.22, u * 1.22, u * 0.44),
            (42, 'HI-HAT', x + w * 0.89, y + h * 0.46, u * 0.84, u * 0.30),
        ]
        toms = [
            (48, 'TOM ALTO',  x + w * 0.38, y + h * 0.32, u * 0.72),
            (45, 'TOM MEDIO', x + w * 0.62, y + h * 0.32, u * 0.72),
            (38, 'TAROLA',    x + w * 0.23, y + h * 0.60, u * 0.82),
            (41, 'TOM PISO',  x + w * 0.75, y + h * 0.63, u * 0.88),
        ]
        kick_cx, kick_cy, kick_r = x + w * 0.50, y + h * 0.68, u * 1.16

        # 1. Dibuja platillos (ovales indigo como en bateria.png)
        for note_id, label, cx, cy, rx, ry in cymbals:
            self._drum_hit_areas.append((note_id, cx, cy, rx, ry))
            glow, prog = _hit_state(note_id)
            accent = DRUM_ACCENTS[note_id]
            pop = 1.0 + 0.08 * glow

            if glow > 0.02 or (note_id == 42 and hh_open):
                cr.save()
                cr.translate(cx, cy)
                cr.scale(rx * (1.1 + 0.38 * prog), ry * (1.1 + 0.38 * prog))
                cr.arc(0.0, 0.0, 1.0, 0.0, math.tau)
                cr.restore()
                alpha = 0.65 * glow if glow > 0.02 else 0.45
                cr.set_source_rgba(accent[0], accent[1], accent[2], alpha)
                cr.set_line_width(4.0)
                cr.stroke()

            cr.save()
            cr.translate(cx, cy)
            cr.scale(rx * pop, ry * pop)
            cr.arc(0.0, 0.0, 1.0, 0.0, math.tau)
            cr.restore()
            r = 0.24 + (accent[0] - 0.24) * glow
            g = 0.32 + (accent[1] - 0.32) * glow
            b = 0.74 + (accent[2] - 0.74) * glow
            cr.set_source_rgba(r, g, b, 0.96)
            cr.fill_preserve()
            cr.set_source_rgba(0.85, 0.90, 1.0, 0.65 + 0.35 * glow)
            cr.set_line_width(2.2 + 2.0 * glow)
            cr.stroke()

            # Campana del platillo
            cr.save()
            cr.translate(cx, cy)
            cr.scale(rx * 0.28 * pop, ry * 0.34 * pop)
            cr.arc(0.0, 0.0, 1.0, 0.0, math.tau)
            cr.restore()
            cr.set_source_rgba(0.95, 0.96, 1.0, 0.35 + 0.55 * glow)
            cr.fill()

            _draw_centered_text(
                cr, label, cx, cy + ry + 15.0,
                max(10.5, u * 0.16), (0.94, 0.96, 1.0, 0.95), bold=True,
            )

        # 2. Dibuja toms y tarola (cascos azul cobalto + aro plateado)
        for note_id, label, cx, cy, rad in toms:
            self._drum_hit_areas.append((note_id, cx, cy, rad, rad))
            glow, prog = _hit_state(note_id)
            accent = DRUM_ACCENTS[note_id]
            r_pop = rad * (1.0 + 0.09 * glow)

            if glow > 0.02:
                cr.arc(cx, cy, rad * (1.06 + 0.38 * prog), 0.0, math.tau)
                cr.set_source_rgba(accent[0], accent[1], accent[2], 0.75 * glow)
                cr.set_line_width(5.0 * glow + 1.5)
                cr.stroke()

            # Casco exterior azul cobalto
            cr.arc(cx, cy, r_pop, 0.0, math.tau)
            cr.set_source_rgba(
                0.08 + (accent[0] - 0.08) * glow * 0.85,
                0.32 + (accent[1] - 0.32) * glow * 0.85,
                0.56 + (accent[2] - 0.56) * glow * 0.85,
                0.98,
            )
            cr.fill_preserve()
            cr.set_source_rgba(0.84, 0.88, 0.94, 0.92)
            cr.set_line_width(4.0)
            cr.stroke()

            # Parche interior
            cr.arc(cx, cy, r_pop * 0.78, 0.0, math.tau)
            cr.set_source_rgba(
                0.76 + (accent[0] - 0.76) * glow * 0.75,
                0.80 + (accent[1] - 0.80) * glow * 0.75,
                0.88 + (accent[2] - 0.88) * glow * 0.75,
                0.94,
            )
            cr.fill()

            _draw_centered_text(
                cr, label, cx, cy,
                max(10.0, rad * 0.24),
                (1.0, 1.0, 1.0, 1.0) if glow > 0.35 else (0.10, 0.14, 0.22, 0.95),
                bold=True,
            )

        # 3. Bombo central gigante con la X iconica de bateria.png
        self._drum_hit_areas.append((36, kick_cx, kick_cy, kick_r, kick_r))
        k_glow, k_prog = _hit_state(36)
        k_accent = DRUM_ACCENTS[36]
        kr = kick_r * (1.0 + 0.09 * k_glow)

        if k_glow > 0.02:
            cr.arc(kick_cx, kick_cy, kick_r * (1.08 + 0.34 * k_prog), 0.0, math.tau)
            cr.set_source_rgba(k_accent[0], k_accent[1], k_accent[2], 0.82 * k_glow)
            cr.set_line_width(7.0 * k_glow + 2.0)
            cr.stroke()

        # Aro azul profundo del bombo
        cr.arc(kick_cx, kick_cy, kr, 0.0, math.tau)
        cr.set_source_rgba(
            0.06 + (k_accent[0] - 0.06) * k_glow * 0.75,
            0.28 + (k_accent[1] - 0.28) * k_glow * 0.75,
            0.50 + (k_accent[2] - 0.50) * k_glow * 0.75,
            1.0,
        )
        cr.fill_preserve()
        cr.set_source_rgba(0.82, 0.86, 0.94, 0.95)
        cr.set_line_width(5.0)
        cr.stroke()

        # Parche lavanda del bombo
        cr.arc(kick_cx, kick_cy, kr * 0.80, 0.0, math.tau)
        cr.set_source_rgba(
            0.66 + (k_accent[0] - 0.66) * k_glow * 0.70,
            0.68 + (k_accent[1] - 0.68) * k_glow * 0.70,
            0.86 + (k_accent[2] - 0.86) * k_glow * 0.70,
            0.98,
        )
        cr.fill()

        # La X iconica del bombo
        arm = kr * 0.38
        cr.set_source_rgba(
            0.12 + 0.88 * k_glow,
            0.18 + 0.82 * k_glow,
            0.28 + 0.72 * k_glow,
            0.95,
        )
        cr.set_line_width(max(6.0, kr * 0.12))
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.move_to(kick_cx - arm, kick_cy - arm)
        cr.line_to(kick_cx + arm, kick_cy + arm)
        cr.move_to(kick_cx + arm, kick_cy - arm)
        cr.line_to(kick_cx - arm, kick_cy + arm)
        cr.stroke()

        _draw_centered_text(
            cr, 'BOMBO', kick_cx, kick_cy + kr * 0.62,
            max(10.5, kick_r * 0.16), (0.10, 0.14, 0.22, 0.92), bold=True,
        )
