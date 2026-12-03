import gi
gi.require_version('Gtk', '3.0')
gi.require_version('Gdk', '3.0')
from gi.repository import Gtk, Gdk, GdkPixbuf, GLib
import os
import signal
import sys

# Carpeta donde guardaras tus PNG (misma carpeta del script)
ASSETS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(ASSETS_DIR)
for _p in (REPO_ROOT, ASSETS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend import CvDawGtkBackend, parse_ui_args
from visualizers import InstrumentVisualizer

# Cambia a False si tampoco quieres que se repitan instrumentos entre extremidades
PERMITIR_REPETIR_EN_EXTREMIDADES = True

# --- ESTILOS CSS (SOLO ASCII: SIN ACENTOS NI EMOJIS) ---
CSS_STYLE = b"""
.bg-principal {
    background: linear-gradient(to bottom, #8E99AD 0%, #9FA7B5 52%, #797E88 100%);
}

/* Tarjetas clickeables (Inicio, Baile, Instrumento) */
.menu-card {
    background-color: rgba(235, 235, 237, 0.94);
    border-radius: 30px;
    padding: 12px;
    border: none;
    box-shadow: 0px 10px 24px rgba(0, 0, 0, 0.22);
    transition: background-color 150ms ease, box-shadow 150ms ease;
}
.menu-card:hover {
    background-color: #FFFFFF;
    box-shadow: 0px 14px 30px rgba(0, 0, 0, 0.30);
}
.menu-card:active {
    background-color: rgba(218, 218, 224, 0.98);
}

/* Tarjetas contenedoras (Fiesta y Extremidades) */
.static-card {
    background-color: rgba(235, 235, 237, 0.94);
    border-radius: 30px;
    padding: 14px;
    border: none;
    box-shadow: 0px 10px 24px rgba(0, 0, 0, 0.22);
}

/* Boton normal de opcion (ajustado al tamano y forma de pildora del PNG) */
.option-btn {
    background: transparent;
    border-radius: 999px;
    border: 3px solid transparent;
    padding: 0px;
    min-width: 0px;
    min-height: 0px;
    outline-style: none;
    outline-width: 0px;
    -gtk-outline-radius: 999px;
    box-shadow: none;
    transition: all 140ms ease;
}
.option-btn:focus,
.option-btn:active {
    outline-style: none;
    outline-width: 0px;
}
.option-btn:hover {
    background-color: rgba(255, 255, 255, 0.35);
    border-color: #7C6FF0;
    box-shadow: 0px 4px 12px rgba(124, 111, 240, 0.35);
}

/* Boton bloqueado porque otra persona ya tomo ese instrumento */
.option-btn-taken,
.option-btn:disabled {
    background-color: transparent;
    border: 3px dashed rgba(130, 136, 150, 0.35);
    box-shadow: none;
    opacity: 0.32;
}

/* Resaltado en EXTREMIDADES (borde y resplandor ajustados a la pildora PNG) */
.option-btn-selected {
    background: linear-gradient(to right, #FBCFE8, #DDD6FE);
    border: 3px solid #A855F7;
    box-shadow: 0px 0px 14px rgba(168, 85, 247, 0.65);
}
.option-btn-selected:hover {
    background: linear-gradient(to right, #F9A8D4, #C4B5FD);
    border-color: #9333EA;
}

/* Resaltado en FIESTA segun color de cada muneco */
.selected-p1 {
    background: linear-gradient(to right, #FFD1E8, #FF9ECE);
    border: 3px solid #FF2E88;
    box-shadow: 0px 0px 14px rgba(255, 46, 136, 0.65);
}
.selected-p1:hover {
    border-color: #E11D74;
}
.selected-p2 {
    background: linear-gradient(to right, #DBEAFE, #93C5FD);
    border: 3px solid #2563EB;
    box-shadow: 0px 0px 14px rgba(37, 99, 235, 0.65);
}
.selected-p2:hover {
    border-color: #1D4ED8;
}
.selected-p3 {
    background: linear-gradient(to right, #DCFCE7, #86EFAC);
    border: 3px solid #16A34A;
    box-shadow: 0px 0px 14px rgba(22, 163, 74, 0.65);
}
.selected-p3:hover {
    border-color: #15803D;
}
.selected-p4 {
    background: linear-gradient(to right, #F3E8FF, #D8B4FE);
    border: 3px solid #9333EA;
    box-shadow: 0px 0px 14px rgba(147, 51, 234, 0.65);
}
.selected-p4:hover {
    border-color: #7E22CE;
}

.btn-back {
    background: none;
    border: none;
    box-shadow: none;
    padding: 0;
}
.btn-back:hover {
    opacity: 0.82;
}

.fallback-title {
    color: #FFFFFF;
    font-family: "Ubuntu", sans-serif;
    font-size: 44px;
    font-weight: bold;
}
.fallback-card-text {
    color: #15171C;
    font-family: "Ubuntu", sans-serif;
    font-size: 21px;
    font-weight: bold;
}
.fallback-option-text {
    color: #15171C;
    font-family: "Ubuntu", sans-serif;
    font-size: 16px;
    font-weight: bold;
    padding: 8px 18px;
}
"""


class CopilobaInterfazGtk(Gtk.Window):
    def __init__(self, args=None):
        super().__init__(title="Copiloba Play Despacito")
        self.set_decorated(False)
        self._cerrado = False
        self.backend = CvDawGtkBackend(
            args if args is not None else parse_ui_args([]),
            on_personas_changed=self.actualizar_personas_detectadas,
        )

        # Resolucion base 16:9 (1280x720)
        screen = Gdk.Screen.get_default()
        if screen is not None:
            self.target_w = screen.get_width()
            self.target_h = screen.get_height()
        else:
            self.target_w = 1280
            self.target_h = 720

        self.scale_x = self.target_w / 1280.0
        self.scale_y = self.target_h / 720.0
        print(f"Motor de Escalado Activo: {self.target_w}x{self.target_h}")

        self.set_position(Gtk.WindowPosition.CENTER)
        self.connect("key-press-event", self.on_key_press)

        # Cargar CSS
        style_provider = Gtk.CssProvider()
        style_provider.load_from_data(CSS_STYLE)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(),
            style_provider,
            Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        self.get_style_context().add_class("bg-principal")
        self.main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.add(self.main_box)

        # Estado general
        self.current_content = None
        self.pantalla_actual = "inicio"
        self._pixbuf_cache = {}
        self._viz_widget = None
        self._viz_timer_id = None

        # Estado FIESTA (1 a 4 personas detectadas por el modelo)
        self.num_personas_fiesta = 1
        self.fiesta_opciones = [
            {"id": "GUITARRA", "png": "btn_guitarra.png"},
            {"id": "BATERIA",  "png": "btn_bateria.png"},
            {"id": "CONGAS",   "png": "btn_congas.png"},
            {"id": "PIANO",    "png": "btn_piano.png"},
        ]
        self.fiesta_selecciones = {1: None, 2: None, 3: None, 4: None}
        self.fiesta_botones_ui = {}

        # Estado EXTREMIDADES
        self.extremidades_opciones = [
            {"id": "PIANO",     "png": "btn_piano.png"},
            {"id": "MARIMBA",    "png": "btn_marimba.png"},
            {"id": "BATERIA",   "png": "btn_bateria.png"},
            {"id": "SYNTHE",    "png": "btn_synthe.png"},
            {"id": "ELECTRICA", "png": "btn_electrica.png"},
        ]
        self.extremidades_selecciones = {
            "brazo_der": None,
            "brazo_izq": None,
            "pierna_der": None,
            "pierna_izq": None,
        }
        self.extremidades_botones_ui = {}

        self.backend.start()
        self.mostrar_pantalla_inicio()
        self.show_all()
        self.maximize()

    # ==========================================
    # CONEXION CON EL BACKEND / MODELO DE VISION
    # ==========================================
    def cerrar_backend(self):
        self._detener_visualizador()
        if self._cerrado:
            return
        self._cerrado = True
        if self.backend is not None:
            self.backend.stop()

    def _detener_visualizador(self):
        if self._viz_timer_id is not None:
            GLib.source_remove(self._viz_timer_id)
            self._viz_timer_id = None
        self._viz_widget = None

    def _actualizar_visualizador(self):
        if self._viz_widget is None:
            self._viz_timer_id = None
            return False
        if self.backend is not None:
            self._viz_widget.set_snapshot(self.backend.get_ui_snapshot())
        else:
            self._viz_widget.queue_draw()
        return True

    def cerrar_aplicacion(self, *_args):
        self.cerrar_backend()
        Gtk.main_quit()

    def actualizar_personas_detectadas(self, cantidad):
        """
        El modelo de vision puede llamar a esta funcion desde cualquier hilo
        pasando el numero de personas detectadas (1 a 4).
        """
        nueva_cantidad = max(1, min(4, int(cantidad)))
        if nueva_cantidad == self.num_personas_fiesta:
            return
        GLib.idle_add(self._aplicar_cambio_personas, nueva_cantidad)

    def _aplicar_cambio_personas(self, nueva_cantidad):
        self.num_personas_fiesta = nueva_cantidad
        for p in range(nueva_cantidad + 1, 5):
            self.fiesta_selecciones[p] = None
        if self.pantalla_actual == "fiesta":
            self.mostrar_pantalla_fiesta(notificar_backend=True)
        return False

    def _enviar_estado_fiesta(self):
        activos = {p: self.fiesta_selecciones[p] for p in range(1, self.num_personas_fiesta + 1)}
        self.enviar_comando("fiesta", activos)

    def enviar_comando(self, tipo, payload):
        """
        Punto unico para conectar los comandos de audio/vision de tu equipo.
        tipo: 'modo_baile', 'modo_instrumento', 'fiesta', 'extremidades', 'detener'
        """
        print(f"[COMANDO -> BACKEND] {tipo}: {payload}", flush=True)
        if self.backend is not None:
            self.backend.send_command(tipo, payload)

    # --- MOTOR DE ESCALADO ---
    def sx(self, ancho):
        return int(ancho * self.scale_x) if ancho >= 0 else -1

    def sy(self, alto):
        return int(alto * self.scale_y) if alto >= 0 else -1

    def on_key_press(self, widget, event):
        if event.keyval == Gdk.KEY_Escape:
            self.cerrar_aplicacion()
        elif self.pantalla_actual == "fiesta":
            teclas = {Gdk.KEY_1: 1, Gdk.KEY_2: 2, Gdk.KEY_3: 3, Gdk.KEY_4: 4}
            if event.keyval in teclas:
                n = teclas[event.keyval]
                if self.backend is not None:
                    self.backend.notify_manual_personas(n)
                self.actualizar_personas_detectadas(n)

    # ==========================================
    # 1. PANTALLA INICIO: ¿QUE QUIERES CREAR?
    # ==========================================
    def mostrar_pantalla_inicio(self):
        self.limpiar_contenido_actual()
        self.pantalla_actual = "inicio"
        self.enviar_comando("detener", None)

        self.current_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.main_box.pack_start(self.current_content, True, True, 0)
        self.current_content.pack_start(Gtk.Box(), True, True, 0)

        title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        title_box.set_halign(Gtk.Align.CENTER)
        title_box.set_margin_bottom(self.sy(28))
        title_box.pack_start(
            self.cargar_imagen_png("titulo_crear.png", 1060, 210, fallback_text="¿QUE QUIERES CREAR?"),
            False, False, 0
        )
        self.current_content.pack_start(title_box, False, False, 0)

        cards_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=self.sx(32))
        cards_row.set_halign(Gtk.Align.CENTER)
        self.current_content.pack_start(cards_row, False, False, 0)

        opciones = [
            {"id": "baile",        "label": "BAILE",        "txt": "texto_baile.png",        "div": "sep_baile.png",        "img": "baile.png"},
            {"id": "fiesta",       "label": "FIESTA",       "txt": "texto_fiesta.png",       "div": "sep_fiesta.png",       "img": "fiesta.png"},
            {"id": "instrumento",  "label": "INSTRUMENTO",  "txt": "texto_instrumento.png",  "div": "sep_instrumento.png",  "img": "instrumento.png"},
            {"id": "extremidades", "label": "EXTREMIDADES", "txt": "texto_extremidades.png", "div": "sep_extremidades.png", "img": "extremidades.png"},
        ]

        for op in opciones:
            btn = self.crear_tarjeta_menu(op, ancho=250, alto=355, img_w=195, img_h=205)
            btn.connect("clicked", self.on_inicio_click, op["id"])
            cards_row.pack_start(btn, False, False, 0)

        self.current_content.pack_start(Gtk.Box(), True, True, 0)
        self.current_content.show_all()

    def on_inicio_click(self, button, categoria_id):
        if categoria_id == "baile":
            self.mostrar_pantalla_baile()
        elif categoria_id == "fiesta":
            self.mostrar_pantalla_fiesta()
        elif categoria_id == "instrumento":
            self.mostrar_pantalla_instrumento()
        elif categoria_id == "extremidades":
            self.mostrar_pantalla_extremidades()

    # ==========================================
    # 2. SUBMENU BAILE: ¿QUE QUIERES BAILAR?
    # ==========================================
    def mostrar_pantalla_baile(self):
        self.limpiar_contenido_actual()
        self.pantalla_actual = "baile"
        self.enviar_comando("detener", None)

        self.current_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.main_box.pack_start(self.current_content, True, True, 0)

        header = self.crear_encabezado_con_regreso(
            "titulo_bailar.png", "¿QUE QUIERES BAILAR?",
            on_back=self.mostrar_pantalla_inicio,
            ancho_titulo=960, alto_titulo=190
        )
        self.current_content.pack_start(header, False, False, 0)
        self.current_content.pack_start(Gtk.Box(), True, True, 0)

        cards_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=self.sx(24))
        cards_row.set_halign(Gtk.Align.CENTER)
        self.current_content.pack_start(cards_row, False, False, 0)

        generos = [
            {"id": "lofi",     "label": "LO-FI",    "txt": "texto_lofi.png",     "div": "sep_lofi.png",     "img": "lofi.png",     "titulo_modo": "titulo_modo_lofi.png"},
            {"id": "afrobeat", "label": "AFROBEAT", "txt": "texto_afrobeat.png", "div": "sep_afrobeat.png", "img": "afrobeat.png", "titulo_modo": "titulo_modo_afrobeat.png"},
            {"id": "disco",    "label": "DISCO",    "txt": "texto_disco.png",    "div": "sep_disco.png",    "img": "disco.png",    "titulo_modo": "titulo_modo_disco.png"},
            {"id": "techno",   "label": "TECHNO",   "txt": "texto_techno.png",   "div": "sep_techno.png",   "img": "techno.png",   "titulo_modo": "titulo_modo_techno.png"},
            {"id": "rock",     "label": "ROCK",     "txt": "texto_rock.png",     "div": "sep_rock.png",     "img": "bateria.png",  "titulo_modo": "titulo_modo_rock.png"},
        ]

        for g in generos:
            btn = self.crear_tarjeta_menu(g, ancho=215, alto=340, img_w=175, img_h=190)
            btn.connect(
                "clicked",
                lambda w, item=g: self.activar_modo_unico(item, "modo_baile", regresar_a=self.mostrar_pantalla_baile)
            )
            cards_row.pack_start(btn, False, False, 0)

        self.current_content.pack_start(Gtk.Box(), True, True, 0)
        self.current_content.show_all()

    # ==========================================
    # 3. SUBMENU INSTRUMENTO: ¿QUE QUIERES TOCAR?
    # ==========================================
    def mostrar_pantalla_instrumento(self):
        self.limpiar_contenido_actual()
        self.pantalla_actual = "instrumento"
        self.enviar_comando("detener", None)

        self.current_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.main_box.pack_start(self.current_content, True, True, 0)

        header = self.crear_encabezado_con_regreso(
            "titulo_tocar.png", "¿QUE QUIERES TOCAR?",
            on_back=self.mostrar_pantalla_inicio,
            ancho_titulo=960, alto_titulo=190
        )
        self.current_content.pack_start(header, False, False, 0)
        self.current_content.pack_start(Gtk.Box(), True, True, 0)

        cards_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=self.sx(45))
        cards_row.set_halign(Gtk.Align.CENTER)
        self.current_content.pack_start(cards_row, False, False, 0)

        instrumentos = [
            {"id": "piano",    "label": "PIANO",    "txt": "texto_piano.png",    "div": "sep_piano.png",    "img": "piano.png",    "titulo_modo": "titulo_modo_piano.png"},
            {"id": "guitarra", "label": "GUITARRA", "txt": "texto_guitarra.png", "div": "sep_guitarra.png", "img": "guitarra.png", "titulo_modo": "titulo_modo_guitarra.png"},
            {"id": "bateria",  "label": "BATERIA",  "txt": "texto_bateria.png",  "div": "sep_bateria.png",  "img": "bateria.png",  "titulo_modo": "titulo_modo_bateria.png"},
        ]

        for inst in instrumentos:
            btn = self.crear_tarjeta_menu(inst, ancho=270, alto=365, img_w=215, img_h=220)
            btn.connect(
                "clicked",
                lambda w, item=inst: self.activar_modo_unico(item, "modo_instrumento", regresar_a=self.mostrar_pantalla_instrumento)
            )
            cards_row.pack_start(btn, False, False, 0)

        self.current_content.pack_start(Gtk.Box(), True, True, 0)
        self.current_content.show_all()

    # ==========================================
    # 4. PANTALLA MODO ACTIVO (BAILE / INSTRUMENTO)
    # ==========================================
    def activar_modo_unico(self, item, tipo_comando, regresar_a):
        self.limpiar_contenido_actual()
        self.pantalla_actual = f"modo_{item['id']}"
        self.enviar_comando(tipo_comando, item["id"])

        if tipo_comando == "modo_instrumento":
            self.current_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            self.main_box.pack_start(self.current_content, True, True, 0)

            header = self.crear_encabezado_con_regreso(
                item["titulo_modo"], f"MODO {item['label']}",
                on_back=regresar_a,
                ancho_titulo=840, alto_titulo=175
            )
            self.current_content.pack_start(header, False, False, 0)
            self.current_content.pack_start(Gtk.Box(), True, True, 0)

            viz_card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            viz_card.get_style_context().add_class("static-card")
            viz_card.set_halign(Gtk.Align.CENTER)
            viz_card.set_valign(Gtk.Align.CENTER)
            viz_card.set_size_request(self.sx(980), self.sy(455))

            self._viz_widget = InstrumentVisualizer(item["id"])
            if self.backend is not None:
                self._viz_widget.set_snapshot(self.backend.get_ui_snapshot())
            viz_card.pack_start(self._viz_widget, True, True, 0)

            self.current_content.pack_start(viz_card, False, False, 0)
            self.current_content.pack_start(Gtk.Box(), True, True, 0)
            self.current_content.show_all()

            self._viz_timer_id = GLib.timeout_add(33, self._actualizar_visualizador)
            return

        self.current_content = Gtk.Overlay()
        self.main_box.pack_start(self.current_content, True, True, 0)

        center_layout = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.current_content.add(center_layout)

        header_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        header_box.set_halign(Gtk.Align.CENTER)
        header_box.set_margin_top(self.sy(25))
        header_box.pack_start(
            self.cargar_imagen_png(item["titulo_modo"], 920, 260, fallback_text=f"MODO {item['label']}"),
            False, False, 0
        )
        center_layout.pack_start(header_box, False, False, 0)

        img_grande = self.cargar_imagen_png(item["img"], 410, 380)
        img_grande.set_halign(Gtk.Align.CENTER)
        img_grande.set_valign(Gtk.Align.CENTER)
        img_grande.set_margin_bottom(self.sy(30))
        center_layout.pack_start(img_grande, True, True, 0)

        btn_back_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        btn_back_box.set_halign(Gtk.Align.START)
        btn_back_box.set_valign(Gtk.Align.CENTER)
        btn_back_box.set_margin_left(self.sx(95))

        btn_back = Gtk.Button()
        btn_back.get_style_context().add_class("btn-back")
        btn_back.add(self.cargar_imagen_png("back.png", 130, 90, fallback_text="<<"))
        btn_back.connect("clicked", lambda w: regresar_a())
        btn_back_box.pack_start(btn_back, False, False, 0)

        self.current_content.add_overlay(btn_back_box)
        self.current_content.show_all()

    # ==========================================
    # 5. FIESTA: ¿QUIEN QUIERE FIESTA? (BOTONES CON PNG + SIN REPETIDOS)
    # ==========================================
    def mostrar_pantalla_fiesta(self, notificar_backend=True):
        self.limpiar_contenido_actual()
        self.pantalla_actual = "fiesta"
        self.fiesta_botones_ui = {}
        if notificar_backend:
            self._enviar_estado_fiesta()

        self.current_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.main_box.pack_start(self.current_content, True, True, 0)

        header = self.crear_encabezado_con_regreso(
            "titulo_fiesta.png", "¿QUIEN QUIERE FIESTA?",
            on_back=self.mostrar_pantalla_inicio,
            ancho_titulo=900, alto_titulo=155
        )
        self.current_content.pack_start(header, False, False, 0)
        self.current_content.pack_start(Gtk.Box(), True, True, 0)

        cards_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=self.sx(24))
        cards_row.set_halign(Gtk.Align.CENTER)
        self.current_content.pack_start(cards_row, False, False, 0)

        card_w = 290 if self.num_personas_fiesta <= 2 else (270 if self.num_personas_fiesta == 3 else 255)

        for p_idx in range(1, self.num_personas_fiesta + 1):
            card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            card.get_style_context().add_class("static-card")
            card.set_size_request(self.sx(card_w), self.sy(470))

            img_txt = self.cargar_imagen_png(
                f"texto_persona{p_idx}.png", 180, 42,
                fallback_text=f"PERSONA {p_idx}", fallback_class="fallback-card-text"
            )
            img_txt.set_margin_top(self.sy(4))
            card.pack_start(img_txt, False, False, 0)

            img_div = self.cargar_imagen_png("sep_persona.png", 170, 22)
            img_div.set_margin_top(self.sy(2))
            img_div.set_margin_bottom(self.sy(6))
            card.pack_start(img_div, False, False, 0)

            # Avatares: persona_1 (rosa), persona_2 (azul), persona_3 (verde), persona_4 (morado)
            img_avatar = self.cargar_imagen_png(f"persona_{p_idx}.png", 130, 130)
            img_avatar.set_margin_bottom(self.sy(12))
            card.pack_start(img_avatar, False, False, 0)

            btns_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=self.sy(7))
            btns_col.set_halign(Gtk.Align.CENTER)
            btns_col.set_valign(Gtk.Align.CENTER)
            self.fiesta_botones_ui[p_idx] = {}

            for op in self.fiesta_opciones:
                op_id = op["id"]
                btn_op = Gtk.Button()
                btn_op.set_can_focus(False)
                btn_op.get_style_context().add_class("option-btn")
                btn_op.set_halign(Gtk.Align.CENTER)
                btn_op.set_valign(Gtk.Align.CENTER)
                btn_op.add(
                    self.cargar_imagen_png(
                        op["png"], 184, 44,
                        fallback_text=op_id, fallback_class="fallback-option-text",
                        recortar_margen=True
                    )
                )
                btn_op.connect("clicked", self.on_fiesta_opcion_click, p_idx, op_id)
                btns_col.pack_start(btn_op, False, False, 0)
                self.fiesta_botones_ui[p_idx][op_id] = btn_op

            card.pack_start(btns_col, True, True, 0)
            cards_row.pack_start(card, False, False, 0)

        self.refrescar_estados_fiesta()
        self.current_content.pack_start(Gtk.Box(), True, True, 0)
        self.current_content.show_all()

    def on_fiesta_opcion_click(self, button, persona_idx, opcion):
        if self.fiesta_selecciones[persona_idx] == opcion:
            self.fiesta_selecciones[persona_idx] = None
        else:
            ocupados_por_otros = {
                self.fiesta_selecciones[p]
                for p in range(1, self.num_personas_fiesta + 1)
                if p != persona_idx and self.fiesta_selecciones[p] is not None
            }
            if opcion in ocupados_por_otros:
                return
            self.fiesta_selecciones[persona_idx] = opcion

        self.refrescar_estados_fiesta()
        self._enviar_estado_fiesta()

    def refrescar_estados_fiesta(self):
        dueno_de = {}
        for p in range(1, self.num_personas_fiesta + 1):
            inst = self.fiesta_selecciones[p]
            if inst is not None:
                dueno_de[inst] = p

        for p_idx, botones in self.fiesta_botones_ui.items():
            clase_color = f"selected-p{p_idx}"
            for opcion, btn in botones.items():
                ctx = btn.get_style_context()
                ctx.remove_class(clase_color)
                ctx.remove_class("option-btn-taken")

                if self.fiesta_selecciones[p_idx] == opcion:
                    ctx.add_class(clase_color)
                    btn.set_sensitive(True)
                elif opcion in dueno_de and dueno_de[opcion] != p_idx:
                    ctx.add_class("option-btn-taken")
                    btn.set_sensitive(False)
                else:
                    btn.set_sensitive(True)

    # ==========================================
    # 6. EXTREMIDADES: ELIGE TU COMBINACION (BOTONES CON PNG)
    # ==========================================
    def mostrar_pantalla_extremidades(self):
        self.limpiar_contenido_actual()
        self.pantalla_actual = "extremidades"
        self.extremidades_botones_ui = {}
        self.enviar_comando("extremidades", dict(self.extremidades_selecciones))

        self.current_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.main_box.pack_start(self.current_content, True, True, 0)

        header = self.crear_encabezado_con_regreso(
            "titulo_combinacion.png", "ELIGE TU COMBINACION",
            on_back=self.mostrar_pantalla_inicio,
            ancho_titulo=920, alto_titulo=160
        )
        self.current_content.pack_start(header, False, False, 0)
        self.current_content.pack_start(Gtk.Box(), True, True, 0)

        cards_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=self.sx(26))
        cards_row.set_halign(Gtk.Align.CENTER)
        self.current_content.pack_start(cards_row, False, False, 0)

        extremidades = [
            {"id": "brazo_der",  "label": "BRAZO DER",  "txt": "texto_brazo_der.png"},
            {"id": "brazo_izq",  "label": "BRAZO IZQ",  "txt": "texto_brazo_izq.png"},
            {"id": "pierna_der", "label": "PIERNA DER", "txt": "texto_pierna_der.png"},
            {"id": "pierna_izq", "label": "PIERNA IZQ", "txt": "texto_pierna_izq.png"},
        ]

        for ext in extremidades:
            ext_id = ext["id"]
            card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
            card.get_style_context().add_class("static-card")
            card.set_size_request(self.sx(250), self.sy(440))

            img_txt = self.cargar_imagen_png(
                ext["txt"], 190, 44,
                fallback_text=ext["label"], fallback_class="fallback-card-text"
            )
            img_txt.set_margin_top(self.sy(6))
            card.pack_start(img_txt, False, False, 0)

            img_div = self.cargar_imagen_png("sep_extremidad.png", 180, 24)
            img_div.set_margin_top(self.sy(4))
            img_div.set_margin_bottom(self.sy(14))
            card.pack_start(img_div, False, False, 0)

            btns_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=self.sy(10))
            btns_col.set_halign(Gtk.Align.CENTER)
            btns_col.set_valign(Gtk.Align.CENTER)
            self.extremidades_botones_ui[ext_id] = {}

            for op in self.extremidades_opciones:
                op_id = op["id"]
                btn_op = Gtk.Button()
                btn_op.set_can_focus(False)
                btn_op.get_style_context().add_class("option-btn")
                btn_op.set_halign(Gtk.Align.CENTER)
                btn_op.set_valign(Gtk.Align.CENTER)
                btn_op.add(
                    self.cargar_imagen_png(
                        op["png"], 192, 46,
                        fallback_text=op_id, fallback_class="fallback-option-text",
                        recortar_margen=True
                    )
                )
                btn_op.connect("clicked", self.on_extremidad_opcion_click, ext_id, op_id)
                btns_col.pack_start(btn_op, False, False, 0)
                self.extremidades_botones_ui[ext_id][op_id] = btn_op

            card.pack_start(btns_col, True, True, 0)
            cards_row.pack_start(card, False, False, 0)

        self.refrescar_estados_extremidades()
        self.current_content.pack_start(Gtk.Box(), True, True, 0)
        self.current_content.show_all()

    def on_extremidad_opcion_click(self, button, ext_id, opcion):
        if self.extremidades_selecciones[ext_id] == opcion:
            self.extremidades_selecciones[ext_id] = None
        else:
            if not PERMITIR_REPETIR_EN_EXTREMIDADES:
                ocupados = {
                    val for k, val in self.extremidades_selecciones.items()
                    if k != ext_id and val is not None
                }
                if opcion in ocupados:
                    return
            self.extremidades_selecciones[ext_id] = opcion

        self.refrescar_estados_extremidades()
        self.enviar_comando("extremidades", dict(self.extremidades_selecciones))

    def refrescar_estados_extremidades(self):
        dueno_de = {}
        if not PERMITIR_REPETIR_EN_EXTREMIDADES:
            for k, val in self.extremidades_selecciones.items():
                if val is not None:
                    dueno_de[val] = k

        for ext_id, botones in self.extremidades_botones_ui.items():
            for opcion, btn in botones.items():
                ctx = btn.get_style_context()
                ctx.remove_class("option-btn-selected")
                ctx.remove_class("option-btn-taken")

                if self.extremidades_selecciones[ext_id] == opcion:
                    ctx.add_class("option-btn-selected")
                    btn.set_sensitive(True)
                elif (not PERMITIR_REPETIR_EN_EXTREMIDADES) and (opcion in dueno_de) and (dueno_de[opcion] != ext_id):
                    ctx.add_class("option-btn-taken")
                    btn.set_sensitive(False)
                else:
                    btn.set_sensitive(True)

    # ==========================================
    # COMPONENTES REUTILIZABLES Y UTILIDADES
    # ==========================================
    def crear_tarjeta_menu(self, data, ancho, alto, img_w, img_h):
        btn_card = Gtk.Button()
        btn_card.get_style_context().add_class("menu-card")
        btn_card.set_size_request(self.sx(ancho), self.sy(alto))

        card_content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        card_content.set_valign(Gtk.Align.FILL)

        img_txt = self.cargar_imagen_png(
            data["txt"], 180, 48,
            fallback_text=data["label"], fallback_class="fallback-card-text"
        )
        img_txt.set_margin_top(self.sy(14))
        img_txt.set_margin_bottom(self.sy(4))
        card_content.pack_start(img_txt, False, False, 0)

        img_div = self.cargar_imagen_png(data["div"], 185, 26)
        img_div.set_margin_bottom(self.sy(8))
        card_content.pack_start(img_div, False, False, 0)

        img_icono = self.cargar_imagen_png(data["img"], img_w, img_h)
        img_icono.set_valign(Gtk.Align.CENTER)
        card_content.pack_start(img_icono, True, True, 0)

        btn_card.add(card_content)
        return btn_card

    def crear_encabezado_con_regreso(self, archivo_titulo, texto_fallback, on_back, ancho_titulo=900, alto_titulo=175):
        overlay = Gtk.Overlay()
        overlay.set_margin_top(self.sy(18))

        title_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        title_box.set_halign(Gtk.Align.CENTER)
        title_box.pack_start(
            self.cargar_imagen_png(archivo_titulo, ancho_titulo, alto_titulo, fallback_text=texto_fallback),
            False, False, 0
        )
        overlay.add(title_box)

        back_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        back_box.set_halign(Gtk.Align.START)
        back_box.set_valign(Gtk.Align.CENTER)
        back_box.set_margin_left(self.sx(35))

        btn_back = Gtk.Button()
        btn_back.get_style_context().add_class("btn-back")
        btn_back.add(self.cargar_imagen_png("back.png", 105, 75, fallback_text="<<"))
        btn_back.connect("clicked", lambda w: on_back())
        back_box.pack_start(btn_back, False, False, 0)
        overlay.add_overlay(back_box)

        return overlay

    def _recortar_transparencia(self, pixbuf, alpha_min=80):
        """Recorta margenes y limpia el velo semi-transparente de las esquinas del PNG."""
        if not pixbuf.get_has_alpha():
            return pixbuf
        w = pixbuf.get_width()
        h = pixbuf.get_height()
        stride = pixbuf.get_rowstride()
        n_ch = pixbuf.get_n_channels()
        if n_ch < 4 or w <= 2 or h <= 2:
            return pixbuf

        pixels = pixbuf.get_pixels()
        min_y, max_y = h, -1
        min_x, max_x = w, -1
        for y in range(h):
            row_start = y * stride
            alphas = pixels[row_start + 3 : row_start + w * n_ch : n_ch]
            if max(alphas) > alpha_min:
                if y < min_y:
                    min_y = y
                if y > max_y:
                    max_y = y
                for x, a in enumerate(alphas):
                    if a > alpha_min:
                        if x < min_x:
                            min_x = x
                        break
                for x in range(w - 1, -1, -1):
                    if alphas[x] > alpha_min:
                        if x > max_x:
                            max_x = x
                        break

        if max_x < min_x or max_y < min_y:
            return pixbuf

        cw = max_x - min_x + 1
        ch = max_y - min_y + 1
        limpio = bytearray(cw * ch * 4)
        dst = 0
        for y in range(min_y, max_y + 1):
            row_start = y * stride + min_x * n_ch
            for x in range(cw):
                src = row_start + x * n_ch
                a = pixels[src + 3]
                if a > alpha_min:
                    limpio[dst] = pixels[src]
                    limpio[dst + 1] = pixels[src + 1]
                    limpio[dst + 2] = pixels[src + 2]
                    limpio[dst + 3] = a
                dst += 4

        return GdkPixbuf.Pixbuf.new_from_bytes(
            GLib.Bytes.new(bytes(limpio)),
            GdkPixbuf.Colorspace.RGB,
            True,
            8,
            cw,
            ch,
            cw * 4,
        )

    def cargar_imagen_png(
        self, nombre_archivo, ancho, alto,
        fallback_text=None, fallback_class="fallback-title",
        recortar_margen=False
    ):
        ruta = os.path.join(ASSETS_DIR, nombre_archivo)
        if os.path.exists(ruta):
            widget_image = Gtk.Image()
            max_w = max(1, self.sx(ancho))
            max_h = max(1, self.sy(alto))
            cache_key = (nombre_archivo, max_w, max_h, recortar_margen)
            pixbuf = self._pixbuf_cache.get(cache_key)
            if pixbuf is None:
                if recortar_margen:
                    base = GdkPixbuf.Pixbuf.new_from_file(ruta)
                    sub = self._recortar_transparencia(base)
                    cw, ch = sub.get_width(), sub.get_height()
                    escala = min(max_w / cw, max_h / ch)
                    new_w = max(1, int(round(cw * escala)))
                    new_h = max(1, int(round(ch * escala)))
                    pixbuf = sub.scale_simple(new_w, new_h, GdkPixbuf.InterpType.BILINEAR)
                else:
                    pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_scale(
                        ruta, max_w, max_h, True
                    )
                self._pixbuf_cache[cache_key] = pixbuf
            widget_image.set_from_pixbuf(pixbuf)
            return widget_image

        if fallback_text:
            lbl = Gtk.Label(label=fallback_text)
            lbl.get_style_context().add_class(fallback_class)
            return lbl

        widget_image = Gtk.Image()
        widget_image.set_from_icon_name("image-missing", Gtk.IconSize.DIALOG)
        return widget_image

    def limpiar_contenido_actual(self):
        self._detener_visualizador()
        if self.current_content is not None:
            self.main_box.remove(self.current_content)
            self.current_content.destroy()
            self.current_content = None


if __name__ == "__main__":
    cli_args = parse_ui_args()
    win = CopilobaInterfazGtk(args=cli_args)
    win.connect("destroy", win.cerrar_aplicacion)
    if hasattr(GLib, "unix_signal_add"):
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, lambda: (win.cerrar_aplicacion(), False)[1])
    try:
        Gtk.main()
    except KeyboardInterrupt:
        pass
    finally:
        win.cerrar_backend()