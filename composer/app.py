"""python -m composer.app: Pose-Only ~30 FPS Full-Body Move Recognition -> Lock-Free C++20 DSP."""
from __future__ import annotations

from dataclasses import replace
import argparse
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import subprocess
import sys
import time
from .brain import Event
from .cameras import resolve_camera
from .diagnose import write_report
from .features import FeatureExtractor, Features, mock_features
from .ipc import Bridge
from .modes import AIR_INSTRUMENTS, EXTENDED_STYLE_ORDER, PLAY_MODES, PerformanceController
from .modes.air_instruments import AirPose, AirSettings, demo_landmarks
from .modes.ensemble import Ensemble
from .modes.instruments import parse_limb_assignment
from .moves import CANONICAL_JOINTS
from .remix import load_song_pack
from .tracker import PoseTracker
from .recorder import SessionRecorder
from .ui.control import MenuControl
from .ui import draw_hud, handle_window_key
from .vision import AsyncPoseWorker, LatestCamera, create_pose_backend
from .wearable import DEFAULT_DEVICE_MAC, DEFAULT_DEVICE_NAME, create_shirt_orchestrator

ROOT = Path(__file__).resolve().parents[1]


def default_build_dir():
    preferred = ROOT / ('realtime/build-mac' if sys.platform == 'darwin' else 'realtime/build')
    if preferred.is_dir():
        return preferred
    fallback = ROOT / 'realtime/build'
    return fallback if fallback.is_dir() else preferred


def _resolve_linux_audio_env(args) -> dict[str, str] | None:
    """Configure low-latency PipeWire quantum & route ALSA `default` to active BlueZ A2DP speakers."""
    if not sys.platform.startswith('linux') or args.offline_audio:
        return None
    alsa_dev = (getattr(args, 'alsa_device', None) or 'default').strip()
    if alsa_dev not in ('default', 'pipewire'):
        return None

    period = int(getattr(args, 'period', None) or getattr(args, 'period_frames', None) or 256)
    child_env = os.environ.copy()
    child_env.setdefault('PIPEWIRE_LATENCY', f'{period}/48000')
    if os.environ.get('PIPEWIRE_RUNTIME_DIR'):
        return child_env

    wpctl = shutil.which('wpctl')
    if not wpctl:
        return child_env

    uid_dir = f'/run/user/{os.geteuid()}'
    xdg_dir = os.environ.get('XDG_RUNTIME_DIR', '')
    candidates: list[str] = []
    for d in (uid_dir, '/run/user/0', '/run/user/1000', xdg_dir):
        if d and d not in candidates and Path(d, 'pipewire-0').exists():
            candidates.append(d)

    fallback_dir: str | None = None
    for runtime_dir in candidates:
        probe_env = os.environ.copy()
        probe_env['XDG_RUNTIME_DIR'] = runtime_dir
        probe_env['PIPEWIRE_RUNTIME_DIR'] = runtime_dir
        try:
            res = subprocess.run(
                [wpctl, 'status'],
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if res.returncode == 0 and 'Sinks:' in (res.stdout or '') and fallback_dir is None:
            fallback_dir = runtime_dir
        if '[bluez5]' not in (res.stdout or ''):
            continue

        dev_m = re.search(r'\b\d+\.\s+(.+?)\s+\[bluez5\]', res.stdout)
        bt_name = dev_m.group(1).strip() if dev_m else 'Bluetooth Speaker'
        sinks_block = res.stdout.split('Sinks:', 1)[1].split('Sources:', 1)[0] if 'Sinks:' in res.stdout else ''
        if dev_m and sinks_block:
            sink_m = re.search(r'(\*?)\s*(\d+)\.\s+' + re.escape(bt_name), sinks_block)
            if sink_m and sink_m.group(1) != '*':
                subprocess.run([wpctl, 'set-default', sink_m.group(2)], env=probe_env, timeout=1.0, check=False)

        try:
            vol_res = subprocess.run(
                [wpctl, 'get-volume', '@DEFAULT_AUDIO_SINK@'],
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=1.0,
                check=False,
            )
            vol_m = re.search(r'Volume:\s*([0-9.]+)', vol_res.stdout or '')
            if vol_m and float(vol_m.group(1)) <= 0.20:
                subprocess.run([wpctl, 'set-volume', '@DEFAULT_AUDIO_SINK@', '0.75'], env=probe_env, timeout=1.0, check=False)
            if 'MUTED' in (vol_res.stdout or ''):
                subprocess.run([wpctl, 'set-mute', '@DEFAULT_AUDIO_SINK@', '0'], env=probe_env, timeout=1.0, check=False)
        except (OSError, subprocess.SubprocessError):
            pass

        child_env['PIPEWIRE_RUNTIME_DIR'] = runtime_dir
        print(
            f'[Audio] Bluetooth A2DP "{bt_name}" activo en PipeWire ({runtime_dir}, '
            f'PIPEWIRE_LATENCY={child_env["PIPEWIRE_LATENCY"]})',
            flush=True,
        )
        return child_env
    if fallback_dir is not None:
        child_env['PIPEWIRE_RUNTIME_DIR'] = fallback_dir
    return child_env


def start_engine(args):
    command = [str(Path(args.engine).resolve()), '--profile']
    if getattr(args, 'performance', False):
        command += ['--performance', str(args.bpm)]
        if args.stems:
            command += ['--stems', str(args.bpm), *(str(Path(stem).resolve()) for stem in args.stems)]
            if args.follow_bounce:
                command += ['--stretch-stems']
        if args.samples:
            command += ['--samples', *(str(Path(sample).resolve()) for sample in args.samples)]
    elif getattr(args, 'song_pack', None) is not None:
        pack = args.song_pack
        command += ['--stems', f'{pack.bpm:.2f}', *(str(p) for p in pack.stem_paths())]
        if not getattr(args, 'tempo_lock', False) and not getattr(args, 'no_stretch_stems', False):
            command += ['--stretch-stems']
    if sys.platform == 'linux' and not args.offline_audio:
        for attr, flag in (('period', '--period'),
                           ('periods', '--periods'), ('audio_cpu', '--audio-cpu'),
                           ('fifo_priority', '--fifo-priority')):
            value = getattr(args, attr, None)
            if value is not None:
                command += [flag, str(value)]
        if getattr(args, 'mlock', False):
            command += ['--mlock']
    if args.offline_audio:
        command += ['--offline', str(math.ceil((args.seconds + 5 if args.seconds else 3600) * 375))]
        if args.record:
            Path(args.record).parent.mkdir(parents=True, exist_ok=True)
            command += ['--render', args.record]
    elif args.record:
        raise ValueError('--record requiere --offline-audio: usa --diagnose para grabar audio en vivo')
    if getattr(args, 'live_record', None) and not args.offline_audio:
        Path(args.live_record).parent.mkdir(parents=True, exist_ok=True)
        command += ['--live-record', str(args.live_record)]
    if getattr(args, 'alsa_device', None) and not args.offline_audio:
        command += ['--alsa-device', str(args.alsa_device)]
    if getattr(args, 'period_frames', None):
        command += ['--period-frames', str(args.period_frames)]
    if getattr(args, 'alsa_periods', None):
        command += ['--alsa-periods', str(args.alsa_periods)]
    if getattr(args, 'strict_alsa', False):
        command += ['--strict-alsa']
    if getattr(args, 'strict_rt', False):
        command += ['--strict-rt']
    if args.seconds and not args.offline_audio and not getattr(args, 'performance', False):
        command += ['--seconds', str(args.seconds + 10)]
    engine_env = _resolve_linux_audio_env(args)
    process = subprocess.Popen(command, cwd=ROOT, env=engine_env, stdout=subprocess.PIPE, text=True, bufsize=1)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ)
    deadline = time.monotonic() + 15
    try:
        while time.monotonic() < deadline:
            if selector.select(0.1):
                line = process.stdout.readline().strip()
                if line:
                    print(line, flush=True)
                if line.startswith(('audio-ready', 'offline-ready')):
                    return process
            if process.poll() is not None:
                raise RuntimeError('El motor terminó antes de estar listo; revisa su mensaje anterior.')
        raise RuntimeError('Timeout al iniciar el motor')
    except BaseException:
        process.terminate()
        process.wait(timeout=5)
        raise
    finally:
        selector.close()


def _clear_one_shots(features):
    if features.moves or features.shoulder_drop:
        return replace(features, moves=(), shoulder_drop=False)
    return features


def add_linux_audio_options(parser):
    if sys.platform == 'linux':
        parser.add_argument('--period', type=int, help='Frames solicitados por período (128 por defecto)')
        parser.add_argument('--periods', type=int, help='Períodos solicitados (2 por defecto)')
        parser.add_argument('--audio-cpu', type=int, help='CPU comprobada para el hilo ALSA')
        parser.add_argument('--fifo-priority', type=int, help='Prioridad SCHED_FIFO del hilo ALSA')
        parser.add_argument('--mlock', action='store_true', help='Solicita mlockall en el motor')


def _build_parser():
    p = argparse.ArgumentParser(description='CV-DAW — Instrumento musical interactivo por movimientos y danza')
    p.add_argument('--mode', choices=('mock', 'camera', 'video'), default='camera')
    p.add_argument('--genre', '--style', dest='genre', choices=EXTENDED_STYLE_ORDER, default=EXTENDED_STYLE_ORDER[0],
                   help='Estilo inicial; N/P cambia en vivo')
    p.add_argument('--play-mode', choices=(*PLAY_MODES, 'remix', 'ensemble'), default=None,
                   help='Modo de juego: band (banda cuerpo completo), limbs (4 extremidades), air (Air Guitar/Piano/Drums), remix (remezcla canción con --song), ensemble (hasta 4 personas)')
    p.add_argument('--song', type=Path, default=None,
                   help='Song Pack (carpeta con 4 stems + song.json) o archivo .wav/.mp3 para remezclar en vivo')
    p.add_argument('--no-stretch-stems', action='store_true',
                   help='Reproduce stems a su BPM original fijo sin time-stretching')
    p.add_argument('--fast-split', action='store_true',
                   help='Usa separador NumPy ultrarrápido al abrir un archivo de audio único con --song')
    p.add_argument('--ensemble-players', type=int, choices=range(1, 5), default=4,
                   help='Número máximo de personas en ensamble (1-4, por defecto 4)')
    p.add_argument('--limb-presets', default=None,
                   help='Instrumentos L_ARM,R_ARM,L_LEG,R_LEG para --play-mode limbs (ej. nylon_guitar,electric_guitar,synth,drums)')
    p.add_argument('--air-instrument', choices=AIR_INSTRUMENTS, default='guitar',
                   help='Instrumento principal para --play-mode air (guitar, piano, drums)')
    p.add_argument('--ensemble-instruments', help='Instrumentos por puesto: congas,guitar,piano,drums (sin repetir)')
    p.add_argument('--piano-width', type=float, default=2.4, help='Ancho del piano en longitudes de torso (1-4)')
    p.add_argument('--piano-octaves', type=int, choices=range(1, 5), default=3)
    p.add_argument('--air-sensitivity', type=float, default=1.0, help='Sensibilidad de gesto Air y ensamble (0.5-2)')
    p.add_argument('--air-diagnostics', action='store_true', help='Muestra la ultima cuerda disparada')
    p.add_argument('--video', type=Path)
    p.add_argument('--camera', type=int, default=None, help='Índice de cámara (por defecto webcam integrada)')
    p.add_argument('--gstreamer', type=str, default=None, help='Pipeline GStreamer opcional (e.g. STM32MP257F-DK CSI/V4L2)')
    p.add_argument('--pose-backend', choices=('auto', 'mediapipe', 'stai-npu', 'movenet-tflite'), default='auto',
                   help='Motor de pose: auto (MediaPipe en Mac, STAI NPU en STM32MP257F-DK)')
    p.add_argument('--npu-model', type=Path, default=None,
                   help='Ruta al modelo MoveNet INT8 (.nb/.tflite) para STM32 NPU o TFLite')
    p.add_argument('--pose-model', choices=('lite', 'full'), default='lite',
                   help='Modelo MediaPipe Pose (.task) — lite (30-60 FPS) por defecto')
    p.add_argument('--inference-width', type=int, default=None,
                   help='Ancho de entrada para inferencia Pose (320px individual, 640px ensamble, 0 = nativo)')
    p.add_argument('--tcn-model', type=Path, default=None,
                   help='Modelo Tier 2 pure-NumPy TCN (.npz) opcional (auto-carga models/dance_tcn.npz si existe)')
    p.add_argument('--dtw-dir', type=Path, default=None,
                   help='Carpeta de plantillas Tier 2 DTW opcional (e.g. datasets/moves)')
    p.add_argument('--alsa-device', type=str, default=None, help='Dispositivo ALSA Linux/STM32 (e.g. default, plughw:0,0)')
    p.add_argument('--period-frames', type=int, default=None, help='Frames por callback ALSA (128 o 256)')
    p.add_argument('--alsa-periods', type=int, default=None, help='Periodos ALSA (2..8)')
    p.add_argument('--strict-alsa', action='store_true', help='Modo ALSA exclusivo estricto (calificación RT)')
    p.add_argument('--strict-rt', action='store_true', help='Falla si mlockall/SCHED_FIFO no tienen permisos')
    p.add_argument('--tempo-lock', action='store_true', help='Bloquea el BPM inicial')
    p.add_argument('--no-mirror', action='store_true', help='Desactiva espejo en la ventana de cámara')
    p.add_argument('--seconds', type=float, default=0, help='0 = hasta q o Control+C')
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--launch-engine', action='store_true')
    build_dir = default_build_dir()
    p.add_argument('--engine', default=str(build_dir / 'cv-daw-engine'))
    suffix = 'dylib' if sys.platform == 'darwin' else 'so'
    p.add_argument('--library', default=str(build_dir / f'libcv_daw_ipc.{suffix}'))
    p.add_argument('--offline-audio', action='store_true', help='Prueba sin dispositivo de audio')
    p.add_argument('--record', help='WAV offline con IPC y compositor Python')
    p.add_argument('--live-record', metavar='ARCHIVO.wav', help='Guarda la mezcla en WAV mientras tocas')
    p.add_argument('--diagnose', nargs='?', const=15.0, type=float, default=None,
                   help='Graba sesión de diagnóstico en vivo (WAV + JSONL + reporte .md)')
    p.add_argument('--diagnose-dir', type=Path, default=ROOT / 'artifacts')
    p.add_argument('--ui-ipc', action='store_true', help='Control GTK por líneas JSON en stdin, inicia en espera')
    p.add_argument('--ui-status-fd', type=int, help=argparse.SUPPRESS)
    p.add_argument('--no-window', action='store_true')
    p.add_argument('--metrics', type=Path)
    p.add_argument('--wearable', choices=('off', 'ble', 'serial', 'mock'), default='off',
                   help='Sincroniza playera LED ESP32 (ble = BLE Low Energy NUS, serial = USB, mock = consola)')
    p.add_argument('--wearable-name', default=DEFAULT_DEVICE_NAME,
                   help=f'Nombre BLE del ESP32 (por defecto: {DEFAULT_DEVICE_NAME})')
    p.add_argument('--wearable-addr', default=DEFAULT_DEVICE_MAC,
                   help=f'Dirección MAC/UUID BLE del ESP32 (por defecto: {DEFAULT_DEVICE_MAC})')
    p.add_argument('--wearable-protocol', choices=('lr', 'full'), default='lr',
                   help='Protocolo BLE ESP32: lr = L0..24/R0..24/OFF (firmware actual), full = S.../FX.../CFG')
    p.add_argument('--wearable-mode', choices=('music', 'limb', 'hybrid'), default='music',
                   help='Modo de luces: music = toda la tira al beat, limb = altura por brazo, hybrid = pecho al ritmo + brazos en modo limb')
    p.add_argument('--wearable-port', default=None, help='Puerto USB Serial para --wearable serial')
    p.add_argument('--wearable-leds', default=None,
                   help='Conteo de LEDs: 4/5 valores cintura,der,pecho,izq[,cola] (300 LEDs) o 3 valores izq,pecho,der')
    p.add_argument('--wearable-segments', default=None,
                   help='Ruta JSON opcional de segmentos calibrados (auto-carga composer/wearable/segments.json si existe)')
    p.add_argument('--wearable-no-reverse-left', action='store_true',
                   help='Desactiva la inversión hombro->muñeca del brazo izquierdo')
    add_linux_audio_options(p)
    return p


def main():
    parser = _build_parser()
    args = parser.parse_args()
    menu = MenuControl(args.ui_status_fd) if args.ui_ipc else None
    if menu:
        args.no_window = True
    song_pack = None
    if args.song is not None:
        try:
            song_pack = load_song_pack(args.song, fast_split=args.fast_split)
        except Exception as exc:
            parser.error(f'No se pudo cargar --song {args.song}: {exc}')
    args.song_pack = song_pack
    if args.play_mode is None:
        args.play_mode = 'remix' if song_pack is not None else 'band'
    if args.play_mode == 'remix' and song_pack is None:
        parser.error('--play-mode remix requiere --song <carpeta_song_pack_o_archivo_audio>')
    multiplayer = args.play_mode == 'ensemble'
    if not 1.0 <= args.piano_width <= 4.0 or not 0.5 <= args.air_sensitivity <= 2.0:
        parser.error('--piano-width admite 1-4 y --air-sensitivity admite 0.5-2')
    settings = AirSettings(args.piano_width, args.piano_octaves, args.air_sensitivity, args.air_diagnostics)
    assignments = args.ensemble_instruments.split(',') if args.ensemble_instruments else None
    if assignments is not None:
        assignments = [role.strip().lower() for role in assignments]
    if args.limb_presets is not None:
        try:
            parse_limb_assignment(args.limb_presets)
        except ValueError as exc:
            parser.error(str(exc))
    if multiplayer and args.mode != 'mock' and args.pose_backend not in ('auto', 'mediapipe', 'stai-npu', 'movenet-tflite'):
        parser.error('ensemble requiere MediaPipe o YOLOv8-Pose (stai-npu / movenet-tflite)')
    if args.inference_width is None:
        args.inference_width = 640 if multiplayer else 320
    if args.live_record and (not args.launch_engine or args.offline_audio or args.diagnose is not None or args.record):
        parser.error('--live-record requiere --launch-engine en vivo y una sola ruta de grabación')
    diag_jsonl = diag_wav = None

    if args.diagnose is not None:
        if not math.isfinite(args.diagnose) or args.diagnose <= 0:
            parser.error('--diagnose requiere una duración positiva en segundos')
        if not args.launch_engine:
            parser.error('--diagnose requiere --launch-engine para capturar el audio en vivo')
        stamp = time.strftime('%Y%m%d_%H%M%S')
        args.diagnose_dir.mkdir(parents=True, exist_ok=True)
        diag_jsonl = args.diagnose_dir / f'diag_{args.genre}_{stamp}.jsonl'
        diag_wav = args.diagnose_dir / f'diag_{args.genre}_{stamp}.wav'
        if args.offline_audio:
            args.record = str(diag_wav)
        else:
            args.live_record = str(diag_wav)
        if not args.seconds:
            args.seconds = args.diagnose

    if not math.isfinite(args.seconds) or args.seconds < 0:
        parser.error('--seconds debe ser un número no negativo')
    if args.mode == 'video' and not args.video:
        parser.error('--mode video requiere --video archivo.mp4')
    if (args.record or args.offline_audio) and not args.launch_engine:
        parser.error('--record y --offline-audio requieren --launch-engine')

    process = bridge = capture = detector = pose_worker = recorder = shirt = cv2 = None
    started = time.monotonic()
    frames = tracked_frames = notes = 0
    max_loop = 0.0
    energy_min, energy_max = 1.0, 0.0
    probes: list[float] = []
    tcn_path = args.tcn_model
    if tcn_path is None:
        default_tcn = ROOT / 'models/dance_tcn.npz'
        if default_tcn.is_file():
            tcn_path = default_tcn
    composer = PerformanceController(
        args.seed,
        genre=args.genre,
        tempo_lock=args.tempo_lock,
        play_mode='band' if multiplayer else args.play_mode,
        limb_presets=args.limb_presets,
        air_instrument=args.air_instrument,
        air_settings=settings,
        song_pack=song_pack,
    )
    try:
        ensemble = Ensemble(composer.band.profile, composer.bpm, args.ensemble_players,
                            assignments=assignments, settings=settings) if multiplayer else None
    except ValueError as exc:
        parser.error(str(exc))
    extractor = FeatureExtractor(tcn_model_path=tcn_path, dtw_dir=args.dtw_dir) if menu or not ensemble else None
    flash_state = {'move': ('', 0.0)}
    report: dict = {}

    try:
        if diag_jsonl is not None:
            recorder = SessionRecorder(
                diag_jsonl, diag_wav,
                {'mode': args.mode, 'initial_style': args.genre, 'pose_model': args.pose_model},
            )
            print(f'Grabando sesión de diagnóstico ({args.seconds:.0f}s) -> {diag_wav} + {diag_jsonl}', flush=True)

        if args.mode != 'mock':
            import cv2

            if ensemble or menu:
                if args.pose_backend in ('stai-npu', 'movenet-tflite') or args.npu_model:
                    detector = create_pose_backend(
                        args.pose_backend,
                        pose_model=args.pose_model,
                        inference_width=args.inference_width,
                        npu_model=args.npu_model,
                    )
                else:
                    try:
                        detector = PoseTracker(
                            args.pose_model, inference_width=args.inference_width, num_poses=args.ensemble_players
                        )
                    except ImportError:
                        detector = create_pose_backend(
                            'auto',
                            pose_model=args.pose_model,
                            inference_width=args.inference_width,
                            npu_model=args.npu_model,
                        )
            else:
                detector = create_pose_backend(
                    args.pose_backend,
                    pose_model=args.pose_model,
                    inference_width=args.inference_width,
                    npu_model=args.npu_model,
                )
            if args.mode == 'camera':
                if args.gstreamer:
                    print(f'Cámara GStreamer: {args.gstreamer}', flush=True)
                    capture = LatestCamera(cv2, 0, pipeline=args.gstreamer)
                else:
                    camera_index, camera_name = resolve_camera(args.camera)
                    print(f'Cámara: {camera_name} — índice OpenCV {camera_index}', flush=True)
                    capture = LatestCamera(cv2, camera_index)
                pose_worker = AsyncPoseWorker(capture, detector, multiple=multiplayer, paused=bool(menu))
            else:
                capture = cv2.VideoCapture(str(args.video))
                if not capture.isOpened():
                    raise RuntimeError('No se puede leer el vídeo')
            video_fps = capture.get(cv2.CAP_PROP_FPS) if args.mode == 'video' else 60
            if not video_fps or video_fps < 1:
                video_fps = 30

        if args.wearable != 'off':
            shirt = create_shirt_orchestrator(
                args.wearable,
                leds_spec=args.wearable_leds,
                reverse_left=not args.wearable_no_reverse_left,
                device_name=args.wearable_name,
                address=args.wearable_addr,
                serial_port=args.wearable_port,
                protocol=args.wearable_protocol,
                light_mode=args.wearable_mode,
                segments_file=args.wearable_segments,
            )
            print(
                f'Playera LED activa ({args.wearable.upper()} -> {args.wearable_name} [{args.wearable_addr}], '
                f'protocol={args.wearable_protocol}, mode={args.wearable_mode}, total={shirt.config.total_leds} LEDs)',
                flush=True,
            )

        if args.launch_engine:
            process = start_engine(args)
        bridge = Bridge(args.library)
        probes.append(bridge.probe())
        initial_consumed = bridge.metric(1)
        started = time.monotonic()

        if cv2 and not args.no_window:
            cv2.namedWindow('CV-DAW Studio', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('CV-DAW Studio', 960, 720)
        if ensemble:
            print(f'[ENSEMBLE] Hasta {len(ensemble.players)} personas. [1-4] puesto, [I] instrumento, [Q] salir.', flush=True)
        else:
            extra_song = '  [7/8/9/0] Stems  [R] Restart  [U] Tape-Stop' if composer.song_loaded else ''
            print(
                f'[{composer.mode_badge}] {composer.preset} ({composer.bpm:.0f} BPM) — '
                f'[1-{len(EXTENDED_STYLE_ORDER)}] estilo, [M] modo, [I] inst/rig, [Z/X/C/V] extremidad{extra_song}, [q] salir.',
                flush=True,
            )

        last_pose_seq = 0
        last_features = Features(tracked=False) if ensemble else extractor.missing()
        last_points = None
        air_pose = None
        mirror = args.mode == 'camera' and not args.no_mirror

        if menu:
            menu.silence(bridge, composer, shirt)
            ensemble = None
        while not args.seconds or time.monotonic() - started < args.seconds:
            begin = time.monotonic()
            if process and process.poll() is not None:
                raise RuntimeError('El motor se detuvo durante la ejecución')
            if menu:
                command = menu.poll()
                if menu.closed:
                    break
                if command:
                    try:
                        changed = menu.apply(command, composer, settings)
                    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
                        print(f'Comando de interfaz inválido: {exc}', file=sys.stderr)
                        changed = False
                    if changed and menu.changed_limbs is not None:
                        for bus in menu.changed_limbs:
                            for _ in range(2):
                                bridge.send(Event(bus, 2, 0, 0.0, 0))
                    elif changed:
                        menu.silence(bridge, composer, shirt)
                        ensemble = menu.party
                        last_features = extractor.missing()
                        composer.calibrator.reset()
                        air_pose = last_points = None
                        if pose_worker:
                            pose_worker.configure(paused=menu.paused and not ensemble, multiple=bool(ensemble),
                                                  interval=0.25 if menu.paused else 0)
                if menu.paused and not ensemble:
                    menu.wait(0.1)
                    continue
            elapsed = begin - started
            rec_label = f'REC {elapsed:04.1f}/{args.seconds:.0f}s' if recorder and args.seconds else ('REC' if recorder else None)
            is_new_pose = False

            if args.mode == 'mock':
                features = ensemble.demo(elapsed) if ensemble else mock_features(elapsed)
                is_new_pose = True
                if composer.play_mode in ('air', 'limbs'):
                    air_pose = AirPose.from_landmarks(demo_landmarks(elapsed), elapsed, 1.0, mirror=True)
            else:
                if args.mode == 'camera':
                    packet = pose_worker.poll(last_pose_seq)
                    if packet is not None:
                        last_pose_seq, timestamp, image, points = packet
                        is_new_pose = True
                else:
                    ok, image = capture.read()
                    if not ok:
                        break
                    timestamp = time.monotonic()
                    points = detector.process_all(image, timestamp) if ensemble else detector.process(image, timestamp)
                    is_new_pose = True

                if is_new_pose:
                    aspect = image.shape[0] / image.shape[1]
                    if ensemble:
                        features = ensemble.observe(points, timestamp, aspect, mirror=mirror)
                        last_points = points[0] if points else None
                    else:
                        last_points = points
                        previous_air_pose = air_pose
                        instrument_mode = composer.play_mode in ('air', 'limbs')
                        air_pose = AirPose.from_landmarks(points, timestamp, aspect, mirror=mirror) if instrument_mode else None
                        torso_visible = points and all(points[i][3] > 0.5 for i in (11, 12, 23, 24))
                        if instrument_mode:
                            features = air_pose.features(previous_air_pose, points) if air_pose else Features(tracked=False)
                            if composer.play_mode == 'limbs':
                                features = composer.calibrate_features(features, points, timestamp)
                        elif torso_visible and any(points[i][3] > 0.5 for i in (15, 16)):
                            features = extractor.update(
                                points, timestamp, aspect, bpm_range=composer.bpm_sync_range(),
                            )
                            features = composer.calibrate_features(features, points, timestamp)
                        else:
                            features = extractor.missing(timestamp)
                            composer.calibrate_features(features, None, timestamp)
                        if features.moves and features.active_move_label:
                            flash_state['move'] = (features.active_move_label, time.monotonic() + 0.70)
                    last_features = features
                else:
                    features = _clear_one_shots(last_features)
                if not args.no_window:
                    key = cv2.waitKey(1) & 0xFF
                    quit_requested = ensemble.handle_key(key) if ensemble else handle_window_key(key, composer)
                    if quit_requested:
                        break

            if menu and ensemble:
                menu.people(len(ensemble.visible), begin)
                if menu.paused:
                    ensemble.pending.clear()
                    menu.wait(0.05)
                    continue
            frame = bridge.metric(0)
            events = ensemble.events(frame) if ensemble else composer.update(features, frame, elapsed, pose=air_pose)
            if menu and menu.muted:
                events = [e for e in events if e.kind != 0 or e.limb not in menu.muted]
            for event in events:
                bridge.send(event)
                notes += event.kind == 0
            ctrl = ensemble.controls() if ensemble else composer.controls(features)
            if menu:
                for bus in menu.muted:
                    ctrl['gain'][bus] = 0.0
            bridge.controls(ctrl)
            if shirt is not None:
                shirt.update(
                    features,
                    ensemble if ensemble else composer,
                    events=events,
                    controls=ctrl,
                )
            if cv2 is not None and not args.no_window and is_new_pose:
                if ensemble:
                    display = ensemble.draw(cv2, detector, image, mirror)
                else:
                    glitch_idxs = {idx for idx, name in CANONICAL_JOINTS if name in features.glitch_joints}
                    detector.draw(image, points, glitch_indices=glitch_idxs)
                    display = cv2.flip(image, 1) if mirror else image
                    draw_hud(cv2, display, features, composer, flash_state, rec_label)
                cv2.imshow('CV-DAW Studio', display)
            if recorder is not None:
                recorder.record_frame(
                    elapsed_s=elapsed, audio_frame=frame, is_new_pose=is_new_pose,
                    points=last_points, features=features, composer=composer, controls=ctrl, events=events,
                )
            tracked_frames += features.tracked
            energy_min = min(energy_min, features.energy)
            energy_max = max(energy_max, features.energy)
            frames += 1
            max_loop = max(max_loop, (time.monotonic() - begin) * 1000)
            rate = video_fps if args.mode == 'video' else (60 if args.mode == 'camera' else 30)
            delay = 1 / rate - (time.monotonic() - begin)
            if delay > 0:
                if menu:
                    menu.wait(delay)
                else:
                    time.sleep(delay)

        probes.append(bridge.probe())
        deadline = time.monotonic() + 1
        while bridge.metric(1) - initial_consumed < bridge.sent - 1 and time.monotonic() < deadline:
            time.sleep(0.001)
        duration = time.monotonic() - started
        frequency = bridge.metric(12)
        calls = bridge.metric(9)
        report = {
            'mode': args.mode, 'seconds': duration, 'processed_frames': frames,
            'processed_fps': frames / max(duration, 0.001), 'tracked_frames': tracked_frames,
            'camera_frames': capture.count if isinstance(capture, LatestCamera) else None,
            'max_python_processing_ms': max_loop, 'ipc_roundtrip_ms': probes,
            'events_sent': bridge.sent, 'note_ons': notes,
            'energy_min': energy_min if frames else 0, 'energy_max': energy_max,
            'command_drops': bridge.metric(2), 'invalid_commands': bridge.metric(3),
            'late_commands': bridge.metric(4), 'scheduler_overflows': bridge.metric(5),
            'composer_skipped_ticks': composer.skipped_ticks,
            'callback_count': calls,
            'callback_mean_us': bridge.metric(10) / frequency / calls * 1e6 if frequency and calls else None,
            'callback_max_us': bridge.metric(11) / frequency * 1e6 if frequency and calls else None,
            'physical_camera_verified': args.mode == 'camera' and frames > 0,
            'physical_sound_verified': False,
        }
        if report['command_drops'] or report['invalid_commands'] or report['scheduler_overflows']:
            raise RuntimeError('Se detectaron pérdidas/rechazos IPC; consulta métricas')
    except KeyboardInterrupt:
        print('Deteniendo compositor...')
    finally:
        if shirt is not None:
            shirt.close()
        if recorder is not None:
            recorder.record_footer(report)
            recorder.close()
        if bridge:
            bridge.close()
        if process:
            if process.poll() is None:
                process.terminate()
            output, _ = process.communicate(timeout=5)
            if output:
                print(output.strip())
        if pose_worker:
            pose_worker.close()
        if isinstance(capture, LatestCamera):
            capture.close()
        elif capture:
            capture.release()
        if detector:
            detector.close()
        if cv2 and not args.no_window:
            cv2.destroyAllWindows()

    if diag_jsonl is not None and diag_jsonl.is_file():
        diag, report_md = write_report(diag_jsonl, diag_wav if (diag_wav and diag_wav.is_file()) else None)
        print(f'\n=== DIAGNÓSTICO GUARDADO ===\nWAV:     {diag_wav}\nJSONL:   {diag_jsonl}\nREPORTE: {report_md}', flush=True)
        for item in diag['findings']:
            print(f'  * {item}', flush=True)
    if report:
        print(json.dumps(report, indent=2))
        if args.metrics:
            args.metrics.parent.mkdir(parents=True, exist_ok=True)
            args.metrics.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
