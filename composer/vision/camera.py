"""Threaded low-latency camera capture and async Pose-Only vision worker (~28-30 FPS)."""
from __future__ import annotations

from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
import time


def _configure_v4l2_low_latency(index, pipeline: str | None) -> None:
    """Disable indoor FPS-halving auto-exposure priority (`exposure_dynamic_framerate=0`) on Linux UVC webcams."""
    if not sys.platform.startswith('linux'):
        return
    v4l2_ctl = shutil.which('v4l2-ctl')
    if not v4l2_ctl:
        return
    dev_node: str | None = None
    if pipeline:
        m = re.search(r'device=(/dev/video\d+)', pipeline)
        if m:
            dev_node = m.group(1)
    elif isinstance(index, int) and index >= 0:
        dev_node = f'/dev/video{index}'
    elif isinstance(index, str) and index.startswith('/dev/video'):
        dev_node = index
    if not dev_node or not Path(dev_node).exists():
        return
    for ctrl in ('exposure_dynamic_framerate=0', 'exposure_auto_priority=0'):
        try:
            r = subprocess.run(
                [v4l2_ctl, '-d', dev_node, '-c', ctrl],
                capture_output=True,
                timeout=1.0,
                check=False,
            )
            if r.returncode == 0:
                break
        except (OSError, subprocess.SubprocessError):
            break


class LatestCamera:
    """Drops stale camera frames so MediaPipe always sees the freshest frame."""

    def __init__(self, cv2, index, *, fps=30, pipeline=None, width=640, height=480, fourcc=None):
        self.cv2 = cv2
        _configure_v4l2_low_latency(index, pipeline)
        if pipeline:
            self.cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        elif sys.platform == 'darwin':
            self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        elif sys.platform == 'linux':
            self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        else:
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.cap.release()
            hint = ('Revisa permisos de Cámara para Terminal y cierra otras apps.'
                    if sys.platform == 'darwin' else 'Revisa el dispositivo, permisos y backend de OpenCV.')
            raise RuntimeError(f'No se pudo abrir la cámara. {hint}')
        if not pipeline:
            if fourcc:
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if fps:
                self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.negotiated_width = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        self.negotiated_height = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        self.negotiated_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.count = 0
        self.worker = threading.Thread(target=self.read, daemon=True)
        self.worker.start()

    def read(self):
        while not self.stop.is_set():
            ok, image = self.cap.read()
            if not ok:
                break
            self.count += 1
            item = (time.monotonic(), image)
            try:
                self.frames.put_nowait(item)
            except queue.Full:
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.frames.put_nowait(item)
                except queue.Full:
                    pass

    def get(self):
        try:
            return self.frames.get(timeout=2)
        except queue.Empty as exc:
            raise RuntimeError('La cámara no está entregando imágenes') from exc

    def close(self):
        self.stop.set()
        self.worker.join(timeout=3)
        if self.worker.is_alive():
            raise RuntimeError('La captura no se detuvo a tiempo; cierra la aplicación antes de reiniciar la cámara.')
        self.cap.release()


class AsyncPoseWorker:
    """Runs PoseLandmarker on a dedicated thread so the 60 Hz musical clock never stalls."""

    def __init__(self, capture, pose_detector, *, multiple=False, paused=False):
        self._capture = capture
        self._detector = pose_detector
        self._config = (paused, multiple, 0.0)
        self._generation = 0
        self._wake = threading.Condition()
        self._lock = threading.Lock()
        self._latest = None
        self._seq = 0
        self._error = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def configure(self, *, paused=False, multiple=False, interval=0.0):
        with self._wake:
            self._config = (paused, multiple, interval)
            self._generation += 1
            with self._lock:
                self._latest = None
            self._wake.notify()

    def _run(self):
        while not self._stop.is_set():
            with self._wake:
                self._wake.wait_for(lambda: self._stop.is_set() or not self._config[0])
                if self._stop.is_set():
                    return
                generation = self._generation
                _, multiple, interval = self._config
            start = time.monotonic()
            try:
                timestamp, image = self._capture.get()
                process = self._detector.process_all if multiple else self._detector.process
                points = process(image, timestamp)
            except Exception as exc:
                with self._lock:
                    self._error = exc
                return
            with self._wake:
                if generation != self._generation:
                    continue
                with self._lock:
                    self._seq += 1
                    self._latest = (self._seq, timestamp, image, points)
                if interval:
                    self._wake.wait_for(lambda: self._stop.is_set() or generation != self._generation,
                                        timeout=max(0, start + interval - time.monotonic()))

    def poll(self, last_seq: int):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._latest is None or self._latest[0] == last_seq:
                return None
            return self._latest

    def close(self):
        self._stop.set()
        with self._wake:
            self._wake.notify()
        self._thread.join(timeout=3)
