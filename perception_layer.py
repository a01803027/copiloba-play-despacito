"""Portable camera and timestamped anatomical landmarks."""
from dataclasses import dataclass
import importlib
import logging
import math
import re
import subprocess
import sys
import time

import numpy as np


@dataclass(frozen=True)
class PerceptionFrame:
    timestamp: float
    pose_landmarks: np.ndarray | None
    left_hand: np.ndarray | None
    right_hand: np.ndarray | None
    normalized_pose: np.ndarray | None
    hip_y: float | None
    sequence: int = 0
    filtered_left_hand: np.ndarray | None = None
    filtered_right_hand: np.ndarray | None = None


class CameraStream:
    def __init__(self, index=None, *, device=None, exposure=None,
                 pipeline=None, fps=None, width=640, height=480, fourcc=None):
        import cv2
        from composer.cameras import resolve_camera
        from composer.vision import LatestCamera

        if device and (sys.platform != 'linux' or not re.fullmatch(r'/dev/video[0-9]+', device)):
            raise ValueError('Se requiere /dev/videoN en Linux')
        if exposure is not None:
            if not device or exposure <= 0:
                raise ValueError('--exposure requiere --device y un valor positivo')
            self.set_exposure(device, exposure)
        if pipeline:
            camera, self.name = None, 'GStreamer'
        elif device:
            camera, self.name = device, device
        else:
            camera, self.name = resolve_camera(index)
            if fps is None and sys.platform == 'darwin':
                fps = 60  # Mantiene la solicitud histórica en AVFoundation.
        self.capture = LatestCamera(cv2, camera, fps=fps, pipeline=pipeline,
                                    width=width, height=height, fourcc=fourcc)

    @staticmethod
    def set_exposure(device, exposure):
        command = ['v4l2-ctl', '-d', device]
        controls = subprocess.check_output([*command, '--list-ctrls-menus'], text=True)
        blocks = re.split(r'^\s*(\w+)\s+0x[0-9a-f]+', controls, flags=re.MULTILINE | re.IGNORECASE)
        menu = dict(zip(blocks[1::2], blocks[2::2]))
        auto = next((name for name in ('auto_exposure', 'exposure_auto') if name in menu), None)
        shutter = next((name for name in ('exposure_time_absolute', 'exposure_absolute') if name in menu), None)
        manual = re.search(r'^\s*(\d+):\s*Manual\b', menu.get(auto, ''), re.MULTILINE | re.IGNORECASE)
        if not (shutter and manual):
            raise RuntimeError('El sensor no anuncia un modo manual de exposición compatible')
        mode = manual[1]
        subprocess.run([*command, '--set-ctrl', f'{auto}={mode}'], check=True)
        subprocess.run([*command, '--set-ctrl', f'{shutter}={exposure}'], check=True)
        settings = subprocess.check_output([*command, '--get-ctrl', f'{auto},{shutter}'], text=True)
        readback = dict(re.findall(r'^\s*(\w+):\s*(-?\d+)', settings, re.MULTILINE))
        if readback.get(auto) != mode or readback.get(shutter) != str(exposure):
            raise RuntimeError(f'El sensor no mantuvo la exposición solicitada: {settings.strip()}')

    def read(self):
        return self.capture.get()

    def close(self):
        self.capture.close()


class VectorizedOneEuroFilter:
    def __init__(self, min_cutoff=1.2, beta=.04, d_cutoff=1.):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.timestamp = self.raw = self.filtered = self.derivative = None

    @staticmethod
    def alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * math.pi * dt * cutoff))

    def update(self, values, timestamp):
        if self.timestamp is not None and timestamp <= self.timestamp:
            return self.filtered
        dt = timestamp - self.timestamp if self.timestamp is not None else math.inf
        if dt > .2:
            self.filtered = values.copy()
            self.derivative = np.zeros_like(values)
        else:
            derivative = (values - self.raw) / dt
            self.derivative += self.alpha(self.d_cutoff, dt) * (derivative - self.derivative)
            cutoff = self.min_cutoff + self.beta * np.abs(self.derivative)
            self.filtered = self.filtered + self.alpha(cutoff, dt) * (values - self.filtered)
        self.raw, self.timestamp = values.copy(), timestamp
        return self.filtered


class TorsoNormalizer:
    @staticmethod
    def normalize(pose):
        hip = (pose[23] + pose[24]) * .5
        shoulder = (pose[11] + pose[12]) * .5
        scale = max(float(np.linalg.norm((shoulder - hip)[:2])), 1e-4)
        return (pose - hip) / scale, float(hip[1])


class TFLiteSkeletonBackend:
    """Full-frame RGB graph with detection and anatomical left/right outputs."""
    def __init__(self, model, delegate):
        from tflite_model import TFLiteModel

        self.model = TFLiteModel(model, delegate)
        batch, self.height, self.width, channels = map(int, self.model.input['shape'])
        expected = {(1, 33, 4), (1, 2, 21, 3), (1, 2)}
        actual = {tuple(item['shape']) for item in self.model.outputs}
        if batch != 1 or channels != 3 or min(self.height, self.width) < 1 or actual != expected:
            raise ValueError('El grafo TFLite no cumple el contrato de pose y manos')

    def infer(self, rgb):
        import cv2

        image = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        outputs = {value.shape: value[0] for value in self.model.invoke(image[None] / np.float32(255))}
        pose = outputs[(1, 33, 4)]
        hands = outputs[(1, 2, 21, 3)]
        confidence = outputs[(1, 2)]
        # Preserve the shared backend's MediaPipe label convention.
        result = {label: hand for label, hand, score in zip(('Right', 'Left'), hands, confidence)
                  if score >= .5}
        return pose, result

    def close(self):
        self.model = None


class SkeletonTracker:
    def __init__(self, backend=None, *, model=None, delegate=None, pose_tracker=None):
        from perception.run import MediaPipeBackend

        self.pose_tracker = pose_tracker
        self.backend = None
        if backend:
            self.backend = self._attempt(backend, lambda: importlib.import_module(backend).create_backend())
        elif model:
            self.backend = self._attempt(str(model), lambda: TFLiteSkeletonBackend(model, delegate))
        self.using_alternate_backend = self.backend is not None
        if self.backend is None and self.pose_tracker is None:
            self.backend = MediaPipeBackend()
        self.filters = [VectorizedOneEuroFilter() for _ in range(3)]
        self.sequence = 0
        self.pose_visibility = None

    @staticmethod
    def _attempt(name, factory):
        try:
            return factory()
        except Exception as exc:
            logging.warning('No se pudo activar %s. Se usará CPU. %s', name, exc)
            return None

    @staticmethod
    def array(values, shape):
        if values is None:
            return None
        array = np.asarray(values, dtype=np.float32)
        return array if array.shape == shape and np.isfinite(array).all() else None

    def process(self, image, timestamp):
        import cv2

        if self.pose_tracker is not None:
            pose, hands = self.pose_tracker.process(image, timestamp), {}
        else:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            try:
                pose, hands = self.backend.infer(rgb)
            except Exception:
                if not self.using_alternate_backend:
                    raise
                logging.exception('Falló el backend alternativo. Se usará CPU.')
                from perception.run import MediaPipeBackend
                self.backend.close()
                self.backend = MediaPipeBackend()
                self.using_alternate_backend = False
                self.pose_visibility = None
                for smoothing in self.filters:
                    smoothing.reset()
                pose, hands = self.backend.infer(rgb)
        self.sequence += 1
        pose = self.array(pose, (33, 4))
        # MediaPipe Hands assumes a mirrored input. Capture is unmirrored.
        left = self.array(hands.get('Right'), (21, 3))
        right = self.array(hands.get('Left'), (21, 3))
        aspect = np.array([1., image.shape[0] / image.shape[1], 1.], dtype=np.float32)
        normalized = hip_y = None
        if pose is not None and np.all(pose[[11, 12, 23, 24], 3] >= .5):
            visibility = pose[:, 3] >= .5
            coordinates = pose[:, :3] * aspect
            coordinates[:, 2] = 0
            smoothing = self.filters[0]
            if self.pose_visibility is not None and timestamp > smoothing.timestamp:
                reacquired = visibility & ~self.pose_visibility
                smoothing.filtered[reacquired] = coordinates[reacquired]
                smoothing.raw[reacquired] = coordinates[reacquired]
                smoothing.derivative[reacquired] = 0
            filtered = smoothing.update(coordinates, timestamp)
            normalized, hip_y = TorsoNormalizer.normalize(filtered)
            self.pose_visibility = visibility
        else:
            self.filters[0].reset()
            self.pose_visibility = None
        filtered_hands = []
        for hand, smoothing in zip((left, right), self.filters[1:]):
            if hand is None:
                smoothing.reset()
            filtered_hands.append(smoothing.update(hand * aspect, timestamp) if hand is not None else None)
        return PerceptionFrame(timestamp, pose, left, right, normalized, hip_y, self.sequence, *filtered_hands)

    def close(self):
        tracker = self.pose_tracker if self.pose_tracker is not None else self.backend
        tracker.close()


def draw_frame(image, frame, fps):
    import cv2

    cv2.putText(image, f'{fps:.1f} FPS | y cruda / y normalizada', (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 1)
    if frame.normalized_pose is not None:
        for row, index in enumerate((15, 16, 27, 28), 2):
            raw = frame.pose_landmarks[index]
            normalized = frame.normalized_pose[index]
            cv2.putText(image, f'{index}: {raw[1]:.2f} / {normalized[1]:+.2f}', (10, 22 * row),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 255, 0), 1)
            if raw[3] >= .5:
                cv2.circle(image, (int(raw[0] * image.shape[1]), int(raw[1] * image.shape[0])),
                           5, (0, 255, 0), -1)


def main():
    import argparse
    import cv2

    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int)
    parser.add_argument('--device')
    parser.add_argument('--exposure', type=int)
    parser.add_argument('--backend')
    parser.add_argument('--pose-model')
    parser.add_argument('--pose-delegate')
    args = parser.parse_args()
    tracker = SkeletonTracker(args.backend, model=args.pose_model, delegate=args.pose_delegate)
    camera = None
    try:
        camera = CameraStream(args.camera, device=args.device, exposure=args.exposure)
        started = time.monotonic()
        while True:
            timestamp, image = camera.read()
            frame = tracker.process(image, timestamp)
            draw_frame(image, frame, frame.sequence / max(time.monotonic() - started, .001))
            cv2.imshow('CV-DAW Percepcion', image)
            if cv2.waitKey(1) & 255 == ord('q'):
                break
    finally:
        tracker.close()
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
