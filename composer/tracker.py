"""Modern MediaPipe Tasks API (1.2+) PoseTracker for Python 3.14+.

Uses mediapipe.tasks.python.vision.PoseLandmarker in VIDEO mode with local
.task models in models/ (pose_landmarker_full.task / pose_landmarker_lite.task).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / 'models'

MODEL_FILES = {
    'full': MODELS_DIR / 'pose_landmarker_full.task',
    'lite': MODELS_DIR / 'pose_landmarker_lite.task',
}

# Fallback connections if PoseLandmarksConnections is unavailable.
DEFAULT_CONNECTIONS = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
)


def resolve_pose_model(model: str = 'full') -> Path:
    """Resolve 'full', 'lite', or an explicit .task path."""
    candidate = MODEL_FILES.get(model, Path(model))
    if not candidate.is_file():
        raise FileNotFoundError(
            f'Modelo MediaPipe no encontrado: {candidate}. '
            f'Asegúrate de tener pose_landmarker_full.task o pose_landmarker_lite.task en {MODELS_DIR}.'
        )
    return candidate


class PoseTracker:
    """MediaPipe Tasks PoseLandmarker wrapper with monotonic video timestamps."""

    def __init__(
        self,
        model: str = 'lite',
        detection_confidence: float = 0.5,
        presence_confidence: float = 0.5,
        tracking_confidence: float = 0.5,
        inference_width: int = 320,
        num_poses: int = 1,
    ):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._vision = vision
        self.model_name = model
        self.model_path = resolve_pose_model(model)
        self.inference_width = int(inference_width) if inference_width and inference_width > 0 else 0

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
            min_pose_detection_confidence=detection_confidence,
            min_pose_presence_confidence=presence_confidence,
            min_tracking_confidence=tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts_ms = -1
        self._connections = [
            (c.start, c.end)
            for c in getattr(getattr(vision, 'PoseLandmarksConnections', None), 'POSE_LANDMARKS', ())
        ] or list(DEFAULT_CONNECTIONS)

    def process(self, image_bgr, timestamp_s: float) -> Optional[list[tuple[float, float, float, float]]]:
        """Run pose estimation on a BGR OpenCV frame and return 33 (x, y, z, visibility) points."""
        poses = self.process_all(image_bgr, timestamp_s)
        return poses[0] if poses else None

    def process_all(self, image_bgr, timestamp_s: float):
        """Return all complete poses from one inference call."""
        import cv2

        src = image_bgr
        if self.inference_width and image_bgr.shape[1] > self.inference_width:
            h, w = image_bgr.shape[:2]
            new_w = self.inference_width
            new_h = max(1, int(round(h * (new_w / float(w)))))
            src = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        return self._process_all_rgb(cv2.cvtColor(src, cv2.COLOR_BGR2RGB), timestamp_s)

    def process_rgb(self, rgb, timestamp_s: float):
        """Return the first complete pose for the RGB perception adapter."""
        poses = self._process_all_rgb(rgb, timestamp_s)
        return poses[0] if poses else None

    def _process_all_rgb(self, rgb, timestamp_s: float):
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int(timestamp_s * 1000)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        return [
            [(float(lm.x), float(lm.y), float(lm.z),
              float(lm.visibility if lm.visibility is not None else 1.0))
             for lm in landmarks]
            for landmarks in result.pose_landmarks if len(landmarks) == 33
        ]

    def draw(
        self,
        image_bgr,
        points: Optional[list[tuple[float, float, float, float]]],
        min_visibility: float = 0.5,
        glitch_indices: Optional[set[int]] = None,
    ):
        """Draw pose skeleton cleanly onto a BGR OpenCV frame (glitched joints highlighted in red)."""
        if not points:
            return image_bgr
        import cv2

        h, w = image_bgr.shape[:2]
        pixel_pts = [(int(p[0] * w), int(p[1] * h), p[3]) for p in points]
        glitches = glitch_indices or set()

        for start, end in self._connections:
            if start < len(pixel_pts) and end < len(pixel_pts):
                x1, y1, v1 = pixel_pts[start]
                x2, y2, v2 = pixel_pts[end]
                if v1 >= min_visibility and v2 >= min_visibility:
                    line_color = (50, 60, 255) if (start in glitches or end in glitches) else (220, 220, 220)
                    cv2.line(image_bgr, (x1, y1), (x2, y2), line_color, 2, cv2.LINE_AA)

        key_limbs = {15, 16, 27, 28}
        for idx, (x, y, vis) in enumerate(pixel_pts):
            if vis < min_visibility:
                continue
            if idx in glitches:
                color = (40, 40, 255)
                radius = 8
            elif idx in key_limbs:
                color = (0, 215, 255)
                radius = 6
            else:
                color = (80, 220, 120)
                radius = 3
            cv2.circle(image_bgr, (x, y), radius, color, -1, cv2.LINE_AA)
        return image_bgr

    def close(self):
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
