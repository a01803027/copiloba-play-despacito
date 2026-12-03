"""CPU pose/hand inference and geometric posture recognition."""
import math
import time


def posture(points):
    """Rotation-invariant geometric baseline: OPEN/FIST/PINCH/PEACE."""
    def distance(a, b):
        return math.sqrt(sum((points[a][i] - points[b][i]) ** 2 for i in range(3)))
    palm = max(distance(0, 9), 1e-6)
    if distance(4, 8) / palm < 0.25:
        return 2
    extended = [distance(0, tip) > 1.15 * distance(0, pip)
                for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]]
    if extended == [True, True, False, False]:
        return 3
    if sum(extended) <= 1:
        return 1
    return 0


class MediaPipeBackend:
    """CPU reference implementation; NPU delegates require a board-specific adapter."""
    def __init__(self):
        import mediapipe as mp
        self.tasks = not hasattr(mp, 'solutions')
        if self.tasks:
            from pathlib import Path
            from mediapipe.tasks.python import BaseOptions, vision
            from composer.tracker import PoseTracker

            self.mp = mp
            self.pose = PoseTracker(model='lite')
            hand_model = Path(__file__).resolve().parents[1] / 'models' / 'hand_landmarker.task'
            try:
                self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(hand_model)),
                    running_mode=vision.RunningMode.VIDEO, num_hands=2,
                ))
            except BaseException:
                self.pose.close()
                raise
            self.last_ts = -1
        else:
            self.pose = mp.solutions.pose.Pose(model_complexity=0, smooth_landmarks=False)
            self.hands = mp.solutions.hands.Hands(max_num_hands=2, model_complexity=0)

    def infer(self, rgb):
        if self.tasks:
            return self.infer_tasks(rgb)
        p = self.pose.process(rgb)
        h = self.hands.process(rgb)
        pose = None
        if p.pose_landmarks:
            pose = [(v.x, v.y, v.z, v.visibility) for v in p.pose_landmarks.landmark]
        hands = {}
        if h.multi_hand_landmarks:
            for landmarks, handedness in zip(h.multi_hand_landmarks, h.multi_handedness):
                hands[handedness.classification[0].label] = [(v.x, v.y, v.z) for v in landmarks.landmark]
        return pose, hands

    def infer_tasks(self, rgb):
        self.last_ts = max(self.last_ts + 1, time.monotonic_ns() // 1_000_000)
        pose = self.pose.process_rgb(rgb, self.last_ts / 1000)

        # Tasks devuelve lateralidad anatómica. El filtro compartido espera
        # las etiquetas históricas de Solutions sobre RGB sin espejo.
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.hands.detect_for_video(image, self.last_ts)
        hands = {}
        for landmarks, categories in zip(result.hand_landmarks, result.handedness):
            if categories and categories[0].category_name in ('Left', 'Right'):
                label = 'Right' if categories[0].category_name == 'Left' else 'Left'
                hands[label] = [(v.x, v.y, v.z) for v in landmarks]
        return pose, hands

    def close(self):
        try:
            self.pose.close()
        finally:
            self.hands.close()
