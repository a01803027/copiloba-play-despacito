"""Causal side-specific pelvis accents from the visible 2D torso."""
from __future__ import annotations

import math

from .pose_frame import PoseFrame
from .recognizer import MoveEvent


class PelvisSubphase:
    """Latch each downward tilt until the hip returns through the release zone."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_time = None
        self.center = (0.0, 0.0)
        self.prev_tilt = 0.0
        self.prev_height = 0.0
        self.prev_difference = 0.0
        self.extreme = [0.0, 0.0]
        self.armed = [True, True]
        self.phase = 0.0
        self.lateral = 0.0

    def update(self, pose: PoseFrame, points, aspect: float) -> MoveEvent | None:
        if not pose.tracked or any(j in pose.glitch_joints for j in ('l_hip', 'r_hip')):
            self.reset()
            return None

        # Aspect-correct image y is positive downward. Remove rigid torso roll
        # by projecting the shoulder slope across the signed width of the hips.
        left, right = points[23], points[24]
        sh_left, sh_right = points[11], points[12]
        width = sh_left[0] - sh_right[0]
        if abs(width) < 0.10 * pose.scale:
            self.reset()
            return None
        roll = (sh_left[1] - sh_right[1]) * (left[0] - right[0]) / width
        difference = (left[1] - right[1]) * aspect
        tilt = (difference - roll * aspect) / pose.scale
        dx = pose.hip_xy[0] - pose.shoulder_xy[0]
        dy = pose.hip_xy[1] - pose.shoulder_xy[1]
        previous = self.last_time
        self.last_time = pose.timestamp
        if previous is None or not 0 < pose.timestamp - previous <= 0.25:
            self.center = (dx, dy)
            self.prev_tilt = tilt
            self.prev_height = dy
            self.prev_difference = difference
            self.extreme = [tilt, -tilt]
            self.armed = [True, True]
            self.phase = self.lateral = 0.0
            return None

        dt = pose.timestamp - previous
        cx, cy = self.center
        self.lateral = (dx - cx) / pose.scale
        self.phase = math.atan2((dy - cy) / pose.scale, self.lateral)
        alpha = -math.expm1(-dt / 2.0)
        self.center = (cx + alpha * (dx - cx), cy + alpha * (dy - cy))

        velocity = (tilt - self.prev_tilt) / dt
        self.prev_tilt = tilt
        difference_speed = (difference - self.prev_difference) / (pose.scale * dt)
        center_speed = (dy - self.prev_height) / (pose.scale * dt)
        self.prev_difference, self.prev_height = difference, dy
        hit = None
        for i, (name, sign) in enumerate((('left', 1), ('right', -1))):
            depth = sign * tilt
            if not self.armed[i]:
                self.extreme[i] = max(self.extreme[i], depth)
                if self.extreme[i] - depth < 0.065:
                    continue
                self.armed[i] = True
                self.extreme[i] = depth
            self.extreme[i] = min(self.extreme[i], depth)
            side_speed = sign * difference_speed
            if (depth >= 0.09 and depth - self.extreme[i] >= 0.065
                    and sign * velocity >= 0.40 and side_speed >= 0.40
                    and center_speed + 0.5 * side_speed >= 0.18):
                self.armed[i] = False
                self.extreme[i] = depth
                hit = MoveEvent('HIP_DROP_' + name.upper(), name, min(1.0, 0.55 + side_speed * 0.12))
        return hit
