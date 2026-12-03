"""True Floor-Anchored Footwork & Body Expression Calibrator (`composer/modes/calibrator.py`).

Fixes monocular torso-foreshortening & walk-back floor-latching illusions WITHOUT modifying
`composer/kinematics/body.py`:
  1. Ignores off-bottom-of-frame (`y > 0.98`) or low-confidence (`vis < 0.65`) ankle hallucinations
     when estimating floor height.
  2. Uses a fast-adapting rolling 2.0-second 80th-percentile (`p80`) floor anchor + planted-other-foot
     asymmetry cross-check so walking back from the laptop adapts in ~1s instead of latching to `y > 1.0`!
  3. Applies a calibrated webcam ankle-jitter deadzone (`spd > 0.85`) so standing still produces
     `leg_energy = 0.0` and ZERO phantom beats, while real steps, stomps, and hip grooves hit hard.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
from ..features import Features, clamp


class BodyExpressionCalibrator:
    """Refines `Features` using true floor-anchored screen-space leg tracking (15-joint 2D safe)."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last_ts: float | None = None
        self._ref_scale: float | None = None
        self._leg_source = None
        self._leg_pos: list[tuple[float, float] | None] = [None, None]
        self._y_hist: list[deque[tuple[float, float]]] = [deque(maxlen=90), deque(maxlen=90)]
        self._recent_lift: list[float] = [0.0, 0.0]
        self._smooth_leg_e: float = 0.0
        self._smooth_energy: float = 0.0

    def calibrate(
        self,
        features: Features,
        points: list[tuple[float, float, float, float]] | None,
        timestamp: float,
    ) -> Features:
        """Return calibrated `Features` with foreshortening-free leg energy and verified leg moves."""
        if points is None or len(points) < 29 or not features.tracked:
            if not features.tracked:
                self.reset()
            return features

        dt = (timestamp - self._last_ts) if self._last_ts is not None else (1.0 / 30.0)
        self._last_ts = timestamp
        if dt <= 1e-4 or dt > 0.35:
            dt = 1.0 / 30.0

        sh_y = 0.5 * (points[11][1] + points[12][1])
        hip_y = 0.5 * (points[23][1] + points[24][1])
        inst_torso = max(0.08, abs(hip_y - sh_y))
        if self._ref_scale is None:
            self._ref_scale = inst_torso
        else:
            tau = 1.2 if inst_torso > self._ref_scale else 5.0
            self._ref_scale += (1.0 - math.exp(-dt / tau)) * (inst_torso - self._ref_scale)
        ref = max(0.10, self._ref_scale)

        # Require reliable in-frame ankles (`vis >= 0.65` and `y <= 0.985`); otherwise fall back cleanly to knees!
        ankles_ok = (
            points[27][3] >= 0.65 and 0.02 <= points[27][1] <= 0.985,
            points[28][3] >= 0.65 and 0.02 <= points[28][1] <= 0.985,
        )
        knees_ok = (
            points[25][3] >= 0.55 and 0.02 <= points[25][1] <= 0.985,
            points[26][3] >= 0.55 and 0.02 <= points[26][1] <= 0.985,
        )
        use_ankles = ankles_ok[0] and ankles_ok[1]
        idxs = (27, 28) if use_ankles else (25, 26)
        oks = ankles_ok if use_ankles else knees_ok
        if idxs != self._leg_source:
            # Never compare a newly visible knee to the previous ankle's floor.
            self._leg_source = idxs
            self._leg_pos = [None, None]
            self._recent_lift = [0.0, 0.0]
            for history in self._y_hist:
                history.clear()

        fys: list[float | None] = [None, None]
        true_spds = [0.0, 0.0]

        for s in (0, 1):
            if not oks[s]:
                self._leg_pos[s] = None
                self._recent_lift[s] *= math.exp(-dt / 0.22)
                continue

            rx, ry = float(points[idxs[s]][0]), float(points[idxs[s]][1])
            prev = self._leg_pos[s]
            if prev is None:
                fx, fy = rx, ry
                spd = 0.0
            else:
                fx = prev[0] + 0.45 * (rx - prev[0])
                fy = prev[1] + 0.45 * (ry - prev[1])
                # Weight vertical foot motion more than horizontal camera jitter!
                spd = math.hypot((fx - prev[0]) * 0.65, fy - prev[1]) / (ref * dt)
            self._leg_pos[s] = (fx, fy)
            fys[s] = fy
            true_spds[s] = max(0.0, spd - 0.85)

            hist = self._y_hist[s]
            hist.append((timestamp, fy))
            cutoff_t = timestamp - 2.0
            while len(hist) > 4 and hist[0][0] < cutoff_t:
                hist.popleft()

        true_lifts = [0.0, 0.0]
        lift_div = 0.40 if use_ankles else 0.30
        for s in (0, 1):
            fy = fys[s]
            if fy is None:
                continue
            ys_sorted = sorted(v for _, v in self._y_hist[s])
            floor_p80 = ys_sorted[min(len(ys_sorted) - 1, int(0.80 * len(ys_sorted)))]
            other_fy = fys[1 - s]
            # Anchor floor to the Rolling p80, capped near the planted opposite foot so walk-backs never over-read!
            anchor_y = min(floor_p80, other_fy + 0.04 * ref) if other_fy is not None else floor_p80
            raw_up = max(0.0, (anchor_y - fy) / ref - 0.055)
            true_lifts[s] = clamp(raw_up / lift_div)
            self._recent_lift[s] = max(true_lifts[s], self._recent_lift[s] * math.exp(-dt / 0.30))

        legs_vis = oks[0] or oks[1]
        hip_rhythm = clamp(max(0.0, abs(features.hip_sway) - 0.24) * 0.80 + max(0.0, abs(features.hip_bounce_vel) - 0.55) / 2.4)
        if legs_vis:
            avg_spd = 0.5 * (true_spds[0] + true_spds[1]) if (oks[0] and oks[1]) else max(true_spds)
            target_leg_e = clamp(avg_spd / 2.10 + 0.75 * max(true_lifts) + 0.40 * hip_rhythm)
        else:
            target_leg_e = 0.0

        l_tau = 0.12 if target_leg_e > self._smooth_leg_e else 0.26
        self._smooth_leg_e += (1.0 - math.exp(-dt / l_tau)) * (target_leg_e - self._smooth_leg_e)

        arm_e = clamp(0.5 * (features.left_speed + features.right_speed) / 4.8)
        core_e = clamp(
            0.38 * max(0.0, features.shoulder_bounce - 0.18)
            + 0.34 * max(0.0, abs(features.torso_lean) - 0.10)
            + 0.32 * max(0.0, abs(features.hip_sway) - 0.14)
            + 0.25 * clamp(max(0.0, abs(features.head_nod_vel) - 0.35) / 2.2)
        )
        if legs_vis:
            target_e = clamp(0.48 * self._smooth_leg_e + 0.32 * arm_e + 0.28 * core_e)
        else:
            target_e = clamp(0.55 * arm_e + 0.45 * core_e)
        e_tau = 0.12 if target_e > self._smooth_energy else 0.35
        self._smooth_energy += (1.0 - math.exp(-dt / e_tau)) * (target_e - self._smooth_energy)

        clean_moves = []
        for mv in features.moves:
            if mv.kind == 'KNEE_STOMP':
                s_idx = 0 if mv.side == 'left' else 1
                if self._recent_lift[s_idx] < 0.32:
                    continue
            elif mv.kind == 'FOOT_STEP':
                s_idx = 0 if mv.side == 'left' else 1
                if self._recent_lift[s_idx] < 0.12:
                    continue
            clean_moves.append(mv)

        return replace(features, left_leg_lift=true_lifts[0], right_leg_lift=true_lifts[1],
                       left_leg_speed=true_spds[0], right_leg_speed=true_spds[1],
                       legs_visible=legs_vis, leg_energy=self._smooth_leg_e, energy=self._smooth_energy,
                       stillness=1.0 - self._smooth_energy, moves=tuple(clean_moves))
