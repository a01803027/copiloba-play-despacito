"""Pluggable Pose Backend Protocol & STM32MP257F-DK X-LINUX-AI (MoveNet INT8 NPU / TFLite) Trackers.

Allows swapping MediaPipe Pose (macOS / desktop) with MoveNet SinglePose INT8 on the
STM32MP257F-DK 1.35 TOPS VeriSilicon NPU (`X-LINUX-AI` / `stai_mpu`) or TFLite CPU without
changing a single line of Tier 0 PoseSanitizer, Tier 1 Kinematics, Tier 2 Pure-NumPy TCN/DTW,
or the C++20 Audio Composer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Sequence
import numpy as np

# Mapping from COCO-17 keypoint indices (MoveNet / YOLOv8-Pose / X-LINUX-AI) to MediaPipe-33 indices.
COCO17_TO_MP33: tuple[tuple[int, int], ...] = (
    (0, 0),    # nose
    (1, 2),    # left_eye
    (2, 5),    # right_eye
    (3, 7),    # left_ear
    (4, 8),    # right_ear
    (5, 11),   # left_shoulder
    (6, 12),   # right_shoulder
    (7, 13),   # left_elbow
    (8, 14),   # right_elbow
    (9, 15),   # left_wrist
    (10, 16),  # right_wrist
    (11, 23),  # left_hip
    (12, 24),  # right_hip
    (13, 25),  # left_knee
    (14, 26),  # right_knee
    (15, 27),  # left_ankle
    (16, 28),  # right_ankle
)

# Standard skeleton connections drawn for COCO-17 / MediaPipe-33 shared joints.
SHARED_SKELETON_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
)

# Default directories where ST X-LINUX-AI installs MoveNet NPU models on STM32MP257F-DK.
DEFAULT_STAI_MODEL_DIRS: tuple[Path, ...] = (
    Path('/usr/local/x-linux-ai/pose-estimation/models'),
    Path('/usr/local/demo-ai/pose-estimation/models'),
)


class PoseBackend(Protocol):
    """Unified interface satisfied by MediaPipe PoseTracker and STM32 NPU / TFLite MoveNet trackers."""

    def process(self, image_bgr, timestamp_s: float) -> list[tuple[float, float, float, float]] | None: ...

    def draw(self, image_bgr, points, min_visibility: float = 0.5, glitch_indices: set[int] | None = None): ...

    def close(self) -> None: ...


def calibrate_movenet_score(raw_score: float, min_valid_score: float = 0.28) -> float:
    """Map MoveNet INT8 confidence scores (~0.28..0.75) cleanly onto MediaPipe's visibility scale (0..1).

    Ensures downstream `PoseSanitizer` visibility gates (0.50..0.60) treat MoveNet identically to MediaPipe:
      - `raw_score < min_valid_score` -> mapped below 0.45 (rejected cleanly)
      - `raw_score == min_valid_score` -> 0.58 (passes wrist/elbow/torso gates)
      - `raw_score >= 0.65` -> 1.00
    """
    s = float(raw_score)
    if s < min_valid_score:
        return max(0.0, (s / max(min_valid_score, 1e-4)) * 0.45)
    frac = (s - min_valid_score) / max(0.65 - min_valid_score, 1e-4)
    return min(1.0, 0.58 + 0.42 * frac)


def coco17_to_mediapipe33(
    keypoints_17: Sequence[Sequence[float]],
    *,
    yx_order: bool = False,
    calibrate_score: bool = False,
    min_valid_score: float = 0.28,
) -> list[tuple[float, float, float, float]]:
    """Convert 17 normalized COCO keypoints into the 33-point `(x, y, z=0.0, vis)` layout.

    Args:
        keypoints_17: 17 entries of `(x, y, score)` (YOLOv8-Pose) or `(y, x, score)` (MoveNet when `yx_order=True`).
        yx_order: Set True for TensorFlow/TFLite/STAI MoveNet outputs where channels are `(y, x, score)`.
        calibrate_score: Set True for MoveNet INT8 outputs to align confidence range with MediaPipe gates.
    """
    if len(keypoints_17) != 17:
        raise ValueError(f'Expected 17 COCO keypoints, got {len(keypoints_17)}')
    out: list[tuple[float, float, float, float]] = [(0.5, 0.5, 0.0, 0.0)] * 33
    for coco_i, mp_i in COCO17_TO_MP33:
        kp = keypoints_17[coco_i]
        if yx_order:
            y, x, score = float(kp[0]), float(kp[1]), float(kp[2]) if len(kp) >= 3 else 1.0
        else:
            x, y, score = float(kp[0]), float(kp[1]), float(kp[2]) if len(kp) >= 3 else 1.0
        vis = calibrate_movenet_score(score, min_valid_score=min_valid_score) if calibrate_score else score
        out[mp_i] = (x, y, 0.0, vis)
    return out


def draw_shared_skeleton(
    image_bgr,
    points: list[tuple[float, float, float, float]] | None,
    min_visibility: float = 0.5,
    glitch_indices: set[int] | None = None,
):
    """Draw the shared 15-joint skeleton onto a BGR OpenCV frame (zero MediaPipe dependency)."""
    if not points:
        return image_bgr
    import cv2

    h, w = image_bgr.shape[:2]
    pixel_pts = [(int(p[0] * w), int(p[1] * h), p[3]) for p in points]
    glitches = glitch_indices or set()

    for start, end in SHARED_SKELETON_CONNECTIONS:
        if start < len(pixel_pts) and end < len(pixel_pts):
            x1, y1, v1 = pixel_pts[start]
            x2, y2, v2 = pixel_pts[end]
            if v1 >= min_visibility and v2 >= min_visibility:
                color = (50, 60, 255) if (start in glitches or end in glitches) else (220, 220, 220)
                cv2.line(image_bgr, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    key_limbs = {15, 16, 27, 28}
    for _, mp_i in COCO17_TO_MP33:
        x, y, vis = pixel_pts[mp_i]
        if vis < min_visibility:
            continue
        if mp_i in glitches:
            col, rad = (40, 40, 255), 8
        elif mp_i in key_limbs:
            col, rad = (0, 215, 255), 6
        else:
            col, rad = (80, 220, 120), 4
        cv2.circle(image_bgr, (x, y), rad, col, -1, cv2.LINE_AA)
    return image_bgr


def _parse_image_input_shape(in_shape: Sequence[int]) -> tuple[int, int, str]:
    """Extract `(in_h, in_w, layout)` across NHWC `(1, H, W, 3)`, NCHW `(1, 3, H, W)`, and 3D shapes."""
    dims = [int(d) for d in in_shape]
    if len(dims) == 4:
        if dims[3] == 3:
            return dims[1], dims[2], 'NHWC'
        if dims[1] == 3:
            return dims[2], dims[3], 'NCHW'
        return dims[1], dims[2], 'NHWC'
    if len(dims) == 3:
        if dims[2] == 3:
            return dims[0], dims[1], 'HWC'
        if dims[0] == 3:
            return dims[1], dims[2], 'CHW'
    return 192, 192, 'NHWC'


def _quantize_rgb_tensor(
    arr: np.ndarray,
    dtype: np.dtype,
    quant_scale: float = 0.0,
    quant_zp: int = 0,
    *,
    normalize_float_01: bool = False,
) -> np.ndarray:
    """Convert uint8 RGB tensor into model's target dtype (`uint8`, `int8`, or `float32`) cleanly."""
    if dtype == np.uint8:
        if quant_scale > 0.0 and (abs(quant_scale - (1.0 / 255.0)) > 0.01 or quant_zp != 0):
            norm = arr.astype(np.float32) / 255.0 if quant_scale < 0.1 else arr.astype(np.float32)
            return np.ascontiguousarray(np.clip(np.round(norm / quant_scale + quant_zp), 0, 255).astype(np.uint8))
        return np.ascontiguousarray(arr.astype(np.uint8))
    if dtype == np.int8:
        if quant_scale > 0.0:
            norm = arr.astype(np.float32) / 255.0 if quant_scale < 0.1 else arr.astype(np.float32)
            q = np.round(norm / quant_scale + quant_zp)
            return np.ascontiguousarray(np.clip(q, -128, 127).astype(np.int8))
        return np.ascontiguousarray((arr.astype(np.int16) - 128).astype(np.int8))
    out_f = arr.astype(np.float32)
    if normalize_float_01:
        out_f = out_f / 255.0
    return np.ascontiguousarray(out_f)


def _format_rgb_layout(rgb: np.ndarray, layout: str) -> np.ndarray:
    if layout == 'NCHW':
        return np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)
    if layout == 'CHW':
        return np.transpose(rgb, (2, 0, 1))
    if layout == 'HWC':
        return rgb
    return np.expand_dims(rgb, axis=0)


def _preprocess_movenet_input(
    image_bgr,
    in_h: int,
    in_w: int,
    dtype: np.dtype,
    quant_scale: float = 0.0,
    quant_zp: int = 0,
    layout: str = 'NHWC',
) -> np.ndarray:
    """Resize BGR image to RGB `(1, in_h, in_w, 3)` matching MoveNet's expected dtype & quantization."""
    import cv2

    resized = cv2.resize(image_bgr, (in_w, in_h), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = _format_rgb_layout(rgb, layout)
    return _quantize_rgb_tensor(arr, dtype, quant_scale, quant_zp, normalize_float_01=False)


def _preprocess_yolov8_pose_input(
    image_bgr,
    in_h: int,
    in_w: int,
    dtype: np.dtype,
    quant_scale: float = 0.0,
    quant_zp: int = 0,
    layout: str = 'NHWC',
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Aspect-preserving letterbox resize for YOLOv8-Pose (`256x256` / `640x640` NPU `.nb` or `.tflite`).

    Preserves natural body proportions from 4:3 (`640x480`) and 16:9 (`1920x1080` Logitech C920)
    webcams using standard `(114, 114, 114)` padding, returning `(input_tensor, (pad_l, pad_t, new_w, new_h))`.
    """
    import cv2

    src_h, src_w = image_bgr.shape[:2]
    scale = min(in_w / max(src_w, 1), in_h / max(src_h, 1))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    pad_left = (in_w - new_w) // 2
    pad_top = (in_h - new_h) // 2
    pad_right = in_w - new_w - pad_left
    pad_bottom = in_h - new_h - pad_top

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if pad_top or pad_bottom or pad_left or pad_right:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
    else:
        padded = resized
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    arr = _format_rgb_layout(rgb, layout)
    inp = _quantize_rgb_tensor(arr, dtype, quant_scale, quant_zp, normalize_float_01=True)
    return inp, (pad_left, pad_top, new_w, new_h)


def _extract_quant_params(info: Any) -> tuple[float, int]:
    """Read `(scale, zero_point)` safely across STAI MPU (`static_affine` / `qparams`) and TFLite dicts."""
    def _to_pair(obj: Any) -> tuple[float, int] | None:
        if obj is None:
            return None
        s_raw = getattr(obj, 'scale', None)
        z_raw = getattr(obj, 'zero_point', None)
        if s_raw is None and hasattr(obj, 'scales'):
            s_raw = getattr(obj, 'scales', None)
        if z_raw is None and hasattr(obj, 'zero_points'):
            z_raw = getattr(obj, 'zero_points', None)
        if s_raw is None:
            return None
        s_arr = np.asarray(s_raw, dtype=np.float64).reshape(-1)
        if s_arr.size == 0:
            return None
        scale = float(s_arr[0])
        zp = 0
        if z_raw is not None:
            z_arr = np.asarray(z_raw).reshape(-1)
            if z_arr.size > 0:
                zp = int(round(float(z_arr[0])))
        return scale, zp

    if hasattr(info, 'get_qparams'):
        qp = info.get_qparams()
        # STAI MPU C++/Python bindings store static affine params under `qp.static_affine.{scale,zero_point}`.
        pair = _to_pair(getattr(qp, 'static_affine', None))
        if pair is not None and pair[0] > 0.0:
            return pair
        pair = _to_pair(qp)
        if pair is not None:
            return pair
    pair = _to_pair(info)
    if pair is not None and pair[0] > 0.0:
        return pair
    if isinstance(info, dict):
        qp = info.get('quantization', (0.0, 0))
        if isinstance(qp, (list, tuple)) and len(qp) >= 2:
            return float(qp[0] or 0.0), int(qp[1] or 0)
    return 0.0, 0


def _decode_movenet_output(raw: np.ndarray, out_scale: float = 0.0, out_zp: int = 0) -> np.ndarray:
    """Convert raw MoveNet output `(1, 1, 17, 3)` (float32 or quantized int8/uint8) to float32 `(17, 3)`."""
    arr = np.asarray(raw)
    if np.issubdtype(arr.dtype, np.integer) and out_scale > 0.0:
        arr = (arr.astype(np.float32) - float(out_zp)) * float(out_scale)
    else:
        arr = arr.astype(np.float32)
    arr = np.squeeze(arr)
    if arr.shape != (17, 3):
        arr = arr.reshape((17, 3))
    return arr


def _nms_xywh(boxes_xywh: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    """Fast pure-NumPy greedy NMS on `(M, 4)` center-`(cx, cy, w, h)` bounding boxes."""
    if boxes_xywh.shape[0] == 0:
        return []
    x1 = boxes_xywh[:, 0] - 0.5 * boxes_xywh[:, 2]
    y1 = boxes_xywh[:, 1] - 0.5 * boxes_xywh[:, 3]
    x2 = boxes_xywh[:, 0] + 0.5 * boxes_xywh[:, 2]
    y2 = boxes_xywh[:, 1] + 0.5 * boxes_xywh[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter + 1e-6
        order = rest[(inter / union) <= iou_thresh]
    return keep


def _yolov8_oob_fraction(mat: np.ndarray) -> float:
    """Fraction of `person_conf` and `kp_conf` entries outside valid `[0, 1]` sigmoid bounds."""
    p_conf = mat[4]
    kp_conf = mat[7::3]
    oob_p = float(np.mean((p_conf < -0.08) | (p_conf > 1.08)))
    oob_kp = float(np.mean((kp_conf < -0.08) | (kp_conf > 1.08)))
    return 0.5 * (oob_p + oob_kp)


def _yolov8_grid_roughness(mat: np.ndarray) -> float:
    """Measure step roughness along `cx` and `cy` anchor rows (true layout is smooth across grid cells)."""
    span = min(256, mat.shape[1])
    if span < 4:
        return 0.0
    return float(np.mean(np.abs(np.diff(mat[0, :span])))) + float(np.mean(np.abs(np.diff(mat[1, :span]))))


def _resolve_yolov8_pose_layout(arr_f32: np.ndarray, out_shape: Sequence[int] | None = None) -> str:
    """Determine once whether a YOLOv8-Pose buffer is `'ch_first'` `(56, N)` or `'anchor_first'` `(N, 56)`."""
    n_anchors = arr_f32.size // 56
    sq = np.squeeze(arr_f32)
    hint: str | None = None
    if sq.ndim == 2:
        if sq.shape == (56, n_anchors):
            hint = 'ch_first'
        elif sq.shape == (n_anchors, 56):
            hint = 'anchor_first'
    if hint is None and out_shape:
        dims = [int(d) for d in out_shape if int(d) != 1]
        if len(dims) == 2:
            if dims[0] == 56 and dims[1] == n_anchors:
                hint = 'ch_first'
            elif dims[0] == n_anchors and dims[1] == 56:
                hint = 'anchor_first'

    if n_anchors == 56:
        return 'anchor_first' if hint == 'anchor_first' else 'ch_first'

    flat = arr_f32.reshape(-1)
    mat_ch = flat.reshape(56, n_anchors)
    mat_an = flat.reshape(n_anchors, 56).T
    oob_ch = _yolov8_oob_fraction(mat_ch)
    oob_an = _yolov8_oob_fraction(mat_an)
    rough_ch = _yolov8_grid_roughness(mat_ch)
    rough_an = _yolov8_grid_roughness(mat_an)

    if hint == 'ch_first':
        if oob_an < 0.02 and (oob_ch > 0.05 or rough_an * 3.0 < rough_ch):
            return 'anchor_first'
        return 'ch_first'
    if hint == 'anchor_first':
        if oob_ch < 0.02 and (oob_an > 0.05 or rough_ch * 3.0 < rough_an):
            return 'ch_first'
        return 'anchor_first'

    score_ch = oob_ch * 20.0 + rough_ch
    score_an = oob_an * 20.0 + rough_an
    return 'ch_first' if score_ch <= score_an else 'anchor_first'


def _resolve_yolov8_pose_matrix(arr_f32: np.ndarray, out_shape: Sequence[int] | None = None) -> np.ndarray:
    """Resolve raw YOLOv8-Pose output (`75264 = 56x1344`, `56x8400`, etc.) into `(56, N)` channel-first layout."""
    n_anchors = arr_f32.size // 56
    layout = _resolve_yolov8_pose_layout(arr_f32, out_shape=out_shape)
    flat = arr_f32.reshape(-1)
    return flat.reshape(56, n_anchors) if layout == 'ch_first' else flat.reshape(n_anchors, 56).T


def _decode_yolov8_pose_candidates(
    raw: np.ndarray,
    *,
    in_h: int,
    in_w: int,
    letterbox: tuple[int, int, int, int] | None = None,
    out_shape: Sequence[int] | None = None,
    out_scale: float = 0.0,
    out_zp: int = 0,
    conf_thresh: float = 0.25,
    cached_layout: str | None = None,
    max_poses: int = 1,
) -> tuple[list[np.ndarray], str]:
    """Fast-path YOLOv8-Pose decoder (`< 0.5 ms` on Cortex-A35 once layout is cached on Frame 1)."""
    arr = np.asarray(raw)
    n_anchors = arr.size // 56
    layout = cached_layout

    if layout is None:
        if np.issubdtype(arr.dtype, np.integer):
            arr_f = (arr.astype(np.float32) - float(out_zp)) * float(out_scale) if out_scale > 0.0 else arr.astype(np.float32)
        else:
            arr_f = arr if arr.dtype == np.float32 else arr.astype(np.float32)
        layout = _resolve_yolov8_pose_layout(arr_f, out_shape=out_shape)
        flat_f = arr_f.reshape(-1)
        preds_full = flat_f.reshape(56, n_anchors) if layout == 'ch_first' else flat_f.reshape(n_anchors, 56).T
        scores_all = preds_full[4, :]
        keep = np.flatnonzero(scores_all >= conf_thresh)
        if keep.size == 0:
            return [], layout
        if keep.size > 32:
            keep = keep[np.argsort(scores_all[keep])[::-1][:32]]
        preds_sub = preds_full[:, keep]
    elif np.issubdtype(arr.dtype, np.integer) and out_scale > 0.0:
        flat_q = arr.reshape(-1)
        q_preds = flat_q.reshape(56, n_anchors) if layout == 'ch_first' else flat_q.reshape(n_anchors, 56).T
        q_thresh = int(np.floor(conf_thresh / out_scale + float(out_zp)))
        keep = np.flatnonzero(q_preds[4, :] >= q_thresh)
        if keep.size == 0:
            return [], layout
        if keep.size > 32:
            keep = keep[np.argsort(q_preds[4, keep])[::-1][:32]]
        preds_sub = (q_preds[:, keep].astype(np.float32) - float(out_zp)) * float(out_scale)
        preds_sub = preds_sub[:, preds_sub[4, :] >= conf_thresh]
        if preds_sub.shape[1] == 0:
            return [], layout
    else:
        flat_f = (arr if arr.dtype == np.float32 else arr.astype(np.float32)).reshape(-1)
        f_preds = flat_f.reshape(56, n_anchors) if layout == 'ch_first' else flat_f.reshape(n_anchors, 56).T
        scores_all = f_preds[4, :]
        keep = np.flatnonzero(scores_all >= conf_thresh)
        if keep.size == 0:
            return [], layout
        if keep.size > 32:
            keep = keep[np.argsort(scores_all[keep])[::-1][:32]]
        preds_sub = f_preds[:, keep]

    cand_scores = preds_sub[4, :]
    boxes = preds_sub[0:4, :].T  # (M, 4): cx, cy, w, h
    kps = preds_sub[5:56, :].T.reshape(-1, 17, 3)  # (M, 17, 3): x, y, conf

    max_coord = max(float(np.max(np.abs(boxes))), float(np.max(np.abs(kps[:, :, :2]))))
    if max_coord > 2.0:
        boxes_px = boxes.copy()
        kx_px = kps[:, :, 0]
        ky_px = kps[:, :, 1]
    else:
        boxes_px = np.column_stack((
            boxes[:, 0] * float(in_w),
            boxes[:, 1] * float(in_h),
            boxes[:, 2] * float(in_w),
            boxes[:, 3] * float(in_h),
        ))
        kx_px = kps[:, :, 0] * float(in_w)
        ky_px = kps[:, :, 1] * float(in_h)

    kc = kps[:, :, 2]
    if float(np.min(kc)) < -0.1 or float(np.max(kc)) > 1.1:
        kc = 1.0 / (1.0 + np.exp(-np.clip(kc, -20.0, 20.0)))
    else:
        kc = np.clip(kc, 0.0, 1.0)

    surviving = _nms_xywh(boxes_px, cand_scores, iou_thresh=0.45)
    if not surviving:
        return [], layout

    surv_arr = np.asarray(surviving, dtype=np.int32)
    areas = np.maximum(0.0, boxes_px[surv_arr, 2]) * np.maximum(0.0, boxes_px[surv_arr, 3])
    area_frac = np.clip(areas / max(float(in_w * in_h), 1.0), 0.0, 1.0)
    rank = cand_scores[surv_arr] * (0.65 + 0.35 * np.sqrt(area_frac))
    ordered = surv_arr[np.argsort(rank)[::-1][:max(1, int(max_poses))]]

    pad_left, pad_top, new_w, new_h = letterbox if letterbox is not None else (0, 0, in_w, in_h)
    inv_w = 1.0 / max(float(new_w), 1.0)
    inv_h = 1.0 / max(float(new_h), 1.0)
    out_poses: list[np.ndarray] = []
    for idx in ordered:
        i = int(idx)
        x_norm = np.clip((kx_px[i] - float(pad_left)) * inv_w, -0.15, 1.15)
        y_norm = np.clip((ky_px[i] - float(pad_top)) * inv_h, -0.15, 1.15)
        out_poses.append(np.stack((x_norm, y_norm, kc[i]), axis=-1).astype(np.float32))
    return out_poses, layout


def _decode_yolov8_pose_output(
    raw: np.ndarray,
    *,
    in_h: int,
    in_w: int,
    letterbox: tuple[int, int, int, int] | None = None,
    out_shape: Sequence[int] | None = None,
    out_scale: float = 0.0,
    out_zp: int = 0,
    conf_thresh: float = 0.25,
) -> np.ndarray | None:
    """Decode ST X-LINUX-AI / Ultralytics YOLOv8-Pose `(56, N)` output into normalized `(17, 3)` `(x, y, conf)`."""
    poses, _ = _decode_yolov8_pose_candidates(
        raw,
        in_h=in_h,
        in_w=in_w,
        letterbox=letterbox,
        out_shape=out_shape,
        out_scale=out_scale,
        out_zp=out_zp,
        conf_thresh=conf_thresh,
        cached_layout=None,
        max_poses=1,
    )
    return poses[0] if poses else None


def _detect_pose_arch(out_shape: Sequence[int]) -> str:
    """Identify whether an NPU / TFLite pose model is `yolov8_pose` (`56 x N`) or `movenet` (`17 x 3`)."""
    elems = int(np.prod([max(1, int(d)) for d in out_shape])) if out_shape else 0
    if elems > 56 and elems % 56 == 0:
        return 'yolov8_pose'
    return 'movenet'


class StaiMpuPoseTracker:
    """STM32MP257F-DK VeriSilicon NPU tracker supporting BOTH ST X-LINUX-AI YOLOv8-Pose & MoveNet `.nb` models."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        use_hw_acceleration: bool = True,
        min_valid_score: float = 0.28,
        yx_order: bool = True,
        network_override: Any = None,
    ):
        self.model_path = Path(model_path)
        self.min_valid_score = float(min_valid_score)
        self.yx_order = bool(yx_order)

        if network_override is not None:
            self._net = network_override
        else:
            if not self.model_path.is_file():
                raise FileNotFoundError(
                    f'STAI NPU pose model not found: {self.model_path}. '
                    f'Install X-LINUX-AI pose package: `x-linux-ai -i stai-mpu-pose-estimation-python-ovx-npu`.'
                )
            from stai_mpu import stai_mpu_network

            self._net = stai_mpu_network(str(self.model_path), use_hw_acceleration=use_hw_acceleration)

        in_info = self._net.get_input_infos()[0]
        out_info = self._net.get_output_infos()[0]
        in_shape = tuple(int(d) for d in (in_info.get_shape() if hasattr(in_info, 'get_shape') else in_info['shape']))
        out_shape = tuple(int(d) for d in (out_info.get_shape() if hasattr(out_info, 'get_shape') else out_info['shape']))
        self._in_h, self._in_w, self._in_layout = _parse_image_input_shape(in_shape)
        self._out_shape = out_shape
        self._arch = _detect_pose_arch(out_shape)
        self._yolo_layout: str | None = None
        raw_dtype = in_info.get_dtype() if hasattr(in_info, 'get_dtype') else in_info.get('dtype', np.uint8)
        self._in_dtype = np.dtype(raw_dtype)
        self._in_scale, self._in_zp = _extract_quant_params(in_info)
        self._out_scale, self._out_zp = _extract_quant_params(out_info)
        if network_override is None:
            print(
                f'[STAI-NPU] Loaded {self.model_path.name} ({self._arch}, '
                f'in={self._in_w}x{self._in_h} {self._in_dtype.name}, out={self._out_shape})',
                flush=True,
            )

    def _infer_poses(self, image_bgr, max_poses: int = 1) -> list[list[tuple[float, float, float, float]]]:
        letterbox: tuple[int, int, int, int] | None = None
        if self._arch == 'yolov8_pose':
            inp, letterbox = _preprocess_yolov8_pose_input(
                image_bgr,
                self._in_h,
                self._in_w,
                self._in_dtype,
                self._in_scale,
                self._in_zp,
                layout=self._in_layout,
            )
        else:
            inp = _preprocess_movenet_input(
                image_bgr,
                self._in_h,
                self._in_w,
                self._in_dtype,
                self._in_scale,
                self._in_zp,
                layout=self._in_layout,
            )
        self._net.set_input(0, inp)
        self._net.run()
        raw_out = np.asarray(self._net.get_output(index=0))

        # Auto-promote to YOLOv8-Pose decoder even if `get_shape()` omitted dimensions at init time.
        if self._arch == 'yolov8_pose' or (raw_out.size > 56 and raw_out.size % 56 == 0):
            if self._arch != 'yolov8_pose':
                self._arch = 'yolov8_pose'
            poses_17, self._yolo_layout = _decode_yolov8_pose_candidates(
                raw_out,
                in_h=self._in_h,
                in_w=self._in_w,
                letterbox=letterbox,
                out_shape=self._out_shape,
                out_scale=self._out_scale,
                out_zp=self._out_zp,
                conf_thresh=max(0.22, self.min_valid_score * 0.85),
                cached_layout=self._yolo_layout,
                max_poses=max_poses,
            )
            return [
                coco17_to_mediapipe33(
                    kp17,
                    yx_order=False,
                    calibrate_score=True,
                    min_valid_score=self.min_valid_score,
                )
                for kp17 in poses_17
                if float(np.max(kp17[:, 2])) >= self.min_valid_score
            ]

        kp17 = _decode_movenet_output(raw_out, self._out_scale, self._out_zp)
        if float(np.max(kp17[:, 2])) < self.min_valid_score:
            return []
        return [
            coco17_to_mediapipe33(
                kp17,
                yx_order=self.yx_order,
                calibrate_score=True,
                min_valid_score=self.min_valid_score,
            )
        ]

    def process(self, image_bgr, timestamp_s: float) -> list[tuple[float, float, float, float]] | None:
        del timestamp_s
        poses = self._infer_poses(image_bgr, max_poses=1)
        return poses[0] if poses else None

    def process_all(self, image_bgr, timestamp_s: float, max_poses: int = 4) -> list[list[tuple[float, float, float, float]]]:
        del timestamp_s
        return self._infer_poses(image_bgr, max_poses=max_poses)

    def draw(self, image_bgr, points, min_visibility: float = 0.5, glitch_indices: set[int] | None = None):
        return draw_shared_skeleton(image_bgr, points, min_visibility=min_visibility, glitch_indices=glitch_indices)

    def close(self) -> None:
        self._net = None


class TfliteMoveNetPoseTracker:
    """Portable MoveNet / YOLOv8-Pose `.tflite` tracker (works on Mac or Linux CPU via LiteRT / TFLite)."""

    def __init__(self, model_path: Path | str, *, min_valid_score: float = 0.28, yx_order: bool = True):
        self.model_path = Path(model_path)
        self.min_valid_score = float(min_valid_score)
        self.yx_order = bool(yx_order)
        if not self.model_path.is_file():
            raise FileNotFoundError(f'Pose TFLite model not found: {self.model_path}')

        interpreter_cls = None
        for mod_name in ('ai_edge_litert.interpreter', 'tflite_runtime.interpreter'):
            try:
                mod = __import__(mod_name, fromlist=['Interpreter'])
                interpreter_cls = mod.Interpreter
                break
            except ImportError:
                continue
        if interpreter_cls is None:
            raise ImportError('Install ai-edge-litert or tflite-runtime for CPU pose inference')

        self._interp = interpreter_cls(model_path=str(self.model_path))
        self._interp.allocate_tensors()
        in_det = self._interp.get_input_details()[0]
        out_det = self._interp.get_output_details()[0]
        self._in_idx = int(in_det['index'])
        self._out_idx = int(out_det['index'])
        self._in_h, self._in_w, self._in_layout = _parse_image_input_shape(in_det['shape'])
        self._out_shape = tuple(int(d) for d in out_det['shape'])
        self._arch = _detect_pose_arch(self._out_shape)
        self._yolo_layout: str | None = None
        self._in_dtype = np.dtype(in_det['dtype'])
        self._in_scale, self._in_zp = _extract_quant_params(in_det)
        self._out_scale, self._out_zp = _extract_quant_params(out_det)

    def _infer_poses(self, image_bgr, max_poses: int = 1) -> list[list[tuple[float, float, float, float]]]:
        letterbox: tuple[int, int, int, int] | None = None
        if self._arch == 'yolov8_pose':
            inp, letterbox = _preprocess_yolov8_pose_input(
                image_bgr,
                self._in_h,
                self._in_w,
                self._in_dtype,
                self._in_scale,
                self._in_zp,
                layout=self._in_layout,
            )
        else:
            inp = _preprocess_movenet_input(
                image_bgr,
                self._in_h,
                self._in_w,
                self._in_dtype,
                self._in_scale,
                self._in_zp,
                layout=self._in_layout,
            )
        self._interp.set_tensor(self._in_idx, inp)
        self._interp.invoke()
        raw_out = np.asarray(self._interp.get_tensor(self._out_idx))

        if self._arch == 'yolov8_pose' or (raw_out.size > 56 and raw_out.size % 56 == 0):
            poses_17, self._yolo_layout = _decode_yolov8_pose_candidates(
                raw_out,
                in_h=self._in_h,
                in_w=self._in_w,
                letterbox=letterbox,
                out_shape=self._out_shape,
                out_scale=self._out_scale,
                out_zp=self._out_zp,
                conf_thresh=max(0.22, self.min_valid_score * 0.85),
                cached_layout=self._yolo_layout,
                max_poses=max_poses,
            )
            return [
                coco17_to_mediapipe33(
                    kp17,
                    yx_order=False,
                    calibrate_score=True,
                    min_valid_score=self.min_valid_score,
                )
                for kp17 in poses_17
                if float(np.max(kp17[:, 2])) >= self.min_valid_score
            ]

        kp17 = _decode_movenet_output(raw_out, self._out_scale, self._out_zp)
        if float(np.max(kp17[:, 2])) < self.min_valid_score:
            return []
        return [
            coco17_to_mediapipe33(
                kp17,
                yx_order=self.yx_order,
                calibrate_score=True,
                min_valid_score=self.min_valid_score,
            )
        ]

    def process(self, image_bgr, timestamp_s: float) -> list[tuple[float, float, float, float]] | None:
        del timestamp_s
        poses = self._infer_poses(image_bgr, max_poses=1)
        return poses[0] if poses else None

    def process_all(self, image_bgr, timestamp_s: float, max_poses: int = 4) -> list[list[tuple[float, float, float, float]]]:
        del timestamp_s
        return self._infer_poses(image_bgr, max_poses=max_poses)

    def draw(self, image_bgr, points, min_visibility: float = 0.5, glitch_indices: set[int] | None = None):
        return draw_shared_skeleton(image_bgr, points, min_visibility=min_visibility, glitch_indices=glitch_indices)

    def close(self) -> None:
        self._interp = None


def discover_stai_pose_model() -> Path | None:
    """Locate an installed ST X-LINUX-AI YOLOv8-Pose or MoveNet `.nb` / `.tflite` model on STM32MP257F-DK."""
    for folder in DEFAULT_STAI_MODEL_DIRS:
        if not folder.is_dir():
            continue
        for pattern in ('*yolo*pose*.nb', '*movenet*.nb', '*pose*.nb', '*yolo*pose*.tflite', '*movenet*.tflite', '*pose*.tflite'):
            matches = sorted(folder.rglob(pattern))
            if matches:
                return matches[0]
    return None


def create_pose_backend(
    backend: str = 'auto',
    *,
    pose_model: str = 'lite',
    inference_width: int = 320,
    npu_model: Path | str | None = None,
) -> PoseBackend:
    """Instantiate the requested pose tracker without importing MediaPipe on STM32 NPU boards."""
    choice = backend.strip().lower()
    if choice == 'stai-npu':
        model = Path(npu_model) if npu_model else discover_stai_pose_model()
        if model is None:
            raise FileNotFoundError(
                'No STAI NPU pose model specified or found. Pass --npu-model /path/to/movenet.nb '
                'or install `x-linux-ai -i stai-mpu-pose-estimation-python-ovx-npu`.'
            )
        return StaiMpuPoseTracker(model)

    if choice == 'movenet-tflite':
        if not npu_model:
            raise ValueError('--pose-backend movenet-tflite requires --npu-model /path/to/movenet.tflite')
        return TfliteMoveNetPoseTracker(npu_model)

    if choice == 'mediapipe':
        from ..tracker import PoseTracker
        return PoseTracker(model=pose_model, inference_width=inference_width)

    if choice == 'auto':
        if npu_model is not None:
            try:
                import stai_mpu  # noqa: F401
                return StaiMpuPoseTracker(npu_model)
            except ImportError:
                return TfliteMoveNetPoseTracker(npu_model)
        try:
            import mediapipe  # noqa: F401
            from ..tracker import PoseTracker
            return PoseTracker(model=pose_model, inference_width=inference_width)
        except ImportError:
            found = discover_stai_pose_model()
            if found is not None:
                return StaiMpuPoseTracker(found)
            raise RuntimeError(
                'Neither MediaPipe nor an STM32 X-LINUX-AI MoveNet model was found. '
                'On STM32MP257F-DK install X-LINUX-AI (`x-linux-ai -i stai-mpu-pose-estimation-python-ovx-npu`) '
                'or pass `--pose-backend stai-npu --npu-model /path/to/movenet.nb`.'
            )

    raise ValueError(f'Unknown pose backend: {backend!r} (choose auto, mediapipe, stai-npu, movenet-tflite)')
