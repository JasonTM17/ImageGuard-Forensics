"""Đồng bộ biểu cảm & khẩu hình miệng có cổng MAR (Pillar 3 — ADR-048).

Giải quyết triệt để lỗi "rò nụ cười / hở răng" khi ảnh nguồn (donor) đang cười
mở miệng (ví dụ ``portrait_02.jpg``, ``MAR MAE = 0,1331``) nhưng người trong
camera đích đang khép miệng trung tính, hoặc khi người đích há miệng lớn hơn
khẩu hình mặc định của generator:

1. ``compute_ear_68`` / ``compute_mar_68``: đo Eye Aspect Ratio & inner Mouth
   Aspect Ratio chuẩn iBUG 68 điểm (pure NumPy, chạy trên cả CPU và GPU).
2. ``neutralize_donor_mouth_liveportrait``: chạy **MỘT LẦN** trên ảnh nguồn khi
   ``MAR_donor >= mar_thresh`` bằng ``stitching_lip.onnx`` + runtime LivePortrait
   ``ort_4d_engine.LivePortrait4DOnnxEngine`` thuần ONNX Runtime, rồi ghép
   **chỉ vùng môi/cằm** trở lại ảnh nguồn. Giữ ảnh gốc nếu thiếu mô hình.
3. ``sync_mouth_expression_gated``: cổng MAR theo từng khung trên không gian
   crop (legacy 68 mốc mặc định ``0.08``; chế độ zero-cutout / mốc trực tiếp
   106/478 mặc định ``0.025``) — nhánh legacy dùng TPS cục bộ 20 mốc miệng;
   nhánh trực tiếp dùng phép co/giãn đơn điệu không gập lưới và chỉ pha tối
   khoang răng bên trong ``INNER_LIP_CONTOUR`` đã co biên 2 px.
4. ``sync_eyelid_and_gaze_3d``: đồng bộ mí mắt trái/phải độc lập (wink) và
   liếc mống mắt bằng biến đổi đơn điệu theo trục pháp tuyến mắt + bump bán kính
   hữu hạn, bảo đảm Jacobian dương (> 0.15) không tự gập lưới, có cổng tin cậy
   mống mắt và lọc thông thấp qua ``gaze_state``.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    EYE_CONTOURS,
    INNER_LIP_CONTOUR,
    IRIS_CENTERS,
    OUTER_LIP_CONTOUR,
    signed_eye_opening,
)
from imageguard.evaluation.live_smile import enamel_weight
from imageguard.evaluation.neural_swap import (
    _landmarks_68_in_crop,
    _tps_warp_crop,
    refine_landmarks_68,
)
from imageguard.forensics.ml.face_detect import detect_primary_face_details
from imageguard.forensics.ml.liveportrait import ort_4d_engine
from imageguard.forensics.ml.ort_runtime import create_onnx_session

DEFAULT_MAR_GATE = 0.08
DEFAULT_MAR_GATE_TIGHT = 0.025
DEFAULT_DONOR_MAR_THRESH = 0.10
DEFAULT_IRIS_CONFIDENCE_THRESHOLD = 0.65

_LP_BASE_ONNX_FILES = (
    "appearance_feature_extractor.onnx",
    "motion_extractor.onnx",
    "landmark.onnx",
    "stitching_lip.onnx",
)
_EYE68_INDICES = ((36, 37, 38, 39, 40, 41), (42, 43, 44, 45, 46, 47))

# Keep the decoder and all four auxiliary sessions from the same configuration.
_LP_NEUTRALIZER_LOCK = threading.Lock()
_LP_NEUTRALIZER_CACHE: tuple[tuple[Path, Path, str], dict[str, Any]] | None = None


def compute_ear_68(pts68: np.ndarray) -> float:
    """Eye Aspect Ratio trung bình hai mắt từ 68 mốc iBUG."""
    p = np.asarray(pts68, dtype=np.float32).reshape(-1, 2)
    if p.shape[0] < 68 or not np.isfinite(p).all():
        return 0.0

    def _eye(idx: tuple[int, int, int, int, int, int]) -> float:
        p0, p1, p2, p3, p4, p5 = (p[i] for i in idx)
        w = float(np.linalg.norm(p0 - p3))
        if w <= 1e-4:
            return 0.0
        v = float(np.linalg.norm(p1 - p5) + np.linalg.norm(p2 - p4))
        return float(np.clip(v / (2.0 * w), 0.0, 2.0))

    left = _eye((36, 37, 38, 39, 40, 41))
    right = _eye((42, 43, 44, 45, 46, 47))
    return 0.5 * (left + right)


def compute_mar_68(pts68: np.ndarray) -> float:
    """Inner Mouth Aspect Ratio từ 68 mốc iBUG (mốc trong môi 60..67).

    Khi khép miệng hoàn toàn ``MAR ≈ 0.01–0.05``; khi cười hở răng/nói to
    ``MAR ≈ 0.15–0.45``.
    """
    p = np.asarray(pts68, dtype=np.float32).reshape(-1, 2)
    if p.shape[0] < 68 or not np.isfinite(p).all():
        return 0.0
    width = float(np.linalg.norm(p[60] - p[64]))
    if width <= 1e-4:
        width = float(np.linalg.norm(p[48] - p[54]))
    if width <= 1e-4:
        return 0.0
    v1 = float(np.linalg.norm(p[61] - p[67]))
    v2 = float(np.linalg.norm(p[62] - p[66]))
    v3 = float(np.linalg.norm(p[63] - p[65]))
    return float(np.clip((v1 + v2 + v3) / (3.0 * width), 0.0, 2.0))


def _lp_model_dir() -> Path:
    return ort_4d_engine.liveportrait_dir()


def liveportrait_neutralizer_available() -> bool:
    """Check the five ONNX files without starting sessions or loading the decoder."""
    try:
        import onnxruntime  # noqa: F401

        directory = _lp_model_dir()
        return ort_4d_engine.liveportrait_4d_available() and all(
            path.is_file() and path.stat().st_size > 0
            for path in (directory / name for name in _LP_BASE_ONNX_FILES)
        )
    except (ImportError, OSError):
        return False


def _lp_crop_image(
    img_rgb: np.ndarray, pts: np.ndarray, dsize: int, scale: float, vy_ratio: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop tương tự chuẩn LivePortrait (không phụ thuộc ``scripts/``)."""
    pts_a = np.asarray(pts, dtype=np.float32)
    center = pts_a.mean(axis=0)
    lt = pts_a.min(axis=0)
    rb = pts_a.max(axis=0)
    size = float(max(rb[0] - lt[0], rb[1] - lt[1])) * float(scale)
    size = max(size, 16.0)
    center = center + np.array([0.0, float(vy_ratio) * size], dtype=np.float32)
    s = float(dsize) / size
    m_o2c = np.array(
        [
            [s, 0.0, float(dsize) * 0.5 - s * float(center[0])],
            [0.0, s, float(dsize) * 0.5 - s * float(center[1])],
        ],
        dtype=np.float32,
    )
    crop = cv2.warpAffine(
        img_rgb,
        m_o2c,
        (int(dsize), int(dsize)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    ones = np.ones((pts_a.shape[0], 1), dtype=np.float32)
    pt_crop = (np.hstack([pts_a, ones]) @ m_o2c.T).astype(np.float32)
    m_h = np.vstack([m_o2c, np.array([0.0, 0.0, 1.0], dtype=np.float32)])
    m_c2o = np.linalg.inv(m_h).astype(np.float32)
    return crop, pt_crop, m_c2o


def _lp_headpose_deg(pred: np.ndarray) -> np.ndarray:
    if pred.ndim > 1 and pred.shape[1] == 66:
        p = np.exp(pred - pred.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        return np.sum(p * np.arange(66, dtype=np.float32), axis=1) * 3.0 - 97.5
    return pred


def _lp_rot_matrix(pitch: np.ndarray, yaw: np.ndarray, roll: np.ndarray) -> np.ndarray:
    p, y, r = np.deg2rad(pitch), np.deg2rad(yaw), np.deg2rad(roll)
    bs = p.shape[0]
    ones = np.ones((bs, 1), np.float32)
    zeros = np.zeros((bs, 1), np.float32)
    rx = np.concatenate(
        [ones, zeros, zeros, zeros, np.cos(p), -np.sin(p), zeros, np.sin(p), np.cos(p)],
        axis=1,
    ).reshape(bs, 3, 3)
    ry = np.concatenate(
        [np.cos(y), zeros, np.sin(y), zeros, ones, zeros, -np.sin(y), zeros, np.cos(y)],
        axis=1,
    ).reshape(bs, 3, 3)
    rz = np.concatenate(
        [np.cos(r), -np.sin(r), zeros, np.sin(r), np.cos(r), zeros, zeros, zeros, ones],
        axis=1,
    ).reshape(bs, 3, 3)
    return np.transpose(rz @ ry @ rx, (0, 2, 1))


def _load_lp_neutralizer() -> dict[str, Any]:
    global _LP_NEUTRALIZER_CACHE
    directory = _lp_model_dir().absolute()
    decoder = ort_4d_engine.resolve_liveportrait_4d_onnx_path().absolute()
    provider = (
        os.environ.get("IMAGEGUARD_LP4D_PROVIDER", "").strip().lower()
        or os.environ.get("IMAGEGUARD_ML_PROVIDER", "").strip().lower()
        or "auto"
    )
    key = (directory, decoder, provider)
    with _LP_NEUTRALIZER_LOCK:
        cached = _LP_NEUTRALIZER_CACHE
        if cached is not None and cached[0] == key:
            return cached[1]

        # Publish the decoder and all four sessions together, only on success.
        engine = ort_4d_engine.LivePortrait4DOnnxEngine(decoder, allow_missing=False)
        sessions = {
            name: create_onnx_session(directory / filename, env_var="IMAGEGUARD_LP4D_PROVIDER")
            for name, filename in zip(("app", "mot", "lmk", "lip"), _LP_BASE_ONNX_FILES, strict=True)
        }
        sessions.update(wd=engine, backend="ort_4d_onnx")
        _LP_NEUTRALIZER_CACHE = key, sessions
        return sessions


def unload_sessions(keep: set[str] | None = None) -> list[str]:
    """Release the neutralizer cache without invalidating an in-flight portrait."""
    global _LP_NEUTRALIZER_CACHE
    if keep and "liveportrait_4d" in keep:
        return []
    with _LP_NEUTRALIZER_LOCK:
        if _LP_NEUTRALIZER_CACHE is None:
            return []
        _LP_NEUTRALIZER_CACHE = None
        return ["liveportrait_4d"]


def _lp_blob(img_rgb: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(
        (img_rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    )


def _lp_run(sess: Any, arr: np.ndarray) -> list[np.ndarray]:
    return [np.asarray(o) for o in sess.run(None, {sess.get_inputs()[0].name: arr})]


def _mouth_only_mask_from_pts68(
    shape_hw: tuple[int, int], pts68: np.ndarray
) -> np.ndarray:
    """Tạo mặt nạ mượt bao vùng miệng + mép cằm dưới mũi (giữ nguyên mắt/mũi/má trên)."""
    h, w = shape_hw
    mouth = np.asarray(pts68[48:60], dtype=np.float32)
    cx, cy = mouth.mean(axis=0)
    mw = max(8.0, float(np.linalg.norm(pts68[54] - pts68[48])))
    mh = max(6.0, float(mouth[:, 1].max() - mouth[:, 1].min()))
    rx = max(12, round(mw * 0.85))
    ry = max(10, round(max(mh * 1.15, mw * 0.50)))
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (round(cx), round(cy + mh * 0.08)),
        (rx, ry),
        0.0,
        0.0,
        360.0,
        1.0,
        -1,
    )
    # Cắt trần dưới chóp mũi (điểm 33) để không bao giờ đè lên lỗ mũi
    nose_y = round(float(pts68[33, 1]))
    if 0 < nose_y < h:
        mask[:nose_y, :] = 0.0
    sigma = max(3.0, 0.14 * mw)
    mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    peak = float(mask.max())
    if peak > 1e-4:
        mask = np.clip(mask / peak, 0.0, 1.0)
    return mask


def neutralize_donor_mouth_liveportrait(
    donor_bgr: np.ndarray,
    *,
    mar_thresh: float = DEFAULT_DONOR_MAR_THRESH,
    target_lip_ratio: float = 0.02,
    mouth_only_composite: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Khép miệng ảnh nguồn (donor) về trung tính MỘT LẦN bằng LivePortrait.

    Chỉ kích hoạt khi ``MAR_donor >= mar_thresh`` (ví dụ ảnh đang cười hở răng
    như ``portrait_02.jpg``). Nếu thiếu mô hình LivePortrait 4D hoặc phiên
    ONNX bị lỗi, trả nguyên ``donor_bgr`` cùng lý do.
    """
    det = detect_primary_face_details(donor_bgr)
    if det is None:
        return donor_bgr, {"neutralized": False, "reason": "no_face"}
    bbox, _conf, raw5 = det
    _r5, pts68_before = refine_landmarks_68(donor_bgr, bbox, np.asarray(raw5, np.float32))
    mar_before = compute_mar_68(pts68_before) if pts68_before is not None else None
    if mar_before is not None and mar_before < float(mar_thresh):
        return donor_bgr, {
            "neutralized": False,
            "reason": "already_closed",
            "donor_mar_before": round(mar_before, 4),
            "donor_mar_after": round(mar_before, 4),
        }

    if not liveportrait_neutralizer_available():
        return donor_bgr, {
            "neutralized": False,
            "reason": "liveportrait_unavailable",
            "donor_mar_before": round(mar_before, 4) if mar_before is not None else None,
        }

    try:
        lp = _load_lp_neutralizer()
        img_rgb = cv2.cvtColor(donor_bgr, cv2.COLOR_BGR2RGB)
        pts5 = np.asarray(raw5, dtype=np.float32)

        # 203-kp trên crop 224×224 chuẩn LivePortrait
        crop_224, _, m_c2o_224 = _lp_crop_image(img_rgb, pts5, 224, 1.5, -0.1)
        out_lmk = _lp_run(lp["lmk"], _lp_blob(crop_224))[2]
        lmk203 = (out_lmk.reshape(-1, 2) * 224.0) @ m_c2o_224[:2, :2].T + m_c2o_224[:2, 2]

        # Tỉ lệ mở môi chuẩn LivePortrait (90..102 dọc / 48..66 ngang)
        lip_v = float(np.linalg.norm(lmk203[90] - lmk203[102]))
        lip_h = float(np.linalg.norm(lmk203[48] - lmk203[66])) + 1e-6
        c_s_lip = np.array([[lip_v / lip_h]], dtype=np.float32)

        # Crop nguồn 512×512 (scale 2.3, vy -0.125 theo chuẩn LivePortrait)
        img_crop, _, m_c2o = _lp_crop_image(img_rgb, lmk203, 512, 2.3, -0.125)
        img_256 = cv2.resize(img_crop, (256, 256), interpolation=cv2.INTER_AREA)

        pitch, yaw, roll, t, exp, scale, kp = _lp_run(lp["mot"], _lp_blob(img_256))
        bs = kp.shape[0]
        p_deg = _lp_headpose_deg(pitch)[:, None].astype(np.float32)
        y_deg = _lp_headpose_deg(yaw)[:, None].astype(np.float32)
        r_deg = _lp_headpose_deg(roll)[:, None].astype(np.float32)
        rot = _lp_rot_matrix(p_deg, y_deg, r_deg)
        x_s = (kp.reshape(bs, 21, 3) @ rot + exp.reshape(bs, 21, 3)) * scale[..., None]
        x_s[:, :, 0:2] += t[:, None, 0:2]
        x_s = x_s.astype(np.float32)

        f_s = _lp_run(lp["app"], _lp_blob(img_256))[0].astype(np.float32)
        combined = np.concatenate(
            [c_s_lip, np.array([[float(target_lip_ratio)]], dtype=np.float32)], axis=1
        )
        feat = np.ascontiguousarray(
            np.concatenate([x_s.reshape(bs, -1), combined.reshape(bs, -1)], axis=1),
            dtype=np.float32,
        )
        lip_raw = _lp_run(lp["lip"], feat)[0].astype(np.float32)
        lip_delta = lip_raw[..., : 3 * 21].reshape(bs, 21, 3)
        x_d = (x_s + lip_delta).astype(np.float32)

        gen_rgb_512 = np.clip(np.rint(lp["wd"].decode(f_s, x_s, x_d)), 0, 255).astype(
            np.uint8
        )
        gen_bgr_512 = cv2.cvtColor(gen_rgb_512, cv2.COLOR_RGB2BGR)

        h, w = donor_bgr.shape[:2]
        warped_full = cv2.warpAffine(
            gen_bgr_512,
            m_c2o[:2, :],
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        if mouth_only_composite and pts68_before is not None:
            mask = _mouth_only_mask_from_pts68((h, w), pts68_before)
        else:
            # Fallback: ellipse mặt dưới trong không gian crop 512
            m512 = np.zeros((512, 512), dtype=np.float32)
            cv2.ellipse(m512, (256, 330), (110, 80), 0.0, 0.0, 360.0, 1.0, -1)
            m512 = cv2.GaussianBlur(m512, (0, 0), 22.0)
            mask = np.clip(
                cv2.warpAffine(m512, m_c2o[:2, :], (w, h), flags=cv2.INTER_LINEAR),
                0.0,
                1.0,
            )

        out = cv2.blendLinear(warped_full, donor_bgr, mask, 1.0 - mask)
        _r5_a, pts68_after = refine_landmarks_68(out, bbox, np.asarray(raw5, np.float32))
        mar_after = compute_mar_68(pts68_after) if pts68_after is not None else None
        return out, {
            "neutralized": True,
            "reason": "liveportrait_lip_retarget",
            "neutralizer_backend": str(lp.get("backend", "unknown")),
            "donor_mar_before": round(mar_before, 4) if mar_before is not None else None,
            "donor_mar_after": round(mar_after, 4) if mar_after is not None else None,
            "lp_lip_ratio_before": round(float(c_s_lip[0, 0]), 4),
        }
    except Exception as exc:  # noqa: BLE001
        return donor_bgr, {
            "neutralized": False,
            "reason": f"liveportrait_error:{type(exc).__name__}",
            "donor_mar_before": round(mar_before, 4) if mar_before is not None else None,
        }


def _coerce_landmarks(pts: Any) -> np.ndarray | None:
    if pts is None:
        return None
    try:
        arr = np.asarray(pts, dtype=np.float32)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 2 or arr.shape[1] < 2:
        return None
    return arr[:, :2]


def _landmark_layout(n: int) -> str | None:
    if n == 68:
        return "68"
    if n == 106:
        return "106"
    if n in (468, 478):
        return "478"
    return None


def _contour_metrics(contour: np.ndarray) -> dict[str, Any] | None:
    """Corner-aligned orthonormal frame and opening ratio of a closed contour."""
    c = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
    n = c.shape[0]
    if n < 4 or not np.isfinite(c).all():
        return None
    p0 = c[0]
    p1 = c[n // 2]
    axis = p1 - p0
    width = float(np.hypot(float(axis[0]), float(axis[1])))
    if width < 1e-3:
        return None
    ux = float(axis[0]) / width
    uy = float(axis[1]) / width
    vx, vy = -uy, ux
    rel = c - p0
    u = rel[:, 0] * ux + rel[:, 1] * uy
    v = rel[:, 0] * vx + rel[:, 1] * vy
    v_min = float(v.min())
    v_max = float(v.max())
    height = v_max - v_min
    return {
        "p0": p0,
        "e_u": (ux, uy),
        "e_v": (vx, vy),
        "width": width,
        "u_min": float(u.min()),
        "u_max": float(u.max()),
        "u_center": 0.5 * (float(u.min()) + float(u.max())),
        "v_min": v_min,
        "v_max": v_max,
        "height": height,
        "mid": 0.5 * (v_min + v_max),
        "ratio": float(height / width),
    }


def _eye_contours_from_landmarks(pts: np.ndarray) -> np.ndarray | None:
    n = pts.shape[0]
    if n >= 478:
        indices: tuple[Sequence[int], Sequence[int]] = (
            list(EYE_CONTOURS[0]),
            list(EYE_CONTOURS[1]),
        )
    elif n >= 468:
        indices = (list(EYE_CONTOURS[0]), list(EYE_CONTOURS[1]))
    elif n >= 106:
        indices = (tuple(range(33, 43)), tuple(range(87, 97)))
    elif n >= 68:
        indices = _EYE68_INDICES
    else:
        return None
    out = np.empty((2, len(indices[0]), 2), dtype=np.float32)
    for side in range(2):
        out[side] = pts[np.asarray(indices[side], dtype=np.int64)]
    if not np.isfinite(out).all():
        return None
    return out


def _iris_centers_from_landmarks(pts: np.ndarray) -> np.ndarray | None:
    if pts.shape[0] < 478:
        return None
    centers = pts[np.asarray(IRIS_CENTERS, dtype=np.int64)]
    if not np.isfinite(centers).all():
        return None
    return centers.astype(np.float32)


def _mar_inner8(inner: np.ndarray) -> float:
    """MAR kiểu iBUG trên 8 mốc môi trong (68: 60..67, 106: 64..71)."""
    p = np.asarray(inner, dtype=np.float32).reshape(-1, 2)
    if p.shape[0] < 8 or not np.isfinite(p).all():
        return 0.0
    width = float(np.linalg.norm(p[0] - p[4]))
    if width <= 1e-4:
        return 0.0
    v1 = float(np.linalg.norm(p[1] - p[7]))
    v2 = float(np.linalg.norm(p[2] - p[6]))
    v3 = float(np.linalg.norm(p[3] - p[5]))
    return float(np.clip((v1 + v2 + v3) / (3.0 * width), 0.0, 2.0))


def _extract_mouth_geometry(pts: np.ndarray) -> dict[str, Any] | None:
    p = np.asarray(pts, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] < 2:
        return None
    p = p[:, :2]
    layout = _landmark_layout(p.shape[0])
    if layout is None:
        return None
    if layout == "68":
        if not np.isfinite(p).all():
            return None
        outer = p[48:60]
        inner = p[60:68]
        mar = compute_mar_68(p)
    elif layout == "106":
        outer = p[52:64]
        inner = p[64:72]
        if not (np.isfinite(outer).all() and np.isfinite(inner).all()):
            return None
        mar = _mar_inner8(inner)
    else:
        outer = p[np.asarray(OUTER_LIP_CONTOUR, dtype=np.int64)]
        inner = p[np.asarray(INNER_LIP_CONTOUR, dtype=np.int64)]
        if not (np.isfinite(outer).all() and np.isfinite(inner).all()):
            return None
    frame = _contour_metrics(inner)
    if frame is None:
        return None
    if layout not in ("68", "106"):
        mar = float(frame["ratio"])
    outer_frame = _contour_metrics(outer)
    return {
        "layout": layout,
        "outer": outer,
        "inner": inner,
        "frame": frame,
        "outer_frame": outer_frame,
        "mar": float(np.clip(mar, 0.0, 2.0)),
    }


def _eroded_inner_patch(
    shape_hw: tuple[int, int],
    contour: np.ndarray,
    erode_px: float = 2.0,
    feather: float = 1.25,
) -> tuple[slice, slice, np.ndarray] | None:
    """Return the nonzero part of the eroded inner lip mask in crop coordinates."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    pts = np.asarray(contour, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] < 3 or not np.isfinite(pts).all():
        return None
    x, y, bw, bh = cv2.boundingRect(pts)
    if bw < 2 or bh < 2:
        return None
    erode = max(0.0, float(erode_px))
    feather = max(0.05, float(feather))
    pad = math.ceil(erode + feather) + 2
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w, x + bw + pad)
    y1 = min(h, y + bh + pad)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    local = pts - np.float32((x0, y0))
    poly = np.rint(local * 16.0).astype(np.int32)
    fill = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(fill, [poly], 255, lineType=cv2.LINE_8, shift=4)
    if not np.any(fill):
        return None
    dist = cv2.distanceTransform(fill, cv2.DIST_L2, 3)
    alpha = np.clip((dist - np.float32(erode)) / np.float32(feather), 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    left, top, width, height = cv2.boundingRect((alpha > 0).astype(np.uint8))
    if not width or not height:
        return None
    rows = slice(y0 + top, y0 + top + height)
    cols = slice(x0 + left, x0 + left + width)
    return rows, cols, alpha[top:top + height, left:left + width]


def _pair_values(
    value: float | Sequence[float] | np.ndarray | None, default: float
) -> np.ndarray:
    if value is None:
        return np.full(2, default, dtype=np.float32)
    try:
        arr = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError):
        return np.full(2, default, dtype=np.float32)
    if arr.ndim == 0:
        return np.full(2, float(arr), dtype=np.float32)
    flat = arr.reshape(-1)
    if flat.size == 1:
        return np.full(2, float(flat[0]), dtype=np.float32)
    if flat.size >= 2:
        return flat[:2].astype(np.float32, copy=True)
    return np.full(2, default, dtype=np.float32)


def _gaze_delta_arrays(
    gaze_delta: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None,
) -> tuple[np.ndarray, bool]:
    out = np.zeros((2, 2), dtype=np.float32)
    if gaze_delta is None:
        return out, True
    try:
        arr = np.asarray(gaze_delta, dtype=np.float32)
    except (TypeError, ValueError):
        return out, False
    if arr.shape == (2,):
        out[:] = arr
    elif arr.shape == (1, 2):
        out[:] = arr[0]
    elif arr.shape == (2, 2):
        out[:] = arr
    else:
        return out, False
    if not np.isfinite(out).all():
        out[:] = 0.0
        return out, False
    return out, True


def _invert_gaze_field(
    u: np.ndarray,
    v: np.ndarray,
    *,
    du: float,
    dv: float,
    c1u: float,
    c1v: float,
    Ru: float,
    Rv: float,
    iterations: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Newton inverse of ``p + delta * bump(|p - c1|) = q`` (vectorized)."""
    p1u = u.copy()
    p1v = v.copy()
    inv_ru2 = np.float32(1.0 / (Ru * Ru))
    inv_rv2 = np.float32(1.0 / (Rv * Rv))
    c1u_f = np.float32(c1u)
    c1v_f = np.float32(c1v)
    du_f = np.float32(du)
    dv_f = np.float32(dv)
    four = np.float32(-4.0)
    for _ in range(int(iterations)):
        su = p1u - c1u_f
        sv = p1v - c1v_f
        rho2 = su * su * inv_ru2 + sv * sv * inv_rv2
        one_minus = np.maximum(np.float32(0.0), np.float32(1.0) - rho2)
        w_ = one_minus * one_minus
        gx = four * one_minus * su * inv_ru2
        gy = four * one_minus * sv * inv_rv2
        res_u = p1u + du_f * w_ - u
        res_v = p1v + dv_f * w_ - v
        denom = np.maximum(np.float32(1e-4), np.float32(1.0) + du_f * gx + dv_f * gy)
        gres = gx * res_u + gy * res_v
        factor = gres / denom
        p1u = p1u - (res_u - du_f * factor)
        p1v = p1v - (res_v - dv_f * factor)
    return p1u, p1v


def _aperture_radius(height: float, scale: float, shift: float, radius: float) -> float:
    half = height * 0.5
    return max(radius, 1.6 * max(half, abs(shift) + scale * half))


def _aperture_slopes(height: float, scale: float, shift: float, radius: float) -> tuple[float, float]:
    """Bound all four pieces, including both transitions and untouched skin."""
    radius = _aperture_radius(height, scale, shift, radius)
    half = height * 0.5
    gap = radius - scale * half
    return (
        min(1.0, scale, (gap - abs(shift)) / (radius - half)),
        max(1.0, scale, (gap + abs(shift)) / (radius - half)),
    )


def _map_aperture(
    position: np.ndarray, mid: float, height: float, scale: float,
    shift: float, radius: float, *, inverse: bool,
) -> np.ndarray:
    """Scale the opening only, returning monotonically to fixed skin on both sides.

    Extending the inverse aperture ratio through the entire feather samples
    the nose, glasses or even the opposite side of a reflected crop during
    closure. The outer anchors are identical in both coordinate systems.
    """
    half = height * 0.5
    radius = _aperture_radius(height, scale, shift, radius)
    lo, hi = mid - radius, mid + radius
    source = (lo, mid - half, mid + half, hi)
    target = (lo, mid + shift - scale * half, mid + shift + scale * half, hi)
    knots, values = (target, source) if inverse else (source, target)
    bounded = np.interp(position, knots, values).astype(np.float32)
    return np.where((position > lo) & (position < hi), bounded, position)


def _move_visible_points(
    points: np.ndarray, delta: np.ndarray, coverage: np.ndarray, x0: int, y0: int,
    indices: tuple[int, ...],
) -> np.ndarray:
    """Follow a local forward warp, fading displacement at its blend boundary."""
    # A strong contraction would otherwise pull unrelated points into the
    # destination mask (e.g. an iris approaching the mouth on a closing lip).
    if len(points) in (468, 478):
        selected = np.asarray([i for i in indices if i < len(points)])
    else:
        h, w = coverage.shape
        x, y = points.T
        selected = np.flatnonzero((x >= x0) & (x < x0 + w) & (y >= y0) & (y < y0 + h))
    if not len(selected):
        return points
    destination = np.asarray(points[selected] + delta[selected] - (x0, y0), np.float32)
    weight = cv2.remap(
        coverage, destination[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
    )
    moved = points.copy()
    moved[selected] += weight * delta[selected]
    return moved


def _target_iris_shift(
    eye: np.ndarray,
    frame: dict[str, Any] | None,
    center: np.ndarray,
    target: np.ndarray,
    target_frame: dict[str, Any] | None,
    target_center: np.ndarray,
    *,
    live_eye_crop: bool,
) -> tuple[float, float] | None:
    """Compare gaze in each eye's own axes, independent of head motion and blink."""
    if frame is None or target_frame is None:
        return None
    positions = []
    for contour, basis, point in ((eye, frame, center), (target, target_frame, target_center)):
        if (
            basis["width"] < 9 or not 0.16 < basis["ratio"] < 0.55
            or not np.isfinite(point).all() or not 0.14 < signed_eye_opening(contour)[1] < 0.55
        ):
            return None
        clearance = cv2.pointPolygonTest(contour, tuple(map(float, point)), True)
        if clearance < max(0.5, 0.10 * basis["height"]):
            return None
        x, y = point - basis["p0"]
        ux, uy = basis["e_u"]
        u = (x * ux + y * uy) / basis["width"]
        v = (y * ux - x * uy - basis["mid"]) / basis["height"]
        positions.append((u, v))

    # The lid warp already scales vertical distances. Request only the
    # residual at the resulting aperture, in generated crop pixels.
    width = frame["width"]
    du = float(positions[1][0] - positions[0][0]) * width
    dv = float(positions[1][1] - positions[0][1]) * target_frame["ratio"] * width
    length = math.hypot(du, dv)
    if not 0.012 * width < length < 0.16 * width:
        return None
    if live_eye_crop:
        # align_visible_irises can still move up to 7.5% of the eye width
        # in the final UV map, using a newer observation without an RGB warp.
        reserve = 0.075 * width
        if length <= reserve:
            return None
        gain = 1.0 - reserve / length
        du, dv = du * gain, dv * gain
    ux, uy = frame["e_u"]
    return du * ux - dv * uy, du * uy + dv * ux


def sync_eyelid_and_gaze_3d(
    face_bgr: np.ndarray,
    *,
    landmarks: np.ndarray | None = None,
    eye_contours: np.ndarray | Sequence[np.ndarray] | None = None,
    target_landmarks: np.ndarray | None = None,
    target_eye_contours: np.ndarray | Sequence[np.ndarray] | None = None,
    target_ear: float | Sequence[float] | None = None,
    iris_centers: np.ndarray | Sequence[float] | None = None,
    iris_confidence: float | Sequence[float] | None = None,
    gaze_delta: Sequence[float] | Sequence[Sequence[float]] | np.ndarray | None = None,
    gaze_units: str = "px",
    track_target_gaze: bool = False,
    live_eye_crop: bool = False,
    confidence_threshold: float = DEFAULT_IRIS_CONFIDENCE_THRESHOLD,
    gaze_lowpass: float = 0.5,
    gaze_state: dict[str, Any] | None = None,
    hold_on_low_confidence: bool = True,
    jacobian_floor: float = 0.16,
    min_lid_slope: float = 0.18,
    max_lid_slope: float = 1.8,
    include_maps: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Monotonic 3D eyelid + iris-gaze warp without any cutout.

    The eye-local frame follows the corner-aligned orthonormal basis from
    :mod:`live_eye_texture`.  The normal axis ``v`` is mapped by a strictly
    monotone affine transform ``v' = mid + k * (v - mid)`` and the iris by a
    compactly supported radial bump; gaze amplitude is clamped analytically so
    the forward Jacobian determinant stays above ``jacobian_floor`` (> 0.15 by
    default, also bounded above for the inverse remap), therefore no fold is
    possible.  Left/right eyes are processed independently (wink-ready).

    Returns ``(out_bgr, meta)`` where ``meta`` carries ``offsets`` (per-eye
    inverse displacement fields within the ROI), ``mask`` (full-resolution
    float32 coverage), per-eye details and measured Jacobian extrema.
    Live rendering can skip diagnostic maps without changing the warp.
    With paired dense meshes, live_eye_crop reserves the final fine adjustment
    for the compositor and keeps a reusable eye texture across blinks.
    """
    # Only paired dense mesh observations carry eye-local correspondences.
    # Explicit gaze commands and custom contours keep their original semantics.
    infer_gaze = (
        track_target_gaze and gaze_delta is None and eye_contours is None
        and target_eye_contours is None and target_ear is None and iris_centers is None
    )
    # An invalid observation must break the filter chain, even on early return.
    prior = gaze_state.pop("gaze", None) if infer_gaze and isinstance(gaze_state, dict) else None
    img = np.asarray(face_bgr)
    if img.ndim != 3 or img.shape[2] != 3 or img.shape[0] < 2 or img.shape[1] < 2:
        return face_bgr, {
            "applied": False,
            "reason": "invalid_image",
            "mode": "zero_cutout_organ_3d",
            "offsets": {"left": None, "right": None} if include_maps else None,
            "mask": None,
            "eyes": {},
        }
    h_img, w_img = int(img.shape[0]), int(img.shape[1])
    mask_full = np.zeros((h_img, w_img), dtype=np.float32) if include_maps else None
    offsets: dict[str, Any] = {"left": None, "right": None}
    eyes_meta: dict[str, Any] = {}

    contours: np.ndarray | None = None
    lm_pts = _coerce_landmarks(landmarks)
    moved = lm_pts
    if eye_contours is not None:
        try:
            ec = np.asarray(eye_contours, dtype=np.float32)
        except (TypeError, ValueError):
            ec = None
        if (
            ec is not None
            and ec.ndim == 3
            and ec.shape[0] == 2
            and ec.shape[2] == 2
            and ec.shape[1] >= 4
        ):
            contours = ec
    elif lm_pts is not None:
        contours = _eye_contours_from_landmarks(lm_pts)
    if iris_centers is None and lm_pts is not None:
        iris_centers = _iris_centers_from_landmarks(lm_pts)
    if contours is None or not np.isfinite(contours).all() or np.any(contours < 0):
        return face_bgr, {
            "applied": False,
            "reason": "no_eye_contours",
            "mode": "zero_cutout_organ_3d",
            "offsets": offsets if include_maps else None,
            "mask": mask_full,
            "eyes": eyes_meta,
        }

    frames: list[dict[str, Any] | None] = [
        _contour_metrics(contours[0]),
        _contour_metrics(contours[1]),
    ]

    target_shifts: list[tuple[float, float] | None] = [None, None]
    target_ratios: np.ndarray | None = None
    if target_ear is not None:
        vals = _pair_values(target_ear, float("nan"))
        if np.isfinite(vals).all():
            target_ratios = np.clip(vals, 0.0, 2.0).astype(np.float32)
    if target_ratios is None:
        tgt_contours: np.ndarray | None = None
        tp = None
        if target_eye_contours is not None:
            try:
                tc = np.asarray(target_eye_contours, dtype=np.float32)
            except (TypeError, ValueError):
                tc = None
            if tc is not None and tc.ndim == 3 and tc.shape[0] == 2 and tc.shape[2] == 2:
                tgt_contours = tc
        elif target_landmarks is not None:
            tp = _coerce_landmarks(target_landmarks)
            if tp is not None:
                tgt_contours = _eye_contours_from_landmarks(tp)
        if tgt_contours is not None:
            ratios = []
            for side in range(2):
                metric = _contour_metrics(tgt_contours[side])
                ratios.append(float(metric["ratio"]) if metric is not None else np.nan)
                if (
                    infer_gaze and lm_pts is not None and lm_pts.shape == (478, 2)
                    and tp is not None and tp.shape == (478, 2) and iris_centers is not None
                ):
                    target_shifts[side] = _target_iris_shift(
                        contours[side], frames[side], lm_pts[IRIS_CENTERS[side]],
                        tgt_contours[side], metric, tp[IRIS_CENTERS[side]],
                        live_eye_crop=live_eye_crop,
                    )
            if np.isfinite(ratios).any():
                target_ratios = np.asarray(ratios, dtype=np.float32)

    iris_arr: np.ndarray | None = None
    if iris_centers is not None:
        try:
            ic = np.asarray(iris_centers, dtype=np.float32)
        except (TypeError, ValueError):
            ic = None
        if ic is not None:
            if ic.shape == (2, 2) and np.isfinite(ic).all():
                iris_arr = ic
            elif ic.shape == (4,) and np.isfinite(ic).all():
                iris_arr = ic.reshape(2, 2)

    gaze_raw, gaze_valid = _gaze_delta_arrays(gaze_delta)
    if gaze_units not in ("px", "normalized"):
        gaze_valid = False
    if gaze_units == "normalized":
        for side in range(2):
            frame_s = frames[side]
            if frame_s is not None:
                gaze_raw[side] = gaze_raw[side] * float(frame_s["width"])
    if not gaze_valid:
        gaze_raw[:] = 0.0

    confidence = _pair_values(iris_confidence, 1.0)
    confidence = np.where(np.isfinite(confidence), confidence, 0.0).astype(np.float32)
    threshold = float(confidence_threshold)
    prev_gaze: np.ndarray | None = None
    if isinstance(gaze_state, dict):
        stored = prior if infer_gaze else gaze_state.get("gaze")
        try:
            arr = np.asarray(stored, dtype=np.float32)
        except (TypeError, ValueError):
            arr = None
        if arr is not None and arr.shape == (2, 2) and np.isfinite(arr).all():
            prev_gaze = arr.copy()

    candidates = np.zeros((2, 2), dtype=np.float32)
    gated_flags: list[bool] = [False, False]
    for side in range(2):
        if infer_gaze:
            shift = target_shifts[side]
            if shift is None or float(confidence[side]) < threshold or not gaze_valid:
                gated_flags[side] = True
            else:
                gaze_raw[side] = candidates[side] = shift
        elif not gaze_valid:
            gated_flags[side] = True
            candidates[side] = 0.0
        elif float(confidence[side]) < threshold:
            gated_flags[side] = True
            if hold_on_low_confidence and prev_gaze is not None:
                candidates[side] = prev_gaze[side]
            else:
                candidates[side] = 0.0
        else:
            candidates[side] = gaze_raw[side]

    alpha_lp = float(np.clip(gaze_lowpass, 0.0, 1.0))
    filtered = candidates.copy()
    if isinstance(gaze_state, dict):
        if prev_gaze is not None and alpha_lp < 1.0:
            filtered = prev_gaze + alpha_lp * (candidates - prev_gaze)
        if infer_gaze:
            # No residual belongs to a covered, closed or already aligned
            # eye. Do not carry a previous saccade into a blink.
            filtered[gated_flags] = 0.0
            if prev_gaze is not None:
                for side in range(2):
                    if prev_gaze[side] @ candidates[side] <= 0:
                        filtered[side] = candidates[side]
        gaze_state["gaze"] = filtered.astype(np.float32).copy()

    # Guarantee a strict > 0.15 determinant floor regardless of caller input.
    jf = max(0.1505, min(float(jacobian_floor), 0.45))
    k_min = max(float(min_lid_slope), jf + 0.005)
    k_max = max(float(max_lid_slope), k_min)
    k_max = min(k_max, 0.5 / max(jf, 1e-3))

    out: np.ndarray | None = None
    gaze_count = 0
    for side in range(2):
        side_name = "left" if side == 0 else "right"
        frame = frames[side]
        info: dict[str, Any] = {
            "applied": False,
            "reason": "ok",
            "gaze_requested": [round(float(gaze_raw[side, 0]), 4), round(float(gaze_raw[side, 1]), 4)],
            "gaze_applied": [0.0, 0.0],
            "gaze_confidence": round(float(confidence[side]), 4),
            "gaze_gated": bool(gated_flags[side]),
            "gaze_clamped": False,
            "lid_applied": False,
            "lid_scale": 1.0,
        }
        if frame is None or frame["width"] < 2.0 or frame["height"] < 0.5:
            info["reason"] = "invalid_eye"
            eyes_meta[side_name] = info
            continue
        source_ratio = float(frame["ratio"])
        info["source_ear"] = round(source_ratio, 4)
        k = 1.0
        lid_applied = False
        if target_ratios is not None and np.isfinite(target_ratios[side]):
            t_ratio = float(target_ratios[side])
            info["target_ear"] = round(t_ratio, 4)
            if infer_gaze and live_eye_crop:
                # Never bake a full blink into a crop that may still be in
                # use when the eye reopens. The current mesh closes the lids.
                t_ratio = max(t_ratio, min(source_ratio, 0.18))
                if abs(t_ratio - source_ratio) < 0.025:
                    t_ratio = source_ratio
            k_raw = t_ratio / max(source_ratio, 1e-4)
            k = float(np.clip(k_raw, k_min, k_max))
            lid_applied = abs(k - 1.0) > 1e-3
        info["lid_scale"] = round(k, 5)
        info["lid_applied"] = bool(lid_applied)

        p0 = frame["p0"]
        ux, uy = frame["e_u"]
        vx, vy = frame["e_v"]
        width = float(frame["width"])
        height = float(frame["height"])
        mid = float(frame["mid"])
        u_center = float(frame["u_center"])
        u_min, u_max = float(frame["u_min"]), float(frame["u_max"])
        v_min, v_max = float(frame["v_min"]), float(frame["v_max"])

        if iris_arr is not None:
            rel_i = iris_arr[side] - p0
            c_u = float(rel_i[0] * ux + rel_i[1] * uy)
            c_v = float(rel_i[0] * vx + rel_i[1] * vy)
            if not (
                u_min - 0.15 * width <= c_u <= u_max + 0.15 * width
                and v_min - 0.35 * height <= c_v <= v_max + 0.35 * height
            ):
                c_u, c_v = u_center, mid
        else:
            c_u, c_v = u_center, mid

        delta_g = filtered[side]
        du = float(delta_g[0] * ux + delta_g[1] * uy)
        dv = float(delta_g[0] * vx + delta_g[1] * vy)
        req_mag = float(math.hypot(du, dv))
        Ru = max(2.0, 0.36 * width)
        Rv = max(1.5, 0.55 * height, 0.18 * width)
        g_max = 1.5396007178288754 / max(min(Ru, Rv), 1e-3)
        ry = max(1.8, 0.85 * height * max(1.0, k), 0.24 * width)
        lid_min, lid_max = _aperture_slopes(height, k, 0.0, ry)
        budget = min(1.0 - jf / lid_min, 1.0 / (jf * lid_max) - 1.0)
        allowed_mag = max(0.0, budget) / g_max * 0.995
        allowed_mag = min(allowed_mag, req_mag)
        gaze_clamped = bool(req_mag > 1e-4 and allowed_mag + 1e-4 < req_mag)
        scale_g = allowed_mag / req_mag if req_mag > 1e-6 else 0.0
        du_eff = du * scale_g
        dv_eff = dv * scale_g
        gaze_applied = allowed_mag > 1e-4
        applied_global_x = du_eff * ux + dv_eff * vx
        applied_global_y = du_eff * uy + dv_eff * vy
        info["gaze_applied"] = [
            round(float(applied_global_x), 4),
            round(float(applied_global_y), 4),
        ]
        info["gaze_clamped"] = gaze_clamped
        info["gaze_local_requested"] = [round(du, 4), round(dv, 4)]
        info["gaze_local_applied"] = [round(du_eff, 4), round(dv_eff, 4)]
        if not lid_applied and not gaze_applied:
            info["reason"] = "no_change"
            eyes_meta[side_name] = info
            continue

        cx = float(p0[0] + u_center * ux + mid * vx)
        cy = float(p0[1] + u_center * uy + mid * vy)
        rx = max(2.5, 0.58 * width)
        hx = math.sqrt((rx * ux) ** 2 + (ry * vx) ** 2) + 1.5
        hy = math.sqrt((rx * uy) ** 2 + (ry * vy) ** 2) + 1.5
        x0 = max(0, math.floor(cx - hx))
        x1 = min(w_img, math.ceil(cx + hx) + 1)
        y0 = max(0, math.floor(cy - hy))
        y1 = min(h_img, math.ceil(cy + hy) + 1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            info["reason"] = "roi_out_of_bounds"
            eyes_meta[side_name] = info
            continue

        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
        grid_x = xs[None, :]
        grid_y = ys[:, None]
        relx = grid_x - np.float32(p0[0])
        rely = grid_y - np.float32(p0[1])
        u = relx * np.float32(ux) + rely * np.float32(uy)
        v = relx * np.float32(vx) + rely * np.float32(vy)
        rr = np.sqrt(
            ((u - np.float32(u_center)) / np.float32(rx)) ** 2
            + ((v - np.float32(mid)) / np.float32(ry)) ** 2
        )
        ramp = np.clip((1.0 - rr) / np.float32(0.38), 0.0, 1.0)
        cov = ramp * ramp * (3.0 - 2.0 * ramp)
        if not np.any(cov > 0.0):
            info["reason"] = "empty_mask"
            eyes_meta[side_name] = info
            continue

        c1u = c_u
        c1v = mid + k * (c_v - mid)
        if gaze_applied:
            p1u, p1v = _invert_gaze_field(
                u,
                v,
                du=du_eff,
                dv=dv_eff,
                c1u=c1u,
                c1v=c1v,
                Ru=Ru,
                Rv=Rv,
            )
        else:
            p1u, p1v = u, v
        u_src = p1u
        v_src = _map_aperture(p1v, mid, height, k, 0.0, ry, inverse=True)
        src_x = (
            np.float32(p0[0])
            + u_src * np.float32(ux)
            + v_src * np.float32(vx)
        ).astype(np.float32)
        src_y = (
            np.float32(p0[1])
            + u_src * np.float32(uy)
            + v_src * np.float32(vy)
        ).astype(np.float32)
        if not (np.isfinite(src_x).all() and np.isfinite(src_y).all()):
            info["reason"] = "non_finite_warp"
            eyes_meta[side_name] = info
            continue

        warped = cv2.remap(
            img,
            src_x,
            src_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        orig_roi = np.ascontiguousarray(img[y0:y1, x0:x1])
        inv_cov = (1.0 - cov).astype(np.float32, copy=False)
        blended = cv2.blendLinear(warped, orig_roi, cov, inv_cov)
        if out is None:
            out = img.copy()
        out[y0:y1, x0:x1] = blended
        gaze_count += int(gaze_applied)
        if mask_full is not None:
            mask_view = mask_full[y0:y1, x0:x1]
            np.maximum(mask_view, cov, out=mask_view)
            offsets[side_name] = {
                "roi": (x0, y0, x1, y1),
                "dx": src_x - grid_x,
                "dy": src_y - grid_y,
            }
        if moved is not None:
            # Apply the forward counterpart of the inverse pixel sampler above.
            rel = moved - p0
            pu = rel[:, 0] * ux + rel[:, 1] * uy
            pv = rel[:, 0] * vx + rel[:, 1] * vy
            lid_v = _map_aperture(pv, mid, height, k, 0.0, ry, inverse=False)
            rho2 = ((pu - c1u) / Ru) ** 2 + ((lid_v - c1v) / Rv) ** 2
            gaze_weight = np.maximum(0.0, 1.0 - rho2) ** 2
            delta = (lid_v - pv)[:, None] * (vx, vy)
            delta += gaze_weight[:, None] * (applied_global_x, applied_global_y)
            iris = IRIS_CENTERS[side]
            moved = _move_visible_points(
                moved, delta, cov, x0, y0, (*EYE_CONTOURS[side], *range(iris, iris + 5)),
            )
        fwd_lower = float(lid_min * max(0.0, 1.0 - allowed_mag * g_max))
        fwd_upper = float(lid_max * (1.0 + allowed_mag * g_max))
        inv_lower = 1.0 / fwd_upper if fwd_upper > 1e-6 else 0.0
        # Both forward and inverse remap stay strictly monotone (>0.15).
        assert fwd_lower > 0.15 and inv_lower > 0.15
        info.update(
            {
                "applied": True,
                "reason": "eyelid_gaze_3d",
                "roi": (x0, y0, x1, y1),
                "mask_peak": round(float(cov.max()), 4),
                "jacobian_floor": round(jf, 4),
                "forward_determinant_lower_bound": round(fwd_lower, 4),
                "inverse_determinant_lower_bound": round(inv_lower, 4),
                "jacobian_min": round(min(fwd_lower, inv_lower), 4),
                "jacobian_max": round(fwd_upper, 4),
            }
        )
        eyes_meta[side_name] = info

    applied_any = any(bool(item.get("applied")) for item in eyes_meta.values())
    if not applied_any:
        reason = "no_op"
        for item in eyes_meta.values():
            if item.get("reason") not in ("ok", "no_change"):
                reason = str(item.get("reason"))
                break
        return face_bgr, {
            "applied": False,
            "reason": reason,
            "mode": "zero_cutout_organ_3d",
            "offsets": offsets if include_maps else None,
            "mask": mask_full,
            "eyes": eyes_meta,
            "gaze_filtered": filtered.astype(np.float32).copy(),
            "gaze_gated": gated_flags,
            "gaze_count": 0,
            "min_jacobian": None,
            "cutout_ratio": 0.0,
        }
    assert out is not None
    jac_mins = [
        float(item["jacobian_min"])
        for item in eyes_meta.values()
        if item.get("applied") and item.get("jacobian_min") is not None
    ]
    return out, {
        "applied": True,
        "reason": "eyelid_gaze_3d",
        "mode": "zero_cutout_organ_3d",
        "output_landmarks": moved,
        "offsets": offsets if include_maps else None,
        "mask": mask_full,
        "eyes": eyes_meta,
        "gaze_filtered": filtered.astype(np.float32).copy(),
        "gaze_gated": gated_flags,
        "gaze_count": gaze_count,
        "min_jacobian": min(jac_mins) if jac_mins else None,
        "cutout_ratio": 0.0,
    }


def _sync_mouth_direct(
    face_bgr: np.ndarray,
    target_geo: dict[str, Any],
    source_geo: dict[str, Any],
    *,
    target_pts: np.ndarray | None,
    source_pts: np.ndarray,
    mar_target: float,
    mar_swapped: float,
    mar_thresh: float,
    warp_alpha: float,
    zero_cutout_mode: bool,
    cavity_shading: bool,
    inner_cavity_threshold: float,
    inner_cavity_erode_px: float,
    min_mouth_slope: float,
    max_mouth_slope: float,
    include_maps: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    mar_diff = abs(mar_swapped - mar_target)
    base_meta: dict[str, Any] = {
        "mode": "zero_cutout_3d" if zero_cutout_mode else "direct_landmarks_monotone",
        "zero_cutout_mode": bool(zero_cutout_mode),
        "cutout_ratio": 0.0,
        "landmark_layout": str(target_geo["layout"]),
        "source_layout": str(source_geo["layout"]),
        "mar_target": round(float(mar_target), 4),
        "mar_swapped": round(float(mar_swapped), 4),
        "mar_diff": round(float(mar_diff), 4),
    }
    if mar_diff <= float(mar_thresh):
        return face_bgr, {
            "applied": False,
            "reason": "below_mar_gate",
            **base_meta,
        }
    frame = source_geo["frame"]
    width = float(frame["width"])
    height = float(frame["height"])
    if width < 3.0 or height < 0.2:
        return face_bgr, {"applied": False, "reason": "invalid_source_mouth", **base_meta}

    alpha = float(np.clip(warp_alpha, 0.0, 1.0))
    min_slope = max(0.02, float(min_mouth_slope))
    max_slope = max(float(max_mouth_slope), min_slope)
    k_raw = float(mar_target) / max(float(mar_swapped), 1e-4)
    k_clamped = float(np.clip(k_raw, min_slope, max_slope))
    k_eff = float(k_clamped**alpha) if alpha < 1.0 else float(k_clamped)
    if not math.isfinite(k_eff) or k_eff <= 0.02:
        return face_bgr, {"applied": False, "reason": "invalid_scale", **base_meta}

    p0 = frame["p0"]
    ux, uy = frame["e_u"]
    vx, vy = frame["e_v"]
    mid = float(frame["mid"])
    # Optional 50%-blended vertical alignment toward the target mouth center.
    shift = 0.0
    if target_geo["frame"] is not None:
        tframe = target_geo["frame"]
        tc = tframe["p0"] + np.float32(tframe["u_center"]) * np.float32(tframe["e_u"]) + np.float32(
            tframe["mid"]
        ) * np.float32(tframe["e_v"])
        rel_tc = tc - p0
        tv = float(rel_tc[0] * vx + rel_tc[1] * vy)
        shift = 0.5 * alpha * (tv - mid)
        shift = float(np.clip(shift, -0.25 * height, 0.25 * height))

    outer_frame = source_geo.get("outer_frame") or frame
    outer_width = float(outer_frame["width"])
    outer_height = float(outer_frame["height"])
    mouth_cx = float(
        outer_frame["p0"][0]
        + float(outer_frame["u_center"]) * outer_frame["e_u"][0]
        + float(outer_frame["mid"]) * outer_frame["e_v"][0]
    )
    mouth_cy = float(
        outer_frame["p0"][1]
        + float(outer_frame["u_center"]) * outer_frame["e_u"][1]
        + float(outer_frame["mid"]) * outer_frame["e_v"][1]
    )
    rx = max(10.0, 0.80 * outer_width)
    ry = max(8.0, 1.05 * outer_height, 0.42 * outer_width)
    h_img, w_img = int(face_bgr.shape[0]), int(face_bgr.shape[1])
    pad = math.ceil(max(rx, ry) * 0.55) + 2
    x0 = max(0, math.floor(mouth_cx - rx) - pad)
    x1 = min(w_img, math.ceil(mouth_cx + rx) + pad + 1)
    y0 = max(0, math.floor(mouth_cy - ry) - pad)
    y1 = min(h_img, math.ceil(mouth_cy + ry) + pad + 1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return face_bgr, {"applied": False, "reason": "mouth_roi_invalid", **base_meta}

    xs = np.arange(x0, x1, dtype=np.float32)
    ys = np.arange(y0, y1, dtype=np.float32)
    grid_x = xs[None, :]
    grid_y = ys[:, None]
    relx = grid_x - np.float32(p0[0])
    rely = grid_y - np.float32(p0[1])
    u = relx * np.float32(ux) + rely * np.float32(uy)
    v = relx * np.float32(vx) + rely * np.float32(vy)
    support = max(0.8 * outer_height, 0.32 * outer_width)
    v_src = _map_aperture(v, mid, height, k_eff, shift, support, inverse=True)
    u_src = u
    src_x = (
        np.float32(p0[0]) + u_src * np.float32(ux) + v_src * np.float32(vx)
    ).astype(np.float32)
    src_y = (
        np.float32(p0[1]) + u_src * np.float32(uy) + v_src * np.float32(vy)
    ).astype(np.float32)
    # Forward-map the source inner-lip contour to the destination cavity outline.
    inner = source_geo["inner"]
    rel_in = inner - p0
    in_u = rel_in[:, 0] * ux + rel_in[:, 1] * uy
    in_v = rel_in[:, 0] * vx + rel_in[:, 1] * vy
    out_v = mid + shift + k_eff * (in_v - mid)
    dst_inner = np.empty_like(inner, dtype=np.float32)
    dst_inner[:, 0] = p0[0] + in_u * ux + out_v * vx
    dst_inner[:, 1] = p0[1] + in_u * uy + out_v * vy

    cavity_color = np.array([34.0, 30.0, 38.0], dtype=np.float32)  # BGR
    leakage_close = mar_target <= 0.06 and mar_swapped > mar_target + max(
        mar_thresh, 0.06
    )
    open_target = mar_target > float(inner_cavity_threshold)
    # Full closure still suppresses residual white streaks. When speaking,
    # keep the dark cavity behind the teeth instead of tinting the entire row.
    closing = leakage_close and not open_target
    strength = 0.82 if closing else 0.38

    def shade(region: np.ndarray, support: np.ndarray) -> np.ndarray:
        mix = support * np.float32(strength)
        if not closing:
            mix *= 1.0 - 0.85 * enamel_weight(region)
        return region + (cavity_color - region) * mix[..., None]

    cavity_mask: np.ndarray | None = None
    cavity_applied = False
    cavity_strength = 0.0
    prewarp_patch = post_patch = None
    if cavity_shading and (open_target or leakage_close):
        post_patch = _eroded_inner_patch(
            (h_img, w_img),
            dst_inner,
            erode_px=inner_cavity_erode_px,
            feather=1.25,
        )
        if post_patch is None:
            # A closed mouth can compress the inner cavity below 2 px thickness:
            # shade strictly inside the *source* eroded inner contour before the
            # monotone remap so no white teeth streak survives the squeeze.
            prewarp_patch = _eroded_inner_patch(
                (h_img, w_img),
                inner,
                erode_px=inner_cavity_erode_px,
                feather=1.25,
            )

    remap_source = face_bgr
    if prewarp_patch is not None:
        remap_source = face_bgr.copy()
        rows, cols, m_pre = prewarp_patch
        reg_pre = face_bgr[rows, cols].astype(np.float32)
        shaded_pre = shade(reg_pre, m_pre)
        shaded_pre_u8 = np.clip(np.rint(shaded_pre), 0.0, 255.0).astype(np.uint8)
        region_u8 = remap_source[rows, cols]
        changed_pre = m_pre > 0.0
        region_u8[changed_pre] = shaded_pre_u8[changed_pre]

    warped = cv2.remap(
        remap_source,
        src_x,
        src_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # Smooth mouth-only composition mask (same spirit as legacy 68 helper).
    rel_mx = grid_x - np.float32(mouth_cx)
    rel_my = grid_y - np.float32(mouth_cy)
    er = np.sqrt((rel_mx / np.float32(rx)) ** 2 + (rel_my / np.float32(ry)) ** 2)
    ramp = np.clip((1.0 - er) / np.float32(0.30), 0.0, 1.0)
    mask = ramp * ramp * (3.0 - 2.0 * ramp)
    if target_pts is not None:
        nose_map = {"68": 33, "106": 86, "478": 4}
        nose_idx = nose_map.get(str(target_geo["layout"]), 33)
        if target_pts.shape[0] > nose_idx:
            nose_y = float(target_pts[nose_idx, 1])
            if math.isfinite(nose_y) and 0.0 < nose_y < mouth_cy:
                mask = mask.copy()
                mask[ys < np.float32(nose_y), :] = 0.0
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.5, 0.10 * outer_width))
    peak = float(mask.max())
    if peak > 1e-4:
        mask = np.clip(mask / peak, 0.0, 1.0).astype(np.float32)
    else:
        return face_bgr, {"applied": False, "reason": "empty_mouth_mask", **base_meta}

    orig_roi = face_bgr[y0:y1, x0:x1].astype(np.float32)
    a = mask[..., None]
    blended = warped.astype(np.float32) * a + orig_roi * (1.0 - a)
    out = face_bgr.copy()
    out[y0:y1, x0:x1] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)

    if post_patch is not None:
        rows, cols, m_loc = post_patch
        if include_maps:
            cavity_mask = np.zeros((h_img, w_img), dtype=np.float32)
            cavity_mask[rows, cols] = m_loc
        region = out[rows, cols].astype(np.float32)
        shaded = shade(region, m_loc)
        out_reg = out[rows, cols]
        changed = m_loc > 0.0
        shaded_u8 = np.clip(np.rint(shaded), 0.0, 255.0).astype(np.uint8)
        out_reg[changed] = shaded_u8[changed]
        cavity_applied = True
        cavity_strength = float(strength)
    elif prewarp_patch is not None:
        # Report the destination-space support actually shaded through remap.
        rows, cols, m_pre = prewarp_patch
        prewarp_mask = np.zeros((h_img, w_img), dtype=np.float32)
        prewarp_mask[rows, cols] = m_pre
        warped_cavity = cv2.remap(
            prewarp_mask,
            src_x,
            src_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        warped_cavity = np.clip(warped_cavity, 0.0, 1.0).astype(np.float32)
        if np.any(warped_cavity > 0.0):
            if include_maps:
                cavity_mask = np.zeros((h_img, w_img), dtype=np.float32)
                cavity_mask[y0:y1, x0:x1] = warped_cavity * mask
            cavity_applied = True
            cavity_strength = float(strength)

    after = _contour_metrics(dst_inner)
    mar_after = float(after["ratio"]) if after else mar_swapped
    forward_v = (source_pts - p0) @ np.float32([vx, vy])
    displacement = _map_aperture(
        forward_v, mid, height, k_eff, shift, support, inverse=False,
    ) - forward_v
    moved = _move_visible_points(
        source_pts, displacement[:, None] * (vx, vy), mask, x0, y0,
        (*OUTER_LIP_CONTOUR, *INNER_LIP_CONTOUR),
    )
    return out, {
        "applied": True,
        "reason": "mar_gated_mouth_monotone",
        "output_landmarks": moved,
        **base_meta,
        "mar_after": round(float(mar_after), 4),
        "lid_scale": round(float(k_eff), 5),
        "warp_alpha": round(alpha, 4),
        "warp_jacobian_min": round(_aperture_slopes(height, k_eff, shift, support)[0], 5),
        "coverage_mask": mask if include_maps else None,
        "coverage_roi": (x0, y0, x1, y1),
        "inner_contour_dst": dst_inner,
        "inner_cavity_mask": cavity_mask,
        "inner_cavity_applied": bool(cavity_applied),
        "inner_cavity_strength": round(cavity_strength, 4),
        "inner_cavity_erode_px": round(float(inner_cavity_erode_px), 3),
        "inner_cavity_threshold": round(float(inner_cavity_threshold), 4),
        "offsets": {
            "roi": (x0, y0, x1, y1),
            "dx": src_x - grid_x,
            "dy": src_y - grid_y,
        } if include_maps else None,
    }


def sync_mouth_expression_gated(
    face_bgr: np.ndarray,
    aligned_target: np.ndarray,
    pts68_target_crop: np.ndarray | None,
    *,
    mar_thresh: float | None = None,
    warp_alpha: float = 0.90,
    pts68_swapped_crop: np.ndarray | None = None,
    target_landmarks: np.ndarray | None = None,
    swapped_landmarks: np.ndarray | None = None,
    zero_cutout_mode: bool = False,
    cavity_shading: bool | None = None,
    inner_cavity_threshold: float = 0.12,
    inner_cavity_erode_px: float = 2.0,
    min_mouth_slope: float = 0.05,
    max_mouth_slope: float = 2.2,
    include_maps: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Đồng bộ khẩu hình miệng theo từng khung khi ``|MAR_swapped - MAR_target| > mar_thresh``.

    - Nhánh trực tiếp cho phép bỏ bản đồ chẩn đoán bằng ``include_maps=False``.
      Phép biến đổi và mốc đầu ra giữ nguyên.
    - Legacy (mặc định, 68 mốc iBUG): TPS cục bộ dịch 20 mốc miệng ``48:68``,
      neo cứng 48 mốc trên ``0:48``, hoà trong ROI miệng mượt — giữ nguyên hành vi
      và đầu ra cũ từng bit.
    - Mở rộng trực tiếp: nhận thẳng mốc 68/106/478 (qua ``pts68_*`` hoặc
      ``target_landmarks`` / ``swapped_landmarks``) mà **không chạy lại 2DFAN-4**.
      Nhánh này dùng phép co/giãn trục pháp tuyến miệng đơn điệu (det > 0, không
      gập lưới) và chỉ pha tối khoang miệng trong ``INNER_LIP_CONTOUR`` đã co
      biên ``inner_cavity_erode_px`` (mặc định 2 px), tuyệt đối không chạm bờ
      môi ngoài.
    - ``mar_thresh=None`` giữ ngưỡng cũ ``0.08`` cho legacy 68 mốc và dùng ngưỡng
      siết ``DEFAULT_MAR_GATE_TIGHT = 0.025`` cho chế độ zero-cutout / mốc trực tiếp.
    """
    raw_target = target_landmarks if target_landmarks is not None else pts68_target_crop
    raw_swapped = swapped_landmarks if swapped_landmarks is not None else pts68_swapped_crop
    if raw_target is None:
        return face_bgr, {"applied": False, "reason": "no_target_pts68"}
    pts_t = _coerce_landmarks(raw_target)
    target_geo = _extract_mouth_geometry(pts_t) if pts_t is not None else None
    if target_geo is None:
        return face_bgr, {"applied": False, "reason": "invalid_target_pts68"}

    if raw_swapped is not None:
        pts_s = _coerce_landmarks(raw_swapped)
        source_geo = _extract_mouth_geometry(pts_s) if pts_s is not None else None
        if source_geo is None:
            return face_bgr, {"applied": False, "reason": "no_swapped_pts68"}
    else:
        detected = _landmarks_68_in_crop(face_bgr)
        pts_s = _coerce_landmarks(detected)
        source_geo = _extract_mouth_geometry(pts_s) if pts_s is not None else None
        if source_geo is None:
            return face_bgr, {"applied": False, "reason": "no_swapped_pts68"}
    assert pts_s is not None and pts_t is not None

    if mar_thresh is None:
        thresh_val = (
            DEFAULT_MAR_GATE_TIGHT
            if (zero_cutout_mode or target_geo["layout"] != "68" or source_geo["layout"] != "68")
            else DEFAULT_MAR_GATE
        )
    else:
        thresh_val = float(mar_thresh)

    use_legacy = (
        not zero_cutout_mode
        and not bool(cavity_shading)
        and target_geo["layout"] == "68"
        and source_geo["layout"] == "68"
        and pts_t.shape[0] == 68
        and pts_s.shape[0] == 68
    )
    if not use_legacy:
        apply_cavity = (
            bool(cavity_shading)
            if cavity_shading is not None
            else bool(
                zero_cutout_mode
                or target_geo["layout"] != "68"
                or source_geo["layout"] != "68"
            )
        )
        return _sync_mouth_direct(
            face_bgr,
            target_geo,
            source_geo,
            target_pts=pts_t,
            source_pts=pts_s,
            mar_target=float(target_geo["mar"]),
            mar_swapped=float(source_geo["mar"]),
            mar_thresh=thresh_val,
            warp_alpha=warp_alpha,
            zero_cutout_mode=zero_cutout_mode,
            cavity_shading=apply_cavity,
            inner_cavity_threshold=inner_cavity_threshold,
            inner_cavity_erode_px=inner_cavity_erode_px,
            min_mouth_slope=min_mouth_slope,
            max_mouth_slope=max_mouth_slope,
            include_maps=include_maps,
        )

    mar_t = compute_mar_68(pts_t)
    mar_s = compute_mar_68(pts_s)
    mar_diff = abs(mar_s - mar_t)
    legacy_meta = {
        "mode": "legacy_68_tps",
        "zero_cutout_mode": False,
        "cutout_ratio": 0.0,
        "landmark_layout": "68",
    }
    if mar_diff <= float(thresh_val):
        return face_bgr, {
            "applied": False,
            "reason": "below_mar_gate",
            "mar_target": round(mar_t, 4),
            "mar_swapped": round(mar_s, 4),
            "mar_diff": round(mar_diff, 4),
            **legacy_meta,
        }

    # Neo cứng toàn bộ 48 mốc ngoài miệng (0..47), chỉ dịch 20 mốc miệng (48..67)
    # theo vector khẩu hình đích (giữ nguyên tâm miệng của swapped để không trượt ngang).
    dst68 = pts_s.copy()
    center_s = pts_s[48:68].mean(axis=0)
    center_t = pts_t[48:68].mean(axis=0)
    # Cho phép cả căn chỉnh hình dạng mở/đóng (tương đối theo tâm) + 50% dịch tâm miệng
    rel_t = pts_t[48:68] - center_t
    rel_s = pts_s[48:68] - center_s
    a = float(np.clip(warp_alpha, 0.0, 1.0))
    new_center = center_s + (0.5 * a) * (center_t - center_s)
    dst68[48:68] = new_center + rel_s + a * (rel_t - rel_s)

    warped = _tps_warp_crop(face_bgr, pts_s, dst68, grid_step=6, reg=6.0)
    h, w = face_bgr.shape[:2]
    mouth_mask = _mouth_only_mask_from_pts68((h, w), dst68)

    # Nếu target khép chặt (MAR < 0.07) trong khi swapped từng hở răng (MAR > mar_t + mar_thresh),
    # làm dịu nhẹ khe sáng răng dọc đường khe môi (mốc 60..67) bằng cách kéo L-channel
    # khe môi về gần đường khe môi của aligned_target để không còn vệt trắng răng.
    if mar_t < 0.07 and mar_s > mar_t + float(thresh_val):
        slit = np.zeros((h, w), dtype=np.float32)
        lip_line = np.round(dst68[60:68]).astype(np.int32)
        cv2.fillPoly(slit, [lip_line], 1.0)
        slit = cv2.GaussianBlur(slit, (0, 0), max(1.5, 0.04 * float(w)))
        slit_peak = float(slit.max())
        if slit_peak > 1e-4:
            slit = np.clip(slit / slit_peak, 0.0, 1.0) * 0.55
            warped = cv2.blendLinear(aligned_target, warped, slit, 1.0 - slit)

    out = cv2.blendLinear(warped, face_bgr, mouth_mask, 1.0 - mouth_mask)
    pts_after = _landmarks_68_in_crop(out) if raw_swapped is None else dst68
    mar_after = compute_mar_68(pts_after) if pts_after is not None else mar_s
    return out, {
        "applied": True,
        "reason": "mar_gated_mouth_tps",
        "mar_target": round(mar_t, 4),
        "mar_swapped": round(mar_s, 4),
        "mar_after": round(mar_after, 4),
        "mar_diff": round(mar_diff, 4),
        **legacy_meta,
    }


def _safe_finite_float(val: float) -> float:
    return float(val) if math.isfinite(val) else 0.0


__all__ = [
    "DEFAULT_DONOR_MAR_THRESH",
    "DEFAULT_IRIS_CONFIDENCE_THRESHOLD",
    "DEFAULT_MAR_GATE",
    "DEFAULT_MAR_GATE_TIGHT",
    "compute_ear_68",
    "compute_mar_68",
    "liveportrait_neutralizer_available",
    "neutralize_donor_mouth_liveportrait",
    "sync_eyelid_and_gaze_3d",
    "sync_mouth_expression_gated",
]
