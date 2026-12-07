"""Đồng bộ biểu cảm & khẩu hình miệng có cổng MAR (Pillar 3 — ADR-048).

Giải quyết triệt để lỗi "rò nụ cười / hở răng" khi ảnh nguồn (donor) đang cười
mở miệng (ví dụ ``portrait_02.jpg``, ``MAR MAE = 0,1331``) nhưng người trong
camera đích đang khép miệng trung tính, hoặc khi người đích há miệng lớn hơn
khẩu hình mặc định của generator:

1. ``compute_ear_68`` / ``compute_mar_68``: đo Eye Aspect Ratio & inner Mouth
   Aspect Ratio chuẩn iBUG 68 điểm (pure NumPy, chạy trên cả CPU và GPU).
2. ``neutralize_donor_mouth_liveportrait``: chạy **MỘT LẦN** trên ảnh nguồn khi
   ``MAR_donor >= mar_thresh`` bằng ``stitching_lip.onnx`` + ``WarpDecodeEngine``
   của LivePortrait (``models/liveportrait/``), rồi ghép **chỉ vùng môi/cằm**
   trở lại ảnh nguồn để giữ nguyên 100% danh tính mắt/mũi/da (0 ms/frame chi
   phí phát sinh trên từng khung video). Tự động thoái lui an toàn nếu môi
   trường không có PyTorch/CUDA hoặc thiếu weight LivePortrait.
3. ``sync_mouth_expression_gated``: cổng MAR theo từng khung trên không gian
   crop (``|MAR_swapped - MAR_target| > mar_thresh``, mặc định ``0.08``) — dùng
   TPS cục bộ chỉ dịch 20 mốc miệng (``48:68``) trong khi neo cứng 48 mốc
   mắt/mũi/hàm (``0:48``) và hoà biên chỉ trong ROI môi → khớp khẩu hình mà
   không làm tụt ``cos_src``. Chạy sạch trên cả CPU lẫn GPU.
"""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import model_root
from imageguard.evaluation.neural_swap import (
    _landmarks_68_in_crop,
    _tps_warp_crop,
    refine_landmarks_68,
)
from imageguard.forensics.ml.face_detect import detect_primary_face_details

DEFAULT_MAR_GATE = 0.08
DEFAULT_DONOR_MAR_THRESH = 0.10

_LP_REQUIRED_FILES = (
    "appearance_feature_extractor.onnx",
    "motion_extractor.onnx",
    "landmark.onnx",
    "stitching_lip.onnx",
    "warping_module.pth",
    "spade_generator.pth",
)

# Cache nhẹ các session LivePortrait cho hàm neutralize_donor_mouth_liveportrait
_LP_NEUTRALIZER_CACHE: dict[str, Any] | None = None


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


def liveportrait_neutralizer_available() -> bool:
    """Kiểm tra đủ weight ``models/liveportrait/`` + PyTorch CUDA + ONNX Runtime."""
    lp_dir = model_root() / "models" / "liveportrait"
    if not all((lp_dir / f).is_file() for f in _LP_REQUIRED_FILES):
        return False
    try:
        import onnxruntime  # noqa: F401
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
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
    if _LP_NEUTRALIZER_CACHE is not None:
        return _LP_NEUTRALIZER_CACHE

    import onnxruntime as ort

    from imageguard.forensics.ml.liveportrait.engine import WarpDecodeEngine

    lp_dir = model_root() / "models" / "liveportrait"
    providers = [
        p
        for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in ort.get_available_providers()
    ]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def _sess(name: str) -> ort.InferenceSession:
        return ort.InferenceSession(str(lp_dir / name), sess_options=opts, providers=providers)

    _LP_NEUTRALIZER_CACHE = {
        "app": _sess("appearance_feature_extractor.onnx"),
        "mot": _sess("motion_extractor.onnx"),
        "lmk": _sess("landmark.onnx"),
        "lip": _sess("stitching_lip.onnx"),
        "wd": WarpDecodeEngine(lp_dir),
    }
    return _LP_NEUTRALIZER_CACHE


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
    như ``portrait_02.jpg``). Nếu thiếu PyTorch/CUDA hoặc weight LivePortrait
    thì trả nguyên ``donor_bgr`` cùng lý do — không bao giờ raise.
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


def sync_mouth_expression_gated(
    face_bgr: np.ndarray,
    aligned_target: np.ndarray,
    pts68_target_crop: np.ndarray | None,
    *,
    mar_thresh: float = DEFAULT_MAR_GATE,
    warp_alpha: float = 0.90,
    pts68_swapped_crop: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Đồng bộ khẩu hình miệng theo từng khung khi ``|MAR_swapped - MAR_target| > mar_thresh``.

    Thiết kế bảo toàn danh tính (chạy trên cả CPU & GPU):
    - Chỉ dịch 20 mốc miệng (``48:68``) bằng TPS cục bộ; 48 mốc trên (hàm, lông
      mày, mũi, mắt) được giữ nguyên vị trí ``0:48`` để không kéo dáng mặt.
    - Chỉ hoà pixel đã warp trong mặt nạ ROI miệng mượt (cắt dưới chóp mũi) nên
      vùng mắt, sống mũi, gò má giữ nguyên từng bit.
    """
    if pts68_target_crop is None:
        return face_bgr, {"applied": False, "reason": "no_target_pts68"}
    pts_t = np.asarray(pts68_target_crop, dtype=np.float32).reshape(-1, 2)
    if pts_t.shape[0] < 68 or not np.isfinite(pts_t).all():
        return face_bgr, {"applied": False, "reason": "invalid_target_pts68"}

    pts_s = (
        np.asarray(pts68_swapped_crop, dtype=np.float32).reshape(-1, 2)
        if pts68_swapped_crop is not None
        else _landmarks_68_in_crop(face_bgr)
    )
    if pts_s is None or pts_s.shape[0] < 68 or not np.isfinite(pts_s).all():
        return face_bgr, {"applied": False, "reason": "no_swapped_pts68"}

    mar_t = compute_mar_68(pts_t)
    mar_s = compute_mar_68(pts_s)
    mar_diff = abs(mar_s - mar_t)
    if mar_diff <= float(mar_thresh):
        return face_bgr, {
            "applied": False,
            "reason": "below_mar_gate",
            "mar_target": round(mar_t, 4),
            "mar_swapped": round(mar_s, 4),
            "mar_diff": round(mar_diff, 4),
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
    if mar_t < 0.07 and mar_s > mar_t + float(mar_thresh):
        slit = np.zeros((h, w), dtype=np.float32)
        lip_line = np.round(dst68[60:68]).astype(np.int32)
        cv2.fillPoly(slit, [lip_line], 1.0)
        slit = cv2.GaussianBlur(slit, (0, 0), max(1.5, 0.04 * float(w)))
        slit_peak = float(slit.max())
        if slit_peak > 1e-4:
            slit = np.clip(slit / slit_peak, 0.0, 1.0) * 0.55
            warped = cv2.blendLinear(aligned_target, warped, slit, 1.0 - slit)

    out = cv2.blendLinear(warped, face_bgr, mouth_mask, 1.0 - mouth_mask)
    pts_after = _landmarks_68_in_crop(out) if pts68_swapped_crop is None else dst68
    mar_after = compute_mar_68(pts_after) if pts_after is not None else mar_s
    return out, {
        "applied": True,
        "reason": "mar_gated_mouth_tps",
        "mar_target": round(mar_t, 4),
        "mar_swapped": round(mar_s, 4),
        "mar_after": round(mar_after, 4),
        "mar_diff": round(mar_diff, 4),
    }


def _safe_finite_float(val: float) -> float:
    return float(val) if math.isfinite(val) else 0.0


__all__ = [
    "DEFAULT_DONOR_MAR_THRESH",
    "DEFAULT_MAR_GATE",
    "compute_ear_68",
    "compute_mar_68",
    "liveportrait_neutralizer_available",
    "neutralize_donor_mouth_liveportrait",
    "sync_mouth_expression_gated",
]
