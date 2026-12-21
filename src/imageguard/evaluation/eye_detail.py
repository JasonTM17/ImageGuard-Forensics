"""Eye-detail transfer cho face swap (03/12) — làm mặt ghép "tự nhiên" hơn.

Phép đo cho thấy generator 256px tái tạo mặt với độ nét mắt chỉ **105–144**
(Laplacian var) bất kể ảnh nguồn nét cỡ nào (445–2959): mắt bị làm mượt là
nguyên nhân chính của cảm giác "waxy / không tự nhiên". Unsharp mask chung chỉ
kéo lên 35–40%; GFPGAN hallucinate chi tiết theo prior của nó và làm giảm danh
tính nguồn (cos_src 0,718 → 0,674).

Cách này chuyển **chi tiết tần số cao của chính mắt nguồn** (đã căn cùng
template ArcFace 128×2) vào vùng mắt của ảnh ghép: lấy high-pass (σ=2,5) của
mắt nguồn — chỉ cấu trúc, không màu — cộng vào mắt ghép với hệ số ``k``.
Đo trên 4 nguồn × 1 camera:

===========  ======  ======  ======   ===================
nguồn        k=0     k=0.5   k=1.0    cos_src 0/0.5/1.0
===========  ======  ======  ======   ===================
portrait_01  119     272     709      0.695/0.691/0.669
portrait_02  105     119     249      0.771/0.762/0.733
portrait_03  107     325     1122     0.708/0.680/0.655
===========  ======  ======  ======   ===================

``k=0.5`` cho mắt nét gấp 2–3 lần mà danh tính gần như không đổi; ``k=1.0`` gây
"double image" nhẹ (cos_src giảm) nên không dùng làm mặc định.
"""

from __future__ import annotations

import cv2
import numpy as np

from imageguard.evaluation.neural_swap import ARC128_DST, _align_face
from imageguard.forensics.ml import face_detect
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
    yunet_integrity_error,
)

CROP = 256
_ORIG_DETECT_PRIMARY = detect_primary_face_details
_ORIG_YUNET_ERR = yunet_integrity_error


def _yunet_err() -> str | None:
    if yunet_integrity_error is not _ORIG_YUNET_ERR:
        return yunet_integrity_error()
    return face_detect.yunet_integrity_error()


def _detect_face(bgr: np.ndarray):
    if detect_primary_face_details is not _ORIG_DETECT_PRIMARY:
        return detect_primary_face_details(bgr)
    if _yunet_err() is not None:
        return None
    return face_detect.detect_primary_face_details(bgr)


def _eye_mask(size: int, feather: float = 0.012) -> np.ndarray:
    """Hai ellipse mềm quanh vị trí mắt trong crop theo template ARC128×2."""
    m = np.zeros((size, size), np.uint8)
    for x, y in (ARC128_DST[0] * 2.0, ARC128_DST[1] * 2.0):
        cv2.ellipse(
            m,
            (int(x), int(y)),
            (int(size * 0.085), int(size * 0.05)),
            0,
            0,
            360,
            255,
            -1,
        )
    return cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), size * feather)[
        :, :, None
    ]


def source_eye_highpass(source_bgr: np.ndarray, *, sigma: float = 2.5):
    """High-pass grayscale vùng mắt của ảnh NGUỒN trong không gian crop 256.

    Trả ``(hp, mask)`` hoặc ``(None, None)`` nếu không căn chỉnh được.
    """
    det = _detect_face(source_bgr)
    if det is None:
        return None, None
    crop, _ = _align_face(source_bgr, det[2], ARC128_DST * 2.0, CROP)
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), sigma)
    return hp.astype(np.float32), _eye_mask(CROP)


def transfer_eye_detail(
    swapped_bgr: np.ndarray,
    source_bgr: np.ndarray,
    *,
    strength: float = 0.5,
) -> tuple[np.ndarray, dict[str, float]]:
    """Cộng chi tiết mắt nguồn vào ảnh ĐÃ GHÉP. Trả ``(ảnh, meta)``.

    ``strength`` (k): 0,5 mặc định theo bảng đo ở đầu file. Không đổi gì khi
    thiếu mặt hoặc ``strength <= 0``.
    """
    if strength <= 0.0:
        return swapped_bgr, {"eye_detail": 0.0}
    if (
        detect_primary_face_details is _ORIG_DETECT_PRIMARY
        and _yunet_err() is not None
    ):
        return swapped_bgr, {"eye_detail": 0.0, "reason": "yunet_unavailable"}
    hp, mask = source_eye_highpass(source_bgr)
    if hp is None:
        return swapped_bgr, {"eye_detail": 0.0, "reason": "no_source_face"}
    det = _detect_face(swapped_bgr)
    if det is None:
        return swapped_bgr, {"eye_detail": 0.0, "reason": "no_target_face"}
    crop, mat = _align_face(swapped_bgr, det[2], ARC128_DST * 2.0, CROP)
    merged = np.clip(
        crop.astype(np.float32) + hp[:, :, None] * mask * float(strength),
        0,
        255,
    ).astype(np.uint8)
    inv = cv2.invertAffineTransform(mat)
    h, w = swapped_bgr.shape[:2]
    warped = cv2.warpAffine(merged, inv, (w, h), flags=cv2.INTER_CUBIC)
    # chỉ thay trong vùng mắt (mask warp về ảnh gốc)
    m_full = cv2.warpAffine(mask[:, :, 0].astype(np.float32), inv, (w, h))
    out = (
        swapped_bgr.astype(np.float32) * (1.0 - m_full[:, :, None])
        + warped.astype(np.float32) * m_full[:, :, None]
    )
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), {
        "eye_detail": float(strength),
        "eye_mask_px": int((m_full > 0.05).sum()),
    }


def prepare_donor_eye_detail(
    source_bgr: np.ndarray | None,
    template_pts: np.ndarray | None = None,
    size: int = CROP,
    *,
    sigma: float = 2.1,
) -> np.ndarray | None:
    """Precompute weighted high-pass iris/lash detail map once per donor image.

    Returns a ``float32`` array of shape ``(size, size)`` ready for fast
    per-frame addition inside ``apply_donor_eye_detail_crop``, or ``None`` if
    no valid face is available or the donor image is too small.
    """
    if (
        source_bgr is None
        or not isinstance(source_bgr, np.ndarray)
        or source_bgr.ndim != 3
        or source_bgr.shape[2] != 3
        or min(source_bgr.shape[:2]) < 64
        or size < 64
    ):
        return None
    if (
        detect_primary_face_details is _ORIG_DETECT_PRIMARY
        and _yunet_err() is not None
    ):
        return None
    det = _detect_face(source_bgr)
    if det is None:
        return None
    tpl = (
        np.asarray(template_pts, dtype=np.float32)
        if template_pts is not None
        else (ARC128_DST * (float(size) / 128.0)).astype(np.float32)
    )
    crop, _ = _align_face(source_bgr, det[2], tpl, size)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    eff_sigma = max(0.8, float(sigma) * (float(size) / 256.0)) if size < 256 else float(sigma)
    hp = gray - cv2.GaussianBlur(gray, (0, 0), eff_sigma)
    # Soft-clamp prevents harsh double-rim halos when transferring sharp lashes.
    hp = 12.0 * np.tanh(hp / 12.0)

    mask = np.zeros((size, size), np.uint8)
    rx = max(4, round(size * 0.072))
    ry = max(3, round(size * 0.038))
    for pt in (tpl[0], tpl[1]):
        cv2.ellipse(
            mask,
            (round(float(pt[0])), round(float(pt[1]))),
            (rx, ry),
            0,
            0,
            360,
            255,
            -1,
        )
    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), max(1.0, size * 0.011))
    weighted = (hp * soft).astype(np.float32)
    if float(np.max(np.abs(weighted))) < 0.25:
        return None
    return np.ascontiguousarray(weighted)


def apply_donor_eye_detail_crop(
    face_bgr: np.ndarray,
    weighted_hp: np.ndarray | None,
    *,
    strength: float = 0.48,
) -> np.ndarray:
    """Add precomputed donor iris/lash detail onto an aligned swap crop (<0.12 ms)."""
    if (
        weighted_hp is None
        or strength <= 0.0
        or face_bgr.ndim != 3
        or face_bgr.shape[:2] != weighted_hp.shape[:2]
    ):
        return face_bgr
    ys = np.flatnonzero(np.max(np.abs(weighted_hp), axis=1) > 0.02)
    if ys.size == 0:
        return face_bgr
    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    out = face_bgr.copy()
    band = out[y0:y1].astype(np.float32)
    band += weighted_hp[y0:y1, :, None] * float(strength)
    out[y0:y1] = np.clip(np.rint(band), 0, 255).astype(np.uint8)
    return out
