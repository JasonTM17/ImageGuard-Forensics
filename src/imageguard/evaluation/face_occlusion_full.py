"""Full-frame glasses occlusion for the face-swap demo (03/12).

``face_occlusion.glasses_frame_mask`` chỉ giữ pixel *tối* trong BiSeNet class 6
(``eye_g``), nên gọng sáng, tròng kính và phản chiếu vẫn bị mặt ghép thay thế —
đo trên hai capture có kính: vẫn hỏng 58–60% pixel vùng gọng khi
``preserve_glasses=True``.

Module này giữ **toàn bộ** class 6 (trừ hai ellipse mắt để mắt nguồn vẫn lộ qua
tròng), làm sạch hình thái và dán pixel gốc của ảnh đích lên vùng đó. Cùng phép
đo: hỏng giảm còn **16–19%** (phần còn lại là biên mask lệch vài pixel).

Thiếu BiSeNet / không có kính / không có mặt → trả ``None``; caller giữ swap
thường. Không phụ thuộc ONNX lúc import.
"""

from __future__ import annotations

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import FaceDetection
from imageguard.forensics.ml.face_detect import detect_primary_face_details


def full_glasses_frame_mask(
    target_bgr: np.ndarray,
    *,
    keep_eyes: bool = True,
    dilate_px: int = 2,
    face_detection: FaceDetection | None = None,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Mask uint8 0/255 của TOÀN BỘ vùng kính (BiSeNet class 6), trừ mắt.

    Trả ``(mask, bbox)`` hoặc ``None`` khi không có kính / thiếu model / lỗi.
    """
    if target_bgr.ndim != 3 or target_bgr.shape[2] != 3:
        return None
    try:
        det = face_detection if face_detection is not None else detect_primary_face_details(target_bgr)
        if det is None:
            return None
        bbox, _conf, pts = det
        from imageguard.evaluation.neural_swap import predict_bisenet_classes

        x, y, w, h = (int(v) for v in bbox)
        if w < 24 or h < 24:
            return None
        cls = predict_bisenet_classes(target_bgr[y : y + h, x : x + w])
        if cls.shape[:2] != (h, w):
            cls = cv2.resize(
                cls.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST
            )
        full = np.zeros(target_bgr.shape[:2], np.uint8)
        full[y : y + h, x : x + w] = (cls == 6).astype(np.uint8) * 255
        if int(np.count_nonzero(full)) < 200:
            return None

        if keep_eyes:
            from imageguard.evaluation.face_occlusion import _eye_ellipses

            eyes = _eye_ellipses(pts, full.shape, scale_x=0.22, scale_y=0.16)
            full = cv2.bitwise_and(full, cv2.bitwise_not(eyes))
        full = cv2.morphologyEx(full, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        full = cv2.morphologyEx(full, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if dilate_px > 0:
            k = 2 * int(dilate_px) + 1
            full = cv2.dilate(full, np.ones((k, k), np.uint8))
        full[:2, :] = 0
        full[-2:, :] = 0
        full[:, :2] = 0
        full[:, -2:] = 0
        frac = float(np.mean(full > 0))
        if frac < 0.0005 or frac > 0.12:
            return None
        return full, bbox
    except Exception:  # noqa: BLE001 - occlusion helper is optional, never break the swap
        return None


def apply_full_glasses_overlay(
    swapped_bgr: np.ndarray,
    target_bgr: np.ndarray,
    *,
    source_bgr: np.ndarray | None = None,
    face_detection: FaceDetection | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Dán pixel gọng/tròng kính GỐC của ảnh đích lên mặt đã ghép.

    ``source_bgr`` đeo kính (class 6 đủ lớn) → bỏ overlay để không chèn gọng
    đích lên gọng nguồn. Trả ``(ảnh, meta)`` với ``glasses_frame_preserved``.
    """
    meta: dict[str, object] = {
        "glasses_frame_preserved": False,
        "glasses_mode": "full_class6",
    }
    if source_bgr is not None:
        src = full_glasses_frame_mask(source_bgr, keep_eyes=False)
        if src is not None and float(np.mean(src[0] > 0)) >= 0.001:
            meta["glasses_overlay_skipped"] = "source_wears_glasses"
            return swapped_bgr, meta
    got = full_glasses_frame_mask(target_bgr, face_detection=face_detection)
    if got is None:
        return swapped_bgr, meta
    frame, _bbox = got
    soft = cv2.GaussianBlur(frame.astype(np.float32) / 255.0, (0, 0), 1.0)[:, :, None]
    out = (
        swapped_bgr.astype(np.float32) * (1.0 - soft)
        + target_bgr.astype(np.float32) * soft
    )
    meta["glasses_frame_preserved"] = True
    meta["glasses_frame_frac"] = round(float(np.mean(frame > 0)), 6)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), meta
