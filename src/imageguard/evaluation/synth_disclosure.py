"""Nhãn công bố nội dung tổng hợp deepfake cho sản phẩm trình bày (W5 12/2026).

Mọi ảnh/video deepfake RỜI khỏi công cụ dưới dạng sản phẩm trình bày (plate đối
chứng, video tổng hợp, ảnh fake lưu ra thư mục kết quả) đều được dán:

1. badge góc trên-phải nền đỏ chữ trắng "DEEPFAKE SYNTHETIC";
2. watermark chéo mờ toàn ảnh để crop mất badge vẫn còn dấu công bố;
3. siêu dữ liệu ``disclosure_metadata()`` cho JSON/Markdown báo cáo.

Luồng virtual camera vào Meet và các khung burst dùng để bộ dò tự đánh giá
KHÔNG dán nhãn: đó là kịch bản kiểm chứng khả năng phát hiện, dán nhãn sẽ làm
lệch phép đo (và badge thêm biên tần số cao vào ảnh chấm physics).
"""

from __future__ import annotations

import cv2
import numpy as np

DISCLOSURE_LABEL = "DEEPFAKE SYNTHETIC"
DISCLOSURE_TOOL = "ImageGuard Forensics"


def disclosure_metadata() -> dict[str, object]:
    """Trường siêu dữ liệu công bố cho JSON/Markdown báo cáo."""
    return {
        "synthetic": True,
        "label": DISCLOSURE_LABEL,
        "tool": DISCLOSURE_TOOL,
        "note": (
            "Ảnh/video tổng hợp gắn khuôn mặt bằng pipeline face-swap trong máy, "
            "chỉ phục vụ trình diễn và kiểm chứng bộ dò."
        ),
    }


def _badge_size(width: int) -> tuple[float, int]:
    scale = max(0.45, min(1.3, width / 1000.0))
    thick = max(1, round(scale * 2))
    return scale, thick


def apply_deepfake_disclosure(bgr: np.ndarray, *, badge_alpha: float = 0.75) -> np.ndarray:
    """Dán badge + watermark chéo lên ảnh BGR; trả bản sao mới."""
    out = np.ascontiguousarray(bgr).copy()
    h, w = out.shape[:2]
    if h < 48 or w < 48:
        return out
    # Idempotent: ảnh đã dán badge rồi thì không dán chồng (plate nhận ảnh đã đánh dấu).
    # Median theo cửa sổ nhỏ trong lòng badge: bền với chữ trắng và nền tự nhiên.
    if w >= 200 and h >= 60:
        probe = out[10:24, w - 108 : w - 8]
        if probe.size:
            med_r = float(np.median(probe[:, :, 0]))
            med_b = float(np.median(probe[:, :, 2]))
            if med_b > 110 and med_r < 80:
                return out
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = _badge_size(w)
    text = DISCLOSURE_LABEL
    (tw, th), _base = cv2.getTextSize(text, font, scale, thick)
    bw, bh = tw + 20, th + 14
    x0, y0 = max(0, w - bw - 8), 8
    x1, y1 = min(w, x0 + bw), min(h, y0 + bh)
    if x1 > x0 and y1 > y0:
        region = out[y0:y1, x0:x1]
        red = np.zeros_like(region)
        red[:, :] = (0, 0, 190)
        a = float(np.clip(badge_alpha, 0.0, 1.0))
        out[y0:y1, x0:x1] = cv2.addWeighted(region, 1.0 - a, red, a, 0)
        cv2.putText(
            out,
            text,
            (x0 + 10, y0 + bh - 10),
            font,
            scale,
            (255, 255, 255),
            thick,
            cv2.LINE_AA,
        )
    # Watermark chéo mờ: dựng lớp chữ rồi xoay -30 độ, cộng alpha thấp.
    wm_scale = max(0.8, min(2.2, w / 700.0))
    wm_thick = max(1, round(wm_scale))
    layer = np.zeros((h, w), dtype=np.uint8)
    wm_text = f"{DISCLOSURE_LABEL} · {DISCLOSURE_TOOL}"
    (wtw, wth), _ = cv2.getTextSize(wm_text, font, wm_scale, wm_thick)
    cx, cy = w // 2, h // 2
    cv2.putText(
        layer,
        wm_text,
        (max(0, cx - wtw // 2), max(wth, cy + wth // 2)),
        font,
        wm_scale,
        255,
        wm_thick,
        cv2.LINE_AA,
    )
    mat = cv2.getRotationMatrix2D((cx, cy), -30, 1.0)
    layer = cv2.warpAffine(layer, mat, (w, h), flags=cv2.INTER_LINEAR)
    mask = (layer > 0).astype(np.float32) * 0.12
    mask3 = mask[:, :, None]
    white = np.full_like(out, 255, dtype=np.uint8)
    out = np.clip(
        out.astype(np.float32) * (1.0 - mask3) + white.astype(np.float32) * mask3,
        0,
        255,
    ).astype(np.uint8)
    return out
