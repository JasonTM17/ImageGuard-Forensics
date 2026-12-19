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
    """Dán nhãn và dấu chìm lên bản sao của ảnh BGR có giá trị màu từ 0 đến 255."""
    h, w = bgr.shape[:2]
    if h < 48 or w < 48:
        return bgr.copy()
    # OpenCV only antialiases text on 8-bit buffers. Render the same glyphs
    # we test for when an exported frame is reused on a comparison plate.
    out = bgr.copy() if bgr.dtype == np.uint8 else np.clip(bgr, 0, 255).astype(np.uint8, order="C")
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = _badge_size(w)
    text = DISCLOSURE_LABEL
    (tw, th), _base = cv2.getTextSize(text, font, scale, thick)
    bw, bh = tw + 20, th + 14
    x0, y0 = max(0, w - bw - 8), 8
    x1, y1 = min(w, x0 + bw), min(h, y0 + bh)
    if x1 > x0 and y1 > y0:
        region = out[y0:y1, x0:x1]
        # A plate may receive an already marked frame. Check the lettering
        # at its actual scale and position, since red scenery alone is common.
        blue, green, red_mean, _ = cv2.mean(region)
        if red_mean > max(blue, green):
            glyphs = np.zeros(region.shape[:2], np.uint8)
            cv2.putText(glyphs, text, (10, bh - 10), font, scale, 255, thick, cv2.LINE_AA)
            # White letters brighten both channels. At opacity >= 0.6 the
            # panel alone leaves at most 102 in either, even on white.
            strokes = cv2.subtract(cv2.min(region[:, :, 0], region[:, :, 1]), 102)
            match = cv2.matchTemplate(strokes, glyphs, cv2.TM_CCOEFF_NORMED)
            if match[0, 0] >= 0.85:
                return out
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
