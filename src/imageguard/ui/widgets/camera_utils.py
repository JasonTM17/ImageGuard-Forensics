"""Tiện ích hiển thị tên thiết bị camera và lớp phủ HUD xem trước trực tiếp."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def friendly_camera_names() -> list[str]:
    """Lấy danh sách tên thân thiện của camera gắn trên hệ thống qua QtMultimedia."""
    try:
        from PySide6.QtMultimedia import QMediaDevices

        return [dev.description() for dev in QMediaDevices.videoInputs()]
    except Exception:  # noqa: BLE001 - fallback an toàn khi thiếu multimedia backend
        return []


def format_camera_label(index: int, names: list[str] | None = None) -> str:
    """Định dạng nhãn camera theo dạng ``[index] Tên thiết bị``."""
    idx = int(index)
    dev_names = list(names) if names is not None else friendly_camera_names()
    if 0 <= idx < len(dev_names) and dev_names[idx].strip():
        return f"[{idx}] {dev_names[idx].strip()}"
    return f"[{idx}] Camera #{idx}"


def _hud_font(size: int = 14) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ):
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def draw_live_hud(
    bgr: np.ndarray,
    *,
    face_bbox: tuple[int, int, int, int] | None = None,
    landmarks: np.ndarray | None = None,
    status_line: str = "",
    warning_line: str = "",
) -> np.ndarray:
    """Vẽ khung mặt YuNet, 5 mốc landmark và thanh thông số HUD lên bản sao xem trước."""
    canvas = bgr.copy()
    h, w = canvas.shape[:2]

    if face_bbox is not None:
        x, y, bw, bh = (int(v) for v in face_bbox)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w - 1, x + max(1, bw)), min(h - 1, y + max(1, bh))
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (34, 197, 94), 2)

    if landmarks is not None:
        pts = np.asarray(landmarks, dtype=np.float32).reshape(-1, 2)
        for px, py in pts[:5]:
            ix, iy = round(float(px)), round(float(py))
            if 0 <= ix < w and 0 <= iy < h:
                cv2.circle(canvas, (ix, iy), 4, (0, 255, 255), -1)
                cv2.circle(canvas, (ix, iy), 5, (15, 23, 42), 1)

    lines: list[tuple[str, tuple[int, int, int]]] = []
    if status_line.strip():
        lines.append((status_line.strip(), (248, 250, 252)))
    if warning_line.strip():
        lines.append((warning_line.strip(), (253, 224, 71)))
    if not lines:
        return canvas

    bar_h = min(h, 10 + 22 * len(lines))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.62, canvas, 0.38, 0.0, canvas)

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = _hud_font(14)
    for idx, (text, color) in enumerate(lines):
        draw.text((10, 6 + idx * 22), text, fill=color, font=font)
    return cv2.cvtColor(np.asarray(pil, dtype=np.uint8), cv2.COLOR_RGB2BGR)
