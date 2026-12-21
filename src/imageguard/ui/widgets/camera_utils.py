"""Tiện ích hiển thị tên thiết bị camera và lớp phủ HUD xem trước trực tiếp."""

from __future__ import annotations

import sys
from functools import lru_cache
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


def _directshow_camera_names() -> list[str]:
    """Match VideoCapture(CAP_DSHOW) without opening the devices."""
    if sys.platform != "win32":
        return []
    try:
        from cv2_enumerate_cameras import enumerate_cameras

        devices = sorted(enumerate_cameras(cv2.CAP_DSHOW), key=lambda dev: dev.index)
        # Never renumber a partial list or combine indices from two backends.
        if any(dev.index != i or dev.backend != cv2.CAP_DSHOW for i, dev in enumerate(devices)):
            return []
        return [dev.name.strip() for dev in devices]
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
        return []


def studio_camera_names() -> list[str]:
    """Qt can omit DirectShow-only sources such as OBS Virtual Camera."""
    return _directshow_camera_names() or friendly_camera_names()


def format_camera_label(index: int, names: list[str] | None = None) -> str:
    """Định dạng nhãn camera theo dạng ``[index] Tên thiết bị``."""
    idx = int(index)
    dev_names = list(names) if names is not None else friendly_camera_names()
    if 0 <= idx < len(dev_names) and dev_names[idx].strip():
        return f"[{idx}] {dev_names[idx].strip()}"
    return f"[{idx}] Camera #{idx}"


def _settings():
    from PySide6.QtCore import QSettings

    return QSettings("ImageGuard", "Forensics")


def load_preferred_camera(default: int = 0) -> int:
    """Đọc lựa chọn camera người dùng đã lưu (QSettings); mặc định ``default``."""
    try:
        val = _settings().value("live/camera_index", default)
        return int(val)
    except Exception:  # noqa: BLE001 - hỏng config thì về mặc định, không crash
        return int(default)


def save_preferred_camera(index: int) -> None:
    """Lưu lựa chọn camera để lần mở sau giữ nguyên nguồn."""
    try:
        _settings().setValue("live/camera_index", int(index))
    except Exception:
        import logging

        logging.getLogger(__name__).debug("save_preferred_camera skipped", exc_info=True)


def load_swap_eyes_preference() -> bool:
    """Keep webcam eyes for a new profile until the user chooses otherwise."""
    try:
        return int(_settings().value("live/swap_eyes", 0)) == 1
    except (ValueError, TypeError, RuntimeError, OSError):
        return False


def save_swap_eyes_preference(checked: bool) -> None:
    """Remember the user's lens choice independently of the camera and output."""
    try:
        _settings().setValue("live/swap_eyes", int(checked))
    except (RuntimeError, OSError):
        import logging

        logging.getLogger(__name__).debug("save_swap_eyes_preference skipped", exc_info=True)


def load_live_pipeline_preference(default: str = "v1") -> str:
    """Load the saved live 3D pipeline choice (``'v1'`` or ``'v2'``)."""
    try:
        val = str(_settings().value("live/pipeline_3d", default) or default).strip().lower()
        return val if val in ("v1", "v2") else default
    except (ValueError, TypeError, RuntimeError, OSError):
        return default


def save_live_pipeline_preference(mode: str) -> None:
    """Persist the user's live 3D pipeline choice (``'v1'`` or ``'v2'``)."""
    val = str(mode or "").strip().lower()
    if val not in ("v1", "v2"):
        return
    try:
        _settings().setValue("live/pipeline_3d", val)
    except (RuntimeError, OSError):
        import logging

        logging.getLogger(__name__).debug("save_live_pipeline_preference skipped", exc_info=True)


def resolve_camera_index(preferred: int, available: list[int]) -> tuple[int, bool]:
    """Chọn camera: ưu tiên ``preferred`` nếu còn trong ``available``.

    Trả ``(index_chọn, đã_fallback)``. Nếu preferred vắng mặt (rút USB, đổi cổng),
    fallback về thiết bị khả dụng đầu tiên và báo để UI thông báo tử tế.
    """
    avail = [int(i) for i in available]
    if not avail:
        return int(preferred), True
    if int(preferred) in avail:
        return int(preferred), False
    return avail[0], True


@lru_cache(maxsize=4)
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


@lru_cache(maxsize=24)
def _hud_text_overlay(
    status_line: str, warning_line: str, width: int, height: int,
) -> tuple[tuple[slice, slice], np.ndarray, np.ndarray] | None:
    """Cache only the text bounds and its premultiplied BGR weights."""
    rgba = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    font = _hud_font(14)
    lines: list[tuple[str, tuple[int, int, int, int]]] = []
    if status_line.strip():
        lines.append((status_line.strip(), (248, 250, 252, 255)))
    if warning_line.strip():
        lines.append((warning_line.strip(), (253, 224, 71, 255)))
    for idx, (text, color) in enumerate(lines):
        draw.text((10, 6 + idx * 22), text, fill=color, font=font)
    box = rgba.getbbox()
    if box is None:
        return None
    x0, y0, x1, y1 = box
    arr = np.asarray(rgba.crop(box), dtype=np.uint8)
    alpha = arr[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    color_bgr = arr[..., 2::-1].astype(np.float32)
    return np.s_[y0:y1, x0:x1], cv2.merge((1.0 - alpha,) * 3), color_bgr * alpha


@lru_cache(maxsize=4)
def _hud_tint(width: int, height: int, dtype: np.dtype) -> np.ndarray:
    tint = np.full((height, width, 3), (15, 23, 42), dtype=dtype)
    tint.setflags(write=False)
    return tint


def draw_live_hud(
    bgr: np.ndarray,
    *,
    face_bbox: tuple[int, int, int, int] | None = None,
    landmarks: np.ndarray | None = None,
    status_line: str = "",
    warning_line: str = "",
    copy: bool = True,
) -> np.ndarray:
    """Vẽ khung mặt YuNet, 5 mốc landmark và thanh thông số HUD lên bản sao xem trước."""
    canvas = bgr.copy() if (copy or not bgr.flags.writeable) else bgr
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

    # Blend and convert only the strip that contains the HUD text.
    bar_h = min(h, 11 + 22 * len(lines))
    if bar_h <= 0 or w <= 0:
        return canvas
    bar = canvas[:bar_h]
    tint = _hud_tint(w, bar_h, bar.dtype)
    cv2.addWeighted(tint, 0.62, bar, 0.38, 0.0, dst=bar)
    overlay = _hud_text_overlay(
        status_line.strip(), warning_line.strip(), w, bar_h,
    )
    # Camera frames are bytes, so the tinted pixels outside the text box
    # are already final. Preserve whole-strip rounding for other dtypes.
    if bar.dtype == np.uint8:
        if overlay is None:
            return canvas
        region, gain, text = overlay
        bar = bar[region]
        blended = bar.astype(np.float32)
        blended *= gain
        blended += text
    else:
        blended = bar.astype(np.float32)
        if overlay is not None:
            region, gain, text = overlay
            blended[region] *= gain
            blended[region] += text
    blended += 0.5
    np.clip(blended, 0.0, 255.0, out=blended)
    bar[:] = blended.astype(np.uint8)
    return canvas
