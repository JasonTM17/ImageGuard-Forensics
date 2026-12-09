"""Phát khung BGR lên virtual camera (OBS Virtual Camera) — Qt-free.

Dùng cho kịch bản "gắn mặt Deepfake vào Meet": engine tạo một camera ảo trên hệ
thống, ứng dụng họp (Google Meet/Zoom/Teams) chọn camera đó làm webcam. Mọi khung
gửi đi là ảnh đã qua face-swap, không phải camera thật.

Backend: ``pyvirtualcam``. Trên Windows, backend ``obs`` dùng driver OBS Virtual
Camera (có thể đã cài sẵn cùng OBS hoặc driver rời). Không phụ thuộc Qt.
"""

from __future__ import annotations

import contextlib
from typing import Any, Self

import cv2
import numpy as np


class VirtualCameraError(RuntimeError):
    """Không mở được virtual camera hoặc backend chưa sẵn sàng."""


def _require_pyvirtualcam() -> Any:
    try:
        import pyvirtualcam
    except ImportError as exc:  # pragma: no cover - phụ thuộc môi trường
        raise VirtualCameraError(
            "Chưa cài pyvirtualcam. Chạy: "
            '.venv\\Scripts\\pip install -e ".[virtualcam]"'
        ) from exc
    return pyvirtualcam


def virtual_camera_available(
    width: int = 640, height: int = 480, fps: int = 20
) -> tuple[bool, str]:
    """``(available, detail)`` — thử mở/đóng virtual camera để kiểm tra backend."""
    try:
        pyvirtualcam = _require_pyvirtualcam()
    except VirtualCameraError as exc:
        return False, str(exc)
    try:
        cam = pyvirtualcam.Camera(
            int(width),
            int(height),
            int(fps),
            fmt=pyvirtualcam.PixelFormat.BGR,
            print_fps=False,
        )
    except Exception as exc:  # noqa: BLE001 - backend lỗi/đang bận
        return False, f"{type(exc).__name__}: {exc}"
    try:
        return True, f"{cam.device} ({cam.backend})"
    finally:
        with contextlib.suppress(Exception):
            cam.close()


def _letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize giữ tỉ lệ rồi đệm viền đen cho đúng kích thước virtual camera."""
    h, w = frame.shape[:2]
    if (w, h) == (width, height):
        return frame
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x0, y0 = (width - nw) // 2, (height - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


class VirtualCameraSender:
    """Gửi khung BGR lên virtual camera; khung sai kích thước được letterbox."""

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        fps: int = 20,
        *,
        device: str | None = None,
        backend: str | None = None,
        print_fps: bool = False,
    ) -> None:
        pyvirtualcam = _require_pyvirtualcam()
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        try:
            self._cam = pyvirtualcam.Camera(
                self.width,
                self.height,
                self.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
                device=device,
                backend=backend,
                print_fps=print_fps,
            )
        except Exception as exc:
            raise VirtualCameraError(
                "Không mở được virtual camera. Kiểm tra OBS Virtual Camera "
                f"hoặc driver virtual camera. Chi tiết: {type(exc).__name__}: {exc}"
            ) from exc
        self.device = str(self._cam.device)
        self.backend = str(self._cam.backend)
        self._closed = False

    def send(self, frame_bgr: np.ndarray, *, pace: bool = False) -> None:
        """Gửi một khung; ``pace=True`` ngủ tới nhịp khung kế tiếp."""
        if self._closed:
            raise VirtualCameraError("Virtual camera đã đóng.")
        frame = np.asarray(frame_bgr)
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise VirtualCameraError("Khung gửi virtual camera phải là BGR HxWx3.")
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = _letterbox(np.ascontiguousarray(frame), self.width, self.height)
        self._cam.send(frame)
        if pace:
            self._cam.sleep_until_next_frame()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            self._cam.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
