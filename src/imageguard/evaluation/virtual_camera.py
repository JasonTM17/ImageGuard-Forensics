"""Phát khung BGR lên virtual camera (OBS Virtual Camera) — Qt-free.

Dùng cho kịch bản "gắn mặt Deepfake vào Meet": engine tạo một camera ảo trên hệ
thống, ứng dụng họp (Google Meet/Zoom/Teams) chọn camera đó làm webcam. Mọi khung
gửi đi là ảnh đã qua face-swap, không phải camera thật.

Backend: ``pyvirtualcam``. Trên Windows, backend ``obs`` dùng driver OBS Virtual
Camera (có thể đã cài sẵn cùng OBS hoặc driver rời). Không phụ thuộc Qt.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from dataclasses import dataclass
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
        self._i420: np.ndarray | None = None
        camera = None
        i420 = getattr(pyvirtualcam.PixelFormat, "I420", None)
        if (
            sys.platform == "win32"
            and backend in (None, "obs")
            and self.width % 2 == self.height % 2 == 0
            and i420 is not None
        ):
            # Windows OBS converts BGR to I420 and then to NV12 while holding
            # the GIL. Let OpenCV do the first conversion before the native send.
            with contextlib.suppress(Exception):
                camera = pyvirtualcam.Camera(
                    self.width, self.height, self.fps, fmt=i420, device=device,
                    backend="obs", print_fps=print_fps,
                )
            if camera is not None:
                self._i420 = np.empty((self.height * 3 // 2, self.width), dtype=np.uint8)
        try:
            if camera is None:
                camera = pyvirtualcam.Camera(
                    self.width, self.height, self.fps, fmt=pyvirtualcam.PixelFormat.BGR,
                    device=device, backend=backend, print_fps=print_fps,
                )
        except Exception as exc:
            raise VirtualCameraError(
                "Không mở được virtual camera. Kiểm tra OBS Virtual Camera "
                f"hoặc driver virtual camera. Chi tiết: {type(exc).__name__}: {exc}"
            ) from exc
        self._cam = camera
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
        if self._i420 is not None:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420, dst=self._i420)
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


@dataclass(frozen=True, slots=True, eq=False)
class PublishedVirtualFrame:
    """Khung đã gửi thành công kèm trạng thái của nguồn và thiết bị."""

    frame: np.ndarray
    waiting: bool
    device: str
    backend: str


class LatestVirtualCameraPublisher:
    """Gửi OBS ngoài luồng gọi, giữ tối đa một khung đang chờ.

    Khung vừa nhận thay thế khung đang chờ để video theo kịp chuyển động.
    Bên gọi phải giữ nguyên nội dung mảng sau khi chuyển cho publisher.
    """

    def __init__(self, fps: int = 30) -> None:
        self._fps = fps
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._pending: tuple[np.ndarray, bool] | None = None
        self._published: PublishedVirtualFrame | None = None
        self._generation = 0
        self._closed = False
        self._error: str | None = None

    def submit(self, frame: np.ndarray, *, waiting: bool) -> None:
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
            raise VirtualCameraError("Khung gửi virtual camera phải là BGR HxWx3.")
        with self._condition:
            if self._closed:
                raise VirtualCameraError(self._error or "Virtual camera đã đóng.")
            self._pending = frame, waiting
            if self._thread is None:
                thread = threading.Thread(
                    target=self._run, name="VirtualCameraPublisher", daemon=True
                )
                thread.start()
                self._thread = thread
            self._condition.notify()

    def poll(self) -> PublishedVirtualFrame | None:
        """Lấy kết quả mới nhất một lần hoặc báo lỗi của luồng gửi."""
        with self._condition:
            if self._error is not None:
                raise VirtualCameraError(self._error)
            result = self._published
            self._published = None
            return result

    def clear_pending(self) -> None:
        """Bỏ khung chờ và kết quả cũ. Lần gửi đã bắt đầu có thể hoàn tất."""
        with self._condition:
            self._pending = None
            self._published = None
            self._generation += 1

    def close(self, timeout: float = 0.5) -> bool:
        """Dừng nhận khung và cho biết luồng đã giải phóng thiết bị hay chưa."""
        with self._condition:
            self._closed = True
            self._pending = None
            self._published = None
            thread = self._thread
            self._condition.notify()
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _run(self) -> None:
        sender: VirtualCameraSender | None = None
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(lambda: self._closed or self._pending is not None)
                    if self._closed:
                        return
                    assert self._pending is not None
                    frame, waiting = self._pending
                    generation = self._generation
                    self._pending = None

                height, width = frame.shape[:2]
                if sender is None or (sender.width, sender.height) != (width, height):
                    if sender is not None:
                        sender.close()
                        sender = None
                    sender = VirtualCameraSender(width, height, self._fps)

                # A native device open can be slow. Recheck before committing
                # the frame to the backend, then release the lock during send.
                with self._condition:
                    if self._closed or generation != self._generation:
                        continue
                sender.send(frame, pace=False)
                with self._condition:
                    if not self._closed and generation == self._generation:
                        self._published = PublishedVirtualFrame(
                            frame, waiting, sender.device, sender.backend
                        )
        except Exception as exc:  # noqa: BLE001 - relay worker/driver failures to the caller
            with self._condition:
                if not self._closed:
                    self._error = str(exc) or type(exc).__name__
                    self._closed = True
                    self._pending = None
                    self._published = None
        finally:
            if sender is not None:
                sender.close()
