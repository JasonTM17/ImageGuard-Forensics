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
import time
from collections.abc import Callable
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


def _readback_metrics(
    frame: np.ndarray,
    expected_i16: np.ndarray,
    expected_gray: np.ndarray,
) -> tuple[np.ndarray, float, bool]:
    """So khung đọc lại với khung gửi: MAD 64×36 + tương quan luma chuẩn hoá.

    MAD một mình dễ nhận nhầm webcam/cảnh khác có nền tương tự; tương quan luma
    bắt buộc đúng bố cục/cấu trúc cảnh. Khung gửi phẳng (std < 2) dùng ngưỡng MAD
    chặt hơn vì tương quan không xác định.
    """
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    diff = float(np.mean(np.abs(small.astype(np.int16) - expected_i16)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    exp_std = float(expected_gray.std())
    got_std = float(gray.std())
    if exp_std >= 2.0 and got_std >= 2.0:
        corr = float(np.corrcoef(expected_gray.ravel(), gray.ravel())[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    else:
        corr = 1.0 if exp_std < 2.0 and got_std < 2.0 else 0.0
    if exp_std < 2.0 and got_std < 2.0:
        accepted = diff <= 12.0
    else:
        accepted = corr >= 0.55
    return small, diff, accepted


def _obs_readback_frames_impl(
    expected_bgr: np.ndarray,
    *,
    frames: int,
    start_index: int,
    max_devices: int,
    skip_index: int | None,
    preferred_index: int | None,
    attempts_per_index: int,
    match_threshold: float,
    dedupe_mad: float,
) -> tuple[list[np.ndarray], int | None, str]:
    if (
        not isinstance(expected_bgr, np.ndarray)
        or expected_bgr.ndim != 3
        or expected_bgr.shape[2] != 3
        or expected_bgr.size == 0
    ):
        return [], None, "khung_tham_chieu_khong_hop_le"
    if sys.platform != "win32" or not hasattr(cv2, "CAP_DSHOW"):
        return [], None, "obs_readback_chi_ho_tro_windows_dshow"
    want = max(1, min(8, int(frames)))
    start = max(0, int(start_index))
    preferred = None if preferred_index is None else int(preferred_index)
    candidates: list[int] = []
    if preferred is not None and preferred >= start and preferred != skip_index:
        candidates.append(preferred)
    for idx in range(start, start + max(1, int(max_devices))):
        if idx == skip_index or idx in candidates:
            continue
        candidates.append(idx)
    if not candidates:
        return [], None, "khong_co_ung_vien_obs"

    expected_small = cv2.resize(expected_bgr, (64, 36), interpolation=cv2.INTER_AREA)
    expected_i16 = expected_small.astype(np.int16)
    expected_gray = cv2.cvtColor(expected_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    eh, ew = expected_bgr.shape[:2]
    expected_aspect = float(ew) / max(1, eh)
    backend = cv2.CAP_DSHOW
    tried: list[str] = []
    pre = max(1, int(attempts_per_index))
    for idx in candidates:
        cap = None
        try:
            cap = cv2.VideoCapture(idx, backend)
            if cap is None or not cap.isOpened():
                tried.append(f"{idx}:dong")
                continue
            with contextlib.suppress(Exception):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(ew))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(eh))
                if hasattr(cv2, "CAP_PROP_FOURCC") and hasattr(cv2, "VideoWriter_fourcc"):
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"NV12"))
            best_diff = 999.0
            matched = False
            kept_smalls: list[np.ndarray] = []
            collected: list[np.ndarray] = []
            pre_used = 0
            max_reads = pre + (want - 1) * 4
            reads = 0
            while reads < max_reads:
                reads += 1
                try:
                    ok, frame = cap.read()
                except Exception:  # noqa: BLE001 - camera driver lỗi -> thử khung/index khác
                    ok, frame = False, None
                if not ok or not isinstance(frame, np.ndarray) or frame.size == 0:
                    if not matched:
                        pre_used += 1
                        if pre_used >= pre:
                            break
                        time.sleep(0.01)
                    continue
                if frame.ndim != 3 or frame.shape[2] != 3:
                    if not matched:
                        pre_used += 1
                        if pre_used >= pre:
                            break
                    continue
                fh, fw = frame.shape[:2]
                if abs(float(fw) / max(1, fh) - expected_aspect) > 0.12:
                    if not matched:
                        pre_used += 1
                        if pre_used >= pre:
                            break
                    continue
                small, diff, corr_ok = _readback_metrics(
                    frame, expected_i16, expected_gray,
                )
                if not matched:
                    pre_used += 1
                    best_diff = min(best_diff, diff)
                    if diff <= float(match_threshold) and corr_ok:
                        matched = True
                        collected.append(frame)
                        kept_smalls.append(small)
                        if len(collected) >= want:
                            return collected, idx, ""
                    if pre_used >= pre:
                        break
                    continue
                # Đã khớp camera OBS: thu thêm khung khác biệt để chống trùng khung.
                if all(
                    float(np.mean(np.abs(small.astype(np.int16) - kept.astype(np.int16))))
                    >= float(dedupe_mad)
                    for kept in kept_smalls
                ):
                    collected.append(frame)
                    kept_smalls.append(small)
                    if len(collected) >= want:
                        break
                elif want > 1:
                    time.sleep(0.006)
            if matched and collected:
                return collected, idx, ""
            tried.append(f"{idx}:lech={best_diff:.1f}")
        except Exception:  # noqa: BLE001 - thiếu driver/thiết bị bận -> thử index kế
            tried.append(f"{idx}:loi")
        finally:
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()
    return [], None, "khong_doc_duoc_obs_khop_khung_gui (" + ",".join(tried) + ")"


def capture_obs_readback(
    expected_bgr: np.ndarray,
    *,
    start_index: int = 2,
    max_devices: int = 5,
    skip_index: int | None = None,
    preferred_index: int | None = None,
    attempts_per_index: int = 4,
    match_threshold: float = 32.0,
) -> tuple[np.ndarray | None, int | None, str]:
    """Đọc lại một khung từ OBS Virtual Camera để tự kiểm tra đúng khung Meet nhận.

    Trên Windows, DirectShow thường thêm OBS Virtual Camera sau các webcam vật lý
    (``start_index`` = số webcam vật lý). Chỉ thử các index từ ``start_index`` trở đi
    để tránh mở nhầm webcam vật lý khác; mỗi khung đọc được phải khớp gần đúng khung
    ``expected_bgr`` (cùng cảnh, chỉ khác 4:2:0/nén của OBS), nhờ vậy không chấm nhầm
    một camera khác cùng phòng. Trả ``(frame, index, "")`` khi thành công, hoặc
    ``(None, None, lý_do)`` khi không đọc lại được.
    """
    frames, idx, detail = _obs_readback_frames_impl(
        expected_bgr,
        frames=1,
        start_index=start_index,
        max_devices=max_devices,
        skip_index=skip_index,
        preferred_index=preferred_index,
        attempts_per_index=attempts_per_index,
        match_threshold=match_threshold,
        dedupe_mad=0.5,
    )
    if frames and idx is not None:
        return frames[0], idx, ""
    return None, None, detail


def capture_obs_readback_frames(
    expected_bgr: np.ndarray,
    *,
    frames: int = 3,
    start_index: int = 2,
    max_devices: int = 5,
    skip_index: int | None = None,
    preferred_index: int | None = None,
    attempts_per_index: int = 4,
    match_threshold: float = 32.0,
    dedupe_mad: float = 0.5,
) -> tuple[list[np.ndarray], int | None, str]:
    """Như ``capture_obs_readback`` nhưng thu tối đa ``frames`` khung khác biệt.

    Mở OBS Virtual Camera một lần, khớp khung đầu với ``expected_bgr`` rồi đọc tiếp
    các khung kế tiếp đủ khác (bỏ khung trùng do OBS lặp lại cùng frame). Dùng cho
    tự kiểm tra nhiều khung để verdict không phụ thuộc một khung đơn lẻ.
    """
    return _obs_readback_frames_impl(
        expected_bgr,
        frames=frames,
        start_index=start_index,
        max_devices=max_devices,
        skip_index=skip_index,
        preferred_index=preferred_index,
        attempts_per_index=attempts_per_index,
        match_threshold=match_threshold,
        dedupe_mad=dedupe_mad,
    )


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

    def __init__(
        self, fps: int = 30, *, standby: Callable[[int, int], np.ndarray] | None = None,
        frame_deadline: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self._fps = fps
        self._standby = standby
        self._frame_deadline = frame_deadline
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._pending: tuple[np.ndarray, bool, float] | None = None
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
            if not waiting and self._frame_deadline:
                expires_at = self._frame_deadline(frame)
            else:
                expires_at = time.perf_counter() + 0.25
            self._pending = frame, waiting, expires_at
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
            self._condition.notify()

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
        last = None
        board = None
        next_send = 0.0
        try:
            while True:
                with self._condition:
                    while not self._closed and self._pending is None:
                        if self._standby is None or sender is None:
                            self._condition.wait()
                            continue
                        delay = next_send - time.perf_counter()
                        if delay <= 0:
                            break
                        self._condition.wait(delay)
                    if self._closed:
                        return
                    pending = self._pending
                    generation = self._generation
                    self._pending = None
                repeat = pending is None
                if pending is not None:
                    frame, waiting, expires = pending
                elif last is not None and last[0] == generation:
                    _, frame, waiting, expires = last
                else:
                    frame, waiting, expires = board, True, 0.0
                height, width = frame.shape[:2]
                if sender is None or (
                    self._standby is None and (sender.width, sender.height) != (width, height)
                ):
                    if sender is not None:
                        sender.close()
                        sender = None
                    sender = VirtualCameraSender(width, height, self._fps)
                    if self._standby:
                        board = self._standby(width, height)

                # A native device open can be slow. Recheck before committing
                # the frame to the backend, then release the lock during send.
                with self._condition:
                    if self._closed or generation != self._generation:
                        continue
                    if repeat and self._pending is not None:
                        continue
                if board is not None and not waiting and time.perf_counter() >= expires:
                    frame, waiting = board, True
                    repeat = False
                sender.send(frame, pace=False)
                if board is not None:
                    # Only refresh the driver on gaps. Never renew the age of a paste.
                    last = generation, frame, waiting, expires
                    next_send = time.perf_counter() + max(1 / self._fps, 0.08)
                    if not waiting:
                        next_send = min(next_send, expires)
                with self._condition:
                    if not repeat and not self._closed and generation == self._generation:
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
