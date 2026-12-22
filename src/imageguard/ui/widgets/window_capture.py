"""Thu nhận khung từ một cửa sổ cụ thể — tích hợp Google Meet/Zoom/Teams.

Các ứng dụng họp trực tuyến không có API công khai cho bên thứ ba trên desktop,
nên "tích hợp" ở đây theo nghĩa thu nhận: liệt kê các cửa sổ đang mở, tự nhận
diện cửa sổ cuộc họp theo tiêu đề (Google Meet đặt tiêu đề tab "... - Google
Meet") rồi mỗi chu kỳ chụp đúng cửa sổ đó bằng ``PrintWindow`` với cờ
``PW_RENDERFULLCONTENT`` — cách duy nhất bắt được cửa sổ trình duyệt tăng tốc
GPU (Chrome/Edge); ``QScreen.grabWindow`` cho khung đen trên các cửa sổ này.
Khung thu được chính là ô video người dùng đang nhìn, sau khi Meet nén — không
cần kéo cửa sổ ImageGuard tránh che ô video như khi chụp toàn màn hình.

Chỉ Windows có phần dò/chụp cửa sổ (ctypes user32/gdi32); nền tảng khác trả
danh sách rỗng/khung ``None`` và UI tự gợi ý chọn nguồn màn hình/camera.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtGui import QImage

_IS_WINDOWS = sys.platform == "win32"
_dwmapi = None
if _IS_WINDOWS:  # pragma: no cover - chỉ nạp trên Windows thật
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    try:
        _dwmapi = ctypes.WinDLL("dwmapi", use_last_error=False)
    except OSError:
        _dwmapi = None


@dataclass(frozen=True)
class WindowInfo:
    """Một cửa sổ top-level đang mở, đủ lớn để có thể chứa ô video."""

    window_id: int
    title: str
    is_meeting_window: bool


# Chỉ dùng để ưu tiên tự chọn cửa sổ trong danh sách — không ảnh hưởng phán quyết.
_MEETING_TITLE_PATTERNS: tuple[str, ...] = (
    "google meet",
    "meet.google.com",
    "- meet",
    "meet -",
    "zoom meeting",
    "microsoft teams",
)
_BROWSER_HINTS: tuple[str, ...] = (
    "chrome",
    "edge",
    "firefox",
    "brave",
    "opera",
    "vivaldi",
)
_MIN_WINDOW_EDGE = 240
_MAX_WINDOW_EDGE = 16384
_PW_RENDERFULLCONTENT = 0x2  # bắt nội dung cửa sổ render bằng GPU (Chrome/Edge)


def is_meeting_window_title(title: str) -> bool:
    """Tiêu đề trông giống cửa sổ ứng dụng họp trực tuyến? (gợi ý chọn, không khẳng định)."""
    lowered = title.casefold().strip()
    return any(pattern in lowered for pattern in _MEETING_TITLE_PATTERNS)


def is_browser_meeting(title: str) -> bool:
    return is_meeting_window_title(title) and any(
        hint in title.casefold() for hint in _BROWSER_HINTS
    )


def window_minimized(window_id: int) -> bool:
    return _IS_WINDOWS and bool(_user32.IsIconic(wintypes.HWND(window_id)))


def window_caption(window_id: int) -> str:
    """Read just the selected window, without enumerating unrelated tabs."""
    if not _IS_WINDOWS:
        return ""
    hwnd = wintypes.HWND(window_id)
    length = _user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value.strip()


def _meeting_priority(title: str) -> int:
    """0 = cửa sổ họp chắc chắn (Meet trên trình duyệt, Zoom, Teams); 1 = chỉ gợi ý yếu."""
    lowered = title.casefold()
    if "zoom meeting" in lowered or "microsoft teams" in lowered:
        return 0
    if "google meet" in lowered or "meet.google.com" in lowered:
        return 0 if any(hint in lowered for hint in _BROWSER_HINTS) else 1
    return 1


def sort_windows_for_meeting(windows: list[WindowInfo]) -> list[WindowInfo]:
    """Đưa cửa sổ cuộc họp lên đầu (cửa sổ Meet trên trình duyệt trước) để tự chọn."""
    return sorted(
        windows,
        key=lambda w: (
            not w.is_meeting_window,
            _meeting_priority(w.title) if w.is_meeting_window else 1,
            w.title.casefold(),
        ),
    )


def _is_window_cloaked(hwnd: int) -> bool:  # pragma: no cover - Windows thật
    if _dwmapi is None:
        return False
    try:
        cloaked = wintypes.DWORD(0)
        hr = _dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(14),  # DWMWA_CLOAKED
            ctypes.byref(cloaked),
            ctypes.sizeof(cloaked),
        )
        return hr == 0 and bool(cloaked.value)
    except Exception:  # noqa: BLE001 - DWM API không bắt buộc
        return False


def _list_windows_win32() -> list[WindowInfo]:  # pragma: no cover - cần Windows thật
    if not _IS_WINDOWS:
        return []
    results: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _on_window(hwnd: int, _lparam: int) -> bool:
        if (
            not _user32.IsWindowVisible(hwnd)
            or _user32.IsIconic(hwnd)
            or _is_window_cloaked(hwnd)
        ):
            return True
        title = window_caption(hwnd)
        if not title:
            return True
        rect = wintypes.RECT()
        if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return True
        if (rect.right - rect.left) < _MIN_WINDOW_EDGE or (
            rect.bottom - rect.top
        ) < _MIN_WINDOW_EDGE:
            return True
        results.append(WindowInfo(int(hwnd), title, is_meeting_window_title(title)))
        return True

    _user32.EnumWindows(_on_window, 0)
    return results


def list_visible_windows() -> list[WindowInfo]:
    """Danh sách cửa sổ top-level visible, không thu nhỏ, đủ lớn; [] nếu lỗi/không hỗ trợ."""
    try:
        return _list_windows_win32()
    except Exception:  # noqa: BLE001 - API lỗi thì coi như không có cửa sổ
        return []


def window_exists(window_id: int) -> bool:
    """Cửa sổ ``window_id`` còn sống? Không kiểm được thì tin là còn."""
    if not window_id:
        return False
    if not _IS_WINDOWS:  # pragma: no cover - chỉ chạy thật trên Windows
        return True
    try:
        return bool(_user32.IsWindow(int(window_id)))
    except Exception:  # noqa: BLE001 - không xác định được → không chặn người dùng
        return True


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


def _grab_window_win32(hwnd: int) -> np.ndarray | None:  # pragma: no cover - Windows thật
    """Chụp 1 lần bằng PrintWindow(PW_RENDERFULLCONTENT) → ndarray BGR."""
    if _user32.IsIconic(hwnd) or _user32.IsHungAppWindow(hwnd):
        return None
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    width = rect.right - rect.left
    height = rect.bottom - rect.top
    if width <= 0 or height <= 0 or width > _MAX_WINDOW_EDGE or height > _MAX_WINDOW_EDGE:
        return None
    hdc_window = _user32.GetWindowDC(hwnd)
    if not hdc_window:
        return None
    hdc_mem = _gdi32.CreateCompatibleDC(hdc_window)
    hbmp = _gdi32.CreateCompatibleBitmap(hdc_window, width, height)
    try:
        if not hdc_mem or not hbmp:
            return None
        previous = _gdi32.SelectObject(hdc_mem, hbmp)
        if not previous:
            return None
        try:
            if not _user32.PrintWindow(hwnd, hdc_mem, _PW_RENDERFULLCONTENT):
                return None
        finally:
            # GetDIBits and DeleteObject require a deselected bitmap.
            _gdi32.SelectObject(hdc_mem, previous)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down, giữ hướng đúng của cửa sổ
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB
        # DIB 32bpp có thứ tự byte B,G,R,A nên cắt 3 kênh đầu là BGR sẵn cho OpenCV.
        buffer = np.zeros((height, width, 4), dtype=np.uint8)
        copied = _gdi32.GetDIBits(
            hdc_mem,
            hbmp,
            0,
            height,
            buffer.ctypes.data_as(ctypes.POINTER(wintypes.BYTE)),
            ctypes.byref(bmi),
            0,  # DIB_RGB_COLORS
        )
        if copied != height:
            return None
        bgr = cv2.cvtColor(buffer, cv2.COLOR_BGRA2BGR)
        if int(bgr.max()) == 0:
            return None
        return bgr
    finally:
        _gdi32.DeleteObject(hbmp)
        _gdi32.DeleteDC(hdc_mem)
        _user32.ReleaseDC(hwnd, hdc_window)


def grab_window_bgr(window_id: int) -> np.ndarray | None:
    """Chụp nội dung cửa sổ ``window_id`` sang BGR; ``None`` nếu không chụp được."""
    if not window_id or not _IS_WINDOWS:
        return None
    try:
        return _grab_window_win32(int(window_id))
    except Exception:  # noqa: BLE001 - cửa sổ đóng giữa phiên thì để vòng quét báo
        return None


def qimage_to_bgr(image: QImage) -> np.ndarray:
    """Chuyển ``QImage`` sang ndarray BGR (copy, an toàn sau khi QImage hủy)."""
    converted = image.convertToFormat(QImage.Format.Format_RGB888)
    width, height = converted.width(), converted.height()
    if width <= 0 or height <= 0:
        raise ValueError("QImage rỗng")
    stride = converted.bytesPerLine()
    raw = np.frombuffer(converted.constBits(), dtype=np.uint8)
    rgb = np.ascontiguousarray(
        raw.reshape(height, stride)[:, : width * 3].reshape(height, width, 3)
    )
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
