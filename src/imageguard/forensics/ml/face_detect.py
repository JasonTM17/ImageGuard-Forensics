"""YuNet face detection — ROI locator cho GenConViT.

YuNet (``cv2.FaceDetectorYN``) định vị vùng mặt để GenConViT chấm điểm,
độc lập với Haar cascade dùng trong các đặc trưng DIP hiện có. OpenCV của
dự án vẫn là 4.x và không yêu cầu OpenCV 5. Model ONNX ~232 KB từ
opencv_zoo, pin SHA-256, CPU-only, cho cả bbox lẫn landmarks. File model là
tùy chọn và KHÔNG commit vào repo (``models/`` đã gitignore); thiếu file thì
method trả NOT_APPLICABLE thay vì crash.

Detector cache theo (width, height) vì ``setInputSize`` phải khớp cỡ ảnh —
tạo mới mỗi lần tốn ~2 s trong khi detect chỉ ~vài chục ms.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import weakref
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import model_root

_LOGGER = logging.getLogger(__name__)
_DETECTOR_LOCK = threading.RLock()
_PREVIEW_LOCK = threading.RLock()

YUNET_MODEL_PATH = model_root() / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_BYTES = 232_589
YUNET_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"

# Ảnh lớn hơn cạnh này được downscale riêng cho bước detection (dnn chậm theo
# diện tích); bbox sau đó scale ngược về toạ độ ảnh gốc để crop lấy đúng
# pixel nguyên bản — crop KHÔNG lấy từ bản downscale.
DETECT_MAX_SIDE = 1280

_MIN_FACE_SIDE = 32  # px — dưới này crop quá nhỏ cho classifier 224×224


class HashCancelled(Exception):
    """Raised when a cancellable SHA-256 calculation is stopped by its caller."""


def sha256_file(path: Path, *, cancel: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while True:
            if cancel is not None and cancel.is_set():
                raise HashCancelled
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


_ORIG_SHA256_FILE = sha256_file
_SHA256_CACHE_LOCK = threading.RLock()
_SHA256_CACHE: dict[tuple[str, int, int], str] = {}
_CUSTOM_SHA256_CACHE: weakref.WeakKeyDictionary[
    Any, dict[tuple[str, int, int], str]
] = weakref.WeakKeyDictionary()
_SHA256_INFLIGHT_LOCKS: weakref.WeakValueDictionary[
    tuple[Any, tuple[str, int, int]], threading.RLock
] = weakref.WeakValueDictionary()


def _stat_cache_key(path: Path) -> tuple[str, int, int]:
    resolved = path.resolve()
    st = resolved.stat()
    return (os.fspath(resolved), int(st.st_size), int(st.st_mtime_ns))


def peek_cached_sha256(path: Path) -> str | None:
    """Trả SHA-256 đã cache cho ``path`` nếu trùng (resolved, size, mtime_ns); không đọc đĩa."""
    try:
        key = _stat_cache_key(path)
    except OSError:
        return None
    with _SHA256_CACHE_LOCK:
        return _SHA256_CACHE.get(key)


def _lookup_cached_digest(
    key: tuple[str, int, int], effective_fn: Callable[[Path], str]
) -> str | None:
    if effective_fn is _ORIG_SHA256_FILE:
        return _SHA256_CACHE.get(key)
    try:
        fn_cache = _CUSTOM_SHA256_CACHE.get(effective_fn)
    except TypeError:
        return None
    return fn_cache.get(key) if fn_cache is not None else None


def _store_cached_digest(
    key: tuple[str, int, int], effective_fn: Callable[[Path], str], digest: str
) -> None:
    if effective_fn is _ORIG_SHA256_FILE:
        _SHA256_CACHE[key] = digest
        return
    try:
        fn_cache = _CUSTOM_SHA256_CACHE.get(effective_fn)
        if fn_cache is None:
            fn_cache = {}
            _CUSTOM_SHA256_CACHE[effective_fn] = fn_cache
        fn_cache[key] = digest
    except TypeError:
        pass


def cached_sha256_file(
    path: Path,
    *,
    hash_fn: Callable[[Path], str] = sha256_file,
    cancel: threading.Event | None = None,
) -> str:
    """SHA-256 của ``path`` có cache an toàn đa luồng theo ``(resolved, size, mtime_ns)``.

    Nếu truyền ``cancel`` (chỉ có tác dụng với hàm băm gốc), vòng đọc kiểm tra cờ
    hủy mỗi MiB và ném ``HashCancelled`` thay vì giữ luồng UI chờ đóng hộp thoại.
    """
    effective_fn = sha256_file if hash_fn is _ORIG_SHA256_FILE else hash_fn
    key = _stat_cache_key(path)
    fn_token: Any = _ORIG_SHA256_FILE if effective_fn is _ORIG_SHA256_FILE else id(effective_fn)
    inflight_key = (fn_token, key)

    with _SHA256_CACHE_LOCK:
        cached = _lookup_cached_digest(key, effective_fn)
        if cached is not None:
            return cached
        key_lock = _SHA256_INFLIGHT_LOCKS.get(inflight_key)
        if key_lock is None:
            key_lock = threading.RLock()
            _SHA256_INFLIGHT_LOCKS[inflight_key] = key_lock

    if cancel is not None:
        while not key_lock.acquire(timeout=0.05):
            if cancel.is_set():
                raise HashCancelled
    else:
        key_lock.acquire()
    try:
        with _SHA256_CACHE_LOCK:
            cached = _lookup_cached_digest(key, effective_fn)
            if cached is not None:
                return cached
        if cancel is not None and cancel.is_set():
            raise HashCancelled
        if effective_fn is _ORIG_SHA256_FILE:
            digest = sha256_file(path, cancel=cancel)
        else:
            digest = effective_fn(path)
        try:
            post_key = _stat_cache_key(path)
        except OSError:
            return digest
        if post_key == key:
            with _SHA256_CACHE_LOCK:
                _store_cached_digest(key, effective_fn, digest)
        return digest
    finally:
        key_lock.release()


def yunet_integrity_error() -> str | None:
    """None nếu model YuNet hợp lệ; chuỗi mô tả ngắn nếu thiếu/sai integrity."""
    path = Path(YUNET_MODEL_PATH)
    if not path.is_file():
        return "missing"
    if path.stat().st_size != YUNET_MODEL_BYTES:
        return "size-mismatch"
    if cached_sha256_file(path, hash_fn=sha256_file) != YUNET_MODEL_SHA256:
        return "sha256-mismatch"
    return None


def _quiet_cv2_logging() -> None:
    """OpenCV dnn có thể cảnh báo 'Targets are not supported' mỗi lần tạo Net —
    noise thuần, giảm xuống ERROR nếu API tồn tại (không bắt buộc)."""
    set_level = getattr(cv2, "setLogLevel", None)
    level = getattr(cv2, "LOG_LEVEL_ERROR", None)
    if level is None:
        utils_logging = getattr(getattr(cv2, "utils", None), "logging", None)
        level = getattr(utils_logging, "LOG_LEVEL_ERROR", None)
    if set_level is not None and level is not None:
        try:
            set_level(level)
        except Exception:  # logging noise không đáng làm hỏng detection
            _LOGGER.debug("cv2.setLogLevel unavailable", exc_info=True)


@lru_cache(maxsize=4)
def _detector(width: int, height: int) -> Any:
    _quiet_cv2_logging()
    return cv2.FaceDetectorYN.create(
        str(YUNET_MODEL_PATH), "", (width, height), 0.6, 0.3, 5000
    )


def _detect_once(
    bgr: np.ndarray, detect_max_side: int, max_faces: int
) -> list[tuple[tuple[int, int, int, int], float, np.ndarray]]:
    """Một lượt dò YuNet: downscale theo ``detect_max_side`` rồi map bbox về ảnh gốc."""
    if max_faces < 1:
        return []
    h, w = bgr.shape[:2]
    scale = min(1.0, detect_max_side / max(w, h))
    if scale < 1.0:
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        work = cv2.resize(bgr, (dw, dh), interpolation=cv2.INTER_AREA)
    else:
        dw, dh, work = w, h, bgr

    # Match the actual cache key even when multiple callers use different caps.
    # Small preview nets can run while the full-size scan owns its own net.
    lock = _PREVIEW_LOCK if max(dw, dh) <= 480 else _DETECTOR_LOCK
    with lock:
        _, faces = _detector(dw, dh).detect(work)
    if faces is None or len(faces) == 0:
        return []

    inv = 1.0 / scale
    candidates: list[tuple[int, int, tuple[int, int, int, int], np.ndarray]] = []
    for idx, row in enumerate(faces):
        if row.shape != (15,) or not np.isfinite(row).all():
            continue
        x, y, fw, fh = (round(float(value) * inv) for value in row[:4])
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + fw), min(h, y + fh)
        width, height = x1 - x0, y1 - y0
        if width < _MIN_FACE_SIDE or height < _MIN_FACE_SIDE:
            continue
        candidates.append((width * height, idx, (x0, y0, width, height), row))
    candidates.sort(key=lambda item: (-item[0], item[1]))

    results: list[tuple[tuple[int, int, int, int], float, np.ndarray]] = []
    for _area, _idx, rect, row in candidates[:max_faces]:
        pts = np.asarray(row[4:14], dtype=np.float64).reshape(5, 2) * inv
        eyes = sorted((pts[0], pts[1]), key=lambda p: float(p[0]))
        mouths = sorted((pts[3], pts[4]), key=lambda p: float(p[0]))
        ordered = np.asarray(
            [eyes[0], eyes[1], pts[2], mouths[0], mouths[1]], dtype=np.float64
        )
        results.append((rect, float(row[14]), ordered))
    return results


def detect_faces_details(
    bgr: np.ndarray,
    detect_max_side: int = DETECT_MAX_SIDE,
    max_faces: int = 4,
    upscale_retry: bool = False,
) -> list[tuple[tuple[int, int, int, int], float, np.ndarray]]:
    """Trả danh sách tối đa ``max_faces`` mặt hợp lệ, xếp theo diện tích thấy được giảm dần.

    Mặt đầu tiên ``[0]`` luôn khớp hoàn toàn kết quả của ``detect_primary_face_details``
    (giữ nguyên tie-breaking ``(-area, original_index)``).

    ``upscale_retry=True``: nếu lượt đầu không thấy mặt nào, dò lại một lượt với
    cap cạnh gấp đôi — ô video nhỏ trong cửa sổ họp lớn làm mặt bị thu nhỏ quá
    mức sau bước downscale; lượt hai giữ nguyên toạ độ ảnh gốc nên caller dùng
    được ngay.
    """
    faces = _detect_once(bgr, detect_max_side, max_faces)
    if faces or not upscale_retry:
        return faces
    return _detect_once(bgr, min(2560, detect_max_side * 2), max_faces)


def detect_primary_face_details(
    bgr: np.ndarray, detect_max_side: int = DETECT_MAX_SIDE
) -> tuple[tuple[int, int, int, int], float, np.ndarray] | None:
    """Trả bbox, confidence và 5 landmark của mặt đủ điều kiện có vùng thấy được lớn nhất.

    ``landmarks`` có shape ``(5, 2)`` theo thứ tự mắt-trái, mắt-phải, mũi,
    miệng-trái, miệng-phải **theo vị trí x trong ảnh** (không phải danh tính).
    """
    faces = detect_faces_details(bgr, detect_max_side, max_faces=1)
    return faces[0] if faces else None


def detect_primary_face(
    bgr: np.ndarray, detect_max_side: int = DETECT_MAX_SIDE
) -> tuple[tuple[int, int, int, int], float] | None:
    """Trả ((x, y, w, h) toạ độ ảnh gốc, confidence) của mặt đủ điều kiện lớn nhất, hoặc None."""
    details = detect_primary_face_details(bgr, detect_max_side)
    if details is None:
        return None
    rect, confidence, _ = details
    return rect, confidence


def crop_face(
    bgr: np.ndarray, rect: tuple[int, int, int, int], size: int
) -> np.ndarray:
    """Crop tight face rect rồi resize (size×size) INTER_AREA — đúng pipeline
    train của GenConViT (erprogs/GenConViT ``face_rec``)."""
    x, y, w, h = rect
    crop = bgr[y : y + h, x : x + w]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
