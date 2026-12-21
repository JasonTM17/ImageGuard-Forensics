"""Thu nhận khung hình thô từ Webcam máy tính, Camera USB ngoài và Camera IP/IoT.

Mô-đun Qt-free giúp lấy trực tiếp frame cảm biến:
- Webcam nội bộ (``device_index=0``) hoặc Camera USB ngoài (``device_index >= 1``)
  thông qua ``cv2.VideoCapture`` (ưu tiên ``CAP_DSHOW`` trên Windows để mở
  nhanh và ổn định nhiều camera cùng lúc), lưu dạng PNG không nén mất dữ liệu
  (lossless) để tránh tái nén JPEG làm nhiễu dấu vết Forensics/Deepfake.
- Hỗ trợ chụp song song cả 2 camera (``capture_dual_device_frames``) ghép
  cạnh nhau thành 1 ảnh đối chiếu.
- Camera IP / IoT qua HTTP/HTTPS JPEG Snapshot bằng ``pull_due`` trong
  ``http_pull.py`` (giữ đầy đủ kiểm tra SSRF, private metadata block, magic bytes).
"""

from __future__ import annotations

import json
import logging
import secrets
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Self

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from imageguard.core.io import CAPTURE_LAYOUT_KEY
from imageguard.core.paths import data_root
from imageguard.ingest.http_pull import _normalize_host, pull_due

DEFAULT_CAPTURE_DIR = data_root() / "captures"


def _validate_non_negative_int(value: int, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _configure_hd_capture(
    cap: object, width: int = 1280, height: int = 720, fps: int = 30
) -> None:
    """Thử yêu cầu MJPG + HD (1280×720@30fps) + buffer nhỏ để tránh trễ/mờ; an toàn với mock."""
    set_prop = getattr(cap, "set", None)
    if not callable(set_prop):
        return
    mjpg = cv2.VideoWriter_fourcc(*"MJPG")

    def _try_set(prop: int, value: float) -> None:
        try:
            set_prop(prop, value)
        except Exception:
            logging.getLogger(__name__).debug(
                "bỏ qua thuộc tính camera prop=%s value=%s", prop, value, exc_info=True
            )

    # DirectShow renegotiates on every fourcc/fps/resolution change. One
    # fourcc request at the end avoids ~1.2 s of redundant mode switches on
    # cameras that accept the requested mode directly. Cameras that only
    # advertise HD in MJPG mode need the legacy MJPG-first order below.
    _try_set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
    _try_set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
    if hasattr(cv2, "CAP_PROP_FPS"):
        _try_set(cv2.CAP_PROP_FPS, int(fps))
    _try_set(cv2.CAP_PROP_FOURCC, mjpg)
    if not _capture_mode_matches(cap, width, height, fps, mjpg):
        _try_set(cv2.CAP_PROP_FOURCC, mjpg)
        _try_set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        _try_set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        if hasattr(cv2, "CAP_PROP_FPS"):
            _try_set(cv2.CAP_PROP_FPS, int(fps))
        _try_set(cv2.CAP_PROP_FOURCC, mjpg)
    if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
        _try_set(cv2.CAP_PROP_BUFFERSIZE, 1)


def _capture_mode_matches(
    cap: object, width: int, height: int, fps: int, mjpg: int,
) -> bool:
    """Cheap capability check used only to choose a negotiation order."""
    get_prop = getattr(cap, "get", None)
    if not callable(get_prop):
        return True

    def value(prop: int) -> float | None:
        try:
            result = float(get_prop(prop))
        except (TypeError, ValueError, OverflowError, cv2.error):
            return None
        return result if np.isfinite(result) else None

    got_w = value(cv2.CAP_PROP_FRAME_WIDTH)
    got_h = value(cv2.CAP_PROP_FRAME_HEIGHT)
    if got_w is not None and got_w > 0 and abs(got_w - width) > 0.5:
        return False
    if got_h is not None and got_h > 0 and abs(got_h - height) > 0.5:
        return False
    got_fps = value(cv2.CAP_PROP_FPS) if hasattr(cv2, "CAP_PROP_FPS") else None
    if got_fps is not None and got_fps > 0 and abs(got_fps - fps) > 1.0:
        return False
    got_fourcc = value(cv2.CAP_PROP_FOURCC)
    return not (
        got_fourcc is not None and got_fourcc > 0
        and (int(got_fourcc) & 0xFFFFFFFF) != (int(mjpg) & 0xFFFFFFFF)
    )


def _open_capture(device_index: int, *, hd: bool = True):
    """Mở VideoCapture; ưu tiên CAP_DSHOW trên Windows và fallback cho mock/OS khác."""
    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        try:
            cap = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
            if cap.isOpened():
                if hd:
                    _configure_hd_capture(cap)
                return cap
            cap.release()
        except TypeError:
            pass
    cap = cv2.VideoCapture(device_index)
    if hd and getattr(cap, "isOpened", lambda: False)():
        _configure_hd_capture(cap)
    return cap


def open_camera_capture(device_index: int, *, hd: bool = True):
    """Mở ``cv2.VideoCapture`` cho camera cục bộ (public wrapper cho UI)."""
    return _open_capture(int(device_index), hd=hd)


def _is_valid_bgr_frame(candidate: object) -> bool:
    return (
        isinstance(candidate, np.ndarray)
        and candidate.size > 0
        and candidate.ndim == 3
        and candidate.shape[2] == 3
        and candidate.dtype == np.uint8
    )


def has_camera_signal(frame: np.ndarray) -> bool:
    """A few hot pixels on a black sensor do not constitute a usable image."""
    b, g, r, _ = cv2.mean(frame)
    return 0.114 * b + 0.587 * g + 0.299 * r >= 2.0


def _warm_frame(cap: Any, warmup: int, retries: int) -> np.ndarray | None:
    # A closed shutter can produce just one frame per second. Bound retries
    # between reads, without releasing the native handle from a second thread.
    deadline = time.monotonic() + 2.0
    frame = None
    for n in range(warmup + retries):
        ok, candidate = cap.read()
        if ok and _is_valid_bgr_frame(candidate):
            frame = candidate
        if time.monotonic() >= deadline and frame is not None and not has_camera_signal(frame):
            break
        if n + 1 >= warmup:
            if frame is None or has_camera_signal(frame):
                break
            if n >= warmup:
                time.sleep(0.025)
    return frame


def _read_frame_from_device(device_index: int, warmup_frames: int) -> np.ndarray:
    """Đọc ``warmup_frames`` để ổn định phơi sáng rồi trả frame BGR uint8."""
    idx = _validate_non_negative_int(device_index, "device_index", minimum=0)
    warmup = _validate_non_negative_int(warmup_frames, "warmup_frames", minimum=1)

    cap = _open_capture(idx)
    frame: np.ndarray | None = None
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Không mở được thiết bị camera (index={idx}). "
                "Kiểm tra kết nối webcam/camera ngoài."
            )
        frame = _warm_frame(cap, warmup, 12)
        if frame is None:
            raise RuntimeError(
                f"Không đọc được khung hình hợp lệ từ camera (index={idx})."
            )
        return frame
    finally:
        cap.release()


def _read_spaced_frame_burst_from_device(
    device_index: int,
    warmup_frames: int,
    frame_count: int,
    frame_interval_s: float,
) -> tuple[list[np.ndarray], list[float]]:
    """Đọc nhiều frame trong một lần mở camera, cách nhau tối thiểu một khoảng.

    Không đọc back-to-back ở tốc độ sensor: cue thời gian cần đủ khoảng trôi để
    chuyển động tự nhiên xuất hiện; interval phải dương.
    """
    idx = _validate_non_negative_int(device_index, "device_index", minimum=0)
    warmup = _validate_non_negative_int(warmup_frames, "warmup_frames", minimum=1)
    count = _validate_non_negative_int(frame_count, "frame_count", minimum=1)
    if isinstance(frame_interval_s, bool) or not isinstance(
        frame_interval_s, (int, float)
    ):
        raise TypeError("frame_interval_s must be a number")
    interval = float(frame_interval_s)
    if not 0.0 < interval <= 5.0:
        raise ValueError("frame_interval_s must be in (0, 5] seconds")

    cap = _open_capture(idx)
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Không mở được thiết bị camera (index={idx}). "
                "Kiểm tra kết nối webcam/camera ngoài."
            )
        for _ in range(warmup):
            cap.read()

        frames: list[np.ndarray] = []
        read_times: list[float] = []
        invalid_reads = 0
        last_frame_at = 0.0
        while len(frames) < count:
            if frames and interval > 0.0:
                wait = interval - (time.monotonic() - last_frame_at)
                if wait > 0.0:
                    time.sleep(wait)
            ok, candidate = cap.read()
            if ok and _is_valid_bgr_frame(candidate):
                frames.append(candidate)
                last_frame_at = time.monotonic()
                read_times.append(last_frame_at)
                invalid_reads = 0
            else:
                invalid_reads += 1
                if invalid_reads > max(2, count):
                    raise RuntimeError(
                        f"Không đọc được đủ khung hình hợp lệ từ camera (index={idx})."
                    )
        return frames, read_times
    finally:
        cap.release()


def _save_lossless_png(
    frame: np.ndarray,
    out_dir: Path,
    prefix: str,
    *,
    capture_layout: str = "single",
    capture_split_x: int | None = None,
    pair_info: str | None = None,
) -> Path:
    if capture_layout not in {"single", "dual_side_by_side"}:
        raise ValueError("capture_layout không hỗ trợ")
    if capture_layout == "dual_side_by_side" and (
        type(capture_split_x) is not int or not 0 < capture_split_x < frame.shape[1]
    ):
        raise ValueError("capture_split_x phải là vị trí ghép bên trong ảnh")
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    ok_enc, encoded = cv2.imencode(".png", frame)
    if not ok_enc:
        raise RuntimeError("Không mã hóa được khung hình camera sang PNG.")
    raw = encoded.tobytes()
    if capture_layout == "dual_side_by_side":
        # Explicit, dimension-bound layout survives renames and reopening. This
        # records how the app assembled the image, not proof of sensor identity.
        info = PngImagePlugin.PngInfo()
        if pair_info:
            info.add_text("ImageGuard.PairInfo", pair_info)
        info.add_text(
            CAPTURE_LAYOUT_KEY,
            json.dumps(
                {
                    "version": 1,
                    "layout": capture_layout,
                    "split_x": capture_split_x,
                    "width": int(frame.shape[1]),
                    "height": int(frame.shape[0]),
                },
                separators=(",", ":"),
            ),
        )
        buf = BytesIO()
        with Image.open(BytesIO(raw)) as image:
            image.save(buf, format="PNG", pnginfo=info)
        raw = buf.getvalue()

    utc_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    token8 = secrets.token_hex(4)
    out_path = target_dir / f"{prefix}_{utc_stamp}_{token8}.png"
    out_path.write_bytes(raw)
    return out_path


def capture_device_frame(
    device_index: int = 0,
    out_dir: Path | None = None,
    *,
    warmup_frames: int = 2,
) -> Path:
    """Chụp một khung hình thô từ webcam/camera USB theo ``device_index`` và lưu PNG."""
    target_dir = Path(out_dir) if out_dir is not None else data_root() / "captures"
    frame = _read_frame_from_device(device_index, warmup_frames)
    return _save_lossless_png(frame, target_dir, f"camera_dev{int(device_index)}")


def _read_pair(a: int, b: int, warmup: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Measure host completion times, never sensor exposure or hardware sync."""
    def read(index: int) -> tuple[np.ndarray, int]:
        frame = _read_frame_from_device(index, warmup)
        return frame, time.monotonic_ns()

    mode = "parallel"
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(read, a)
            second = pool.submit(read, b)
            left, t1 = first.result()
            right, t2 = second.result()
    except Exception:
        logging.getLogger(__name__).debug(
            "dual capture song song thất bại, thử tuần tự", exc_info=True
        )
        mode = "sequential"
        left, t1 = read(a)
        right, t2 = read(b)
    gap = round(abs(t1 - t2) / 1_000_000)
    return left, right, json.dumps({"mode": mode, "completion_gap_ms": gap})


def capture_dual_device_frames(
    primary_index: int = 0,
    secondary_index: int = 1,
    out_dir: Path | None = None,
    *,
    warmup_frames: int = 3,
) -> Path:
    """Chụp đồng bộ 2 camera (2 luồng, fallback tuần tự nếu bus bận) rồi ghép cạnh."""
    idx_a = _validate_non_negative_int(primary_index, "primary_index", minimum=0)
    idx_b = _validate_non_negative_int(secondary_index, "secondary_index", minimum=0)
    if idx_a == idx_b:
        raise ValueError("primary_index và secondary_index phải khác nhau.")

    target_dir = Path(out_dir) if out_dir is not None else data_root() / "captures"
    frame_a, frame_b, pair_info = _read_pair(idx_a, idx_b, warmup_frames)
    for idx, frame in ((idx_a, frame_a), (idx_b, frame_b)):
        if not has_camera_signal(frame):
            raise RuntimeError(
                f"Camera [{idx}] trả ảnh đen. Kiểm tra nắp che, phím khóa và ánh sáng. "
                "Có thể chọn camera còn lại làm nguồn chính để xem trực tiếp."
            )
    if frame_b.shape[0] != frame_a.shape[0]:
        target_h = frame_a.shape[0]
        target_w = max(1, round(frame_b.shape[1] * target_h / max(1, frame_b.shape[0])))
        interp = cv2.INTER_AREA if target_h < frame_b.shape[0] else cv2.INTER_CUBIC
        frame_b = cv2.resize(frame_b, (target_w, target_h), interpolation=interp)

    combined = np.hstack([frame_a, frame_b])
    return _save_lossless_png(
        combined,
        target_dir,
        f"camera_dual_dev{idx_a}_dev{idx_b}",
        capture_layout="dual_side_by_side",
        capture_split_x=int(frame_a.shape[1]),
        pair_info=pair_info,
    )


def capture_iot_http_frame(
    url: str,
    out_dir: Path | None = None,
    *,
    timeout: float = 5.0,
    allow_loopback: bool = False,
    allow_link_local: bool = False,
) -> Path:
    """Lấy 1 snapshot JPEG từ Camera IP / IoT qua ``http_pull.pull_due``."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL camera không được để trống.")
    cleaned_url = url.strip()
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < float(timeout) <= 60.0
    ):
        raise ValueError("timeout phải nằm trong (0, 60] giây.")

    parsed = urllib.parse.urlsplit(cleaned_url)
    host = _normalize_host(parsed.hostname or "")
    if host is None:
        raise ValueError("URL camera không hợp lệ (thiếu hostname/IP).")

    target_dir = Path(out_dir) if out_dir is not None else data_root() / "captures"
    config = {
        "enabled": True,
        "urls": [cleaned_url],
        "hosts": [host],
        "interval_s": 5.0,
        "timeout_s": float(timeout),
        "max_retries": 0,
        "allow_loopback": bool(allow_loopback),
        "allow_link_local": bool(allow_link_local),
    }
    results = pull_due(config, target_dir, now=datetime.now(UTC))
    if not results:
        raise RuntimeError("Không nhận được phản hồi từ module HTTP camera.")
    res = results[0]
    if res.get("status") != "written":
        reason = res.get("reason", "unknown")
        raise RuntimeError(f"Không lấy được snapshot từ Camera IoT: {reason}")
    return target_dir / res["basename"]


def probe_camera_indices(max_index: int = 3) -> list[int]:
    """Dò nhanh danh sách index camera (0..max_index-1) đang mở được."""
    limit = max(0, int(max_index))
    available: list[int] = []
    for idx in range(limit):
        cap = _open_capture(idx)
        try:
            if cap.isOpened():
                available.append(idx)
        finally:
            cap.release()
    return available


def _open_forensic_video_writer(
    out_path: Path,
    fps: float,
    size: tuple[int, int],
    *,
    lossless: bool = False,
) -> tuple[cv2.VideoWriter, str, Path]:
    """Mở VideoWriter; ưu tiên FFV1 khi ``lossless=True``, fallback MJPG/mp4v."""
    suffix = out_path.suffix.lower()
    use_lossless = lossless or suffix in {".mkv", ".avi"}
    candidates = (
        [
            ("FFV1", out_path),
            ("MJPG", out_path.with_suffix(".avi")),
            ("mp4v", out_path.with_suffix(".mp4")),
        ]
        if use_lossless
        else [("mp4v", out_path)]
    )
    for fourcc_tag, cand_path in candidates:
        writer = cv2.VideoWriter(
            str(cand_path),
            cv2.VideoWriter_fourcc(*fourcc_tag),
            fps,
            size,
        )
        if writer.isOpened():
            if fourcc_tag in {"MJPG", "mp4v"} and hasattr(
                cv2, "VIDEOWRITER_PROP_QUALITY"
            ):
                try:
                    writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
                except Exception:
                    logging.getLogger(__name__).debug(
                        "videowriter quality hint bỏ qua", exc_info=True
                    )
            return writer, fourcc_tag, cand_path
        writer.release()
    raise RuntimeError("không mở được codec video (FFV1/MJPG/mp4v) để ghi.")


def _validate_record_params(
    device_index: int,
    duration_s: float,
    fps: float,
    max_side: int,
    warmup_frames: int,
) -> tuple[int, float, float, int]:
    idx = _validate_non_negative_int(device_index, "device_index", minimum=0)
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        raise TypeError("duration_s must be a number")
    duration = float(duration_s)
    if not 0.0 < duration <= 60.0:
        raise ValueError("duration_s phải trong (0, 60] giây")
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise TypeError("fps must be a number")
    rate = float(fps)
    if not 1.0 <= rate <= 60.0:
        raise ValueError("fps phải trong [1, 60]")
    if isinstance(max_side, bool) or not isinstance(max_side, int) or max_side < 64:
        raise ValueError("max_side phải là số nguyên >= 64")
    warmup = _validate_non_negative_int(warmup_frames, "warmup_frames", minimum=1)
    return idx, duration, rate, warmup


def _configure_preferred_resolution(cap: Any, warmup: int) -> None:
    """Ưu tiên độ phân giải cao nhất (1080p/720p) nếu thiết bị camera hỗ trợ."""
    for want_w, want_h in ((1920, 1080), (1280, 720)):
        try:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)
        except cv2.error:
            break
        for _ in range(warmup):
            cap.read()
        probe_ok, probe = cap.read()
        if probe_ok and probe is not None and probe.shape[1] >= want_w * 0.9:
            break


def _resolve_record_output_path(
    out_path: Path | None, idx: int, *, lossless: bool
) -> Path:
    if out_path is None:
        target_dir = data_root() / "captures"
        target_dir.mkdir(parents=True, exist_ok=True)
        utc_stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        ext = ".mkv" if lossless else ".mp4"
        return target_dir / f"camera_dev{idx}_clip_{utc_stamp}{ext}"
    resolved = Path(out_path)
    if lossless and resolved.suffix.lower() not in {".mkv", ".avi"}:
        resolved = resolved.with_suffix(".mkv")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    return resolved


def _capture_timed_frames(
    cap: Any,
    writer: Any,
    first: np.ndarray,
    w: int,
    h: int,
    duration: float,
    rate: float,
) -> tuple[int, int, float]:
    written = supplied = 0
    try:
        frame = first
        started = time.monotonic()
        next_at = started
        while True:
            now = time.monotonic()
            if now - started >= duration:
                break
            if now >= next_at:
                if frame.shape[0] != h or frame.shape[1] != w:
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                written += 1
                next_at += 1.0 / rate
            ok, candidate = cap.read()
            if not ok or not _is_valid_bgr_frame(candidate):
                continue
            supplied += 1
            frame = candidate
        elapsed = max(1e-3, time.monotonic() - started)
    finally:
        writer.release()
    return written, supplied, elapsed


def record_device_video(
    device_index: int = 0,
    out_path: Path | None = None,
    *,
    duration_s: float = 5.0,
    fps: float = 15.0,
    warmup_frames: int = 3,
    max_side: int = 1280,
    lossless: bool = False,
) -> Path:
    """Quay video ngắn từ webcam/camera USB (hỗ trợ lossless FFV1 .mkv hoặc .mp4)."""
    idx, duration, rate, warmup = _validate_record_params(
        device_index, duration_s, fps, max_side, warmup_frames
    )
    cap = _open_capture(idx)
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Không mở được thiết bị camera (index={idx}) để quay video."
            )
        _configure_preferred_resolution(cap, warmup)
        for _ in range(warmup):
            cap.read()
        ok, first = cap.read()
        if not ok or not _is_valid_bgr_frame(first):
            raise RuntimeError(
                f"Không đọc được khung hình hợp lệ từ camera (index={idx})."
            )
        h, w = first.shape[:2]
        side = max(h, w)
        if side > max_side:
            factor = max_side / float(side)
            w, h = max(1, round(w * factor)), max(1, round(h * factor))
            first = cv2.resize(first, (w, h), interpolation=cv2.INTER_AREA)

        target_path = _resolve_record_output_path(out_path, idx, lossless=lossless)
        writer, _codec, final_path = _open_forensic_video_writer(
            target_path,
            rate,
            (w, h),
            lossless=lossless,
        )
        written, supplied, elapsed = _capture_timed_frames(
            cap, writer, first, w, h, duration, rate
        )
        supplied_fps = supplied / max(elapsed, 1e-3)
        expected = max(2, int(min(rate, max(supplied_fps, 1.0)) * duration * 0.5))
        if written < expected:
            raise RuntimeError(
                f"Video quá ngắn ({written}/{expected} khung tối thiểu, "
                f"thiết bị cấp ~{supplied_fps:.1f} fps) — kiểm tra camera rồi quay lại."
            )
        return final_path
    finally:
        cap.release()


@dataclass(frozen=True)
class CameraProbeInfo:
    """Thông tin kiểm tra chi tiết từng thiết bị camera cục bộ."""

    index: int
    opened: bool
    has_signal: bool
    width: int
    height: int
    mean_luma: float
    clip_high_pct: float
    sharpness: float
    warning: str | None = None


def detect_exposure_warning(bgr: np.ndarray) -> str | None:
    """Phát hiện cảnh báo phơi sáng/tiêu cự trên khung hình camera (Qt-free)."""
    if not _is_valid_bgr_frame(bgr):
        return "Không có dữ liệu khung hình hợp lệ."
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    clip_high_pct = float(np.mean(gray >= 240) * 100.0)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if mean_luma < 12.0:
        return "Khung hình quá tối — kiểm tra nắp che hoặc ánh sáng camera."
    if clip_high_pct >= 5.0 or mean_luma > 205.0:
        return (
            "Vùng sáng bị bão hòa (≥5%) — "
            "nên giảm đèn chiếu trực tiếp hoặc chỉnh góc Camera USB."
        )
    if sharpness < 35.0:
        return "Khung hình bị mờ tiêu cự — giữ ổn định camera trước khi chụp."
    return None


_STDERR_MUTE_LOCK = threading.RLock()


def _safe_close_fd(fd: int) -> None:
    import os

    try:
        os.close(fd)
    except OSError:
        pass


class _MutedProcessStderr:
    """Tắt fd 2 trong lúc mở cổng. Plugin FFmpeg bỏ qua log level của OpenCV."""

    def __init__(self) -> None:
        self._null: int | None = None
        self._saved: int | None = None
        self._locked = False

    def __enter__(self) -> Self:
        import os

        _STDERR_MUTE_LOCK.acquire()
        self._locked = True
        try:
            null_fd = os.open(os.devnull, os.O_WRONLY)
            try:
                saved_fd = os.dup(2)
            except OSError:
                _safe_close_fd(null_fd)
                raise
            try:
                os.dup2(null_fd, 2)
            except OSError:
                _safe_close_fd(saved_fd)
                _safe_close_fd(null_fd)
                raise
            self._null = null_fd
            self._saved = saved_fd
        except OSError:
            self._null = None
            self._saved = None
        except BaseException:
            self._locked = False
            _STDERR_MUTE_LOCK.release()
            raise
        return self

    def __exit__(self, *_exc: object) -> bool:
        import os

        try:
            if self._saved is not None:
                try:
                    os.dup2(self._saved, 2)
                except OSError:
                    pass
                _safe_close_fd(self._saved)
                self._saved = None
            if self._null is not None:
                _safe_close_fd(self._null)
                self._null = None
        finally:
            if self._locked:
                self._locked = False
                _STDERR_MUTE_LOCK.release()
        return False


def silence_opencv_probe_logs() -> None:
    """Chặn WARN/ERROR ``Camera index out of range`` khi dò cổng trống.

    OpenCV 4.14 không có ``cv2.setLogLevel``. Logger đúng là
    ``cv2.utils.logging`` với ``LOG_LEVEL_SILENT`` (giá trị 0). Biến môi
    trường phải được đặt trước khi nạp ``cv2`` thì mới kịp tiến trình mới;
    lần gọi này vẫn hạ mức logger đã khởi tạo.
    """
    import os

    os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
    os.environ["OPENCV_VIDEOIO_DEBUG"] = "0"
    utils = getattr(cv2, "utils", None)
    logger = getattr(utils, "logging", None)
    set_level = getattr(logger, "setLogLevel", None)
    silent = getattr(logger, "LOG_LEVEL_SILENT", 0)
    if callable(set_level):
        try:
            set_level(silent)
        except Exception:
            logging.getLogger(__name__).debug(
                "cv2.utils.logging.setLogLevel bỏ qua", exc_info=True
            )
    legacy = getattr(cv2, "setLogLevel", None)
    if callable(legacy):
        try:
            legacy(int(silent))
        except Exception:
            logging.getLogger(__name__).debug("cv2.setLogLevel bỏ qua", exc_info=True)


def probe_camera_details(
    max_index: int = 4,
    warmup_frames: int = 4,
) -> list[CameraProbeInfo]:
    """Dò tuần tự các camera ``0..max_index-1`` và đo tín hiệu quang học từng cổng."""
    silence_opencv_probe_logs()
    limit = max(0, int(max_index))
    warmup = max(1, int(warmup_frames))
    results: list[CameraProbeInfo] = []
    for idx in range(limit):
        with _MutedProcessStderr():
            cap = _open_capture(idx)
        try:
            if not cap.isOpened():
                results.append(
                    CameraProbeInfo(
                        index=idx,
                        opened=False,
                        has_signal=False,
                        width=0,
                        height=0,
                        mean_luma=0.0,
                        clip_high_pct=0.0,
                        sharpness=0.0,
                        warning="Không mở được thiết bị.",
                    )
                )
                continue
            frame = _warm_frame(cap, warmup, 6)
            if frame is None:
                results.append(
                    CameraProbeInfo(
                        index=idx,
                        opened=True,
                        has_signal=False,
                        width=0,
                        height=0,
                        mean_luma=0.0,
                        clip_high_pct=0.0,
                        sharpness=0.0,
                        warning="Thiết bị mở được nhưng chưa có khung hình.",
                    )
                )
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h, w = frame.shape[:2]
            luma = float(np.mean(gray))
            clip_hi = float(np.mean(gray >= 240) * 100.0)
            sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            has_signal = has_camera_signal(frame)
            results.append(
                CameraProbeInfo(
                    index=idx,
                    opened=True,
                    has_signal=has_signal,
                    width=int(w),
                    height=int(h),
                    mean_luma=round(luma, 2),
                    clip_high_pct=round(clip_hi, 2),
                    sharpness=round(sharp, 1),
                    warning=detect_exposure_warning(frame),
                )
            )
        finally:
            cap.release()
    return results
