"""CameraCaptureDialog — chọn nguồn Webcam, Camera USB ngoài, Dual Camera hoặc Camera IP/IoT."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
import threading
import time
from collections.abc import Callable
from functools import partial
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
)

from imageguard.core.io import _capture_layout
from imageguard.core.paths import data_root
from imageguard.ingest.camera import (
    _is_valid_bgr_frame,
    _open_capture,
    capture_device_frame,
    capture_dual_device_frames,
    capture_iot_http_frame,
    detect_exposure_warning,
    probe_camera_indices,
)
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import sanitize_exception_text
from imageguard.ui.widgets.camera_deepfake_preview import (
    format_burst_deepfake_preview,
    format_deepfake_preview,
)
from imageguard.ui.widgets.camera_utils import (
    draw_live_hud,
    format_camera_label,
    friendly_camera_names,
)
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap


def analyze_camera_frame_ipkit(
    bgr: np.ndarray, is_dual: bool = False, split_x: int | None = None
) -> str:
    """Chẩn đoán quang học thời gian thực bằng ipkit (Chương 2, 3, 4, 6)."""
    from imageguard.ipkit import edges, features_basic, histogram, threshold

    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mean_luma = float(np.mean(gray))
    otsu_t = int(threshold.otsu_threshold(gray))
    hist_counts = histogram.histogram(gray)
    total_px = max(int(np.sum(hist_counts)), 1)
    p_dark = 100.0 * float(np.sum(hist_counts[:30])) / total_px
    p_clip = 100.0 * float(np.sum(hist_counts[240:])) / total_px
    sharpness = float(np.var(edges.laplacian(gray)))

    if is_dual and w >= 64:
        mid = w // 2 if split_x is None else split_x
        if type(mid) is not int or not 0 < mid < w:
            raise ValueError("Vị trí ghép hai camera không hợp lệ.")
        left_g = gray[:, :mid]
        right_g = gray[:, mid:]
        dluma = abs(float(np.mean(left_g)) - float(np.mean(right_g)))
        sharp_l = float(np.var(edges.laplacian(left_g)))
        sharp_r = float(np.var(edges.laplacian(right_g)))
        left_s = cv2.resize(left_g, (96, 96), interpolation=cv2.INTER_AREA)
        right_s = cv2.resize(right_g, (96, 96), interpolation=cv2.INTER_AREA)
        h_l = features_basic.lbph(left_s, grid=(4, 4), uniform=True)
        h_r = features_basic.lbph(right_s, grid=(4, 4), uniform=True)
        chi2_raw = float(features_basic.chi_square_distance(h_l, h_r))
        matched_l = histogram.match_histogram(left_s, right_s)
        h_m = features_basic.lbph(matched_l, grid=(4, 4), uniform=True)
        chi2_matched = float(features_basic.chi_square_distance(h_m, h_r))
        return (
            f"Ảnh ghép 2 Camera ({w}×{h}) · Độ sáng TB: {mean_luma:.1f}/255 · "
            f"Độ nét Trái/Phải: {sharp_l:.0f}/{sharp_r:.0f} · Chênh sáng: {dluma:.1f} · "
            f"Sai biệt kết cấu χ²: {chi2_raw:.2f} → sau hiệu chuẩn: {chi2_matched:.2f}"
        )

    return (
        f"Chẩn đoán cảm biến: {w}×{h} · Độ sáng TB: {mean_luma:.1f}/255 · "
        f"Ngưỡng tách nền: {otsu_t} · Độ nét tiêu cự: {sharpness:.0f} · "
        f"Vùng tối/cháy sáng: {p_dark:.1f}%/{p_clip:.1f}%"
    )


def _append_deepfake_text(
    diagnostics: str, frame: np.ndarray | None, *,
    capture_layout: str = "single", capture_split_x: int | None = None,
) -> str:
    if frame is None:
        return diagnostics
    try:
        extra = format_deepfake_preview(
            frame, capture_layout=capture_layout, capture_split_x=capture_split_x
        )
    except Exception as exc:  # noqa: BLE001 - chỉ hiện tên loại lỗi, giữ chẩn đoán quang học
        extra = type(exc).__name__
    return f"{diagnostics}\n\n{extra}" if diagnostics else extra


def _pillar_text_from_file(path: Path) -> str:
    raw = path.read_bytes()
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Không đọc được khung đã chụp.")
    with Image.open(BytesIO(raw)) as im:
        layout, split_x = _capture_layout(im.info, im.size, im.getexif().get(274, 1))
    manifest = path.with_name(f"{path.stem}.burst.json")
    if manifest.is_file():
        from imageguard.ingest.camera_burst import load_burst_frames

        return format_burst_deepfake_preview(
            load_burst_frames(
                manifest,
                expected_primary_sha256=hashlib.sha256(raw).hexdigest(),
            )
        )
    return format_deepfake_preview(frame, capture_layout=layout, capture_split_x=split_x)


def _preview_result(capture: Callable[[Path], Path], is_dual: bool) -> tuple[bytes, str]:
    with tempfile.TemporaryDirectory() as tmp:
        preview_path = capture(Path(tmp))
        raw = preview_path.read_bytes()
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Không đọc được ảnh xem trước từ camera.")
        with Image.open(BytesIO(raw)) as im:
            layout, split_x = _capture_layout(im.info, im.size, im.getexif().get(274, 1))
        if is_dual and layout == "single":
            # Explicit UI choice supplies the layout for older capture adapters.
            layout, split_x = "dual_side_by_side", frame.shape[1] // 2
        diagnostics = analyze_camera_frame_ipkit(
            frame, is_dual=layout == "dual_side_by_side", split_x=split_x
        )
        if preview_path.with_name(f"{preview_path.stem}.burst.json").is_file():
            try:
                deepfake_text = _pillar_text_from_file(preview_path)
            except Exception as exc:  # noqa: BLE001 - preview phụ không được xoá chẩn đoán quang học
                deepfake_text = type(exc).__name__
            diagnostics = f"{diagnostics}\n\n{deepfake_text}" if diagnostics else deepfake_text
        else:
            diagnostics = _append_deepfake_text(
                diagnostics, frame, capture_layout=layout, capture_split_x=split_x
            )
    return raw, diagnostics


def _unlink_matching_file(path: Path, expected_sha256: str | None = None) -> None:
    """Xoá file artifact do dialog tạo; nếu có hash thì không xoá file đã bị đổi."""
    try:
        if not path.is_file():
            return
        if expected_sha256 is not None and (
            hashlib.sha256(path.read_bytes()).hexdigest().lower()
            != expected_sha256.lower()
        ):
            return
        path.unlink()
    except OSError:
        pass


def discard_capture_artifacts(path: Path, capture_dir: Path) -> None:
    """Bỏ capture chưa được accept cùng burst sidecar do chính dialog tạo.

    Chỉ đụng file ngay trong ``capture_dir``. Frame burst chỉ bị xoá khi hash
    hiện tại còn khớp manifest; nếu user đã chỉnh sửa file, giữ nguyên thay vì
    xoá dữ liệu đã thay đổi.
    """
    try:
        root = capture_dir.resolve()
        target = path.resolve()
    except OSError:
        return
    if target.parent != root:
        return
    manifest = target.with_name(f"{target.stem}.burst.json")
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_bytes().decode("utf-8"))
            sha_map = data.get("sha256") if isinstance(data, dict) else None
            names = data.get("frames") if isinstance(data, dict) else None
            if isinstance(sha_map, dict) and isinstance(names, list):
                for name in names:
                    if isinstance(name, str) and Path(name).name == name and ".." not in name:
                        expected = sha_map.get(name)
                        if isinstance(expected, str):
                            _unlink_matching_file(root / name, expected)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass
        manifest.unlink(missing_ok=True)
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass


def _capture_result(
    capture: Callable[[Path], Path], out_dir: Path
) -> tuple[Path, bytes, str, str]:
    path = capture(out_dir)
    raw = path.read_bytes()
    try:
        pillar_text = _pillar_text_from_file(path)
        pillar_error = ""
    except Exception as exc:  # noqa: BLE001 - giữ PNG gốc để phân tích dù bảng trụ lỗi
        pillar_text = ""
        pillar_error = type(exc).__name__
    return path, raw, pillar_text, pillar_error


class _CameraSignals(QObject):
    completed = Signal(object, str)


class _CameraWorker(QRunnable):
    """Native camera I/O can finish after cancellation. Always signal cleanup."""

    def __init__(self, task: Callable[[], object], reader: threading.Thread | None = None) -> None:
        super().__init__()
        self.task = task
        self.reader = reader
        self.cancelled = threading.Event()
        self.signals = _CameraSignals()

    def run(self) -> None:
        value, error = None, ""
        try:
            # A still capture or probe can follow Stop immediately. Wait for
            # DirectShow to release its handle here, never in the dialog slot.
            if self.reader is not None and not self.cancelled.is_set():
                self.reader.join(timeout=2.0)
                if self.reader.is_alive():
                    raise RuntimeError("Camera đang đóng phiên xem trước. Hãy thử lại.")
            if not self.cancelled.is_set():
                value = self.task()
        except Exception as exc:  # noqa: BLE001 - surface device/decode failures through Qt signals
            error = sanitize_exception_text(exc)
        finally:
            try:
                self.signals.completed.emit(value, error)
            except RuntimeError:
                pass


class _LiveFaceDetection:
    """One immutable camera sample. Only the GUI consumes a finished result."""

    def __init__(self, frame: np.ndarray, seq: int) -> None:
        self.frame = frame
        self.seq = seq
        self.face = None
        self.done = threading.Event()
        self.cancelled = threading.Event()

    def run(self) -> None:
        try:
            if not self.cancelled.is_set():
                from imageguard.forensics.ml.face_detect import (
                    detect_primary_face_details,
                )

                det = detect_primary_face_details(self.frame, detect_max_side=640)
                if det is not None:
                    self.face = (det[0], det[2])
        except Exception:  # A missing overlay must not stop the camera.
            logging.getLogger(__name__).debug("Camera overlay unavailable", exc_info=True)
        finally:
            self.done.set()


class CameraCaptureDialog(QDialog):
    """Hộp thoại chụp một khung hình thô từ webcam máy tính hoặc camera ngoài."""

    def __init__(self, parent=None, *, out_dir: Path | None = None) -> None:
        super().__init__(parent)
        self._out_dir = Path(out_dir) if out_dir is not None else data_root() / "captures"
        self._worker: _CameraWorker | None = None
        self._operation: str | None = None
        self._closed = False
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(33)
        self._live_timer.timeout.connect(self._on_live_tick)
        self._pending_live_index: int | None = None
        self._live_detector: _LiveFaceDetection | None = None
        self._live_next_detection = 1
        self._live_running = False
        self._live_frame_lock = threading.Lock()
        self._live_latest_frame: np.ndarray | None = None
        self._live_frame_seq = 0
        self._live_shown_seq = 0
        self._live_reader_thread: threading.Thread | None = None
        self._live_reader_error = ""
        self._live_tick_count = 0
        self._live_last_ts = 0.0
        self._live_fps = 0.0
        self._live_face = None
        # Frame that produced the current landmarks; used to track them on newer frames.
        self._live_face_frame: np.ndarray | None = None
        self.captured_path: Path | None = None
        self.setWindowTitle(strings.CAMERA_DIALOG_TITLE)
        self.setMinimumSize(560, 480)
        self.resize(700, 580)
        self._build()

    @staticmethod
    def _shrink(widget) -> None:
        widget.setMinimumWidth(0)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        if not widget.toolTip() and hasattr(widget, "text"):
            txt = widget.text().strip()
            if txt:
                widget.setToolTip(txt)

    def _build(self) -> None:
        lay = QVBoxLayout(self)

        self.rad_webcam = QRadioButton(strings.CAMERA_SOURCE_WEBCAM)
        self.rad_webcam.setChecked(True)
        self._shrink(self.rad_webcam)
        lay.addWidget(self.rad_webcam)

        usb_row = QHBoxLayout()
        self.rad_usb = QRadioButton(strings.CAMERA_SOURCE_USB)
        self._shrink(self.rad_usb)
        self.spin_usb = QSpinBox()
        self.spin_usb.setRange(1, 5)
        self.spin_usb.setValue(1)
        self.spin_usb.setEnabled(False)
        usb_row.addWidget(self.rad_usb, 1)
        usb_row.addWidget(self.spin_usb)
        lay.addLayout(usb_row)

        self.rad_dual = QRadioButton(strings.CAMERA_SOURCE_DUAL)
        self._shrink(self.rad_dual)
        lay.addWidget(self.rad_dual)

        self.rad_iot = QRadioButton(strings.CAMERA_SOURCE_IOT)
        self._shrink(self.rad_iot)
        lay.addWidget(self.rad_iot)
        self.edit_url = QLineEdit()
        self.edit_url.setPlaceholderText("http://192.168.1.100:8080/shot.jpg")
        self.edit_url.setEnabled(False)
        lay.addWidget(self.edit_url)

        self.chk_burst = QCheckBox(strings.CAMERA_BURST_CHECK)
        self.chk_burst.setToolTip(strings.CAMERA_BURST_HINT)
        self._shrink(self.chk_burst)
        self._burst_enabled = True
        self.chk_burst.blockSignals(True)
        self.chk_burst.setChecked(True)
        self.chk_burst.blockSignals(False)
        self.chk_burst.toggled.connect(self._on_burst_toggled)
        lay.addWidget(self.chk_burst)

        for rad in (self.rad_webcam, self.rad_usb, self.rad_dual, self.rad_iot):
            rad.toggled.connect(self._on_source_changed)
        self.spin_usb.valueChanged.connect(self._on_source_changed)

        self.lbl_preview = QLabel("Chưa có ảnh xem trước")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(560, 315)
        self.lbl_preview.setStyleSheet(
            "border:1px solid #d1d5db; background:#f9fafb; color:#6b7280;"
        )
        lay.addWidget(self.lbl_preview, 1)

        self.lbl_err = QLabel("")
        self.lbl_err.setWordWrap(True)
        self.lbl_err.setStyleSheet("color:#b91c1c;")
        lay.addWidget(self.lbl_err)

        self.lbl_probe_info = QLabel("")
        self.lbl_probe_info.setWordWrap(True)
        self.lbl_probe_info.setStyleSheet("color:#1e40af; font-size:12px;")
        lay.addWidget(self.lbl_probe_info)

        tool_row = QHBoxLayout()
        self.btn_probe = QPushButton(strings.CAMERA_BTN_PROBE)
        self.btn_probe.clicked.connect(self.probe_ports)
        self.btn_live = QPushButton(strings.CAMERA_BTN_LIVE_START)
        self.btn_live.clicked.connect(self._toggle_live_preview)
        self.btn_preview = QPushButton("Xem thử thiết bị")
        self.btn_preview.clicked.connect(self.preview_now)
        for b in (self.btn_probe, self.btn_live, self.btn_preview):
            self._shrink(b)
            tool_row.addWidget(b, 1)
        lay.addLayout(tool_row)

        action_row = QHBoxLayout()
        self.btn_capture = QPushButton("Chụp khung hình")
        apply_a11y(self.btn_capture, strings.A11Y_CAMERA_OPEN)
        self.btn_capture.clicked.connect(self.capture_now)
        self.btn_cancel = QPushButton(strings.BTN_CANCEL)
        self.btn_cancel.clicked.connect(self.reject)
        self._shrink(self.btn_capture)
        self._shrink(self.btn_cancel)
        action_row.addWidget(self.btn_capture, 2)
        action_row.addWidget(self.btn_cancel, 1)
        lay.addLayout(action_row)

        post_row = QHBoxLayout()
        self.btn_accept_frame = QPushButton(strings.CAMERA_BTN_ACCEPT_FRAME)
        self.btn_accept_frame.clicked.connect(self.accept)
        self.btn_accept_frame.setVisible(False)
        self.btn_retake = QPushButton(strings.CAMERA_BTN_RETAKE)
        self.btn_retake.clicked.connect(self._retake_capture)
        self.btn_retake.setVisible(False)
        post_row.addStretch(1)
        post_row.addWidget(self.btn_retake)
        post_row.addWidget(self.btn_accept_frame)
        lay.addLayout(post_row)

    def probe_ports(self) -> None:
        """Start a port probe and update the suggestion when it completes."""
        self.stop_live_preview()
        self._start_job("probe", partial(probe_camera_indices, max_index=4))

    def _show_ports(self, found: list[int]) -> None:
        if not found:
            self.lbl_probe_info.setText("Không tìm thấy thiết bị camera cục bộ (index 0..3).")
            return
        ext = [idx for idx in found if idx >= 1]
        if ext:
            self.spin_usb.setValue(int(ext[0]))
        names = friendly_camera_names()
        labeled = ", ".join(format_camera_label(idx, names) for idx in found)
        lines = [
            f"Thiết bị phát hiện: {found}",
            f"Tên thiết bị hệ thống: {labeled}",
        ]
        if len(found) == 1:
            lines.append(strings.CAMERA_SINGLE_LIMIT)
        self.lbl_probe_info.setText("\n".join(lines))

    def _on_burst_toggled(self, checked: bool) -> None:
        self._burst_enabled = bool(checked)

    def _burst_selected(self) -> bool:
        return self._burst_enabled and (
            self.rad_webcam.isChecked() or self.rad_usb.isChecked()
        )

    def _capture_burst(self, device_index: int, out_dir: Path) -> Path:
        from imageguard.ingest.camera_burst import capture_device_burst

        primary, _manifest = capture_device_burst(
            device_index, out_dir, frame_count=5
        )
        return primary

    def _on_source_changed(self, *_args) -> None:
        self.stop_live_preview()
        self._sync_inputs()

    def _sync_inputs(self) -> None:
        idle = self._worker is None
        single = self.rad_webcam.isChecked() or self.rad_usb.isChecked()
        self.spin_usb.setEnabled(idle and (self.rad_usb.isChecked() or self.rad_dual.isChecked()))
        self.edit_url.setEnabled(idle and self.rad_iot.isChecked())
        self.chk_burst.setEnabled(idle and single)
        self.btn_live.setEnabled(idle and single)
        if not single:
            self._burst_enabled = False
            if self.chk_burst.isChecked():
                self.chk_burst.setChecked(False)

    def _toggle_live_preview(self) -> None:
        if self._live_timer.isActive():
            self.stop_live_preview()
        else:
            self.start_live_preview()

    def _preview_target_size(self) -> tuple[int, int, float]:
        rect = self.lbl_preview.contentsRect()
        pw = max(420, int(rect.width()))
        ph = max(236, int(rect.height()))
        dpr = max(
            1.0,
            float(self.devicePixelRatioF() if hasattr(self, "devicePixelRatioF") else 1.0),
        )
        return pw, ph, dpr

    def _set_preview_bgr(self, bgr: np.ndarray) -> bool:
        if not isinstance(bgr, np.ndarray) or bgr.size == 0 or bgr.ndim != 3:
            return False
        pw, ph, dpr = self._preview_target_size()
        tw = max(1, round(pw * dpr))
        th = max(1, round(ph * dpr))
        h, w = bgr.shape[:2]
        scale = min(tw / max(1, w), th / max(1, h), 1.0)
        if scale < 1.0:
            nw = max(1, round(w * scale))
            nh = max(1, round(h * scale))
            render = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            render = bgr
        pix = ndarray_to_qpixmap(render)
        if pix.isNull():
            return False
        if dpr > 1.0:
            pix.setDevicePixelRatio(dpr)
        self.lbl_preview.setPixmap(pix)
        return True

    def _live_reader_loop(self, idx: int) -> None:
        # VideoCapture is opened, read and released by this thread. Releasing
        # it from stop_live_preview while read() is blocked can crash the
        # DirectShow backend or leave the device stuck until restart.
        failures = 0
        cap = None
        try:
            if not self._live_running:
                return
            cap = _open_capture(idx)
            if not cap.isOpened():
                raise RuntimeError(f"Không mở được thiết bị camera (index={idx}) để xem trực tiếp.")
            while self._live_running and not self._closed:
                ok, frame = cap.read()
                if ok and _is_valid_bgr_frame(frame):
                    failures = 0
                    with self._live_frame_lock:
                        if not self._live_running:
                            break
                        self._live_latest_frame = frame
                        self._live_frame_seq += 1
                else:
                    failures += 1
                    if failures >= 45:
                        raise RuntimeError("Camera ngừng trả khung hình (đã thử đọc 45 lần).")
                    time.sleep(0.005)
        except Exception as exc:  # noqa: BLE001 - report through the GUI timer
            message = f"Lỗi camera: {sanitize_exception_text(exc)}"
            with self._live_frame_lock:
                if self._live_running:
                    self._live_reader_error = message
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    logging.getLogger(__name__).debug("Camera release failed", exc_info=True)
            if self._live_reader_thread is threading.current_thread():
                self._live_reader_thread = None

    def start_live_preview(self) -> None:
        if self._worker is not None or self._closed or self._live_timer.isActive():
            return
        if not (self.rad_webcam.isChecked() or self.rad_usb.isChecked()):
            self.lbl_err.setText("Xem trực tiếp chỉ hỗ trợ Webcam hoặc Camera USB đơn lẻ.")
            return
        self._pending_live_index = 0 if self.rad_webcam.isChecked() else int(self.spin_usb.value())
        self.lbl_err.setText("")
        self.lbl_probe_info.setText("Đang mở camera…")
        self.btn_live.setText(strings.CAMERA_BTN_LIVE_STOP)
        self._live_timer.start()
        self._start_pending_reader()

    def _start_pending_reader(self) -> None:
        # An immediate restart must not revive a blocked open/read from the
        # previous session. Its owner clears the thread only after release.
        if self._live_reader_thread is not None or self._pending_live_index is None:
            return
        idx, self._pending_live_index = self._pending_live_index, None
        with self._live_frame_lock:
            self._live_latest_frame = None
            self._live_frame_seq = 0
            self._live_shown_seq = 0
            self._live_reader_error = ""
        self._live_running = True
        self._live_tick_count = 0
        self._live_next_detection = 1
        self._live_last_ts = time.perf_counter()
        self._live_fps = 0.0
        self._live_face = None
        self._live_face_frame = None
        reader = threading.Thread(
            target=self._live_reader_loop,
            args=(idx,),
            name="CameraLiveReader",
            daemon=True,
        )
        self._live_reader_thread = reader
        try:
            reader.start()
        except RuntimeError as exc:
            self._live_reader_thread = None
            self.stop_live_preview()
            self.lbl_err.setText(sanitize_exception_text(exc))

    def stop_live_preview(self) -> None:
        if self._live_timer.isActive():
            self._live_timer.stop()
        self._pending_live_index = None
        if self._live_detector is not None:
            self._live_detector.cancelled.set()
            self._live_detector = None
        with self._live_frame_lock:
            self._live_running = False
            self._live_latest_frame = None
            self._live_frame_seq = 0
            self._live_shown_seq = 0
            self._live_reader_error = ""
        self._live_face = None
        self._live_face_frame = None
        if self.lbl_probe_info.text() == "Đang mở camera…":
            self.lbl_probe_info.clear()
        if hasattr(self, "btn_live"):
            self.btn_live.setText(strings.CAMERA_BTN_LIVE_START)

    def _on_live_tick(self) -> None:
        if self._closed:
            self.stop_live_preview()
            return
        if self._pending_live_index is not None:
            self._start_pending_reader()
            return
        if not self._live_running:
            return
        with self._live_frame_lock:
            seq = self._live_frame_seq
            frame = self._live_latest_frame
            reader_error = self._live_reader_error
        if reader_error:
            self.stop_live_preview()
            self.lbl_err.setText(reader_error)
            return
        if frame is None or not _is_valid_bgr_frame(frame):
            return
        new_frame = seq != self._live_shown_seq
        detector = self._live_detector
        ready = detector is not None and detector.done.is_set()
        if not new_frame and not ready:
            return
        if new_frame:
            self._live_shown_seq = seq
            self._live_tick_count += 1
            now = time.perf_counter()
            dt = now - self._live_last_ts
            self._live_last_ts = now
            if dt > 0:
                inst = 1.0 / dt
                self._live_fps = inst if self._live_fps <= 0 else 0.75 * self._live_fps + 0.25 * inst

        if ready:
            self._live_detector = None
            self._live_face = detector.face if 0 <= seq - detector.seq <= 5 else None
            self._live_face_frame = detector.frame if self._live_face is not None else None
        # If YuNet falls behind, skip missed scans and submit just the latest
        # sample. Keep presenting camera frames while inference is in flight.
        if self._live_detector is None and self._live_tick_count >= self._live_next_detection:
            self._live_next_detection = self._live_tick_count + 5
            self._live_detector = _LiveFaceDetection(frame, seq)
            QThreadPool.globalInstance().start(self._live_detector.run)
        if (
            self._live_face is not None and self._live_face_frame is not None
            and not (ready and detector.seq == seq)
        ):
            # Detection runs every fifth frame. Track its landmarks onto the
            # displayed frame so the box cannot lag behind the face.
            previous = self._live_face_frame
            if previous.shape != frame.shape:
                self._live_face = None
                self._live_face_frame = None
            else:
                from imageguard.evaluation.tracker_compositor import (
                    correct_stale_pose_transform,
                )

                bbox, landmarks = self._live_face
                try:
                    corrected_pose = correct_stale_pose_transform(
                        previous, frame, bbox, landmarks
                    )
                except Exception:  # noqa: BLE001 - overlay must not stop the preview
                    corrected_pose = None
                if corrected_pose is None:
                    self._live_face = None
                    self._live_face_frame = None
                else:
                    corrected, mat_full = corrected_pose
                    x, y, w, h = bbox
                    corners = np.array(
                        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                        dtype=np.float32,
                    )
                    moved = cv2.transform(corners[None], mat_full)[0]
                    bx0, bx1 = float(moved[:, 0].min()), float(moved[:, 0].max())
                    by0, by1 = float(moved[:, 1].min()), float(moved[:, 1].max())
                    self._live_face = (
                        (
                            round(bx0),
                            round(by0),
                            max(1, round(bx1 - bx0)),
                            max(1, round(by1 - by0)),
                        ),
                        corrected,
                    )
                    self._live_face_frame = frame

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        luma = float(np.mean(gray))
        clip_hi = float(np.mean(gray >= 240) * 100.0)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        warn = detect_exposure_warning(frame) or ""
        face_bbox, landmarks = self._live_face if self._live_face is not None else (None, None)
        status = f"FPS: {self._live_fps:.1f} · Sáng: {luma:.0f}/255 · Nét: {sharp:.0f}"
        hud = draw_live_hud(
            frame,
            face_bbox=face_bbox,
            landmarks=landmarks,
            status_line=status,
            warning_line=warn,
        )
        self._set_preview_bgr(hud)
        diag = (
            f"{strings.CAMERA_LIVE_RUNNING.format(fps=self._live_fps)}\n"
            f"Luma: {luma:.1f}/255 · Bão hòa: {clip_hi:.1f}% · Độ nét: {sharp:.0f}"
            + (f"\nCảnh báo: {warn}" if warn else "")
        )
        self.lbl_probe_info.setText(diag)

    def _capture_request(self) -> Callable[[Path], Path]:
        """Snapshot Qt inputs on the GUI thread before dispatching native I/O."""
        if self._burst_selected():
            idx = 0 if self.rad_webcam.isChecked() else int(self.spin_usb.value())
            return partial(self._capture_burst, idx)
        if self.rad_webcam.isChecked():
            return partial(capture_device_frame, 0)
        if self.rad_usb.isChecked():
            return partial(capture_device_frame, int(self.spin_usb.value()))
        if self.rad_dual.isChecked():
            return partial(capture_dual_device_frames, 0, int(self.spin_usb.value()))
        return partial(capture_iot_http_frame, self.edit_url.text())

    def _set_busy(self, busy: bool) -> None:
        for control in (
            self.btn_probe,
            self.btn_live,
            self.btn_preview,
            self.btn_capture,
            self.rad_webcam,
            self.rad_usb,
            self.rad_dual,
            self.rad_iot,
            self.chk_burst,
        ):
            control.setEnabled(not busy)
        if busy:
            self.btn_accept_frame.setEnabled(False)
            self.btn_retake.setEnabled(False)
        else:
            pending = self.captured_path is not None
            self.btn_accept_frame.setEnabled(pending and self.btn_accept_frame.isVisible())
            self.btn_retake.setEnabled(pending and self.btn_retake.isVisible())
        self._sync_inputs()

    def _show_frame_preview(self, raw: bytes) -> bool:
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None and self._set_preview_bgr(frame):
            return True
        pix = QPixmap()
        if not pix.loadFromData(raw):
            return False
        pw, ph, dpr = self._preview_target_size()
        tw, th = max(1, round(pw * dpr)), max(1, round(ph * dpr))
        if pix.width() > tw or pix.height() > th:
            pix = pix.scaled(
                tw,
                th,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        if dpr > 1.0:
            pix.setDevicePixelRatio(dpr)
        self.lbl_preview.setPixmap(pix)
        return True

    def _retake_capture(self) -> None:
        self.stop_live_preview()
        if self.captured_path is not None:
            discard_capture_artifacts(self.captured_path, self._out_dir)
        self.captured_path = None
        self.lbl_preview.clear()
        self.lbl_preview.setText("Chưa có ảnh xem trước")
        self.lbl_probe_info.setText("")
        self.btn_accept_frame.setVisible(False)
        self.btn_retake.setVisible(False)
        self._set_busy(False)

    def _start_job(self, operation: str, task: Callable[[], object]) -> None:
        if self._worker is not None or self._closed:
            return
        self.lbl_err.setText("")
        worker = _CameraWorker(task, self._live_reader_thread)
        self._worker, self._operation = worker, operation
        worker.signals.completed.connect(self._on_completed)
        self._set_busy(True)
        # The application pool outlives a cancelled/deleted modal dialog.
        QThreadPool.globalInstance().start(worker)

    @Slot(object, str)
    def _on_completed(self, value: object, error: str) -> None:
        worker, operation = self._worker, self._operation
        self._worker, self._operation = None, None
        if self._closed:
            if operation == "capture" and isinstance(value, tuple) and value:
                discard_capture_artifacts(Path(value[0]), self._out_dir)
            return
        self._set_busy(False)
        if worker is None or worker.cancelled.is_set():
            return
        if error:
            self.lbl_err.setText(error)
            return
        if operation == "probe":
            self._show_ports(value)
        elif operation == "preview":
            raw, diagnostics = value
            if not self._show_frame_preview(raw):
                self.lbl_err.setText("Không hiển thị được ảnh xem trước từ camera.")
                return
            self.lbl_probe_info.setText(diagnostics)
        elif operation == "capture":
            path, raw, pillar_text, pillar_error = value
            self.captured_path = path
            if not self._show_frame_preview(raw):
                self.lbl_err.setText("Không hiển thị được khung đã chụp.")
                self.captured_path = None
                return
            self.lbl_probe_info.setText(pillar_text)
            if pillar_error:
                self.lbl_err.setText(pillar_error)
            self.btn_accept_frame.setVisible(True)
            self.btn_retake.setVisible(True)
            self._set_busy(False)

    def preview_now(self) -> None:
        self.stop_live_preview()
        self._start_job("preview", partial(_preview_result, self._capture_request(),
                                           self.rad_dual.isChecked()))

    def capture_now(self) -> None:
        if self._worker is not None or self._closed:
            return
        self.stop_live_preview()
        self.captured_path = None
        self._start_job("capture", partial(_capture_result, self._capture_request(), self._out_dir))

    def done(self, result: int) -> None:
        self._closed = True
        self.stop_live_preview()
        if result != QDialog.DialogCode.Accepted and self.captured_path is not None:
            discard_capture_artifacts(self.captured_path, self._out_dir)
            self.captured_path = None
        if self._worker is not None:
            self._worker.cancelled.set()
        super().done(result)

    def showEvent(self, event) -> None:
        self._closed = False
        self.captured_path = None
        self.btn_accept_frame.setVisible(False)
        self.btn_retake.setVisible(False)
        self._set_busy(self._worker is not None)
        super().showEvent(event)
