"""Giám sát họp trực tuyến — chụp cửa sổ/màn hình định kỳ và cảnh báo dấu hiệu Deepfake.

Kịch bản ứng dụng: người tham gia cuộc họp nghi ngờ đối tác đang dùng face-swap
(ví dụ camera chính trên Google Meet đã bị gắn deepfake qua OBS Virtual Camera).
Họ mở cửa sổ này, chọn *Cửa sổ cuộc họp* (tự dò cửa sổ Google Meet/Zoom/Teams),
*Màn hình cuộc họp* hoặc *Camera trực tiếp*; mỗi chu kỳ, ứng dụng chụp một khung,
chấm bằng đúng bộ dò Deepfake của engine rồi hiển thị cảnh báo kèm bằng chứng cục
bộ. Đây là *sàng lọc dấu hiệu*, không phải phán quyết.

RULE CỨNG như workers.py: worker không chạm QWidget; mọi cập nhật qua signal;
cancel = cooperative threading.Event.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QGuiApplication, QScreen
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import Verdict
from imageguard.core.paths import data_root
from imageguard.forensics.video import FrameAnalyzer, FrameScanResult
from imageguard.forensics.video.meeting import verify_meeting_frame
from imageguard.ingest.camera import has_camera_signal, open_camera_capture
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import sanitize_exception_text
from imageguard.ui.results_folder import open_results_directory
from imageguard.ui.widgets.camera_utils import friendly_camera_names
from imageguard.ui.widgets.fitted_image import FittedImage
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap
from imageguard.ui.widgets.meeting_tab import TabReceiver
from imageguard.ui.widgets.video_deepfake_dialog import (
    _box_iou,
    _draw_frame_overlay,
    _select_suspicious_boxes,
)
from imageguard.ui.widgets.window_capture import (
    WindowInfo,
    grab_window_bgr,
    is_browser_meeting,
    list_visible_windows,
    qimage_to_bgr,
    sort_windows_for_meeting,
    window_caption,
    window_exists,
    window_minimized,
)

_MEETING_METHOD_KEYS: tuple[tuple[str, str], ...] = (
    ("deepfake_effort", "Effort"),
    ("deepfake_physics", "Vật lý"),
    ("deepfake_screen", "CoC"),
    ("deepfake_ml", "GenConViT"),
)
_MEETING_DEFAULT_METHODS: tuple[str, ...] = (
    "deepfake_effort",
    "deepfake_physics",
    "deepfake_screen",
)
_MEETING_CAMERA_SLOTS = 4
_PREVIEW_MIN_W = 480
_OVERLAY_CACHE_MAX = 40

_MEETING_DISCLAIMER = (
    "Sàng lọc dấu hiệu trên ảnh chụp cửa sổ/màn hình/camera cuộc họp — không "
    "khẳng định người trong cuộc họp là AI, không chứng minh danh tính. Mỗi chu "
    "kỳ chỉ chấm một khung; nguồn đã qua nén/hiển thị nên tín hiệu vật lý cảm "
    "biến có thể mất. Dùng kết quả để quyết định xác minh qua kênh khác, không "
    "làm căn cứ pháp lý."
)

_MEETING_LIMITATIONS = (
    "chỉ chấm một khung mỗi chu kỳ, không phải toàn bộ thời lượng cuộc họp",
    "cảnh báo đỏ cần vùng mặt chồng lấp ở 2/3 lần quét gần nhất, không xác định danh tính",
    "khung là ảnh chụp cửa sổ/màn hình đã qua hiển thị/nén — không phải pixel cảm biến gốc",
    "nguồn Cửa sổ chờ khi đổi tab Meet hoặc thu nhỏ nguồn, dùng Tab Meet để chạy nền",
    "tab được chọn có thể chuyển trang, hãy dừng chia sẻ trước khi dùng tab đó cho việc khác",
    "vùng cửa sổ ImageGuard bị che trên ảnh đem chấm để tránh tự chụp lại",
    "một khung có thể có nhiều mặt; cảnh báo không quy kết danh tính người nào",
    "không định danh người tham gia; cảnh báo chỉ là dấu hiệu cần xác minh",
)


def grab_screen_bgr(screen: QScreen | None) -> np.ndarray | None:
    """Chụp toàn bộ ``screen`` (WId 0) sang BGR; ``None`` nếu không chụp được."""
    if screen is None:
        return None
    pixmap = screen.grabWindow(0)
    if pixmap.isNull():
        return None
    try:
        return qimage_to_bgr(pixmap.toImage())
    except ValueError:
        return None


def _wait_reason(wid: int, title: str) -> str:
    if window_minimized(wid):
        return strings.MEETING_GUARD_WAIT_MINIMIZED
    if is_browser_meeting(title) and window_exists(wid) and window_caption(wid) != title:
        return strings.MEETING_GUARD_WAIT_TAB
    return ""


def _capture_window(wid: int, title: str, cancel=None):
    reason = _wait_reason(wid, title)
    if reason or (cancel is not None and cancel.is_set()):
        return None, reason
    frame = grab_window_bgr(wid)
    reason = _wait_reason(wid, title)
    return (None if reason else frame), reason


class _CaptureSignals(QObject):
    ready = Signal(int, object, str)


class _WindowCapture(QRunnable):
    """One native call at a time. No widget access or queued frame backlog."""

    def __init__(self, gen, wid, title, cancel):
        super().__init__()
        self.gen, self.wid, self.title = gen, wid, title
        self.cancel = cancel
        self.signals = _CaptureSignals()

    def run(self):
        if not self.cancel.is_set():
            frame, reason = _capture_window(self.wid, self.title, self.cancel)
            if not self.cancel.is_set():
                self.signals.ready.emit(self.gen, frame, reason)


class _MeetingScanSignals(QObject):
    finished = Signal(int, object, object, object)  # gen, result, frame, analyzer
    failed = Signal(int, str)  # gen, message


class _MeetingScanWorker(QRunnable):
    """Chấm một khung màn hình trên nền — khởi tạo analyzer lười trong worker."""

    def __init__(
        self,
        analyzer: FrameAnalyzer | None,
        cfg: ThresholdSet,
        methods: list[str],
        frame: np.ndarray,
        frame_index: int,
        timestamp_s: float,
        gen: int,
        digital: bool,
        save: bool,
        peer_review: bool = False,
    ) -> None:
        super().__init__()
        self._analyzer = analyzer
        self._cfg = cfg
        self._methods = methods
        self._frame = frame
        self._frame_index = frame_index
        self._timestamp_s = timestamp_s
        self._gen = gen
        self._digital = digital
        self._peer_review = peer_review
        self._save = save
        self.png = None
        self.cancelled = threading.Event()
        self.signals = _MeetingScanSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
        if self.cancelled.is_set():
            return
        try:
            analyzer = self._analyzer
            if analyzer is None:
                analyzer = FrameAnalyzer(self._methods, self._cfg)
            if self.cancelled.is_set():
                return
            result = analyzer.analyze(
                self._frame,
                frame_index=self._frame_index,
                timestamp_s=self._timestamp_s,
                source_name="meeting-screen",
                cancel=self.cancelled,
            )
            if self._digital and not self.cancelled.is_set():
                verify_meeting_frame(
                    result, self._frame, self._cfg, self.cancelled, peer_review=self._peer_review
                )
            if self.cancelled.is_set():
                return
            boxes = _select_suspicious_boxes(result) or []
            suspicious = result.verdict is Verdict.SUSPICIOUS_INDICATION
            if suspicious and not boxes and len(result.face_boxes) == 1:
                boxes = result.face_boxes
                result.warnings.append(
                    "Thiếu bằng chứng vùng mặt; dùng khung mặt duy nhất."
                )
            overlay = _draw_frame_overlay(
                self._frame, result.face_boxes, suspicious, boxes if suspicious else None
            )
            if self._save and suspicious:
                with contextlib.suppress(cv2.error):
                    ok, encoded = cv2.imencode(".png", overlay)
                    if ok:
                        self.png = encoded
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
            if self.cancelled.is_set():
                return
            self.signals.failed.emit(self._gen, sanitize_exception_text(exc))
            return
        if not self.cancelled.is_set():
            self.signals.finished.emit(self._gen, result, (overlay, boxes, self.png), analyzer)


class _CameraFeed(threading.Thread):
    """One owner for OpenCV, including release. Qt only polls the latest frame."""

    def __init__(self, index: int) -> None:
        super().__init__(daemon=True, name="MeetingCamera")
        self.index = index
        self.cancel = threading.Event()
        self.last_signal = time.monotonic()
        self.error = ""
        self._sample: tuple[float, np.ndarray] | None = None
        self._consumed = 0.0

    def run(self) -> None:
        cap = None
        failure = strings.MEETING_GUARD_ERR_CAMERA_FMT.format(idx=self.index)
        try:
            if self.cancel.is_set():
                return
            cap = open_camera_capture(self.index)
            if cap is None or not cap.isOpened():
                self.error = failure
                return
            while not self.cancel.is_set():
                ok, frame = cap.read()
                if self.cancel.is_set():
                    break
                if (ok and isinstance(frame, np.ndarray) and frame.ndim == 3
                        and frame.shape[2] == 3 and frame.size and frame.dtype == np.uint8
                        and has_camera_signal(frame)):
                    self.last_signal = time.monotonic()
                    self._sample = self.last_signal, frame.copy()
                else:
                    self._sample = None
                self.cancel.wait(0.025)
        except Exception:  # noqa: BLE001 - don't expose native driver errors
            self.error = failure
        finally:
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()

    def latest(self, *, preview: bool = False) -> np.ndarray | None:
        sample = self._sample
        if sample is None or self.cancel.is_set() or self.error:
            return None
        stamp, frame = sample
        if time.monotonic() - stamp > 1.5:
            return None
        if not preview:
            if stamp <= self._consumed:
                return None
            self._consumed = stamp
        return frame


class MeetingGuardDialog(QDialog):
    """Giám sát một màn hình/camera trong cuộc họp và cảnh báo dấu hiệu Deepfake."""

    def __init__(self, cfg: ThresholdSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(strings.MEETING_GUARD_TITLE)
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setSizeGripEnabled(True)
        self.setMinimumSize(960, 660)
        self.resize(1280, 820)
        self._window_wait = ""
        self._tab: TabReceiver | None = None
        self._capture_cancel = threading.Event()
        self._capture_busy = False
        self._scan_requested = False
        self._cfg = cfg
        self._closed = False
        self._running = False
        self._scanning = False
        self._analyzer: FrameAnalyzer | None = None
        self._worker: _MeetingScanWorker | None = None
        # Native inference may outlive this dialog. Never join it on the GUI thread.
        self._pool = QThreadPool.globalInstance()
        self._scan_index = 0
        self._alert_count = 0
        self._failed_scans = 0
        self._session_gen = 0
        self._records: list[dict[str, Any]] = []
        self._overlay_cache: dict[int, np.ndarray] = {}
        self._overlay_keys: deque[int] = deque()
        self._recent_suspicious = deque(maxlen=2)
        self._session_dir: Path | None = None
        self._session_finalized = False
        self._started_at: datetime | None = None
        self._started_monotonic = 0.0
        self._started_source = "screen:primary"
        self._started_screen_name = "—"
        self._started_camera_index: int | None = None
        self._started_window_title = ""
        self._windows: list[WindowInfo] = []
        self._started_methods: list[str] = []
        self._degraded_methods: list[str] = []
        self._base_title = strings.MEETING_GUARD_TITLE
        self._screens: list[QScreen] = list(QGuiApplication.screens())
        self._camera: _CameraFeed | None = None
        self._retiring_cameras: dict[int, _CameraFeed] = {}
        self._last_overlay_until: float = 0.0

        self._next_scan_timer = QTimer(self)
        self._next_scan_timer.setSingleShot(True)
        self._next_scan_timer.timeout.connect(self._request_scan)
        self._preview_timer = QTimer(self)
        self._preview_timer.timeout.connect(self._preview_tick)

        self._build()

    # ---------------------------------------------------------------- layout

    def _build(self) -> None:
        root = QVBoxLayout(self)

        self.banner = QLabel(strings.MEETING_GUARD_IDLE)
        self.banner.setWordWrap(True)
        self.banner.setMinimumHeight(58)
        self.banner.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        apply_a11y(self.banner, strings.A11Y_MEETING_GUARD_BANNER)
        self._set_banner(strings.MEETING_GUARD_IDLE, "idle")
        root.addWidget(self.banner)

        body_widget = QWidget()
        body = QHBoxLayout(body_widget)
        body.setContentsMargins(0, 0, 0, 0)

        left = QVBoxLayout()
        self.lbl_preview = FittedImage()
        self.lbl_preview.setMinimumSize(_PREVIEW_MIN_W, 320)
        self.lbl_preview.setWordWrap(True)
        self.lbl_preview.setStyleSheet(
            "background: #111827; color: #9ca3af; border: 1px solid #374151;"
        )
        self.scan_image = FittedImage()
        self.scan_image.setStyleSheet(self.lbl_preview.styleSheet())
        self.views = QStackedWidget()
        self.views.addWidget(self.lbl_preview)
        self.views.addWidget(self.scan_image)
        left.addWidget(self.views, 1)
        review_row = QHBoxLayout()
        self.scan_caption = QLabel("Đang chờ kết quả đầu tiên")
        self.scan_caption.setWordWrap(True)
        review_row.addWidget(self.scan_caption, 1)
        self.btn_result = QPushButton("Xem kết quả")
        self.btn_result.setFixedWidth(self.btn_result.fontMetrics().horizontalAdvance("Xem trực tiếp") + 36)
        self.btn_result.setCheckable(True)
        self.btn_result.setEnabled(False)
        self.btn_result.toggled.connect(self._toggle_result)
        review_row.addWidget(self.btn_result)
        left.addLayout(review_row)
        self.lbl_status = QLabel()
        self.lbl_status.setWordWrap(True)
        left.addWidget(self.lbl_status)
        body.addLayout(left, 3)

        right = QVBoxLayout()
        source_row = QHBoxLayout()
        source_row.addWidget(QLabel(strings.MEETING_GUARD_SOURCE))
        self.cmb_source = QComboBox()
        self.cmb_source.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.cmb_source.addItem(strings.MEETING_GUARD_SOURCE_SCREEN, "screen")
        self.cmb_source.addItem(strings.MEETING_GUARD_SOURCE_WINDOW, "window")
        self.cmb_source.addItem(strings.MEETING_GUARD_SOURCE_CAMERA, "camera")
        self.cmb_source.addItem("Tab Meet chạy nền (Chrome / Edge)", "tab")
        apply_a11y(self.cmb_source, strings.A11Y_MEETING_GUARD_SOURCE)
        self.cmb_source.currentIndexChanged.connect(self._on_source_changed)
        source_row.addWidget(self.cmb_source, 1)
        right.addLayout(source_row)

        target_row = QHBoxLayout()
        self.lbl_target = QLabel(strings.MEETING_GUARD_SCREEN)
        target_row.addWidget(self.lbl_target)
        self.cmb_target = QComboBox()
        self.cmb_target.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        target_row.addWidget(self.cmb_target, 1)
        self.btn_refresh_windows = QPushButton(strings.MEETING_GUARD_WINDOW_REFRESH)
        self.btn_refresh_windows.setToolTip(strings.MEETING_GUARD_WINDOW_HINT)
        apply_a11y(self.btn_refresh_windows, strings.A11Y_MEETING_GUARD_WINDOW_REFRESH)
        self.btn_refresh_windows.clicked.connect(self._refresh_window_list)
        self.btn_refresh_windows.setVisible(False)
        target_row.addWidget(self.btn_refresh_windows)
        right.addLayout(target_row)
        self.btn_tab = QPushButton("Giám sát tab chạy nền")
        self.btn_tab.clicked.connect(self._select_tab_source)
        right.addWidget(self.btn_tab)
        self.tab_hint = QLabel(
            "Mở Meet trong Chrome hoặc Edge mặc định. Bấm Bắt đầu, rồi chọn tab Meet. "
            "Giữ cả hai tab mở. Chỉ thu hình, không thu âm."
        )
        self.tab_hint.setWordWrap(True)
        right.addWidget(self.tab_hint)
        self._populate_targets()

        methods_box = QGroupBox(strings.MEETING_GUARD_METHODS)
        methods_grid = QGridLayout(methods_box)
        self._method_checks: dict[str, QCheckBox] = {}
        for i, (spec, label) in enumerate(_MEETING_METHOD_KEYS):
            chk = QCheckBox(label)
            chk.setChecked(spec in _MEETING_DEFAULT_METHODS)
            chk.setToolTip(strings.METHOD_LABEL.get(spec, label))
            apply_a11y(chk, f"{strings.A11Y_MEETING_GUARD_METHODS}: {label}")
            methods_grid.addWidget(chk, i // 2, i % 2)
            self._method_checks[spec] = chk
        self.chk_review = QCheckBox("Đối chiếu AI theo mặt")
        self.chk_review.setChecked(True)
        self.chk_review.setToolTip(
            "GenConViT và SBI kiểm tra thêm từng mặt trên tab, cửa sổ hoặc màn hình. "
            "Cần thêm thời gian và các mô hình cục bộ. Có thể tắt để quét nhanh."
        )
        methods_grid.addWidget(self.chk_review, 2, 0, 1, 2)
        self._method_checks["deepfake_effort"].toggled.connect(self._sync_review)
        self._sync_review()
        right.addWidget(methods_box)

        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("Chu kỳ quét"))
        self.spin_interval = QSpinBox()
        self.spin_interval.setRange(3, 60)
        self.spin_interval.setValue(8)
        self.spin_interval.setSuffix(" s")
        apply_a11y(self.spin_interval, strings.A11Y_MEETING_GUARD_INTERVAL)
        interval_row.addWidget(self.spin_interval)
        interval_row.addStretch(1)
        right.addLayout(interval_row)

        self.chk_save = QCheckBox(strings.MEETING_GUARD_SAVE)
        self.chk_save.setChecked(True)
        self.chk_save.setToolTip(
            "Lưu khung nghi vấn làm bằng chứng cục bộ; JSON vẫn ghi mọi lần quét."
        )
        right.addWidget(self.chk_save)
        self.chk_beep = QCheckBox(strings.MEETING_GUARD_BEEP)
        self.chk_beep.setChecked(True)
        right.addWidget(self.chk_beep)

        # Keep Start/Stop reachable on a short display or at high DPI.
        settings = QWidget()
        settings.setLayout(right)
        settings_scroll = QScrollArea()
        settings_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(settings)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.addWidget(settings_scroll, 1)
        run_row = QHBoxLayout()
        self.btn_start = QPushButton(strings.MEETING_GUARD_START)
        apply_a11y(self.btn_start, strings.A11Y_MEETING_GUARD_START)
        self.btn_start.clicked.connect(self._start)
        self.btn_stop = QPushButton(strings.MEETING_GUARD_STOP)
        apply_a11y(self.btn_stop, strings.A11Y_MEETING_GUARD_STOP)
        self.btn_stop.clicked.connect(self._stop)
        self.btn_stop.setEnabled(False)
        run_row.addWidget(self.btn_start, 1)
        run_row.addWidget(self.btn_stop, 1)
        right.addLayout(run_row)

        self.btn_open_folder = QPushButton(strings.MEETING_GUARD_OPEN_FOLDER)
        self.btn_open_folder.setEnabled(False)
        apply_a11y(
            self.btn_open_folder,
            "Mở thư mục chứa ảnh khung và JSON, Markdown của phiên giám sát",
        )
        self.btn_open_folder.clicked.connect(self._open_session_folder)
        right.addWidget(self.btn_open_folder)
        right_host = QWidget()
        right_host.setLayout(right)
        right_host.setMinimumWidth(380)
        right_host.setMaximumWidth(450)
        body.addWidget(right_host, 2)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            [
                strings.MEETING_GUARD_COL_INDEX,
                strings.MEETING_GUARD_COL_TIME,
                strings.MEETING_GUARD_COL_VERDICT,
                strings.MEETING_GUARD_COL_SCORE,
                strings.MEETING_GUARD_COL_NOTE,
            ]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setStyleSheet("QTableWidget { border: 1px solid #d1d5db; }")
        self.table.cellClicked.connect(self._on_row_clicked)
        self.table.setToolTip("Bấm một dòng để xem khung đã phân tích trong 3 giây.")
        header = self.table.horizontalHeader()
        for col in (0, 1):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(2, 172)
        for col in (3, 4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)
        apply_a11y(self.table, strings.A11Y_MEETING_GUARD_TABLE)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(body_widget)
        splitter.addWidget(self.table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([520, 220])
        root.addWidget(splitter, 1)

    def _set_banner(self, text: str, kind: str) -> None:
        palette = {
            "idle": ("#f3f4f6", "#374151", "#9ca3af"),
            "running": ("#f3f4f6", "#374151", "#6b7280"),
            "clean": ("#f9fafb", "#4b5563", "#9ca3af"),
            "inconclusive": ("#fffbeb", "#92400e", "#d97706"),
            "alert": ("#fff7ed", "#b45309", "#ea580c"),
            "error": ("#faf5ff", "#6b21a8", "#a855f7"),
        }
        bg, fg, border = palette.get(kind, palette["idle"])
        self.banner.setText(text)
        self.banner.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border};"
            f" border-left: 5px solid {border}; border-radius: 4px;"
            " padding: 8px 10px; font-weight: 700; font-size: 14px;"
        )

    # -------------------------------------------------------------- capture

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._running and self._source() == "screen":
            self._auto_select_meeting_source()

    def _auto_select_meeting_source(self) -> None:
        """Nếu đang mở cửa sổ họp (Google Meet/Zoom/Teams) thì tự chọn nguồn Cửa sổ."""
        try:
            wins = sort_windows_for_meeting(list_visible_windows())
        except Exception:  # noqa: BLE001
            return
        if any(w.is_meeting_window for w in wins):
            idx = self.cmb_source.findData("window")
            if idx >= 0:
                self.cmb_source.setCurrentIndex(idx)

    def _source(self) -> str:
        return str(self.cmb_source.currentData() or "screen")

    def _select_tab_source(self, _checked: bool = False) -> None:
        self.cmb_source.setCurrentIndex(self.cmb_source.findData("tab"))

    def _populate_targets(self) -> None:
        self.cmb_target.blockSignals(True)
        self.cmb_target.clear()
        source = self._source()
        self.cmb_source.setToolTip(self.cmb_source.currentText())
        self.lbl_target.setVisible(source != "tab")
        self.cmb_target.setVisible(source != "tab")
        self.btn_tab.setVisible(source != "tab")
        self.tab_hint.setVisible(source == "tab")
        if source == "tab":
            self.btn_refresh_windows.hide()
            self.cmb_target.blockSignals(False)
            return
        if source == "camera":
            names = friendly_camera_names()
            for idx in range(_MEETING_CAMERA_SLOTS):
                label = (
                    f"[{idx}] {names[idx].strip()}"
                    if (0 <= idx < len(names) and names[idx].strip())
                    else f"[{idx}] Camera #{idx}"
                )
                self.cmb_target.addItem(label, idx)
            apply_a11y(self.cmb_target, strings.A11Y_MEETING_GUARD_CAMERA)
            self.lbl_target.setText(strings.MEETING_GUARD_CAMERA)
            self.cmb_target.setToolTip(strings.MEETING_GUARD_CAMERA_HINT)
            self.btn_refresh_windows.hide()
        elif source == "window":
            self._windows = sort_windows_for_meeting(list_visible_windows())
            for win in self._windows:
                label = win.title if len(win.title) <= 64 else f"{win.title[:61]}…"
                if win.is_meeting_window:
                    label += strings.MEETING_GUARD_WINDOW_TAG
                self.cmb_target.addItem(label, win.window_id)
            apply_a11y(self.cmb_target, strings.A11Y_MEETING_GUARD_WINDOW)
            self.lbl_target.setText(strings.MEETING_GUARD_WINDOW)
            self.cmb_target.setToolTip(strings.MEETING_GUARD_WINDOW_HINT)
            self.btn_refresh_windows.show()
        else:
            if not self._screens:
                self._screens = list(QGuiApplication.screens())
            for idx, screen in enumerate(self._screens):
                geo = screen.geometry()
                self.cmb_target.addItem(
                    f"{screen.name()} ({geo.width()}×{geo.height()})", idx
                )
            apply_a11y(self.cmb_target, strings.A11Y_MEETING_GUARD_SCREEN)
            self.lbl_target.setText(strings.MEETING_GUARD_SCREEN)
            self.cmb_target.setToolTip("")
            self.btn_refresh_windows.hide()
        self.cmb_target.blockSignals(False)

    def _on_source_changed(self, _index: int) -> None:
        if self._running:
            return
        self._release_camera()
        self._populate_targets()
        self._sync_review()
        self.btn_result.setChecked(False)
        self.lbl_preview.clear()
        self._set_banner(strings.MEETING_GUARD_IDLE, "idle")

    def _sync_review(self) -> None:
        self.chk_review.setVisible(self._source() != "camera")
        self.chk_review.setEnabled(
            not self._running and self._method_checks["deepfake_effort"].isChecked()
        )

    def _current_screen(self) -> QScreen | None:
        if not self._screens:
            self._screens = list(QGuiApplication.screens())
        data = self.cmb_target.currentData()
        if isinstance(data, int) and 0 <= data < len(self._screens):
            return self._screens[data]
        return QGuiApplication.primaryScreen()

    def _current_camera_index(self) -> int:
        data = self.cmb_target.currentData()
        return int(data) if isinstance(data, int) else 0

    def _current_window_id(self) -> int:
        data = self.cmb_target.currentData()
        return int(data) if isinstance(data, int) else 0

    def _current_window_title(self) -> str:
        wid = self._current_window_id()
        for win in self._windows:
            if win.window_id == wid:
                return win.title
        return ""

    def _refresh_window_list(self) -> None:
        """Dò lại cửa sổ sau khi người dùng mở/vào cuộc họp Google Meet."""
        if self._running or self._closed:
            return
        self._populate_targets()
        if self._source() == "window" and self.cmb_target.count() == 0:
            self._set_banner(strings.MEETING_GUARD_ERR_NO_WINDOW, "error")
        else:
            self._set_banner(strings.MEETING_GUARD_IDLE, "idle")

    def _source_label(self) -> str:
        if self._source() == "tab":
            return "browser-tab"
        if self._source() == "camera":
            return f"camera:[{self._current_camera_index()}]"
        if self._source() == "window":
            title = self._current_window_title()
            if len(title) > 60:
                title = f"{title[:57]}…"
            return f"window:{title or 'unknown'}"
        screen = self._current_screen()
        name = screen.name().strip() if screen else ""
        return f"screen:{name or 'primary'}"

    def _open_source(self) -> bool:
        self._release_camera()
        source = self._source()
        if source == "tab":
            try:
                self._tab = TabReceiver()
                if QDesktopServices.openUrl(QUrl(self._tab.url)):
                    return True
            except OSError:
                pass
            self._release_tab()
            self._set_banner("Không mở được trang chia sẻ tab trên máy này.", "error")
            return False
        if source == "camera":
            index = self._current_camera_index()
            previous = self._retiring_cameras.get(index)
            if previous is not None and previous.is_alive():
                self._set_banner("Camera đang đóng. Đợi thiết bị dừng rồi thử lại.", "idle")
                return False
            self._retiring_cameras.pop(index, None)
            self._camera = _CameraFeed(index)
            self._camera.start()
            return True
        if source == "window":
            wid = self._current_window_id()
            if not wid or not window_exists(wid):
                self._set_banner(strings.MEETING_GUARD_ERR_NO_WINDOW, "error")
                return False
        return True

    def _release_tab(self) -> None:
        if self._tab is not None:
            self._tab.close()
            self._tab = None

    def _release_camera(self) -> None:
        cap = self._camera
        self._camera = None
        if cap is not None:
            cap.cancel.set()
            self._retiring_cameras[cap.index] = cap

    def _camera_ready(self) -> bool:
        feed = self._camera
        if feed is None:
            return False
        if not feed.error and time.monotonic() - feed.last_signal < 10:
            return True
        message = feed.error or (
            "Camera không có hình sau 10 giây. Kiểm tra nắp che, ánh sáng hoặc chọn camera khác."
        )
        self._stop()
        self.lbl_preview.clear()
        self._set_banner(message, "error")
        self.lbl_status.setText(message)
        return False

    def _request_scan(self):
        if self._source() != "window":
            self._begin_scan()
            return
        self._scan_requested = True
        self._request_window()

    def _preview_tick(self):
        if self._source() == "window":
            if not self.isMinimized() and time.monotonic() >= self._last_overlay_until:
                self._request_window()
        else:
            self._refresh_preview()

    def _request_window(self):
        if self._capture_busy or not self._running or self._closed:
            return
        self._capture_busy = True
        task = _WindowCapture(
            self._session_gen, self._current_window_id(), self._started_window_title,
            self._capture_cancel,
        )
        task.signals.ready.connect(self._window_ready, Qt.ConnectionType.QueuedConnection)
        self._pool.start(task)

    def _window_ready(self, gen, frame, reason):
        if gen != self._session_gen or not self._running or self._closed:
            return
        self._capture_busy = False
        reason = reason or _wait_reason(self._current_window_id(), self._started_window_title)
        self._show_wait_reason(reason)
        if self._scan_requested:
            self._scan_requested = False
            self._begin_scan(None if reason else frame, captured=True)
        elif not reason and frame is not None and not self.isMinimized():
            if time.monotonic() >= self._last_overlay_until:
                self._show_frame(frame)

    def _show_wait_reason(self, reason):
        if reason == self._window_wait:
            return
        self._window_wait = reason
        if reason:
            self.lbl_preview.clear()
            self._recent_suspicious.clear()
            self._set_banner(reason, "inconclusive")
            self.lbl_status.setText(strings.MEETING_GUARD_WINDOW_HINT)
            self._preview_timer.setInterval(500)
        else:
            self._set_banner("Đã trở lại cửa sổ cuộc họp.", "running")
            self.lbl_status.clear()
            self._preview_timer.setInterval(80)

    def _grab_source_frame(self) -> np.ndarray | None:
        source = self._source()
        if source == "tab":
            return self._tab.latest() if self._tab is not None else None
        if source == "camera":
            return self._camera.latest() if self._camera else None
        if source == "window":
            # Chrome reuses the HWND across tabs. Discard a frame if the
            # selected meeting changed while PrintWindow was running.
            frame, reason = _capture_window(self._current_window_id(), self._started_window_title)
            self._show_wait_reason(reason)
            return frame
        return grab_screen_bgr(self._current_screen())

    def _mask_own_window(self, frame: np.ndarray) -> np.ndarray:
        """Che vùng cửa sổ ứng dụng trên ảnh chụp màn hình (tránh tự chụp lại)."""
        if self._source() != "screen" or not self.isVisible() or self.isMinimized():
            return frame
        screen = self._current_screen()
        if screen is None:
            return frame
        geo = screen.geometry()
        own = self.frameGeometry()
        x = own.x() - geo.x()
        y = own.y() - geo.y()
        h, w = frame.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(w, x + own.width()), min(h, y + own.height())
        if x1 > x0 and y1 > y0:
            frame[y0:y1, x0:x1] = 32
        return frame

    def _show_frame(self, bgr: np.ndarray) -> None:
        self.lbl_preview.set_source(ndarray_to_qpixmap(bgr))

    def _refresh_preview(self) -> None:
        if self._camera and not self._camera_ready():
            return
        if self._tab is not None and self._tab.ended.is_set():
            self._stop()
            self.lbl_preview.clear()
            self._set_banner("Đã ngừng chia sẻ tab. Bấm Bắt đầu để chọn lại.", "idle")
            return
        if self._closed or not self._running or self.isMinimized():
            return
        if time.monotonic() < self._last_overlay_until:
            return
        feed = self._tab or self._camera
        frame = feed.latest(preview=True) if feed else self._grab_source_frame()
        if frame is not None:
            self._show_frame(frame)
        elif self._camera:
            self.lbl_preview.clear()
            self._recent_suspicious.clear()

    # ------------------------------------------------------------- lifecycle

    def _start(self) -> None:
        if self._running or self._closed:
            return
        methods = [
            spec
            for spec, chk in self._method_checks.items()
            if chk.isChecked() and chk.isEnabled()
        ]
        if not methods:
            self._set_banner(strings.MEETING_GUARD_ERR_NO_METHOD, "error")
            return
        if not self._open_source():
            return

        self._running = True
        self._capture_cancel = threading.Event()
        self._capture_busy = False
        self._scan_requested = False
        self._window_wait = ""
        self._last_overlay_until = 0.0
        self.lbl_preview.clear()
        self._scanning = False
        self._scan_index = 0
        self._alert_count = 0
        self._failed_scans = 0
        self._session_gen += 1
        self._records.clear()
        self.btn_result.setChecked(False)
        self.btn_result.setEnabled(False)
        self.scan_image.clear()
        self.scan_caption.setText("Đang chờ kết quả phân tích đầu tiên")
        self._overlay_cache.clear()
        self._overlay_keys.clear()
        self._recent_suspicious.clear()
        self._table_clear()
        self._analyzer = None
        self._worker = None
        self._session_finalized = False
        self._session_dir = self._new_session_dir()
        self._started_at = datetime.now(UTC)
        self._started_monotonic = time.monotonic()
        self._started_methods = list(methods)
        self._degraded_methods = []
        self._started_source = self._source_label()
        if self._source() == "camera":
            self._started_camera_index = self._current_camera_index()
            self._started_screen_name = "—"
            self._started_window_title = ""
        elif self._source() == "window":
            self._started_camera_index = None
            self._started_screen_name = "—"
            self._started_window_title = self._current_window_title()
        elif self._source() == "tab":
            self._started_camera_index = None
            self._started_screen_name = "—"
            self._started_window_title = ""
        else:
            screen = self._current_screen()
            self._started_screen_name = (screen.name() or "primary") if screen else "—"
            self._started_camera_index = None
            self._started_window_title = ""
        self.setWindowTitle(self._base_title)
        self._btn_running(True)
        self._set_banner(strings.MEETING_GUARD_RUNNING, "running")
        self.lbl_status.setText(strings.MEETING_GUARD_RUNNING)
        self._preview_timer.start({"window": 80, "tab": 125, "camera": 100}.get(self._source(), 200))
        self._next_scan_timer.start(0)

    def _stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._session_gen += 1
        self._capture_cancel.set()
        self._release_tab()
        self._next_scan_timer.stop()
        self._preview_timer.stop()
        if self._worker is not None:
            self._worker.cancel()
        self._release_camera()
        self._finalize_session()
        if not self._records or self._window_wait:
            self._set_banner(strings.MEETING_GUARD_IDLE, "idle")
        self._window_wait = ""
        self.setWindowTitle(self._base_title)
        self.lbl_status.setText(
            strings.MEETING_GUARD_DONE_FMT.format(
                n=len(self._records),
                a=self._alert_count,
                folder=self._session_dir.name if self._session_dir else "—",
            )
        )
        self._btn_running(False)

    def _btn_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.cmb_source.setEnabled(not running)
        self.cmb_target.setEnabled(not running)
        self.spin_interval.setEnabled(not running)
        self.btn_refresh_windows.setEnabled(not running)
        self.btn_tab.setEnabled(not running)
        for chk in self._method_checks.values():
            chk.setEnabled(not running)
        self._sync_review()

    def _new_session_dir(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        return data_root() / "meeting_guard" / f"session-{stamp}"

    # ---------------------------------------------------------------- scanning

    def _begin_scan(self, frame=None, *, captured=False) -> None:
        if self._closed or not self._running:
            return
        if self._scanning:
            return
        if not captured:
            frame = self._grab_source_frame()
        if frame is None:
            if self._camera is not None:
                if self._camera_ready():
                    message = f"Đang chờ hình từ camera [{self._camera.index}]…"
                    self._set_banner(message, "running")
                    self.lbl_status.setText(message)
                    self._next_scan_timer.start(150)
                return
            if self._tab is not None:
                self.lbl_preview.clear()
                self._set_banner(
                    "Đang chờ khung mới từ tab đã chia sẻ." if self._tab.started
                    else "Hãy chọn tab Meet trên trang ImageGuard trong trình duyệt.",
                    "inconclusive",
                )
                self.lbl_status.setText("Đang chờ hình từ tab · chưa quét khung mới")
                self._next_scan_timer.start(1000)
                return
            if self._window_wait:
                self._next_scan_timer.start(1500)
                return
            self._failed_scans += 1
            self._set_banner(strings.MEETING_GUARD_ERR_CAPTURE, "error")
            self.lbl_status.setText(strings.MEETING_GUARD_ERR_CAPTURE)
            if self._failed_scans >= 5:
                self._stop()
                self.lbl_status.setText(
                    f"{strings.MEETING_GUARD_ERR_CAPTURE} · đã dừng sau 5 lần thử."
                )
                return
            self._next_scan_timer.start(5000)
            return
        frame = self._mask_own_window(frame)
        self._scanning = True
        self._scan_index += 1
        if not self.isMinimized() and time.monotonic() >= self._last_overlay_until:
            self._show_frame(frame)
        self.lbl_status.setText(
            f"{strings.MEETING_GUARD_SCANNING} (#{self._scan_index})"
        )
        worker = _MeetingScanWorker(
            self._analyzer,
            self._cfg,
            list(self._started_methods),
            frame,
            self._scan_index,
            time.monotonic() - self._started_monotonic,
            self._session_gen,
            self._source() != "camera",
            self.chk_save.isChecked(),
            self.chk_review.isChecked(),
        )
        worker.signals.finished.connect(self._on_scan_done, Qt.ConnectionType.QueuedConnection)
        worker.signals.failed.connect(self._on_scan_failed, Qt.ConnectionType.QueuedConnection)
        self._worker = worker
        self._pool.start(worker)

    def _regional_hits(self, result, boxes):
        # A vote belongs to one scan and one region, not to a participant ID.
        shape = (result.width, result.height)
        now = result.timestamp_s
        digest = result.frame_sha256 if self._source() == "tab" else None
        duration = sum(
            max(0.0, float(getattr(o, "duration_ms", 0) or 0))
            for o in result.outcomes
        ) / 1000.0
        horizon = 3 * self.spin_interval.value() + 10
        hits = max((
            1 + sum(
                prev_shape == shape
                and 0 <= now - then <= horizon + previous_duration + duration
                and (digest is None or digest != previous_digest)
                and any(_box_iou(box, previous) >= 0.5 for previous in prior)
                for (
                    then,
                    prev_shape,
                    prior,
                    previous_digest,
                    previous_duration,
                ) in self._recent_suspicious
            )
            for box in boxes
        ), default=0)
        self._recent_suspicious.append((now, shape, boxes, digest, duration))
        return hits

    def _on_scan_done(
        self,
        gen: int,
        result: FrameScanResult,
        rendered: tuple,
        analyzer: FrameAnalyzer,
    ) -> None:
        if gen != self._session_gen or (self._tab and self._tab.ended.is_set()):
            return
        self._analyzer = analyzer
        self._started_methods = list(analyzer.methods)
        if analyzer.degraded and not self._degraded_methods:
            self._degraded_methods = list(analyzer.degraded)
        self._worker = None
        if self._closed:
            return
        self._scanning = False
        self._failed_scans = 0
        is_suspicious = result.verdict is Verdict.SUSPICIOUS_INDICATION
        overlay, boxes, png = rendered
        if is_suspicious and not boxes:
            result.warnings.append("Chưa định vị được vùng mặt nghi vấn.")
        recent_hits = self._regional_hits(result, boxes)
        record = {
            "index": result.frame_index,
            "elapsed_s": round(result.timestamp_s, 1),
            "captured_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "verdict": result.verdict.value,
            "face_count": result.face_count,
            "suspicious_boxes": boxes,
            "regional_hits": recent_hits,
            "sharpness": round(result.sharpness, 1),
            "scan_ms": sum(o.duration_ms for o in result.outcomes),
            "warnings": list(result.warnings),
            "methods": [
                {
                    "spec": o.spec,
                    "verdict": o.verdict.value,
                    "score": None if o.score is None else round(o.score, 4),
                    "duration_ms": o.duration_ms,
                    "per_face_scores": o.evidence_summary.get("per_face_scores") or [],
                }
                for o in result.outcomes
            ],
            "evidence_file": None,
        }
        evidence = self._save_evidence(result, png, record)
        self._records.append(record)
        self._cache_overlay(result.frame_index, overlay)
        self.scan_caption.setText(f"Lần quét #{result.frame_index} · {result.face_count} mặt")
        self.scan_image.set_source(ndarray_to_qpixmap(self._overlay_cache[result.frame_index]))
        self.btn_result.setEnabled(True)
        self._append_row(record)

        if is_suspicious and recent_hits >= 2:
            self._alert_count += 1
            self._set_banner(
                strings.MEETING_GUARD_ALERT_FMT.format(n=self._alert_count), "alert"
            )
            self._notify_alert()
        elif is_suspicious:
            self._set_banner(
                strings.MEETING_GUARD_EARLY_FMT.format(n=recent_hits) if boxes
                else "Có dấu hiệu nghi vấn, chưa xác định được vùng mặt. Hãy ghim ô video.",
                "inconclusive",
            )
        elif result.face_count == 0:
            self._set_banner(strings.MEETING_GUARD_NO_FACE, "inconclusive")
        elif result.verdict is not Verdict.NO_INDICATION:
            self._set_banner(strings.MEETING_GUARD_INCONCLUSIVE, "inconclusive")
        else:
            self._set_banner(strings.MEETING_GUARD_CLEAN, "clean")

        self.lbl_status.setText(
            f"{strings.MEETING_GUARD_STATUS_FMT.format(n=len(self._records), a=self._alert_count)}"
            + (f" · {evidence}" if evidence else "")
            + ("" if self._running else " · đã dừng")
        )
        if self._degraded_methods and len(self._records) == 1:
            skipped = ", ".join(
                item.split(":", 1)[0] for item in self._degraded_methods
            )
            self.lbl_status.setText(self.lbl_status.text() + f" · bỏ: {skipped}")
        self._write_session_files()
        if not self._running:
            self._finalize_session()
            return
        if self._window_wait:
            self._set_banner(self._window_wait, "inconclusive")
            self.lbl_status.setText(strings.MEETING_GUARD_WINDOW_HINT)
            self._recent_suspicious.clear()
        elapsed = time.monotonic() - self._started_monotonic - result.timestamp_s
        self._next_scan_timer.start(max(100, round((self.spin_interval.value() - elapsed) * 1000)))

    def _on_scan_failed(self, gen: int, message: str) -> None:
        if gen != self._session_gen:
            return
        self._worker = None
        if self._closed:
            return
        self._scanning = False
        self._failed_scans += 1
        self._set_banner(message, "error")
        self.lbl_status.setText(message)
        if self._running and self._failed_scans >= 3:
            self._stop()
            self.lbl_status.setText(f"{message} · đã dừng sau 3 lần lỗi.")
            return
        if self._running:
            self._next_scan_timer.start(5000)

    def _notify_alert(self) -> None:
        if not self.chk_beep.isChecked():
            return
        with contextlib.suppress(Exception):
            QApplication.beep()
            QApplication.alert(self, 0)
        if not self.windowTitle().startswith("⚠"):
            self.setWindowTitle(f"⚠ {self._base_title}")

    # ------------------------------------------------------------------ table

    def _table_clear(self) -> None:
        self.table.setRowCount(0)

    def _append_row(self, record: dict[str, Any]) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        verdict_key = str(record["verdict"])
        verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
        color = strings.VERDICT_COLOR.get(verdict_key)
        says = [
            QTableWidgetItem(str(record["index"])),
            QTableWidgetItem(f"{record['elapsed_s']:.1f}".replace(".", ",")),
            QTableWidgetItem(verdict_txt),
            QTableWidgetItem(_scores_from_record(record)),
            QTableWidgetItem(
                " · ".join([f"{record['face_count']} mặt", *record["warnings"]])
            ),
        ]
        if color:
            says[2].setForeground(QColor(color))
            says[3].setForeground(QColor(color))
        says[3].setToolTip(_scores_from_record(record))
        if record["warnings"]:
            says[4].setToolTip("; ".join(record["warnings"]))
        for col, item in enumerate(says):
            self.table.setItem(row, col, item)
        self.table.scrollToBottom()

    def _toggle_result(self, checked: bool) -> None:
        self.views.setCurrentWidget(self.scan_image if checked else self.lbl_preview)
        self.btn_result.setText("Xem trực tiếp" if checked else "Xem kết quả")

    def _on_row_clicked(self, row: int, _col: int) -> None:
        if not 0 <= row < len(self._records):
            return
        record = self._records[row]
        overlay = self._overlay_cache.get(int(record["index"]))
        if overlay is None:
            overlay = self._load_evidence_overlay(record)
        if overlay is not None:
            self.btn_result.setChecked(False)
            self._last_overlay_until = time.monotonic() + 3
            self._show_frame(overlay)

    def _cache_overlay(self, index: int, overlay: np.ndarray) -> None:
        h, w = overlay.shape[:2]
        if w > 960:
            overlay = cv2.resize(
                overlay, (960, max(1, round(h * 960 / w))), interpolation=cv2.INTER_AREA
            )
        self._overlay_cache[int(index)] = overlay
        self._overlay_keys.append(int(index))
        while len(self._overlay_keys) > _OVERLAY_CACHE_MAX:
            old = self._overlay_keys.popleft()
            self._overlay_cache.pop(old, None)

    def _load_evidence_overlay(self, record: dict[str, Any]) -> np.ndarray | None:
        name = record.get("evidence_file")
        if not name or self._session_dir is None:
            return None
        path = self._session_dir / str(name)
        try:
            raw = np.fromfile(str(path), dtype=np.uint8)
        except OSError:
            return None
        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        return frame if frame is not None else None

    # --------------------------------------------------------------- evidence

    def _save_evidence(
        self,
        result: FrameScanResult,
        encoded: np.ndarray | None,
        record: dict[str, Any],
    ) -> str | None:
        if not self.chk_save.isChecked() or encoded is None:
            return None
        if result.verdict is not Verdict.SUSPICIOUS_INDICATION:
            return None
        if self._session_dir is None:
            return None
        folder = self._session_dir / "frames"
        name = f"scan_{result.frame_index:04d}_{result.verdict.value}.png"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            encoded.tofile(str(folder / name))
        except OSError:
            return None
        record["evidence_file"] = f"frames/{name}"
        return name

    def _write_session_files(self) -> None:
        if self._session_dir is None or not self._records:
            return
        try:
            self._session_dir.mkdir(parents=True, exist_ok=True)
            payload = self._session_payload()
            (self._session_dir / "meeting_guard.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
            (self._session_dir / "meeting_guard.md").write_text(
                self._session_markdown(payload), encoding="utf-8"
            )
            self.btn_open_folder.setEnabled(True)
        except OSError:
            pass

    def _session_payload(self) -> dict[str, Any]:
        ended = datetime.now(UTC)
        duration = (
            (ended - self._started_at).total_seconds() if self._started_at else 0.0
        )
        return {
            "kind": "meeting_guard_session",
            "started_at": self._started_at.isoformat(timespec="seconds")
            if self._started_at
            else "",
            "ended_at": ended.isoformat(timespec="seconds"),
            "duration_s": round(duration, 1),
            "source": self._started_source,
            "screen": self._started_screen_name,
            "camera_index": self._started_camera_index,
            "window_title": self._started_window_title or None,
            "methods": list(getattr(self, "_started_methods", [])),
            "interval_s": int(self.spin_interval.value()),
            "scans": list(self._records),
            "alert_scans": self._alert_count,
            "suspicious_scans": sum(
                1
                for rec in self._records
                if rec["verdict"] == Verdict.SUSPICIOUS_INDICATION.value
            ),
            "disclaimer": _MEETING_DISCLAIMER,
            "limitations": list(_MEETING_LIMITATIONS)
            + [f"bỏ bộ dò chưa sẵn sàng — {item}" for item in self._degraded_methods],
        }

    @staticmethod
    def _session_markdown(payload: dict[str, Any]) -> str:
        lines = [
            "# Phiên giám sát họp trực tuyến",
            "",
            f"- Bắt đầu: {payload['started_at']}",
            f"- Kết thúc: {payload['ended_at']}",
            f"- Thời lượng: {payload['duration_s']} giây",
            f"- Nguồn: {payload['source']}",
            f"- Màn hình: {payload['screen']}",
            f"- Camera: {payload['camera_index'] if payload['camera_index'] is not None else '—'}",
            f"- Cửa sổ: {payload.get('window_title') or '—'}",
            f"- Bộ dò: {', '.join(payload['methods']) or '—'}",
            f"- Chu kỳ: {payload['interval_s']} giây",
            f"- Số lần quét: {len(payload['scans'])}",
            f"- Số khung nghi vấn: {payload.get('suspicious_scans', 0)}",
            f"- Số lần cảnh báo xác nhận: {payload['alert_scans']}",
            "",
            "| # | Giây | Kết luận | Điểm | Mặt | Bằng chứng |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for rec in payload["scans"]:
            scores = _scores_from_record(rec)
            verdict = strings.VERDICT_LABEL.get(rec["verdict"], rec["verdict"])
            lines.append(
                f"| {rec['index']} | {rec['elapsed_s']} | {verdict} | {scores} | "
                f"{rec['face_count']} | {rec['evidence_file'] or '—'} |"
            )
        lines += [
            "",
            "## Giới hạn",
            "",
            *[f"- {item}" for item in payload["limitations"]],
            "",
            f"> {payload['disclaimer']}",
            "",
        ]
        return "\n".join(lines)

    def _finalize_session(self) -> None:
        if self._session_finalized:
            return
        self._session_finalized = True
        self._write_session_files()

    def _open_session_folder(self) -> None:
        if self._session_dir is None or not open_results_directory(self._session_dir):
            self.lbl_status.setText(strings.MEETING_GUARD_NO_SESSION)
            return
        self.lbl_status.setText(f"Đã mở: {self._session_dir.name}")

    # --------------------------------------------------------------- shutdown

    def _shutdown(self) -> None:
        if self._closed:
            return
        self._running = False
        self._session_gen += 1
        self._capture_cancel.set()
        self._release_tab()
        self._next_scan_timer.stop()
        self._preview_timer.stop()
        if self._worker is not None:
            self._worker.cancel()
        self._release_camera()
        self._finalize_session()
        self._closed = True

    def done(self, result: int) -> None:
        self._shutdown()
        super().done(result)

    def reject(self) -> None:
        self._shutdown()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown()
        super().closeEvent(event)


def _scores_from_record(record: dict[str, Any]) -> str:
    parts = [
        f"{m['spec']}={m['score']:.2f}".replace(".", ",")
        for m in record.get("methods", [])
        if m.get("score") is not None
    ]
    for method in record.get("methods", []):
        if method.get("spec") == "meeting_consensus":
            for i, face in enumerate(method.get("per_face_scores", []), 1):
                index = face.get("face_index")
                number = index + 1 if isinstance(index, int) else i
                parts.append(
                    f"Mặt {number} GenConViT {face['genconvit']:.2f} / SBI {face['sbi']:.2f}".replace(".", ",")
                )
    return " · ".join(parts) or "—"
