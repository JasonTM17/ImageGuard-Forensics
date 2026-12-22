"""Read-only monitoring window for two physical cameras."""

from __future__ import annotations

import time
from collections import deque

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
)

from imageguard.evaluation.multicam_live import MAX_AGE, LivePair, Scan
from imageguard.forensics.ml.multi_camera_forensics import (
    IDENTITY_STATUS_VI,
    format_suspect_camera_vi,
)
from imageguard.ui import strings


def _number(value) -> str:
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


def _preview_bgr(frame: np.ndarray, max_w: int, max_h: int) -> np.ndarray:
    """Fit a camera frame for a label without Qt's expensive smooth rescale."""
    height, width = frame.shape[:2]
    max_w, max_h = max(1, int(max_w)), max(1, int(max_h))
    if width <= 0 or height <= 0:
        return np.zeros((1, 1, 3), np.uint8)
    scale = min(max_w / width, max_h / height)
    target_w = max(1, round(width * scale))
    target_h = max(1, round(height * scale))
    if (target_w, target_h) == (width, height):
        return np.ascontiguousarray(frame)
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(
        frame, (target_w, target_h), interpolation=interpolation,
    ))


class MultiCamLiveDialog(QDialog):
    def __init__(self, parent, session: LivePair, labels: tuple[str, str]):
        super().__init__(parent)
        self.session = session
        self.demo = session.comparison is not None
        self.labels = labels
        self._started = False
        self._stopping = False
        self._seen = [-1, -1]
        self._presented = [deque(maxlen=32), deque(maxlen=32)]
        heading = (
            "Gương mặt gốc  /  Deepfake" if self.demo else "Quét Deepfake liên tục"
        )
        self.setWindowTitle(heading)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setSizeGripEnabled(True)
        self.resize(1080, 680)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setStyleSheet("""
            QDialog { background: #101928; }
            QLabel { color: #e4eef9; font-size: 14px; background: transparent; }
            QLabel#title { font-size: 21px; font-weight: 700; }
            QLabel#status { color: #83e5ce; font-weight: 600; }
            QLabel#hint { color: #b3c5db; font-size: 13px; }
            QFrame#card { background: #1b293d; border-radius: 10px; }
            QLabel#video { background: #080e17; border-radius: 6px; }
            QPushButton { background: #fae4df; color: #8d291a; font-weight: 600;
                          border: 0; border-radius: 7px; padding: 10px 20px; }
            QPushButton:hover { background: #ffccc2; }
            QPushButton#expand { background: #253853; color: #f1f6ff; }
            QPushButton#toggle_deepfake { background: #1d4ed8; color: #ffffff; }
            QPushButton#toggle_deepfake:hover { background: #2563eb; }
            QPushButton#toggle_deepfake_real { background: #253853; color: #f1f6ff; }
            QPushButton#toggle_deepfake_real:hover { background: #334e73; }
            QLabel#real { color:#60efce; font-weight:700; font-size:16px; }
            QLabel#fake { color:#ffae83; font-weight:700; font-size:16px; }
            QSlider::groove:horizontal { height:5px; border-radius:2px; background:#ffae83; }
            QSlider::sub-page:horizontal { background:#60efce; border-radius:2px; }
            QSlider::handle:horizontal { background:#fff; width:16px; margin:-6px 0; border-radius:8px; }
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 20)
        root.setSpacing(12)
        top = QHBoxLayout()
        title = self._label(heading, "title")
        title.setWordWrap(False)
        top.addWidget(title)
        top.addStretch()
        self.btn_toggle_deepfake = QPushButton(
            "Xem 2 camera gốc" if self.demo else "Gắn Deepfake Camera phụ"
        )
        self.btn_toggle_deepfake.setObjectName(
            "toggle_deepfake_real" if self.demo else "toggle_deepfake"
        )
        self.btn_toggle_deepfake.setAutoDefault(False)
        self.btn_toggle_deepfake.setToolTip(
            "Quay lại chế độ xem 2 camera gốc nguyên bản (không gắn mặt) để đối chứng sạch."
            if self.demo
            else "Chuyển sang chế độ 1 camera gốc + 1 camera gắn Deepfake trực tiếp "
            "(kèm thanh kéo rèm so sánh) để kiểm chứng phát hiện."
        )
        self.btn_toggle_deepfake.clicked.connect(self._toggle_deepfake_mode)
        if parent is None or self.session.single or not hasattr(parent, "_request_pair_monitor_switch"):
            self.btn_toggle_deepfake.hide()
        top.addWidget(self.btn_toggle_deepfake)
        self.expand = QPushButton("Toàn màn hình   F11")
        self.expand.setObjectName("expand")
        self.expand.setAutoDefault(False)
        self.expand.clicked.connect(self._fullscreen)
        self.shortcut = QShortcut(Qt.Key.Key_F11, self)
        self.shortcut.activated.connect(self._fullscreen)
        top.addWidget(self.expand)
        self.stop_button = QPushButton("Dừng quét")
        self.stop_button.setAutoDefault(False)
        self.stop_button.clicked.connect(self.reject)
        top.addWidget(self.stop_button)
        root.addLayout(top)
        self.status = self._label("Đang chờ phiên camera trước kết thúc…", "status")
        root.addWidget(self.status)
        row = QHBoxLayout()
        self.previews, self.health, self.scores = [], [], []
        for role, label in zip(("Chính", "Phụ"), labels, strict=True):
            card = QFrame()
            card.setObjectName("card")
            column = QVBoxLayout(card)
            if self.demo:
                original = role == "Chính"
                name = "01    GỐC" if original else "02    MÔ PHỎNG DEEPFAKE"
                column.addWidget(self._label(name, "real" if original else "fake"))
                column.addWidget(self._label(label, "hint"))
            else:
                column.addWidget(self._label(f"{role}   ·   {label}"))
            video = self._label("Đang chờ hình…", "video")
            video.setAlignment(Qt.AlignmentFlag.AlignCenter)
            video.setMinimumSize(240, 150)
            video.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.previews.append(video)
            column.addWidget(video, 1)
            self.health.append(self._label("Đang mở camera…", "hint"))
            self.scores.append(self._label(""))
            column.addWidget(self.health[-1])
            column.addWidget(self.scores[-1])
            row.addWidget(card, 1)
        root.addLayout(row, 1)
        if self.demo:
            tools = QHBoxLayout()
            tools.addWidget(self._label("So sánh khung phải"))
            self.wipe = QSlider(Qt.Orientation.Horizontal)
            self.wipe.setAccessibleName("Phần ảnh gốc hiển thị bên trái vạch chia")
            self.wipe.setRange(0, 100)
            self.wipe.setValue(0)
            self.wipe.valueChanged.connect(self._wipe_changed)
            tools.addWidget(self.wipe, 1)
            self.split_text = self._label("Toàn ảnh ghép", "fake")
            tools.addWidget(self.split_text)
            reset = QPushButton("Đặt lại")
            reset.setObjectName("expand")
            reset.setAutoDefault(False)
            reset.clicked.connect(self._reset_wipe)
            tools.addWidget(reset)
            root.addLayout(tools)
        self.verdict = self._label("Chưa có kết quả", "title")
        self.metrics = self._label("")
        self.timing = self._label("", "hint")
        for label in (self.verdict, self.metrics, self.timing):
            root.addWidget(label)
        if self.demo:
            self.wipe.setToolTip("Thanh kéo chỉ đổi hình xem. Bộ dò so toàn bộ hai ảnh.")
        self.metrics.setToolTip("ArcFace đo độ giống khuôn mặt. Phiên này không ghi hình.")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    @staticmethod
    def _label(text, name=""):
        label = QLabel()
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setObjectName(name)
        label.setWordWrap(True)
        label.setText(text)
        return label

    def _toggle_deepfake_mode(self) -> None:
        parent = self.parent()
        if parent is None or not hasattr(parent, "_request_pair_monitor_switch"):
            return
        want_demo = "" if self.demo else "pair"
        self.btn_toggle_deepfake.setEnabled(False)
        parent._request_pair_monitor_switch(want_demo)

    def _fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            self.expand.setText("Toàn màn hình   F11")
        else:
            self.showFullScreen()
            self.expand.setText("Thu nhỏ   F11")
        self._seen = [-1, -1]

    def _reset_wipe(self, _checked=False):
        self.wipe.setValue(0)

    def _wipe_changed(self, value):
        self._seen[1] = -1
        self.split_text.setText(
            "Toàn ảnh gốc"
            if value == 100
            else "Toàn ảnh ghép"
            if not value
            else f"Gốc {value}%  /  Ghép {100 - value}%"
        )

    @staticmethod
    def _set_text(label: QLabel, text: str) -> None:
        if label.text() != text:
            label.setText(text)

    def _paint_split(self, pixmap, original):
        if not self.wipe.value():
            return
        # The displayed pixmap is at physical resolution. Scale the original
        # to match physical pixels and draw in logical coordinates for HiDPI.
        dpr = max(1.0, float(pixmap.devicePixelRatio()))
        lw = pixmap.width() / dpr
        lh = pixmap.height() / dpr
        scaled = _preview_bgr(original, pixmap.width(), pixmap.height())
        h, w = scaled.shape[:2]
        source = QImage(
            scaled.data, w, h, scaled.strides[0], QImage.Format.Format_BGR888
        )
        if dpr > 1.0:
            source.setDevicePixelRatio(dpr)
        x = round(lw * self.wipe.value() / 100)
        painter = QPainter(pixmap)
        try:
            painter.setClipRect(QRectF(0.0, 0.0, float(x), lh))
            painter.drawImage(QRectF(0.0, 0.0, lw, lh), source)
            painter.setClipping(False)
            if x < lw:
                painter.fillRect(QRectF(x - 1.0, 0.0, 2.0, lh), QColor("#ffffff"))
                painter.setBrush(QColor("#ffffff"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QRectF(x - 5.0, lh * 0.5 - 5.0, 10.0, 10.0))
        finally:
            painter.end()

    def _tick(self):
        if self._stopping:
            if not self.session.running():
                self.timer.stop()
                super().done(0)
            return
        if not self._started:
            if self.parent()._cam_reader_thread is not None:
                return
            valid = (
                self.parent()._comparison_sources(self.session.single)
                == (self.session.indices, self.labels)
                if self.demo
                else self.parent()._selected_pair() == self.session.indices
            )
            if not valid:
                self.reject()
                return
            self._started = True
            try:
                self.session.start()
            except RuntimeError:
                self.status.setText("Không thể khởi động. Hãy dừng và mở lại.")
                self.timer.stop()
            return
        feeds, scan, status = self.session.snapshot()
        self._set_text(self.status, status)
        now = time.monotonic()
        for i, feed in enumerate(feeds):
            frame, box = feed.frame, self.previews[i]
            stale = now - feed.when > MAX_AGE
            if frame is None or feed.issue or stale:
                self._set_text(box, feed.issue or "Đang chờ hình mới")
                self._presented[i].clear()
                self._set_text(
                    self.health[i],
                    "Mở nắp che trên viền màn hình hoặc thử lại với một USB."
                    if feed.issue.startswith("Ảnh đen")
                    else "Tạm ngưng đối chiếu",
                )
            elif self._seen[i] != feed.seq:
                self._seen[i] = feed.seq
                if (
                    not isinstance(frame, np.ndarray) or frame.ndim != 3
                    or frame.shape[2] != 3 or frame.dtype != np.uint8 or not frame.size
                ):
                    self._set_text(box, "Khung hình không hợp lệ")
                    self._presented[i].clear()
                    self._set_text(self.health[i], "Tạm ngưng đối chiếu")
                    continue
                h, w = frame.shape[:2]
                dpr = max(
                    1.0,
                    float(box.devicePixelRatioF() if hasattr(box, "devicePixelRatioF") else 1.0),
                )
                pw = max(1, round(box.width() * dpr))
                ph = max(1, round(box.height() * dpr))
                eff_dpr = dpr
                if dpr > 1.0 and w <= pw and h <= ph:
                    display = np.ascontiguousarray(frame)
                    fit = max(w / max(1, box.width()), h / max(1, box.height()))
                    if dpr > 1.10 * fit:
                        eff_dpr = max(1.0, fit)
                else:
                    display = _preview_bgr(frame, pw, ph)
                dh, dw = display.shape[:2]
                image = QImage(
                    display.data, dw, dh, display.strides[0], QImage.Format.Format_BGR888
                )
                pixmap = QPixmap.fromImage(image)
                if eff_dpr > 1.0:
                    pixmap.setDevicePixelRatio(eff_dpr)
                if self.demo and i == 1 and feed.original is not None:
                    self._paint_split(pixmap, feed.original)
                box.setPixmap(pixmap)
                recent = self._presented[i]
                if not recent or recent[-1][0] != feed.seq:
                    recent.append((feed.seq, now))
                rate = (len(recent) - 1) / max(0.001, now - recent[0][1])
                speed = f"{rate:.1f} FPS" if len(recent) > 1 else "Đang đo FPS"
                self._set_text(
                    self.health[i],
                    f"{w} × {h}   ·   {speed}   ·   Khung {feed.seq}"
                    + (f"   ·   {feed.model_label}" if feed.model_label else ""),
                )
        self._render_scan(scan, now)

    def _render_scan(self, scan: Scan | None, now: float):
        if scan is None:
            processing = self.status.text().startswith("Đang phân tích")
            self._set_text(
                self.verdict,
                "Đang chờ kết quả sàng lọc"
                if processing
                else "Chưa đủ dữ liệu để đối chiếu",
            )
            self._set_text(self.metrics, "")
            self._set_text(self.timing, "")
            for label in self.scores:
                self._set_text(label, "")
            return
        result = scan.result
        for label, key in zip(self.scores, ("left", "right"), strict=True):
            side = result[key]
            self._set_text(
                label,
                f"CFA/SRM  {_number(side.get('physics_score'))}    ·    "
                f"GenConViT  {_number(side.get('ml_score'))}",
            )
        verdict = result["verdict"].value
        title = strings.VERDICT_LABEL.get(verdict, verdict)
        if result["identity_status"] == "missing_face":
            missing = [
                name
                for key, name in (("left", "trái"), ("right", "phải"))
                if not result[key]["face_detected"]
            ]
            title = "Chưa thấy rõ mặt ở khung " + " và ".join(missing)
        elif result["identity_status"] in (
            "duplicate_frame", "multiple_faces", "region_conflict", "sensor_conflict"
        ):
            title += " · " + IDENTITY_STATUS_VI[result["identity_status"]]
        elif result.get("suspect_camera") in ("left", "right", "undetermined"):
            title += " · " + format_suspect_camera_vi(
                result["suspect_camera"],
                left_label="Khung trái",
                right_label="Khung phải",
            )
        self._set_text(self.verdict, title)
        pose = result.get("pose_sync") or {}
        self._set_text(
            self.metrics,
            f"ArcFace  {_number(result.get('cos_id'))}    ·    "
            f"Độ lệch mắt (ΔEAR)  {_number(pose.get('ear_diff'))}    ·    "
            f"Độ lệch miệng (ΔMAR)  {_number(pose.get('mar_diff'))}",
        )
        self._set_text(
            self.timing,
            f"Cặp #{scan.number}   ·   "
            + (
                "Cùng nguồn"
                if self.session.single
                else f"Lệch {scan.gap * 1000:.0f} ms"
            )
            + "   ·   "
            f"Phân tích {scan.duration:.2f} s   ·   Ảnh đã phân tích cách đây {now - scan.when:.1f} s",
        )

    def done(self, result):
        if not self._stopping:
            self._stopping = True
            self.session.stop()
            self.stop_button.setEnabled(False)
            self.status.setText("Đang dừng phân tích và nhả hai camera…")
            for box in self.previews:
                box.clear()
            self.timer.start(50)
        if not self.session.running():
            self.timer.stop()
            super().done(result)

    def reject(self):
        self.done(0)
