"""Read-only monitoring window for two physical cameras."""

from __future__ import annotations

import time
from collections import deque

from PySide6.QtCore import Qt, QTimer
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
from imageguard.forensics.ml.multi_camera_forensics import format_suspect_camera_vi
from imageguard.ui import strings


def _number(value) -> str:
    return "—" if value is None else f"{value:.3f}".replace(".", ",")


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
        if self.demo:
            mode = (
                "MỘT CAMERA   /   Cùng khung hình trước và sau khi ghép"
                if session.single
                else "HAI CAMERA   /   Chỉ ghép mặt trên nguồn bên phải"
            )
            root.addWidget(self._label(mode, "hint"))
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
            reset.clicked.connect(lambda: self.wipe.setValue(0))
            tools.addWidget(reset)
            root.addLayout(tools)
        self.verdict = self._label("Chưa có kết quả", "title")
        self.metrics = self._label("Hướng cả hai camera về cùng một người.")
        self.timing = self._label("", "hint")
        for label in (self.verdict, self.metrics, self.timing):
            root.addWidget(label)
        root.addWidget(
            self._label(
                (
                    "Bộ dò luôn so ảnh gốc với toàn ảnh ghép. Thanh kéo chỉ đổi hình xem. "
                    if self.demo
                    else "Chỉ sàng lọc · Độ lệch tính theo lúc máy đọc xong hình. "
                )
                + "ArcFace đo độ giống khuôn mặt. Phiên này không ghi hình.",
                "hint",
            )
        )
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

    def _fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            self.expand.setText("Toàn màn hình   F11")
        else:
            self.showFullScreen()
            self.expand.setText("Thu nhỏ   F11")
        self._seen = [-1, -1]

    def _wipe_changed(self, value):
        self._seen[1] = -1
        self.split_text.setText(
            "Toàn ảnh gốc"
            if value == 100
            else "Toàn ảnh ghép"
            if not value
            else f"Gốc {value}%  /  Ghép {100 - value}%"
        )

    def _paint_split(self, pixmap, original):
        if not self.wipe.value():
            return
        h, w = original.shape[:2]
        source = QImage(
            original.data, w, h, original.strides[0], QImage.Format.Format_BGR888
        )
        x = round(pixmap.width() * self.wipe.value() / 100)
        painter = QPainter(pixmap)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setClipRect(0, 0, x, pixmap.height())
            painter.drawImage(pixmap.rect(), source)
            painter.setClipping(False)
            if x < pixmap.width():
                painter.fillRect(x - 1, 0, 2, pixmap.height(), QColor("#ffffff"))
                painter.setBrush(QColor("#ffffff"))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(x - 5, pixmap.height() // 2 - 5, 10, 10)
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
        self.status.setText(status)
        now = time.monotonic()
        for i, feed in enumerate(feeds):
            frame, box = feed.frame, self.previews[i]
            stale = now - feed.when > MAX_AGE
            if frame is None or feed.issue or stale:
                box.setText(feed.issue or "Đang chờ hình mới")
                self._presented[i].clear()
                self.health[i].setText(
                    "Mở nắp che trên viền màn hình hoặc thử lại với một USB."
                    if feed.issue.startswith("Ảnh đen")
                    else "Tạm ngưng đối chiếu"
                )
            elif self._seen[i] != feed.seq:
                self._seen[i] = feed.seq
                h, w = frame.shape[:2]
                image = QImage(
                    frame.data, w, h, frame.strides[0], QImage.Format.Format_BGR888
                )
                pixmap = QPixmap.fromImage(
                    image.scaled(
                        box.size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
                if self.demo and i == 1 and feed.original is not None:
                    self._paint_split(pixmap, feed.original)
                box.setPixmap(pixmap)
                recent = self._presented[i]
                if not recent or recent[-1][0] != feed.seq:
                    recent.append((feed.seq, now))
                rate = (len(recent) - 1) / max(0.001, now - recent[0][1])
                speed = f"{rate:.1f} FPS" if len(recent) > 1 else "Đang đo FPS"
                self.health[i].setText(
                    f"{w} × {h}   ·   {speed}   ·   Khung {feed.seq}"
                )
        self._render_scan(scan, now)

    def _render_scan(self, scan: Scan | None, now: float):
        if scan is None:
            processing = self.status.text().startswith("Đang phân tích")
            self.verdict.setText(
                "Đang chờ kết quả sàng lọc"
                if processing
                else "Chưa đủ dữ liệu để đối chiếu"
            )
            self.metrics.setText(
                "Kết quả sẽ cập nhật tự động."
                if processing
                else "Nhìn vào camera để bắt đầu."
                if self.session.single
                else "Hướng cả hai camera về cùng một người."
            )
            self.timing.clear()
            for label in self.scores:
                label.clear()
            return
        result = scan.result
        for label, key in zip(self.scores, ("left", "right"), strict=True):
            side = result[key]
            label.setText(
                f"CFA/SRM  {_number(side.get('physics_score'))}    ·    "
                f"GenConViT  {_number(side.get('ml_score'))}"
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
        elif result.get("suspect_camera") in ("left", "right", "undetermined"):
            title += " · " + format_suspect_camera_vi(
                result["suspect_camera"],
                left_label="Khung trái",
                right_label="Khung phải",
            )
        self.verdict.setText(title)
        pose = result.get("pose_sync") or {}
        self.metrics.setText(
            f"ArcFace  {_number(result.get('cos_id'))}    ·    "
            f"Độ lệch mắt (ΔEAR)  {_number(pose.get('ear_diff'))}    ·    "
            f"Độ lệch miệng (ΔMAR)  {_number(pose.get('mar_diff'))}"
        )
        self.timing.setText(
            f"Cặp #{scan.number}   ·   "
            + (
                "Cùng nguồn"
                if self.session.single
                else f"Lệch {scan.gap * 1000:.0f} ms"
            )
            + "   ·   "
            f"Phân tích {scan.duration:.2f} s   ·   Ảnh đã phân tích cách đây {now - scan.when:.1f} s"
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
