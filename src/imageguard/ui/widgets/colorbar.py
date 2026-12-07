"""Thanh chú giải thang xác suất [0, 1] cho bản đồ nhiệt TruFor."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap


class ProbabilityColorbar(QWidget):
    """Hiển thị thang màu JET cố định [0,00 .. 1,00] kèm mốc ngưỡng TruFor."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(2)

        self.lbl_title = QLabel("Thang xác suất TruFor [0,00 – 1,00]")
        self.lbl_title.setStyleSheet("font-size:11px; color:#374151;")
        lay.addWidget(self.lbl_title)

        ramp = np.linspace(0, 255, 256, dtype=np.uint8)[None, :]
        ramp_2d = np.repeat(ramp, 14, axis=0)
        bar_bgr = cv2.applyColorMap(ramp_2d, cv2.COLORMAP_JET)
        self.lbl_bar = QLabel()
        self.lbl_bar.setPixmap(ndarray_to_qpixmap(bar_bgr))
        self.lbl_bar.setScaledContents(True)
        self.lbl_bar.setFixedHeight(14)
        lay.addWidget(self.lbl_bar)

        ticks = QHBoxLayout()
        ticks.setContentsMargins(0, 0, 0, 0)
        for text, align in (
            ("0,00", Qt.AlignmentFlag.AlignLeft),
            ("0,35", Qt.AlignmentFlag.AlignCenter),
            ("0,50", Qt.AlignmentFlag.AlignCenter),
            ("0,65", Qt.AlignmentFlag.AlignCenter),
            ("1,00", Qt.AlignmentFlag.AlignRight),
        ):
            lbl = QLabel(text)
            lbl.setAlignment(align)
            lbl.setStyleSheet("font-size:10px; color:#4b5563;")
            ticks.addWidget(lbl, 1)
        lay.addLayout(ticks)
