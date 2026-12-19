"""Bộ chọn ảnh mẫu tổng hợp có hình xem trước."""

from __future__ import annotations

from pathlib import Path

import cv2
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap
from imageguard.ui.widgets.sample_dialog import generate_demo_sample, render_demo_sample


class SampleGalleryDialog(QDialog):
    def __init__(self, parent=None, *, out_dir: Path | None = None) -> None:
        super().__init__(parent)
        self._out_dir = out_dir
        self.selected_path: Path | None = None
        self.recommended_methods: list[str] = []
        self.setWindowTitle(strings.SAMPLE_GALLERY_TITLE)
        self.resize(660, 440)

        self.samples = QListWidget()
        self.samples.setViewMode(QListView.ViewMode.IconMode)
        self.samples.setMovement(QListView.Movement.Static)
        self.samples.setResizeMode(QListView.ResizeMode.Adjust)
        self.samples.setIconSize(QSize(126, 126))
        self.samples.setGridSize(QSize(190, 160))
        self.samples.setWordWrap(True)
        apply_a11y(self.samples, strings.SAMPLE_GALLERY_TITLE, strings.SAMPLE_GALLERY_HINT)

        self.lbl_error = QLabel()
        self.lbl_error.setWordWrap(True)
        for kind, label in strings.SAMPLE_GALLERY_LABELS.items():
            try:
                image = render_demo_sample(kind)
            except (RuntimeError, cv2.error):
                self.lbl_error.setText(strings.SAMPLE_GALLERY_FAILED)
                continue
            preview = ndarray_to_qpixmap(image).scaled(
                self.samples.iconSize(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            item = QListWidgetItem(QIcon(preview), label)
            item.setData(Qt.ItemDataRole.UserRole, kind)
            self.samples.addItem(item)
        if self.samples.count():
            self.samples.setCurrentRow(0)
        self.samples.itemClicked.connect(self._select)
        self.samples.itemActivated.connect(self._select)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(strings.BTN_CLOSE)
        buttons.rejected.connect(self.reject)
        layout = QVBoxLayout(self)
        hint = QLabel(strings.SAMPLE_GALLERY_HINT)
        hint.setWordWrap(True)
        layout.addWidget(hint)
        layout.addWidget(self.samples, 1)
        layout.addWidget(self.lbl_error)
        layout.addWidget(buttons)
        self.samples.setFocus()

    def _select(self, item: QListWidgetItem) -> None:
        if self.selected_path is not None:
            return
        kind = item.data(Qt.ItemDataRole.UserRole)
        try:
            path, methods = generate_demo_sample(kind, self._out_dir)
        except (OSError, RuntimeError, cv2.error):
            self.lbl_error.setText(strings.SAMPLE_GALLERY_FAILED)
            return
        self.selected_path = path
        self.recommended_methods = methods
        self.accept()
