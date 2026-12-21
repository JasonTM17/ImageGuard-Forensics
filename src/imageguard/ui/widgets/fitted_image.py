"""Aspect-preserving previews that do not dictate the splitter's minimum size."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QResizeEvent
from PySide6.QtWidgets import QLabel, QSizePolicy


class FittedImage(QLabel):
    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self._source = QPixmap()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

    def clear(self) -> None:
        self._source = QPixmap()
        super().clear()

    def set_source(self, pixmap: QPixmap) -> None:
        self._source = pixmap
        self._fit()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        size = self.contentsRect().size()
        if not self._source.isNull() and not size.isEmpty():
            self.setPixmap(self._source.scaled(
                size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            ))
