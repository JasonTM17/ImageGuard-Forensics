"""ImageCanvas — QGraphicsView zoom/pan + overlay layer.

numpy→QImage PHẢI .copy() — QImage giữ pointer tới buffer ndarray, ndarray
bị GC = dangling pointer crash. Đây là bug kinh điển của bridge này.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import (
    QDragEnterEvent,
    QDragMoveEvent,
    QDropEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
)

from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y


def ndarray_to_qimage(bgr: np.ndarray) -> QImage:
    """Convert to an owned QImage that can be passed back from a worker."""
    arr = np.asarray(bgr)
    if np.iscomplexobj(arr) or arr.dtype.kind not in "biuf":
        raise ValueError(f"Unsupported image dtype for QPixmap: {arr.dtype}")
    if arr.size == 0:
        return QImage()
    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        pixels = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        fmt = QImage.Format.Format_RGB888
    elif arr.ndim == 3 and arr.shape[2] == 1:
        pixels = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2RGB)
        fmt = QImage.Format.Format_RGB888
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pixels = arr
        fmt = QImage.Format.Format_BGR888
    elif arr.ndim == 3 and arr.shape[2] == 4:
        pixels = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
        fmt = QImage.Format.Format_RGBA8888
    else:
        raise ValueError(f"Unsupported image shape for QPixmap: {arr.shape}")
    pixels = np.ascontiguousarray(pixels)
    h, w, ch = pixels.shape
    return QImage(pixels.data, w, h, ch * w, fmt).copy()


def ndarray_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(ndarray_to_qimage(bgr))


def heat_to_qpixmap(
    heat: np.ndarray,
    base_shape: tuple[int, int],
    normalize: bool = True,
) -> QPixmap:
    from imageguard.forensics.localize.heatmap import render_heatmap

    target_h, target_w = int(base_shape[0]), int(base_shape[1])
    if target_h <= 0 or target_w <= 0:
        return QPixmap()
    hm = render_heatmap(heat, normalize=normalize)
    if hm.size == 0:
        return QPixmap()
    if hm.shape[:2] != (target_h, target_w):
        hm = cv2.resize(hm, (target_w, target_h))
    return ndarray_to_qpixmap(hm)


class ImageCanvas(QGraphicsView):
    image_dropped = Signal(Path)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._base: QGraphicsPixmapItem | None = None
        self._overlay: QGraphicsPixmapItem | None = None
        self._overlay_full: QPixmap | None = None
        self._overlay_alpha: float = 0.45
        self._split_ratio: float = 1.0
        self._split_line: QGraphicsLineItem | None = None
        self._user_transformed: bool = False
        self._pan_press_pos: QPoint | None = None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setAcceptDrops(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(140, 140)
        apply_a11y(self, strings.A11Y_CANVAS, strings.A11Y_CANVAS_DESC)
        self._show_placeholder()

    def _clear_split_line(self) -> None:
        if self._split_line is not None:
            self._scene.removeItem(self._split_line)
            self._split_line = None

    def _show_placeholder(self) -> None:
        self._scene.clear()
        self._base = None
        self._overlay = None
        self._overlay_full = None
        self._split_line = None
        self._split_ratio = 1.0
        self._user_transformed = False
        self._pan_press_pos = None
        self.resetTransform()
        text_item = self._scene.addText(strings.CANVAS_PLACEHOLDER)
        text_item.setDefaultTextColor(Qt.GlobalColor.darkGray)
        font = text_item.font()
        font.setPointSize(11)
        text_item.setFont(font)
        rect = text_item.boundingRect()
        text_item.setPos(-rect.width() / 2, -rect.height() / 2)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSceneRect(
            -rect.width() / 2 - 12,
            -rect.height() / 2 - 12,
            rect.width() + 24,
            rect.height() + 24,
        )
        self.centerOn(0, 0)

    def clear_image(self) -> None:
        self._show_placeholder()

    def set_image(self, bgr: np.ndarray) -> None:
        pm = ndarray_to_qpixmap(bgr)
        if pm.isNull():
            self.clear_image()
            return
        self._scene.clear()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._base = self._scene.addPixmap(pm)
        self._overlay = None
        self._overlay_full = None
        self._split_line = None
        self._split_ratio = 1.0
        self._user_transformed = False
        self._pan_press_pos = None
        self.resetTransform()
        self.setSceneRect(self._base.boundingRect())
        self.fitInView(self._base, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # fitInView lúc set_image có thể chạy TRƯỚC khi viewport có kích thước
        # cuối → ảnh zoom sai. Re-fit khi widget thay đổi kích thước (trừ khi user đã zoom/pan).
        if self._base is not None and not self._user_transformed:
            self.fitInView(self._base, Qt.AspectRatioMode.KeepAspectRatio)

    def set_overlay(self, pixmap: QPixmap | None, alpha: float = 0.45) -> None:
        self._overlay_full = pixmap
        self._overlay_alpha = float(alpha)
        self._render_split_overlay()

    def set_overlay_split(self, ratio: float) -> None:
        """Điều chỉnh rèm đối chiếu lớp phủ [0,0 .. 1,0] đồng bộ zoom/pan."""
        self._split_ratio = max(0.0, min(1.0, float(ratio)))
        self._render_split_overlay()

    def _render_split_overlay(self) -> None:
        if self._overlay is not None:
            self._scene.removeItem(self._overlay)
            self._overlay = None
        self._clear_split_line()
        full = self._overlay_full
        if full is None or full.isNull():
            return
        w, h = full.width(), full.height()
        if w <= 0 or h <= 0:
            return
        cut_w = round(w * self._split_ratio)
        if cut_w > 0:
            shown = full if cut_w >= w else full.copy(0, 0, cut_w, h)
            self._overlay = self._scene.addPixmap(shown)
            self._overlay.setOpacity(self._overlay_alpha)
        if 0 < cut_w < w:
            pen = QPen(Qt.GlobalColor.white)
            pen.setWidth(2)
            pen.setCosmetic(True)
            self._split_line = self._scene.addLine(float(cut_w), 0.0, float(cut_w), float(h), pen)

    def _zoom_step(self, zoom_in: bool) -> None:
        if self._base is None:
            return
        self._user_transformed = True
        factor = 1.25 if zoom_in else 0.8
        self.scale(factor, factor)

    def _pan_step(self, dx: int, dy: int) -> None:
        if self._base is not None:
            self._user_transformed = True
        self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - dx)
        self.verticalScrollBar().setValue(self.verticalScrollBar().value() - dy)

    def _reset_view(self) -> None:
        if self._base is not None:
            self._user_transformed = False
            self._pan_press_pos = None
            self.resetTransform()
            self.fitInView(self._base, Qt.AspectRatioMode.KeepAspectRatio)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if (
            self._base is not None
            and event.button() == Qt.MouseButton.LeftButton
            and self.dragMode() == QGraphicsView.DragMode.ScrollHandDrag
        ):
            self._pan_press_pos = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._base is not None
            and self._pan_press_pos is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
            and event.position().toPoint() != self._pan_press_pos
        ):
            self._user_transformed = True
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pan_press_pos = None
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        dy = event.angleDelta().y()
        if self._base is not None and dy != 0:
            self._zoom_step(dy > 0)
            event.accept()
        else:
            super().wheelEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._zoom_step(True)
            event.accept()
            return
        if key == Qt.Key.Key_Minus:
            self._zoom_step(False)
            event.accept()
            return
        step = 48
        if key == Qt.Key.Key_Left:
            self._pan_step(step, 0)
            event.accept()
            return
        if key == Qt.Key.Key_Right:
            self._pan_step(-step, 0)
            event.accept()
            return
        if key == Qt.Key.Key_Up:
            self._pan_step(0, step)
            event.accept()
            return
        if key == Qt.Key.Key_Down:
            self._pan_step(0, -step)
            event.accept()
            return
        if key == Qt.Key.Key_Home:
            self._reset_view()
            event.accept()
            return
        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if urls:
                path = Path(urls[0].toLocalFile())
                if path.is_file():
                    event.acceptProposedAction()
                    self.image_dropped.emit(path)
                    return
        super().dropEvent(event)
