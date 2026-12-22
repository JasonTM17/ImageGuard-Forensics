"""VideoSampleGalleryDialog — hộp thoại chọn video mẫu trực quan giống SampleGalleryDialog.

Hiển thị thumbnail khung đầu của từng video kèm nhãn màu rõ ràng:
- ``GỐC`` (xanh lá) cho video gốc / đối chứng.
- ``DEEPFAKE`` (đỏ) cho video deepfake (SDFVD, InSwapper, HyperSwap, Báo cáo).
- ``GỐC | DEEPFAKE`` (chia đôi) cho chế độ xem **Cặp đối chứng Gốc ↔ Deepfake**.

Không dùng ``lambda`` bắt ``self`` khi kết nối signal Qt để tránh access violation
lúc hủy dialog (PySide6 / Shiboken).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)

from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y

_ROLE_CATEGORY = Qt.ItemDataRole.UserRole + 1
_ROLE_SEARCH = Qt.ItemDataRole.UserRole + 2
_ROLE_KIND = Qt.ItemDataRole.UserRole + 3  # "single" | "pair"
_ROLE_SINGLE_PATH = Qt.ItemDataRole.UserRole + 4
_ROLE_PAIR_PATHS = Qt.ItemDataRole.UserRole + 5  # tuple[Path, Path] | None

_ICON_W = 180
_ICON_H = 112
_SYNC_THUMB_COUNT = 18

_VIDEO_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("all", "Tất cả"),
    ("real_all", "Video gốc — Tất cả"),
    ("fake_all", "Video Deepfake — Tất cả"),
    ("pairs", "Cặp đối chứng Gốc ↔ Deepfake"),
    ("real_report_bench", "Video gốc · Báo cáo & Benchmark"),
    ("real_sdfvd_neural", "Video gốc · Internet (Celeb-DF / DFD / SDFVD) & Neural"),
    ("fake_sdfvd", "Video Deepfake · Internet (Celeb-DF / DFD / SDFVD)"),
    ("fake_neural", "Video Deepfake · Neural AI (InSwapper / HyperSwap)"),
    ("fake_report", "Video Deepfake · Báo cáo / Demo"),
)

_THUMB_CACHE: dict[tuple[str, int, int, str], QImage] = {}
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class VideoGalleryEntry:
    label: str
    kind: str  # "real" | "fake"
    sub_cat: str  # real_report_bench | real_sdfvd_neural | fake_sdfvd | fake_neural | fake_report
    path: Path
    source_tag: str


def _classify_video_subcat(kind: str, path: Path) -> tuple[str, str]:
    from imageguard.ui.widgets.video_deepfake_dialog import _parse_multiface_variant

    low = path.name.lower()
    if kind == "real":
        if low.startswith("celebdf_"):
            return "real_sdfvd_neural", "Celeb-DF v2"
        if low.startswith("dfd_"):
            return "real_sdfvd_neural", "Google DFD"
        if low.startswith(("sdfvd_", "inswapper_", "source")):
            src = "SDFVD" if low.startswith("sdfvd_") else "InSwapper"
            return "real_sdfvd_neural", src
        if low.startswith("yaw_"):
            return "real_report_bench", "Yaw/Pose"
        if low.startswith("bench_"):
            return "real_report_bench", "Benchmark"
        return "real_report_bench", "Báo cáo"
    # fake
    mf = _parse_multiface_variant(path.stem)
    if mf is not None:
        return "fake_neural", f"Đa mặt AI {mf[1]} {mf[2]}"
    if low.startswith("celebdf_"):
        return "fake_sdfvd", "Celeb-DF v2"
    if low.startswith("dfd_"):
        return "fake_sdfvd", "Google DFD"
    if low.startswith("sdfvd_fake_vs") and "deepfake" in low:
        return "fake_report", "Demo"
    if low.startswith("sdfvd_"):
        return "fake_sdfvd", "SDFVD"
    if low.startswith("inswapper_"):
        return "fake_neural", "InSwapper"
    if low.startswith(("bench_", "yaw_")):
        return "fake_neural", "HyperSwap"
    if "bao_cao" in low or "clip_goc" in low:
        return "fake_report", "Báo cáo"
    return "fake_report", "Demo"


def _fit_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    canvas = np.full((target_h, target_w, 3), (42, 23, 15), dtype=np.uint8)  # #0f172a BGR
    h, w = frame.shape[:2]
    if w <= 0 or h <= 0:
        return canvas
    scale = min(target_w / w, target_h / h)
    nw = max(1, min(target_w, round(w * scale)))
    nh = max(1, min(target_h, round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (nw, nh), interpolation=interp)
    x0 = (target_w - nw) // 2
    y0 = (target_h - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _stamp_badge(img: np.ndarray, text: str, bgr: tuple[int, int, int], x: int = 6, y: int = 6) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x1 = min(img.shape[1] - 1, x + tw + 10)
    y1 = min(img.shape[0] - 1, y + th + baseline + 6)
    cv2.rectangle(img, (x, y), (x1, y1), bgr, -1)
    cv2.putText(img, text, (x + 5, y + th + 3), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def _read_first_frame_and_meta(path: Path) -> tuple[np.ndarray | None, str]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        return None, ""
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return None, ""
        dur = (n / fps) if (n > 0 and fps > 0) else 0.0
        meta_txt = f"{w}×{h} · {dur:.1f}s · {n} khung".replace(".", ",")
        return frame, meta_txt
    finally:
        cap.release()


def _bgr_to_qimage_copy(bgr: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    return QImage(rgb.data, w, h, w * ch, QImage.Format.Format_RGB888).copy()


def _cache_key(path: Path, tag: str) -> tuple[str, int, int, str] | None:
    try:
        st = path.stat()
        resolved = str(path.resolve())
        return (resolved, int(st.st_mtime_ns), int(st.st_size), tag)
    except OSError:
        return None


def _load_video_thumbnail(path: Path, kind: str) -> tuple[QImage | None, str]:
    ck = _cache_key(path, f"single:{kind}")
    if ck is not None:
        with _CACHE_LOCK:
            cached = _THUMB_CACHE.get(ck)
        if cached is not None:
            return cached, ""
    frame, meta_txt = _read_first_frame_and_meta(path)
    if frame is None:
        return None, ""
    thumb = _fit_letterbox(frame, _ICON_W, _ICON_H)
    if kind == "real":
        _stamp_badge(thumb, "GOC", (61, 128, 21))
    else:
        _stamp_badge(thumb, "DEEPFAKE", (28, 28, 185))
    qimg = _bgr_to_qimage_copy(thumb)
    if ck is not None:
        with _CACHE_LOCK:
            _THUMB_CACHE[ck] = qimg
    return qimg, meta_txt


def _load_pair_thumbnail(real_p: Path, fake_p: Path) -> QImage | None:
    ck = _cache_key(real_p, f"pair:{fake_p.name}")
    if ck is not None:
        with _CACHE_LOCK:
            cached = _THUMB_CACHE.get(ck)
        if cached is not None:
            return cached
    half_w = _ICON_W // 2
    r_frame, _ = _read_first_frame_and_meta(real_p)
    f_frame, _ = _read_first_frame_and_meta(fake_p)
    if r_frame is None and f_frame is None:
        return None
    canvas = np.full((_ICON_H, _ICON_W, 3), (42, 23, 15), dtype=np.uint8)
    if r_frame is not None:
        canvas[:, :half_w] = _fit_letterbox(r_frame, half_w, _ICON_H)
    if f_frame is not None:
        canvas[:, half_w:] = _fit_letterbox(f_frame, _ICON_W - half_w, _ICON_H)
    cv2.line(canvas, (half_w, 0), (half_w, _ICON_H - 1), (255, 255, 255), 2)
    _stamp_badge(canvas, "GOC", (61, 128, 21), x=4, y=4)
    _stamp_badge(canvas, "DEEPFAKE", (28, 28, 185), x=half_w + 4, y=4)
    qimg = _bgr_to_qimage_copy(canvas)
    if ck is not None:
        with _CACHE_LOCK:
            _THUMB_CACHE[ck] = qimg
    return qimg


def _make_placeholder_icon() -> QIcon:
    pm = QPixmap(_ICON_W, _ICON_H)
    pm.fill(QColor("#0f172a"))
    return QIcon(pm)


class _VideoThumbSignals(QObject):
    ready = Signal(int, object, str)  # row, QImage | None, meta_txt


class _VideoThumbWorker(QRunnable):
    def __init__(
        self,
        jobs: list[tuple[int, str, Path, Path | None]],
        cancel: threading.Event,
    ) -> None:
        super().__init__()
        self._jobs = jobs
        self._cancel = cancel
        self.signals = _VideoThumbSignals()

    def run(self) -> None:
        for row, job_kind, path_a, path_b in self._jobs:
            if self._cancel.is_set():
                return
            try:
                if job_kind == "pair" and path_b is not None:
                    qimg = _load_pair_thumbnail(path_a, path_b)
                    meta_txt = ""
                else:
                    qimg, meta_txt = _load_video_thumbnail(path_a, job_kind)
            except Exception:  # noqa: BLE001
                qimg, meta_txt = None, ""
            if self._cancel.is_set():
                return
            self.signals.ready.emit(row, qimg, meta_txt)


class VideoSampleGalleryDialog(QDialog):
    """Hộp thoại chọn video mẫu trực quan với bộ lọc tách rõ Gốc / Deepfake / Cặp."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.selected_path: Path | None = None
        self.selected_pair: tuple[Path, Path] | None = None
        self.open_as_pair: bool = False
        self._thumb_cancel = threading.Event()
        self._closed = False
        self._thumb_pool = QThreadPool(self)
        self._thumb_pool.setMaxThreadCount(1)

        self.setWindowTitle("Chọn video mẫu (Gốc & Deepfake)")
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
        )
        self.setSizeGripEnabled(True)
        self.setMinimumSize(780, 520)
        self.resize(1100, 720)

        from imageguard.ui.widgets.video_deepfake_dialog import (
            _discover_paired_videos,
            _find_paired_video,
            _list_sample_videos_typed,
        )

        self._find_paired_video_fn = _find_paired_video

        # --- Thanh lọc danh mục & tìm kiếm ---
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Danh mục:"))
        self.cmb_category = QComboBox()
        self.cmb_category.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_category.setMinimumContentsLength(18)
        self.cmb_category.setMinimumWidth(0)
        for cat_key, cat_label in _VIDEO_CATEGORIES:
            self.cmb_category.addItem(cat_label, cat_key)
        apply_a11y(self.cmb_category, "Lọc video mẫu theo danh mục gốc hoặc deepfake")
        filter_row.addWidget(self.cmb_category)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText(
            "Tìm theo tên tệp hoặc nhóm (vd: goc, deepfake, sdfvd, inswapper, bench, yaw)..."
        )
        self.txt_search.setClearButtonEnabled(True)
        apply_a11y(self.txt_search, "Tìm kiếm video mẫu")
        filter_row.addWidget(self.txt_search, 1)

        self.lbl_count = QLabel("")
        self.lbl_count.setStyleSheet("color: #94a3b8; font-weight: 600;")
        filter_row.addWidget(self.lbl_count)

        self.samples = QListWidget()
        self.samples.setViewMode(QListView.ViewMode.IconMode)
        self.samples.setMovement(QListView.Movement.Static)
        self.samples.setResizeMode(QListView.ResizeMode.Adjust)
        self.samples.setIconSize(QSize(_ICON_W, _ICON_H))
        self.samples.setGridSize(QSize(226, 188))
        self.samples.setWordWrap(True)
        self.samples.setUniformItemSizes(False)
        apply_a11y(
            self.samples,
            "Chọn video mẫu",
            "Chọn một video gốc, video deepfake hoặc cặp đối chứng để mở.",
        )

        cat_counts: dict[str, int] = {k: 0 for k, _ in _VIDEO_CATEGORIES}
        placeholder = _make_placeholder_icon()
        jobs: list[tuple[int, str, Path, Path | None]] = []

        # 1. Toàn bộ video đơn (Gốc + Deepfake)
        single_items = _list_sample_videos_typed()
        for idx, (kind, label, vpath) in enumerate(single_items):
            sub_cat, src_tag = _classify_video_subcat(kind, vpath)
            if idx < _SYNC_THUMB_COUNT:
                qimg, meta_txt = _load_video_thumbnail(vpath, kind)
                icon = QIcon(QPixmap.fromImage(qimg)) if qimg is not None else placeholder
            else:
                icon = placeholder
                meta_txt = ""
            item = QListWidgetItem(icon, label)
            item.setData(_ROLE_KIND, "single")
            item.setData(_ROLE_SINGLE_PATH, vpath)
            item.setData(_ROLE_PAIR_PATHS, None)
            item.setData(_ROLE_CATEGORY, f"{kind}|{sub_cat}")
            item.setData(
                _ROLE_SEARCH,
                f"{label} {vpath.name} {kind} {'goc' if kind == 'real' else 'deepfake'} {sub_cat} {src_tag} "
                f"{'chau a' if ('châu á' in src_tag.lower() or 'châu á' in label.lower()) else ''} "
                f"{'chau au' if ('châu âu' in src_tag.lower() or 'châu âu' in label.lower()) else ''}".lower(),
            )
            tip_kind = "Video gốc / Đối chứng" if kind == "real" else "Video Deepfake"
            tip_meta = f"\nThông số: {meta_txt}" if meta_txt else ""
            item.setToolTip(f"{label}\nLoại: {tip_kind}\nTệp: {vpath.name}{tip_meta}")
            row = self.samples.count()
            self.samples.addItem(item)
            if idx >= _SYNC_THUMB_COUNT:
                jobs.append((row, kind, vpath, None))
            cat_counts["all"] += 1
            cat_counts["real_all" if kind == "real" else "fake_all"] += 1
            cat_counts[sub_cat] = cat_counts.get(sub_cat, 0) + 1

        # 2. Toàn bộ cặp đối chứng Gốc ↔ Deepfake (chỉ hiện ở mục "pairs")
        pairs = _discover_paired_videos()
        for pair_label, real_p, fake_p in pairs:
            item = QListWidgetItem(placeholder, pair_label)
            item.setData(_ROLE_KIND, "pair")
            item.setData(_ROLE_SINGLE_PATH, real_p)
            item.setData(_ROLE_PAIR_PATHS, (real_p, fake_p))
            item.setData(_ROLE_CATEGORY, "pairs")
            item.setData(
                _ROLE_SEARCH,
                f"{pair_label} {real_p.name} {fake_p.name} pair cap doi chung goc deepfake".lower(),
            )
            item.setToolTip(
                f"{pair_label}\nGốc: {real_p.name}\nDeepfake: {fake_p.name}\n"
                "Nhấn đúp hoặc bấm 'Mở so sánh Song song' để xem song song / rèm kéo."
            )
            row = self.samples.count()
            self.samples.addItem(item)
            jobs.append((row, "pair", real_p, fake_p))
            cat_counts["pairs"] += 1

        for i in range(self.cmb_category.count()):
            key = str(self.cmb_category.itemData(i))
            base_label = dict(_VIDEO_CATEGORIES)[key]
            self.cmb_category.setItemText(i, f"{base_label} ({cat_counts.get(key, 0)})")

        # --- Hàng nút dưới ---
        btn_row = QHBoxLayout()
        self.btn_open_single = QPushButton("Mở video đã chọn")
        self.btn_open_single.setEnabled(False)
        self.btn_open_single.clicked.connect(self._on_open_single)
        self.btn_open_pair = QPushButton("Mở so sánh Song song")
        self.btn_open_pair.setEnabled(False)
        self.btn_open_pair.setStyleSheet("font-weight: 600;")
        self.btn_open_pair.clicked.connect(self._on_open_pair)
        self.btn_close = QPushButton(strings.BTN_CLOSE)
        self.btn_close.clicked.connect(self.reject)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_open_single)
        btn_row.addWidget(self.btn_open_pair)
        btn_row.addWidget(self.btn_close)

        layout = QVBoxLayout(self)
        layout.addLayout(filter_row)
        layout.addWidget(self.samples, 1)
        layout.addLayout(btn_row)

        self.cmb_category.currentIndexChanged.connect(self._apply_filter)
        self.txt_search.textChanged.connect(self._apply_filter)
        self.samples.currentItemChanged.connect(self._on_current_changed)
        self.samples.itemActivated.connect(self._on_item_activated)

        self._apply_filter()
        self.samples.setFocus()
        if jobs:
            worker = _VideoThumbWorker(jobs, self._thumb_cancel)
            worker.signals.ready.connect(self._on_thumb_ready)
            self._thumb_pool.start(worker)

    def _on_thumb_ready(self, row: int, qimg: object, meta_txt: str) -> None:
        if self._closed or row < 0 or row >= self.samples.count():
            return
        item = self.samples.item(row)
        if item is None:
            return
        if isinstance(qimg, QImage) and not qimg.isNull():
            item.setIcon(QIcon(QPixmap.fromImage(qimg)))
        if meta_txt:
            tip = item.toolTip()
            if "Thông số:" not in tip:
                item.setToolTip(f"{tip}\nThông số: {meta_txt}")

    def _apply_filter(self) -> None:
        cat_key = str(self.cmb_category.currentData() or "all")
        query = self.txt_search.text().strip().lower()
        shown = 0
        first_visible: QListWidgetItem | None = None
        for row in range(self.samples.count()):
            item = self.samples.item(row)
            if item is None:
                continue
            item_cat = str(item.data(_ROLE_CATEGORY) or "")
            if cat_key == "all":
                match_cat = item_cat != "pairs"
            elif cat_key == "pairs":
                match_cat = item_cat == "pairs"
            elif cat_key == "real_all":
                match_cat = item_cat.startswith("real|")
            elif cat_key == "fake_all":
                match_cat = item_cat.startswith("fake|")
            else:
                match_cat = item_cat.endswith(f"|{cat_key}")
            search_blob = str(item.data(_ROLE_SEARCH) or "")
            match_text = not query or query in search_blob
            visible = match_cat and match_text
            item.setHidden(not visible)
            if visible:
                shown += 1
                if first_visible is None:
                    first_visible = item
        self.lbl_count.setText(f"{shown} mục")
        if first_visible is not None:
            cur = self.samples.currentItem()
            if cur is None or cur.isHidden():
                self.samples.setCurrentItem(first_visible)
        self._on_current_changed(self.samples.currentItem(), None)

    def _on_current_changed(
        self, current: QListWidgetItem | None, _previous: QListWidgetItem | None
    ) -> None:
        if current is None or current.isHidden():
            self.btn_open_single.setEnabled(False)
            self.btn_open_pair.setEnabled(False)
            return
        item_kind = str(current.data(_ROLE_KIND) or "single")
        if item_kind == "pair":
            self.btn_open_single.setEnabled(False)
            self.btn_open_pair.setEnabled(True)
            return
        self.btn_open_single.setEnabled(True)
        vpath = current.data(_ROLE_SINGLE_PATH)
        has_pair = isinstance(vpath, Path) and self._find_paired_video_fn(vpath) is not None
        self.btn_open_pair.setEnabled(has_pair)

    def _on_open_single(self) -> None:
        item = self.samples.currentItem()
        if item is None or item.isHidden():
            return
        self._accept_item(item, force_pair=False)

    def _on_open_pair(self) -> None:
        item = self.samples.currentItem()
        if item is None or item.isHidden():
            return
        self._accept_item(item, force_pair=True)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        self._accept_item(item, force_pair=(str(item.data(_ROLE_KIND)) == "pair"))

    def _accept_item(self, item: QListWidgetItem, *, force_pair: bool) -> None:
        item_kind = str(item.data(_ROLE_KIND) or "single")
        if item_kind == "pair":
            pair = item.data(_ROLE_PAIR_PATHS)
            if isinstance(pair, tuple) and len(pair) == 2:
                self.selected_pair = (Path(pair[0]), Path(pair[1]))
                self.selected_path = Path(pair[0])
                self.open_as_pair = True
                self.accept()
            return
        vpath = item.data(_ROLE_SINGLE_PATH)
        if not isinstance(vpath, Path):
            return
        if force_pair:
            pair = self._find_paired_video_fn(vpath)
            if pair is not None:
                self.selected_pair = pair
                self.selected_path = pair[0]
                self.open_as_pair = True
                self.accept()
                return
        self.selected_path = vpath
        self.selected_pair = None
        self.open_as_pair = False
        self.accept()

    def _shutdown(self) -> None:
        self._closed = True
        self._thumb_cancel.set()
        self._thumb_pool.waitForDone(2000)

    def done(self, result: int) -> None:
        self._shutdown()
        super().done(result)

    def reject(self) -> None:
        self._shutdown()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown()
        super().closeEvent(event)
