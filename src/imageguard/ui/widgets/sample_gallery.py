"""Bộ chọn ảnh mẫu tổng hợp và ảnh mẫu thực tế cục bộ có lọc danh mục và hình xem trước."""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QVBoxLayout,
)

from imageguard.core.paths import data_root, model_root
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.method_presets import (
    DEMO_COPYMOVE_METHODS,
    DEMO_DEEPFAKE_METHODS,
    DEMO_SPLICING_METHODS,
)
from imageguard.ui.widgets.image_canvas import ndarray_to_qimage, ndarray_to_qpixmap
from imageguard.ui.widgets.sample_dialog import generate_demo_sample, render_demo_sample

_LOCAL_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_MAX_LOCAL_SAMPLES = 600
_SYNC_THUMB_COUNT = 16
_MAX_HASH_BYTES = 25 * 1024 * 1024
_SYNTH_DEMO_DUP_PREFIXES = (
    "demo_clean_",
    "demo_copymove_",
    "demo_deepfake_",
    "demo_jpeg_",
    "demo_splicing_",
)

_ROLE_CATEGORY = Qt.ItemDataRole.UserRole + 1
_ROLE_SEARCH = Qt.ItemDataRole.UserRole + 2
_FACESWAP_06_GROUP = "data/bo_mau_chuan/06_faceswap_doi_chung"
_EVIDENCE_GROUP = "docs/evidence"
# 06_faceswap_doi_chung là bản sao chuẩn hoá của docs/evidence: dùng chung phạm vi
# khử trùng để một nội dung ảnh chỉ xuất hiện một lần dù tên tệp/thư mục khác nhau.
_FACESWAP_DEDUP_SCOPE = "faceswap_control"
_FACESWAP_DEDUP_SOURCES = frozenset({_FACESWAP_06_GROUP, _EVIDENCE_GROUP})

_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("all", "Tất cả"),
    ("copymove", "Copy-Move"),
    ("splicing", "Cắt ghép / Xóa AI"),
    ("jpeg_ela", "Nén JPEG / ELA"),
    ("deepfake", "Deepfake / Face-Swap"),
    ("original", "Ảnh gốc / Đối chứng"),
    ("builtin", "Mẫu tổng hợp nhanh"),
)


@dataclass(frozen=True, slots=True)
class SampleImageEntry:
    """Thông tin một ảnh mẫu cục bộ trong bộ chọn."""

    label: str
    path: Path
    methods: tuple[str, ...]
    category: str
    group_note: str


def _natural_key(path: Path) -> tuple[object, ...]:
    parts = re.split(r"(\d+)", path.stem.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _iter_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    try:
        entries = [
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in _LOCAL_IMAGE_SUFFIXES
        ]
    except OSError:
        return []
    return sorted(entries, key=_natural_key)


def _sha256_prefix(path: Path) -> str | None:
    try:
        if path.stat().st_size > _MAX_HASH_BYTES:
            return None
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def _is_opaque_rgb_image(path: Path) -> bool:
    """Trả True cho ảnh màu đục; loại PNG grayscale mask (0), gray+alpha (4) và RGBA (6)."""
    if path.suffix.lower() != ".png":
        return True
    try:
        with path.open("rb") as fh:
            header = fh.read(26)
    except OSError:
        return False
    if len(header) < 26 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return False
    color_type = header[25]
    return color_type in (2, 3)


def _read_bgr_unicode(path: Path) -> np.ndarray | None:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _load_thumbnail_image(
    path: Path, icon_size: QSize
) -> tuple[QImage | None, tuple[int, int] | None]:
    """Nạp nhanh QImage thu nhỏ (an toàn trên worker thread, hỗ trợ Unicode Windows)."""
    dims: tuple[int, int] | None = None
    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    orig_size = reader.size()
    if orig_size.isValid() and orig_size.width() > 0 and orig_size.height() > 0:
        dims = (orig_size.width(), orig_size.height())
        scaled = orig_size.scaled(icon_size, Qt.AspectRatioMode.KeepAspectRatio)
        reader.setScaledSize(scaled)
    qimg = reader.read()
    if not qimg.isNull():
        return qimg, dims

    image = _read_bgr_unicode(path)
    if image is None:
        return None, None
    h, w = image.shape[:2]
    dims = (w, h)
    qimg = ndarray_to_qimage(image)
    if qimg.isNull():
        return None, None
    scaled_img = qimg.scaled(
        icon_size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    return (scaled_img if not scaled_img.isNull() else None), dims


def _load_thumbnail(path: Path, icon_size: QSize) -> tuple[QPixmap | None, tuple[int, int] | None]:
    """Nạp nhanh ảnh thu nhỏ theo đúng tỉ lệ và hỗ trợ đường dẫn Unicode trên Windows."""
    qimg, dims = _load_thumbnail_image(path, icon_size)
    if qimg is None:
        return None, dims
    pm = QPixmap.fromImage(qimg)
    return (pm if not pm.isNull() else None), dims


def _make_placeholder_icon(icon_size: QSize) -> QIcon:
    pm = QPixmap(icon_size)
    pm.fill(QColor("#1e293b"))
    return QIcon(pm)


class _ThumbSignals(QObject):
    ready = Signal(int, object, object)


class _ThumbBatchWorker(QRunnable):
    """Giải mã ảnh thu nhỏ ở nền để hộp thoại Chọn ảnh mẫu mở tức thì."""

    def __init__(
        self,
        tasks: list[tuple[int, Path]],
        icon_size: QSize,
        cancel: threading.Event,
    ) -> None:
        super().__init__()
        self._tasks = tasks
        self._icon_size = QSize(icon_size)
        self._cancel = cancel
        self.signals = _ThumbSignals()

    def run(self) -> None:
        for row, path in self._tasks:
            if self._cancel.is_set():
                return
            qimg, dims = _load_thumbnail_image(path, self._icon_size)
            if self._cancel.is_set():
                return
            try:
                self.signals.ready.emit(row, qimg, dims)
            except RuntimeError:
                return


def _classify_modelforge(stem: str, split_tag: str) -> tuple[str, str, tuple[str, ...]] | None:
    if stem.endswith("_M"):
        return None
    if stem.endswith("_O"):
        methods = DEMO_COPYMOVE_METHODS if stem.startswith("move_") else DEMO_SPLICING_METHODS
        return (
            f"Ảnh gốc [{split_tag}] ({stem})",
            "original",
            tuple(methods),
        )
    if not stem.endswith("_F"):
        return None
    if stem.startswith("splice_foreign_"):
        return (
            f"Cắt ghép khác nguồn [{split_tag}] ({stem})",
            "splicing",
            tuple(DEMO_SPLICING_METHODS),
        )
    if stem.startswith("splice_keep_"):
        return (
            f"Cắt ghép cùng nguồn [{split_tag}] ({stem})",
            "splicing",
            tuple(DEMO_SPLICING_METHODS),
        )
    if stem.startswith("erase_"):
        return (
            f"Xóa AI (LaMa) [{split_tag}] ({stem})",
            "splicing",
            tuple(DEMO_SPLICING_METHODS),
        )
    if stem.startswith("move_"):
        return (
            f"Copy-Move [{split_tag}] ({stem})",
            "copymove",
            tuple(DEMO_COPYMOVE_METHODS),
        )
    return (
        f"Chỉnh sửa [{split_tag}] ({stem})",
        "splicing",
        tuple(DEMO_SPLICING_METHODS),
    )


def _discover_local_sample_entries() -> list[SampleImageEntry]:
    """Dò toàn bộ ảnh mẫu thực tế duy nhất trên đĩa (ưu tiên ảnh chụp/chân dung lên đầu)."""
    root = data_root()
    candidates: list[SampleImageEntry] = []

    # 0. Ảnh Copy-Move vật tĩnh thực tế (CoMoFoD nếu có trên máy cục bộ).
    # Xếp xen kẽ từng cặp: ảnh giả (và biến thể hậu xử lý) ngay cạnh ảnh gốc.
    for folder_name, label_tag in (
        ("comofod_examples", "CoMoFoD"),
        ("comofod_base", "CoMoFoD"),
    ):
        folder = root / folder_name
        groups: dict[str, tuple[list[Path], list[Path]]] = {}
        for p in _iter_images(folder):
            stem = p.stem
            if stem.endswith(("_B", "_M")):
                continue
            if stem.endswith("_F"):
                groups.setdefault(stem[:-2], ([], []))[0].append(p)
            elif "_F_" in stem:
                groups.setdefault(stem.split("_F_", 1)[0], ([], []))[0].append(p)
            elif stem.endswith("_O"):
                groups.setdefault(stem[:-2], ([], []))[1].append(p)
        limit_pairs = 20
        for base_id in sorted(groups, key=lambda s: _natural_key(Path(s)))[:limit_pairs]:
            forged_list, orig_list = groups[base_id]
            for p in forged_list:
                stem = p.stem
                if "_JC" in stem:
                    lbl = f"Copy-Move + ELA JPEG {label_tag} ({stem})"
                elif "_IB" in stem:
                    lbl = f"Copy-Move mờ / Enhance {label_tag} ({stem})"
                else:
                    lbl = f"Copy-Move {label_tag} giả ({stem})"
                candidates.append(
                    SampleImageEntry(
                        label=lbl,
                        path=p,
                        methods=tuple(DEMO_COPYMOVE_METHODS),
                        category="copymove",
                        group_note=f"data/{folder_name}",
                    )
                )
            for p in orig_list:
                candidates.append(
                    SampleImageEntry(
                        label=f"Ảnh gốc {label_tag} ({p.stem})",
                        path=p,
                        methods=tuple(DEMO_COPYMOVE_METHODS),
                        category="original",
                        group_note=f"data/{folder_name}",
                    )
                )

    # 0a. Ảnh Copy-Move ảnh chụp thật đã chuẩn hoá (cặp gốc ↔ giả 1-1).
    cm_real_dir = root / "bo_mau_chuan" / "01b_copy_move_anh_that"
    cm_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(cm_real_dir):
        stem = p.stem
        if stem.endswith(("_B", "_M")):
            continue
        if stem.endswith("_F"):
            cm_groups.setdefault(stem[:-2], ([], []))[0].append(p)
        elif stem.endswith("_O"):
            cm_groups.setdefault(stem[:-2], ([], []))[1].append(p)
    for base_id in sorted(cm_groups, key=lambda s: _natural_key(Path(s))):
        forged_list, orig_list = cm_groups[base_id]
        for p in forged_list:
            candidates.append(
                SampleImageEntry(
                    label=f"Copy-Move ảnh thật ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="copymove",
                    group_note="data/bo_mau_chuan/01b_copy_move_anh_that",
                )
            )
        for p in orig_list:
            candidates.append(
                SampleImageEntry(
                    label=f"Ảnh gốc Copy-Move ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="original",
                    group_note="data/bo_mau_chuan/01b_copy_move_anh_that",
                )
            )

    # 0b. Ảnh Copy-Move thực tế FAU (chỉ giữ ảnh toàn cảnh RGB đục; xếp xen kẽ cặp _copy ↔ _orig).
    fau_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(root / "fau_samples"):
        low_stem = p.stem.lower()
        if any(tok in low_stem for tok in ("_alpha", "_trim", "_mask", "_gt")):
            continue
        if not _is_opaque_rgb_image(p):
            continue
        if low_stem.endswith("_orig"):
            fau_groups.setdefault(low_stem[:-5], ([], []))[1].append(p)
        elif low_stem.endswith("_o"):
            fau_groups.setdefault(low_stem[:-2], ([], []))[1].append(p)
        elif low_stem.endswith("_copy"):
            fau_groups.setdefault(low_stem[:-5], ([], []))[0].append(p)
        else:
            fau_groups.setdefault(low_stem, ([], []))[0].append(p)
    for key in sorted(fau_groups, key=lambda s: _natural_key(Path(s))):
        f_list, o_list = fau_groups[key]
        for p in f_list:
            candidates.append(
                SampleImageEntry(
                    label=f"FAU Copy-Move giả ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="copymove",
                    group_note="data/fau_samples",
                )
            )
        for p in o_list:
            candidates.append(
                SampleImageEntry(
                    label=f"FAU Ảnh gốc ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="original",
                    group_note="data/fau_samples",
                )
            )

    # 0c. Ảnh Caught-on-Camera (CoC) Deepfake chụp lại màn hình (xếp xen kẽ từng cặp).
    coc_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(root / "coc_samples" / "fake"):
        m = re.match(r"^coc_fake_(\d+)$", p.stem, re.IGNORECASE)
        coc_groups.setdefault(m.group(1) if m else p.stem, ([], []))[0].append(p)
    for p in _iter_images(root / "coc_samples" / "real"):
        m = re.match(r"^coc_real_(\d+)$", p.stem, re.IGNORECASE)
        coc_groups.setdefault(m.group(1) if m else p.stem, ([], []))[1].append(p)
    for key in sorted(coc_groups, key=lambda s: _natural_key(Path(s))):
        f_list, r_list = coc_groups[key]
        for p in f_list:
            candidates.append(
                SampleImageEntry(
                    label=f"CoC Deepfake ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="deepfake",
                    group_note="data/coc_samples/fake",
                )
            )
        for p in r_list:
            candidates.append(
                SampleImageEntry(
                    label=f"CoC Thật ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note="data/coc_samples/real",
                )
            )

    # 1. Bộ Deepfake thật SDFVD (xếp xen kẽ từng cặp giả ↔ thật theo số ID).
    sdfvd_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(root / "deepfake_test_pack" / "fake"):
        m = re.match(r"^sdfvd_fake_vs(\d+)$", p.stem, re.IGNORECASE)
        sdfvd_groups.setdefault(m.group(1) if m else p.stem, ([], []))[0].append(p)
    for p in _iter_images(root / "deepfake_test_pack" / "real"):
        m = re.match(r"^sdfvd_real_v(\d+)$", p.stem, re.IGNORECASE)
        sdfvd_groups.setdefault(m.group(1) if m else p.stem, ([], []))[1].append(p)
    for key in sorted(sdfvd_groups, key=lambda s: _natural_key(Path(s))):
        f_list, r_list = sdfvd_groups[key]
        for p in f_list:
            candidates.append(
                SampleImageEntry(
                    label=f"Deepfake SDFVD ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="deepfake",
                    group_note="data/deepfake_test_pack/fake",
                )
            )
        for p in r_list:
            candidates.append(
                SampleImageEntry(
                    label=f"Ảnh thật SDFVD ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note="data/deepfake_test_pack/real",
                )
            )

    # 1b. Keyframes Celeb-DF v2, Google DFD & Đa mặt AI (xếp xen kẽ từng cặp).
    df_vid_dir = root / "bo_mau_chuan" / "04b_deepfake_celebdf_dfd"
    df_vid_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(df_vid_dir):
        stem = p.stem
        if stem.endswith("_O"):
            df_vid_groups.setdefault(stem[:-2], ([], []))[1].append(p)
        elif "_F_" in stem:
            df_vid_groups.setdefault(stem.split("_F_", 1)[0], ([], []))[0].append(p)
        elif stem.endswith("_F"):
            df_vid_groups.setdefault(stem[:-2], ([], []))[0].append(p)
    for key in sorted(df_vid_groups, key=lambda s: _natural_key(Path(s))):
        f_list, o_list = df_vid_groups[key]
        low_k = key.lower()
        if low_k.startswith("celebdf_"):
            tag_f, tag_o = "Deepfake Celeb-DF v2", "Ảnh thật Celeb-DF v2"
        elif low_k.startswith("dfd_"):
            tag_f, tag_o = "Deepfake Google DFD", "Ảnh thật Google DFD"
        else:
            tag_f, tag_o = "Đa mặt AI (HyperSwap)", "Ảnh gốc Đa mặt AI"
        for p in f_list:
            candidates.append(
                SampleImageEntry(
                    label=f"{tag_f} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="deepfake",
                    group_note="data/bo_mau_chuan/04b_deepfake_celebdf_dfd",
                )
            )
        for p in o_list:
            candidates.append(
                SampleImageEntry(
                    label=f"{tag_o} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note="data/bo_mau_chuan/04b_deepfake_celebdf_dfd",
                )
            )

    # 2. Bộ Face-Swap đối chứng chuẩn data/bo_mau_chuan/06_faceswap_doi_chung
    # (xếp xen kẽ F ↔ O theo case). Đặt trước docs/evidence để tên tệp chuẩn
    # case*_F/_O là mục đại diện khi hai thư mục chứa ảnh trùng nội dung.
    fs_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(root / "bo_mau_chuan" / "06_faceswap_doi_chung"):
        stem = p.stem
        if stem.endswith("_F"):
            fs_groups.setdefault(stem[:-2], ([], []))[0].append(p)
        elif stem.endswith("_O"):
            fs_groups.setdefault(stem[:-2], ([], []))[1].append(p)
    for key in sorted(fs_groups, key=lambda s: _natural_key(Path(s))):
        f_list, o_list = fs_groups[key]
        for p in f_list:
            candidates.append(
                SampleImageEntry(
                    label=f"Face-Swap đối chứng ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="deepfake",
                    group_note=_FACESWAP_06_GROUP,
                )
            )
        for p in o_list:
            candidates.append(
                SampleImageEntry(
                    label=f"Ảnh gốc Face-Swap ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note=_FACESWAP_06_GROUP,
                )
            )

    # 2b. Ảnh bằng chứng Face-Swap trong docs/evidence (xếp xen kẽ từng cặp;
    # bổ sung ảnh riêng nếu có, ảnh trùng nội dung với 06 được lọc ở bước khử trùng).
    mroot = model_root()
    try:
        same_workspace = root.resolve().parent == mroot.resolve()
    except OSError:
        same_workspace = False
    if same_workspace:
        ev_dir = mroot / "docs" / "evidence"
        ev_groups: dict[str, tuple[list[Path], list[Path]]] = {}
        for p in _iter_images(ev_dir):
            if p.name == "swap_contact_sheet.png" or not p.name.startswith("case"):
                continue
            if p.stem.endswith("_swapped"):
                ev_groups.setdefault(p.stem[:-8], ([], []))[0].append(p)
            elif p.stem.endswith("_target"):
                ev_groups.setdefault(p.stem[:-7], ([], []))[1].append(p)
        for key in sorted(ev_groups, key=lambda s: _natural_key(Path(s))):
            f_list, r_list = ev_groups[key]
            for p in f_list:
                candidates.append(
                    SampleImageEntry(
                        label=f"Face-Swap ({p.stem})",
                        path=p,
                        methods=tuple(DEMO_DEEPFAKE_METHODS),
                        category="deepfake",
                        group_note=_EVIDENCE_GROUP,
                    )
                )
            for p in r_list:
                candidates.append(
                    SampleImageEntry(
                        label=f"Mặt gốc ({p.stem})",
                        path=p,
                        methods=tuple(DEMO_DEEPFAKE_METHODS),
                        category="original",
                        group_note=_EVIDENCE_GROUP,
                    )
                )

    # 2c. Ảnh Webcam & Đa camera HD 1280x720 gốc ↔ Face-Swap GPU thực tế.
    cam_live_dir = root / "bo_mau_chuan" / "06b_camera_live_doi_chung"
    cam_groups: dict[str, tuple[list[Path], list[Path]]] = {}
    for p in _iter_images(cam_live_dir):
        stem = p.stem
        if stem.endswith("_F"):
            cam_groups.setdefault(stem[:-2], ([], []))[0].append(p)
        elif stem.endswith("_O"):
            cam_groups.setdefault(stem[:-2], ([], []))[1].append(p)
    for key in sorted(cam_groups, key=lambda s: _natural_key(Path(s))):
        f_list, o_list = cam_groups[key]
        is_dual = key.lower().startswith("cam_dual_")
        tag_f = "Đa camera ghép mặt" if is_dual else "Webcam ghép mặt GPU"
        tag_o = "Đa camera gốc" if is_dual else "Webcam gốc HD"
        for p in f_list:
            candidates.append(
                SampleImageEntry(
                    label=f"{tag_f} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="deepfake",
                    group_note="data/bo_mau_chuan/06b_camera_live_doi_chung",
                )
            )
        for p in o_list:
            candidates.append(
                SampleImageEntry(
                    label=f"{tag_o} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note="data/bo_mau_chuan/06b_camera_live_doi_chung",
                )
            )

    # 3. Ảnh webcam thật & ảnh webcam đã ghép mặt lưu trong demo_samples.
    for p in _iter_images(root / "demo_samples"):
        low = p.name.lower()
        if low.startswith(_SYNTH_DEMO_DUP_PREFIXES):
            continue
        if low.startswith("demo_faceswap_"):
            candidates.append(
                SampleImageEntry(
                    label=f"Webcam ghép mặt ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="deepfake",
                    group_note="data/demo_samples",
                )
            )
        elif low.startswith("demo_live_orig_"):
            candidates.append(
                SampleImageEntry(
                    label=f"Webcam gốc ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note="data/demo_samples",
                )
            )

    # 4. Ảnh Face-Swap đầy đủ khung hình (loại bỏ crop 256×256 trung gian).
    for p in _iter_images(root / "demo_output"):
        if not p.name.startswith(("plan_ablate_", "plan_baseline_")):
            continue
        candidates.append(
            SampleImageEntry(
                label=f"Face-Swap thử nghiệm ({p.stem})",
                path=p,
                methods=tuple(DEMO_DEEPFAKE_METHODS),
                category="deepfake",
                group_note="data/demo_output",
            )
        )

    # 5. Ảnh mặt nguồn cho Face-Swap (mới & legacy).
    for rel_parts, prefix in (
        (("demo_output", "sources"), "Mặt nguồn Face-Swap"),
        (("demo_output", "sources", "legacy"), "Mặt nguồn Face-Swap"),
    ):
        folder = root.joinpath(*rel_parts)
        note = "data/" + "/".join(rel_parts)
        for p in _iter_images(folder):
            candidates.append(
                SampleImageEntry(
                    label=f"{prefix} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category="original",
                    group_note=note,
                )
            )

    # 6. Bộ ModelForge (Holdout & Train): splicing, xóa AI LaMa, copy-move & ảnh gốc.
    for folder_name, split_tag in (
        ("modelforge_audit_holdout_fixed", "Holdout"),
        ("modelforge_audit_train_fixed", "Train"),
    ):
        for p in _iter_images(root / folder_name):
            info = _classify_modelforge(p.stem, split_tag)
            if info is None:
                continue
            label, category, methods = info
            candidates.append(
                SampleImageEntry(
                    label=label,
                    path=p,
                    methods=methods,
                    category=category,
                    group_note=f"data/{folder_name}",
                )
            )

    # 7. Bộ Copy-Move mô phỏng có ground-truth (loại bỏ mặt nạ _M).
    for p in _iter_images(root / "synth_eval"):
        stem = p.stem
        if stem.endswith("_M"):
            continue
        if stem.endswith("_F"):
            candidates.append(
                SampleImageEntry(
                    label=f"Copy-Move giả ({stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="copymove",
                    group_note="data/synth_eval",
                )
            )
        elif stem.endswith("_O"):
            candidates.append(
                SampleImageEntry(
                    label=f"Copy-Move gốc ({stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="original",
                    group_note="data/synth_eval",
                )
            )

    # 8. Bộ mẫu chuẩn bổ sung trong data/bo_mau_chuan/.
    bmc = root / "bo_mau_chuan"
    for p in _iter_images(bmc / "02_copy_move_tong_hop"):
        stem = p.stem
        if stem.endswith("_M"):
            continue
        if stem.endswith("_F"):
            candidates.append(
                SampleImageEntry(
                    label=f"Copy-Move tổng hợp ({stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="copymove",
                    group_note="data/bo_mau_chuan/02_copy_move_tong_hop",
                )
            )
        elif stem.endswith("_O"):
            candidates.append(
                SampleImageEntry(
                    label=f"Copy-Move gốc ({stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="original",
                    group_note="data/bo_mau_chuan/02_copy_move_tong_hop",
                )
            )
    for p in _iter_images(bmc / "03_splicing_xoa_ai"):
        stem = p.stem
        if not stem.startswith("splice_photo_") or stem.endswith("_M"):
            continue
        if stem.endswith("_F"):
            candidates.append(
                SampleImageEntry(
                    label=f"Cắt ghép ảnh thật ({stem})",
                    path=p,
                    methods=tuple(DEMO_SPLICING_METHODS),
                    category="splicing",
                    group_note="data/bo_mau_chuan/03_splicing_xoa_ai",
                )
            )
        elif stem.endswith("_O"):
            candidates.append(
                SampleImageEntry(
                    label=f"Ảnh gốc cắt ghép ({stem})",
                    path=p,
                    methods=tuple(DEMO_SPLICING_METHODS),
                    category="original",
                    group_note="data/bo_mau_chuan/03_splicing_xoa_ai",
                )
            )
    ela_methods = ("ela", "noise", "splicing")
    for p in _iter_images(bmc / "03b_nen_jpeg_ela"):
        stem = p.stem
        if not stem.startswith("ela_jpeg_") or stem.endswith("_M"):
            continue
        if stem.endswith("_F"):
            candidates.append(
                SampleImageEntry(
                    label=f"Nén JPEG / ELA ({stem})",
                    path=p,
                    methods=ela_methods,
                    category="jpeg_ela",
                    group_note="data/bo_mau_chuan/03b_nen_jpeg_ela",
                )
            )
        elif stem.endswith("_O"):
            candidates.append(
                SampleImageEntry(
                    label=f"Ảnh gốc JPEG ({stem})",
                    path=p,
                    methods=ela_methods,
                    category="original",
                    group_note="data/bo_mau_chuan/03b_nen_jpeg_ela",
                )
            )

    # Khử trùng theo đường dẫn/hardlink, và theo nội dung SHA-256 trong cùng nhóm
    # (06_faceswap_doi_chung và docs/evidence dùng chung phạm vi để lọc ảnh trùng
    # nội dung dù khác tên tệp) hoặc khi trùng cả tên tệp lẫn nội dung giữa các
    # thư mục sao chép.
    seen_paths: set[Path] = set()
    seen_inodes: set[tuple[int, int]] = set()
    by_group_size: dict[tuple[str, int], list[Path]] = {}
    group_hashes: dict[tuple[str, int], set[str]] = {}
    by_name_size: dict[tuple[str, int], list[Path]] = {}
    name_hashes: dict[tuple[str, int], set[str]] = {}
    unique: list[SampleImageEntry] = []

    def _is_dup(
        buckets: dict[tuple[str, int], list[Path]],
        hashes_map: dict[tuple[str, int], set[str]],
        bkey: tuple[str, int],
        path: Path,
        digest_cache: list[str | None],
    ) -> bool:
        prev = buckets.get(bkey)
        if prev is None:
            buckets[bkey] = [path]
            return False
        hashes = hashes_map.get(bkey)
        if hashes is None:
            hashes = set()
            for prev_path in prev:
                d0 = _sha256_prefix(prev_path)
                if d0 is not None:
                    hashes.add(d0)
            hashes_map[bkey] = hashes
        if digest_cache[0] is None:
            digest_cache[0] = _sha256_prefix(path)
        digest = digest_cache[0]
        if digest is not None and digest in hashes:
            return True
        if digest is not None:
            hashes.add(digest)
        prev.append(path)
        return False

    for entry in candidates:
        try:
            key = entry.path.resolve()
        except OSError:
            key = entry.path
        if key in seen_paths:
            continue
        seen_paths.add(key)
        try:
            st = entry.path.stat()
            size = st.st_size
            ino_key = (st.st_dev, st.st_ino) if st.st_ino else None
        except OSError:
            size = -1
            ino_key = None
        if ino_key is not None:
            if ino_key in seen_inodes:
                continue
            seen_inodes.add(ino_key)
        if size >= 0:
            dedup_group = (
                _FACESWAP_DEDUP_SCOPE
                if entry.group_note in _FACESWAP_DEDUP_SOURCES
                else entry.group_note
            )
            digest_cache: list[str | None] = [None]
            if _is_dup(
                by_group_size,
                group_hashes,
                (dedup_group, size),
                entry.path,
                digest_cache,
            ) or _is_dup(
                by_name_size,
                name_hashes,
                (entry.path.name.lower(), size),
                entry.path,
                digest_cache,
            ):
                continue
        unique.append(entry)
        if len(unique) >= _MAX_LOCAL_SAMPLES:
            break
    return unique


def _discover_local_sample_images() -> list[tuple[str, Path, list[str]]]:
    """Dò các ảnh mẫu thực tế có sẵn trên đĩa (chỉ đọc, không tạo thư mục)."""
    return [
        (entry.label, entry.path, list(entry.methods))
        for entry in _discover_local_sample_entries()
    ]


class SampleGalleryDialog(QDialog):
    def __init__(self, parent=None, *, out_dir: Path | None = None) -> None:
        super().__init__(parent)
        self._out_dir = out_dir
        self.selected_path: Path | None = None
        self.recommended_methods: list[str] = []
        self._thumb_cancel = threading.Event()
        self._thumb_closed = False
        self._thumb_pool = QThreadPool(self)
        self._thumb_pool.setMaxThreadCount(1)
        self._entry_meta_by_row: dict[int, SampleImageEntry] = {}
        self.setWindowTitle(strings.SAMPLE_GALLERY_TITLE)
        self.setWindowFlags(
            self.windowFlags()
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
        )
        self.setSizeGripEnabled(True)
        self.setMinimumSize(780, 520)
        self.resize(1080, 720)

        # --- Thanh lọc danh mục & tìm kiếm ---
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Danh mục:"))
        self.cmb_category = QComboBox()
        for cat_key, cat_label in _CATEGORIES:
            self.cmb_category.addItem(cat_label, cat_key)
        apply_a11y(self.cmb_category, "Lọc ảnh mẫu theo danh mục")
        filter_row.addWidget(self.cmb_category)

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Tìm theo tên tệp hoặc nhóm (vd: splice, sdfvd, erase, case)...")
        self.txt_search.setClearButtonEnabled(True)
        apply_a11y(self.txt_search, "Tìm kiếm ảnh mẫu")
        filter_row.addWidget(self.txt_search, 1)

        self.lbl_count = QLabel("")
        self.lbl_count.setStyleSheet("color: #94a3b8; font-weight: 600;")
        filter_row.addWidget(self.lbl_count)

        self.samples = QListWidget()
        self.samples.setViewMode(QListView.ViewMode.IconMode)
        self.samples.setMovement(QListView.Movement.Static)
        self.samples.setResizeMode(QListView.ResizeMode.Adjust)
        self.samples.setIconSize(QSize(144, 144))
        self.samples.setGridSize(QSize(202, 206))
        self.samples.setWordWrap(True)
        self.samples.setUniformItemSizes(False)
        apply_a11y(self.samples, strings.SAMPLE_GALLERY_TITLE, strings.SAMPLE_GALLERY_HINT)

        self.lbl_error = QLabel()
        self.lbl_error.setWordWrap(True)
        self.lbl_error.setStyleSheet("color: #b91c1c;")

        cat_counts: dict[str, int] = {k: 0 for k, _ in _CATEGORIES}

        # Nạp đồng bộ màn hình đầu để mở tức thì; phần còn lại giải mã ở nền.
        icon_size = self.samples.iconSize()
        placeholder_icon = _make_placeholder_icon(icon_size)
        pending_thumbs: list[tuple[int, Path]] = []
        for idx, entry in enumerate(_discover_local_sample_entries()):
            if idx < _SYNC_THUMB_COUNT:
                preview, dims = _load_thumbnail(entry.path, icon_size)
                if preview is None:
                    continue
                icon = QIcon(preview)
            else:
                icon = placeholder_icon
                dims = None
            item = QListWidgetItem(icon, entry.label)
            item.setData(Qt.ItemDataRole.UserRole, (entry.path, list(entry.methods)))
            item.setData(_ROLE_CATEGORY, entry.category)
            item.setData(
                _ROLE_SEARCH,
                f"{entry.label} {entry.path.name} {entry.group_note} {entry.category}".lower(),
            )
            size_txt = f"{dims[0]}×{dims[1]} px" if dims is not None else "đang nạp…"
            methods_txt = ", ".join(entry.methods)
            item.setToolTip(
                f"{entry.label}\n"
                f"Tệp: {entry.path.name} ({size_txt})\n"
                f"Thư mục: {entry.group_note}\n"
                f"Phương pháp gợi ý: {methods_txt}"
            )
            row = self.samples.count()
            self.samples.addItem(item)
            if idx >= _SYNC_THUMB_COUNT:
                self._entry_meta_by_row[row] = entry
                pending_thumbs.append((row, entry.path))
            cat_counts[entry.category] = cat_counts.get(entry.category, 0) + 1
            cat_counts["all"] += 1

        # Các mẫu tổng hợp nhanh đặt phía sau (lọc nhanh qua mục "Mẫu tổng hợp nhanh").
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
            item.setData(_ROLE_CATEGORY, "builtin")
            item.setData(_ROLE_SEARCH, f"{label} {kind} tổng hợp".lower())
            item.setToolTip(f"{label}\nNguồn: ảnh tổng hợp nhanh trong ứng dụng")
            self.samples.addItem(item)
            cat_counts["builtin"] += 1
            cat_counts["all"] += 1

        for i in range(self.cmb_category.count()):
            key = str(self.cmb_category.itemData(i))
            base_label = dict(_CATEGORIES)[key]
            self.cmb_category.setItemText(i, f"{base_label} ({cat_counts.get(key, 0)})")

        if self.samples.count():
            self.samples.setCurrentRow(0)
        self.samples.itemClicked.connect(self._select)
        self.samples.itemActivated.connect(self._select)
        self.cmb_category.currentIndexChanged.connect(self._apply_filter)
        self.txt_search.textChanged.connect(self._apply_filter)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText(strings.BTN_CLOSE)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(filter_row)
        layout.addWidget(self.samples, 1)
        layout.addWidget(self.lbl_error)
        layout.addWidget(buttons)
        self._apply_filter()
        self.samples.setFocus()
        if pending_thumbs:
            worker = _ThumbBatchWorker(pending_thumbs, icon_size, self._thumb_cancel)
            worker.signals.ready.connect(self._on_thumb_ready)
            self._thumb_pool.start(worker)

    def _on_thumb_ready(
        self, row: int, qimg: QImage | None, dims: tuple[int, int] | None
    ) -> None:
        if self._thumb_closed or row < 0 or row >= self.samples.count():
            return
        item = self.samples.item(row)
        if item is None:
            return
        if qimg is not None and not qimg.isNull():
            pm = QPixmap.fromImage(qimg)
            if not pm.isNull():
                item.setIcon(QIcon(pm))
        entry = self._entry_meta_by_row.get(row)
        if entry is not None:
            size_txt = f"{dims[0]}×{dims[1]} px" if dims is not None else "—"
            methods_txt = ", ".join(entry.methods)
            item.setToolTip(
                f"{entry.label}\n"
                f"Tệp: {entry.path.name} ({size_txt})\n"
                f"Thư mục: {entry.group_note}\n"
                f"Phương pháp gợi ý: {methods_txt}"
            )

    def _stop_thumbs(self) -> None:
        self._thumb_closed = True
        self._thumb_cancel.set()
        self._thumb_pool.waitForDone(200)

    def accept(self) -> None:
        self._stop_thumbs()
        super().accept()

    def reject(self) -> None:
        self._stop_thumbs()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop_thumbs()
        super().closeEvent(event)

    def _apply_filter(self) -> None:
        cat = str(self.cmb_category.currentData() or "all")
        query = self.txt_search.text().strip().lower()
        total = self.samples.count()
        shown = 0
        for i in range(total):
            item = self.samples.item(i)
            item_cat = str(item.data(_ROLE_CATEGORY) or "")
            item_text = str(item.data(_ROLE_SEARCH) or item.text().lower())
            visible = (cat == "all" or item_cat == cat) and (
                not query or query in item_text
            )
            item.setHidden(not visible)
            if visible:
                shown += 1
        self.lbl_count.setText(f"Hiển thị {shown} / {total} ảnh mẫu")

    def _select(self, item: QListWidgetItem) -> None:
        if self.selected_path is not None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple):
            path, methods = data
            self.selected_path = Path(path)
            self.recommended_methods = list(methods)
            self.accept()
            return
        try:
            path, methods = generate_demo_sample(data, self._out_dir)
        except (OSError, RuntimeError, cv2.error):
            self.lbl_error.setText(strings.SAMPLE_GALLERY_FAILED)
            return
        self.selected_path = path
        self.recommended_methods = methods
        self.accept()
