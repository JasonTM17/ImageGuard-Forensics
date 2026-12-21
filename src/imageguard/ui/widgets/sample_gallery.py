"""Bộ chọn ảnh mẫu tổng hợp và ảnh mẫu thực tế cục bộ có lọc danh mục và hình xem trước."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImageReader, QPixmap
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
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap
from imageguard.ui.widgets.sample_dialog import generate_demo_sample, render_demo_sample

_LOCAL_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
_MAX_LOCAL_SAMPLES = 240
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

_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("all", "Tất cả"),
    ("copymove", "Copy-Move"),
    ("splicing", "Cắt ghép / Xóa AI"),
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


def _read_bgr_unicode(path: Path) -> np.ndarray | None:
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if raw.size == 0:
        return None
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _load_thumbnail(path: Path, icon_size: QSize) -> tuple[QPixmap | None, tuple[int, int] | None]:
    """Nạp nhanh ảnh thu nhỏ theo đúng tỉ lệ và hỗ trợ đường dẫn Unicode trên Windows."""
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
        pm = QPixmap.fromImage(qimg)
        if not pm.isNull():
            return pm, dims

    image = _read_bgr_unicode(path)
    if image is None:
        return None, None
    h, w = image.shape[:2]
    dims = (w, h)
    pm = ndarray_to_qpixmap(image).scaled(
        icon_size,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    return (pm if not pm.isNull() else None), dims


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
    for folder_name, label_tag in (
        ("comofod_examples", "CoMoFoD"),
        ("comofod_base", "CoMoFoD"),
    ):
        folder = root / folder_name
        cm_forged: list[Path] = []
        cm_orig: list[Path] = []
        for p in _iter_images(folder):
            stem = p.stem
            if stem.endswith(("_B", "_M")):
                continue
            if stem.endswith("_F") or "_F_" in stem:
                cm_forged.append(p)
            elif stem.endswith("_O"):
                cm_orig.append(p)
        limit_each = 20
        for p in cm_forged[:limit_each]:
            candidates.append(
                SampleImageEntry(
                    label=f"Copy-Move {label_tag} giả ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="copymove",
                    group_note=f"data/{folder_name}",
                )
            )
        for p in cm_orig[:limit_each]:
            candidates.append(
                SampleImageEntry(
                    label=f"Ảnh gốc {label_tag} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_COPYMOVE_METHODS),
                    category="original",
                    group_note=f"data/{folder_name}",
                )
            )

    # 0b. Ảnh Copy-Move thực tế FAU (nếu đã trích vào data/fau_samples).
    for p in _iter_images(root / "fau_samples"):
        candidates.append(
            SampleImageEntry(
                label=f"FAU Copy-Move ({p.stem})",
                path=p,
                methods=tuple(DEMO_COPYMOVE_METHODS),
                category="copymove",
                group_note="data/fau_samples",
            )
        )

    # 0c. Ảnh Caught-on-Camera (CoC) Deepfake chụp lại màn hình (nếu có).
    for sub, prefix, cat in (
        ("fake", "CoC Deepfake", "deepfake"),
        ("real", "CoC Thật", "original"),
    ):
        for p in _iter_images(root / "coc_samples" / sub):
            candidates.append(
                SampleImageEntry(
                    label=f"{prefix} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category=cat,
                    group_note=f"data/coc_samples/{sub}",
                )
            )

    # 1. Bộ Deepfake thật SDFVD (tất cả khung giả + khung thật, sắp theo số thứ tự).
    for sub, prefix, cat in (
        ("fake", "Deepfake SDFVD", "deepfake"),
        ("real", "Ảnh thật SDFVD", "original"),
    ):
        for p in _iter_images(root / "deepfake_test_pack" / sub):
            candidates.append(
                SampleImageEntry(
                    label=f"{prefix} ({p.stem})",
                    path=p,
                    methods=tuple(DEMO_DEEPFAKE_METHODS),
                    category=cat,
                    group_note=f"data/deepfake_test_pack/{sub}",
                )
            )

    # 2. Ảnh bằng chứng Face-Swap trong docs/evidence (chỉ khi chạy trong cùng repo).
    mroot = model_root()
    try:
        same_workspace = root.resolve().parent == mroot.resolve()
    except OSError:
        same_workspace = False
    if same_workspace:
        ev_dir = mroot / "docs" / "evidence"
        for p in _iter_images(ev_dir):
            if p.name == "swap_contact_sheet.png" or not p.name.startswith("case"):
                continue
            if p.stem.endswith("_swapped"):
                candidates.append(
                    SampleImageEntry(
                        label=f"Face-Swap ({p.stem})",
                        path=p,
                        methods=tuple(DEMO_DEEPFAKE_METHODS),
                        category="deepfake",
                        group_note="docs/evidence",
                    )
                )
            elif p.stem.endswith("_target"):
                candidates.append(
                    SampleImageEntry(
                        label=f"Mặt gốc ({p.stem})",
                        path=p,
                        methods=tuple(DEMO_DEEPFAKE_METHODS),
                        category="original",
                        group_note="docs/evidence",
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

    # 5. Ảnh chân dung mẫu (mới & legacy).
    for rel_parts, prefix in (
        (("demo_output", "sources"), "Chân dung mẫu"),
        (("demo_output", "sources", "legacy"), "Chân dung gốc"),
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

    # Khử trùng theo đường dẫn và theo nội dung SHA-256 trong cùng thư mục nguồn
    # (chỉ băm khi trùng kích thước byte để mở hộp thoại tức thì).
    seen_paths: set[Path] = set()
    by_group_size: dict[tuple[str, int], list[Path]] = {}
    group_hashes: dict[tuple[str, int], set[str]] = {}
    unique: list[SampleImageEntry] = []
    for entry in candidates:
        try:
            key = entry.path.resolve()
        except OSError:
            key = entry.path
        if key in seen_paths:
            continue
        seen_paths.add(key)
        try:
            size = entry.path.stat().st_size
        except OSError:
            size = -1
        if size >= 0:
            bucket_key = (entry.group_note, size)
            prev = by_group_size.get(bucket_key)
            if prev is None:
                by_group_size[bucket_key] = [entry.path]
            else:
                hashes = group_hashes.get(bucket_key)
                if hashes is None:
                    hashes = set()
                    for prev_path in prev:
                        d0 = _sha256_prefix(prev_path)
                        if d0 is not None:
                            hashes.add(d0)
                    group_hashes[bucket_key] = hashes
                digest = _sha256_prefix(entry.path)
                if digest is not None and digest in hashes:
                    continue
                if digest is not None:
                    hashes.add(digest)
                prev.append(entry.path)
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
        self.lbl_count.setStyleSheet("color: #334155; font-weight: 600;")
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

        # Đưa ảnh mẫu thực tế trên đĩa lên trước để thấy ngay ảnh báo cáo / ảnh thật.
        for entry in _discover_local_sample_entries():
            preview, dims = _load_thumbnail(entry.path, self.samples.iconSize())
            if preview is None:
                continue
            item = QListWidgetItem(QIcon(preview), entry.label)
            item.setData(Qt.ItemDataRole.UserRole, (entry.path, list(entry.methods)))
            item.setData(_ROLE_CATEGORY, entry.category)
            item.setData(
                _ROLE_SEARCH,
                f"{entry.label} {entry.path.name} {entry.group_note} {entry.category}".lower(),
            )
            size_txt = f"{dims[0]}×{dims[1]} px" if dims is not None else "—"
            methods_txt = ", ".join(entry.methods)
            item.setToolTip(
                f"{entry.label}\n"
                f"Tệp: {entry.path.name} ({size_txt})\n"
                f"Thư mục: {entry.group_note}\n"
                f"Phương pháp gợi ý: {methods_txt}"
            )
            self.samples.addItem(item)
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
