"""VideoDeepfakeDialog — quét deepfake từng khung trên file video.

Luồng GUI: Chọn video → chọn bộ dò + số khung → Quét. Worker chạy
``VideoDeepfakeScanner`` trên QThreadPool; mỗi khung hoàn tất thì signal
về GUI thread vẽ preview (khung + hộp mặt, viền theo verdict) và thêm hàng
bảng cảnh báo. Kết thúc: banner tổng hợp + Xuất JSON.

RULE CỨNG như workers.py: worker không chạm QWidget; mọi cập nhật qua
signal; cancel = cooperative threading.Event.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import queue
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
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
from imageguard.core.errors import ErrorResult
from imageguard.forensics.video import (
    VideoDeepfakeScanner,
    VideoScanReport,
    video_scan_report_to_dict,
)
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import sanitize_exception_text
from imageguard.ui.results_folder import open_results_directory
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap

_VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mkv", ".mov", ".webm", ".wmv", ".mjpg"})

_VARIANT_LABELS: dict[str, str] = {
    "vn01": "Nam Châu Á · VN 01",
    "vn02": "Nam Châu Á · VN 02",
    "vn04": "Nam Châu Á · VN 04",
    "kr01": "Nam Châu Á · KR 01",
    "vn03": "Nữ Châu Á · VN 03",
    "jp01": "Nữ Châu Á · JP 01",
    "eu01": "Nữ Châu Âu · EU 01",
    "eu04": "Nữ Châu Âu · EU 04",
    "eu03": "Nam Châu Âu · EU 03",
}


def _parse_multiface_variant(stem: str) -> tuple[str, str, str] | None:
    """Tách ``<base>_F_<variant>`` → ``(base, variant_key, vietnamese_label)``."""
    m = re.match(r"^(.+)_F_([a-z0-9-]+)$", stem, re.IGNORECASE)
    if not m:
        return None
    base, var = m.group(1), m.group(2).lower()
    if var not in _VARIANT_LABELS:
        return None
    return base, var, _VARIANT_LABELS[var]


def _bgr_fitted_pixmap(bgr: np.ndarray, label: QLabel, fallback: QSize) -> QPixmap:
    """Resize BGR bằng OpenCV (``INTER_AREA``) trước khi tạo ``QPixmap`` để tránh lag UI."""
    if bgr is None or bgr.size == 0:
        return QPixmap()
    sz = label.contentsRect().size()
    if sz.width() <= 16 or sz.height() <= 16:
        sz = fallback
    h, w = bgr.shape[:2]
    if w <= 0 or h <= 0:
        return QPixmap()
    scale = min(max(1, sz.width()) / w, max(1, sz.height()) / h)
    if scale < 0.999:
        nw = max(1, round(w * scale))
        nh = max(1, round(h * scale))
        small = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        return ndarray_to_qpixmap(small)
    return ndarray_to_qpixmap(bgr)


def _downscale_for_store(bgr: np.ndarray, max_w: int = 640) -> np.ndarray:
    """Thu nhỏ nhẹ khung lưu trong RAM để bấm chuyển dòng tức thì & giảm tốn bộ nhớ."""
    h, w = bgr.shape[:2]
    if w <= max_w or w <= 0 or h <= 0:
        return bgr
    scale = max_w / w
    return cv2.resize(
        bgr,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def _default_face_start_dir() -> str:
    """Chọn thư mục ảnh chân dung nguồn mặc định cho Face-Swap đối chứng."""
    from imageguard.core.paths import data_root

    root = data_root()
    for candidate in (
        root / "bo_mau_chuan" / "07_anh_goc_chan_dung",
        root / "demo_output" / "sources",
    ):
        if candidate.is_dir():
            return str(candidate.resolve())
    return ""


def _dir_has_suffix(directory: Path, suffixes: frozenset[str]) -> bool:
    if not directory.is_dir():
        return False
    try:
        return any(
            entry.is_file() and entry.suffix.lower() in suffixes
            for entry in directory.iterdir()
        )
    except OSError:
        return False


def _is_sample_video_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix.lower() in _VIDEO_SUFFIXES
        and ".tmp" not in path.name.lower()
    )


def _default_video_start_dir(current_video: Path | None = None) -> str:
    """Chọn thư mục mặc định chứa video mẫu khi mở hộp thoại chọn video."""
    if current_video is not None and current_video.parent.is_dir():
        return str(current_video.parent.resolve())
    from imageguard.core.paths import data_root, model_root

    root = data_root()
    mroot = model_root()
    bmc_vid = root / "bo_mau_chuan" / "08_video_goc_va_deepfake"
    if _dir_has_suffix(bmc_vid / "01_video_goc", _VIDEO_SUFFIXES) or _dir_has_suffix(
        bmc_vid / "02_video_deepfake", _VIDEO_SUFFIXES
    ):
        return str(bmc_vid.resolve())
    candidates = [
        root / "external" / "deepfake_videos",
        root / "video_demo",
        root / "live_benchmark_inputs",
    ]
    try:
        if root.resolve().parent == mroot.resolve():
            candidates.append(mroot / "demo_backup")
    except OSError:
        pass
    for candidate in candidates:
        if _dir_has_suffix(candidate, _VIDEO_SUFFIXES):
            return str(candidate.resolve())
    videos_home = Path.home() / "Videos"
    return str(videos_home.resolve()) if videos_home.is_dir() else ""


def _natural_video_key(path: Path) -> tuple[object, ...]:
    parts = re.split(r"(\d+)", path.stem.lower())
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _resolve_dir(folder: Path) -> Path:
    try:
        return folder.resolve()
    except OSError:
        return folder


def _file_head_signature(path: Path) -> tuple[int, str] | None:
    """Trả ``(size, sha256_64k)`` để khử trùng video nguồn nhanh mà không đọc toàn tệp."""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            head = fh.read(65536)
    except OSError:
        return None
    return size, hashlib.sha256(head).hexdigest()


def _discover_paired_videos() -> list[tuple[str, Path, Path]]:
    """Dò các cặp (video gốc, video deepfake) có sẵn cục bộ (chỉ đọc)."""
    from imageguard.core.paths import data_root, model_root

    root = data_root()
    mroot = model_root()
    pairs: list[tuple[str, Path, Path]] = []
    seen: set[tuple[Path, Path]] = set()

    def _add_pair(label: str, real_p: Path, fake_p: Path) -> None:
        if real_p == fake_p or (real_p, fake_p) in seen:
            return
        if not (real_p.is_file() and fake_p.is_file()):
            return
        seen.add((real_p, fake_p))
        pairs.append((label, real_p, fake_p))

    # 1. Cặp đối chứng khép kín & báo cáo (ưu tiên đầu; chặn ghép fake-on-fake).
    demo_dir = root / "video_demo"
    if demo_dir.is_dir():
        demo_res = _resolve_dir(demo_dir)
        try:
            demo_files = sorted(
                (
                    demo_res / entry.name
                    for entry in demo_dir.iterdir()
                    if _is_sample_video_file(entry)
                ),
                key=_natural_video_key,
            )
        except OSError:
            demo_files = []
        by_stem: dict[str, Path] = {}
        search_dirs = [
            demo_dir,
            root / "external" / "deepfake_videos",
            root / "live_benchmark_inputs",
            mroot / "demo_backup",
        ]
        for folder in search_dirs:
            if not folder.is_dir():
                continue
            folder_res = _resolve_dir(folder)
            try:
                for q in folder.iterdir():
                    if _is_sample_video_file(q):
                        by_stem.setdefault(q.stem.lower(), folder_res / q.name)
            except OSError:
                continue
        for p in demo_files:
            stem_low = p.stem.lower()
            if not stem_low.endswith("_deepfake"):
                continue
            base_stem = stem_low[: -len("_deepfake")]
            # Không ghép video gốc vốn đã là deepfake (vd: sdfvd_fake_vs10).
            if "fake" in base_stem:
                continue
            orig = by_stem.get(base_stem)
            if orig is not None:
                tag = "Báo cáo" if base_stem == "webcam_bao_cao" else "Demo"
                _add_pair(
                    f"[{tag}] Gốc ({orig.stem}) ↔ Deepfake ({p.stem})",
                    orig,
                    p,
                )

    insert_internet_idx = len(pairs)

    # 2. Cặp đối chứng Neural Face-Swap (Motion-Control InSwapper, khử trùng source).
    mc_dir = root / "live_benchmark" / "model-dispatch" / "capture-clock" / "motion-control"
    if mc_dir.is_dir():
        mc_res = _resolve_dir(mc_dir)
        seen_src_sigs: set[tuple[int, str]] = set()
        try:
            scenes = sorted(
                (d for d in mc_dir.iterdir() if d.is_dir()),
                key=lambda d: d.name.lower(),
            )
        except OSError:
            scenes = []
        for scene_dir in scenes:
            src_p = next(
                (
                    scene_dir / name
                    for name in ("source.mkv", "source.mp4")
                    if (scene_dir / name).is_file()
                ),
                None,
            )
            fake_p = next(
                (
                    scene_dir / name
                    for name in ("synthetic-inswapper.mkv", "synthetic-inswapper.mp4")
                    if (scene_dir / name).is_file()
                ),
                None,
            )
            if src_p is None or fake_p is None:
                continue
            sig = _file_head_signature(src_p)
            if sig is not None:
                if sig in seen_src_sigs:
                    continue
                seen_src_sigs.add(sig)
            scene_res = mc_res / scene_dir.name
            _add_pair(
                f"[InSwapper · {scene_dir.name}] Gốc ({src_p.stem}) ↔ Deepfake ({fake_p.stem})",
                scene_res / src_p.name,
                scene_res / fake_p.name,
            )

    # 3. Bộ cặp SDFVD: sdfvd_real_v<ID>.mp4 <-> sdfvd_fake_vs<ID>.mp4
    sdfvd_dir = root / "external" / "deepfake_videos"
    if sdfvd_dir.is_dir():
        sdfvd_res = _resolve_dir(sdfvd_dir)
        reals: dict[int, Path] = {}
        fakes: dict[int, Path] = {}
        try:
            entries = sorted(
                (
                    sdfvd_res / p.name
                    for p in sdfvd_dir.iterdir()
                    if _is_sample_video_file(p)
                ),
                key=_natural_video_key,
            )
        except OSError:
            entries = []
        for p in entries:
            m_real = re.match(r"^sdfvd_real_v(\d+)$", p.stem, re.IGNORECASE)
            if m_real:
                reals[int(m_real.group(1))] = p
                continue
            m_fake = re.match(r"^sdfvd_fake_vs(\d+)$", p.stem, re.IGNORECASE)
            if m_fake:
                fakes[int(m_fake.group(1))] = p
        for vid_id in sorted(set(reals) & set(fakes)):
            real_p, fake_p = reals[vid_id], fakes[vid_id]
            _add_pair(
                f"[SDFVD #{vid_id}] Gốc ({real_p.stem}) ↔ Deepfake ({fake_p.stem})",
                real_p,
                fake_p,
            )

    # 4. Dự phòng từ bộ mẫu chuẩn data/bo_mau_chuan/08_video_goc_va_deepfake/.
    bmc_real = root / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    bmc_fake = root / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake"
    if bmc_real.is_dir() and bmc_fake.is_dir():
        existing_sigs = {
            s
            for _lbl, rp, fp in pairs
            for s in (_file_head_signature(rp), _file_head_signature(fp))
            if s is not None
        }
        r_res = _resolve_dir(bmc_real)
        f_res = _resolve_dir(bmc_fake)
        try:
            f_entries = sorted(
                (
                    p
                    for p in bmc_fake.iterdir()
                    if _is_sample_video_file(p)
                ),
                key=_natural_video_key,
            )
        except OSError:
            f_entries = []
        internet_pairs: list[tuple[str, Path, Path]] = []
        multiface_pairs: list[tuple[str, Path, Path]] = []
        for fp in f_entries:
            mf = _parse_multiface_variant(fp.stem)
            if mf is not None:
                base_stem, _var_key, var_label = mf
                rp = next(
                    (
                        bmc_real / f"{base_stem}_O{ext}"
                        for ext in _VIDEO_SUFFIXES
                        if (bmc_real / f"{base_stem}_O{ext}").is_file()
                    ),
                    None,
                )
                if rp is None:
                    continue
                real_res = r_res / rp.name
                fake_res = f_res / fp.name
                if (
                    real_res != fake_res
                    and (real_res, fake_res) not in seen
                    and real_res.is_file()
                    and fake_res.is_file()
                ):
                    seen.add((real_res, fake_res))
                    scene_short = base_stem.removeprefix("inswapper_").removeprefix("yaw_")
                    multiface_pairs.append(
                        (
                            f"[Đa mặt AI · {scene_short} · {var_label}] Gốc ({rp.stem}) ↔ Deepfake ({fp.stem})",
                            real_res,
                            fake_res,
                        )
                    )
                continue
            if not fp.stem.endswith("_F"):
                continue
            base_stem = fp.stem[:-2]
            low_base = base_stem.lower()
            rp = next(
                (
                    bmc_real / f"{base_stem}_O{ext}"
                    for ext in _VIDEO_SUFFIXES
                    if (bmc_real / f"{base_stem}_O{ext}").is_file()
                ),
                None,
            )
            if rp is None:
                continue
            rsig = _file_head_signature(rp)
            fsig = _file_head_signature(fp)
            if (rsig is not None and rsig in existing_sigs) and (
                fsig is not None and fsig in existing_sigs
            ):
                continue
            real_res = r_res / rp.name
            fake_res = f_res / fp.name
            if low_base.startswith("celebdf_"):
                pair_tag = f"Celeb-DF v2 · {base_stem[len('celebdf_'):]}"
                if real_res != fake_res and (real_res, fake_res) not in seen and real_res.is_file() and fake_res.is_file():
                    seen.add((real_res, fake_res))
                    internet_pairs.append(
                        (f"[{pair_tag}] Gốc ({rp.stem}) ↔ Deepfake ({fp.stem})", real_res, fake_res)
                    )
            elif low_base.startswith("dfd_"):
                pair_tag = f"Google DFD · {base_stem[len('dfd_'):]}"
                if real_res != fake_res and (real_res, fake_res) not in seen and real_res.is_file() and fake_res.is_file():
                    seen.add((real_res, fake_res))
                    internet_pairs.append(
                        (f"[{pair_tag}] Gốc ({rp.stem}) ↔ Deepfake ({fp.stem})", real_res, fake_res)
                    )
            else:
                if low_base.startswith(("bench_", "yaw_")):
                    pair_tag = f"HyperSwap · {base_stem}"
                elif low_base.startswith("inswapper_"):
                    pair_tag = f"InSwapper · {base_stem[len('inswapper_'):]}"
                elif low_base.startswith("sdfvd_"):
                    pair_tag = f"SDFVD #{base_stem[len('sdfvd_'):]}"
                else:
                    pair_tag = "Chuẩn"
                _add_pair(
                    f"[{pair_tag}] Gốc ({rp.stem}) ↔ Deepfake ({fp.stem})",
                    real_res,
                    fake_res,
                )
            if rsig is not None:
                existing_sigs.add(rsig)
            if fsig is not None:
                existing_sigs.add(fsig)
        if internet_pairs:
            pairs[insert_internet_idx:insert_internet_idx] = internet_pairs
        if multiface_pairs:
            pairs[0:0] = multiface_pairs

    return pairs


def _classify_sample_video_kind(name: str, tag: str) -> str:
    low = name.lower()
    if tag == "bmc_real":
        return "real"
    if tag == "bmc_fake":
        return "fake"
    if _parse_multiface_variant(Path(name).stem) is not None:
        return "fake"
    if "fake" in low or "_deepfake" in low or low.endswith(("_f.mkv", "_f.mp4")):
        return "fake"
    return "real"


def _list_sample_videos_typed() -> list[tuple[str, str, Path]]:
    """Liệt kê video mẫu kèm phân loại ``real`` / ``fake`` (chỉ đọc, khử trùng hardlink)."""
    from imageguard.core.paths import data_root, model_root

    root = data_root()
    mroot = model_root()
    sources: list[tuple[Path, str]] = [
        (root / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc", "bmc_real"),
        (root / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake", "bmc_fake"),
    ]
    if _resolve_dir(root).parent == _resolve_dir(mroot):
        sources.append((mroot / "demo_backup", "Gốc đối chứng"))
    sources.extend(
        [
            (root / "external" / "deepfake_videos", "sdfvd"),
            (root / "video_demo", "Demo"),
            (root / "live_benchmark_inputs", "Benchmark"),
        ]
    )

    seen_paths: set[Path] = set()
    seen_sigs: set[tuple[int, str]] = set()
    seen_inodes: set[tuple[int, int]] = set()
    items: list[tuple[str, str, Path]] = []
    for folder, tag in sources:
        if not folder.is_dir():
            continue
        folder_res = _resolve_dir(folder)
        try:
            entries = sorted(
                (
                    folder_res / p.name
                    for p in folder.iterdir()
                    if _is_sample_video_file(p)
                ),
                key=_natural_video_key,
            )
        except OSError:
            continue
        for key in entries:
            if key in seen_paths:
                continue
            seen_paths.add(key)
            try:
                st = key.stat()
                if st.st_ino:
                    ino_key = (st.st_dev, st.st_ino)
                    if ino_key in seen_inodes:
                        continue
                    seen_inodes.add(ino_key)
            except OSError:
                pass
            sig = _file_head_signature(key)
            if sig is not None:
                if sig in seen_sigs:
                    continue
                seen_sigs.add(sig)
            kind = _classify_sample_video_kind(key.name, tag)
            prefix = "Video gốc" if kind == "real" else "Deepfake"
            mf = _parse_multiface_variant(key.stem) if kind == "fake" else None
            if mf is not None:
                _base_s, _var_k, var_lbl = mf
                items.append((kind, f"[Deepfake · Đa mặt AI · {var_lbl}] {key.name}", key))
                continue
            if tag == "sdfvd":
                src_note = "SDFVD"
            elif tag in ("bmc_real", "bmc_fake"):
                low = key.name.lower()
                if low.startswith("inswapper_"):
                    src_note = "InSwapper"
                elif low.startswith("celebdf_"):
                    src_note = "Celeb-DF v2"
                elif low.startswith("dfd_"):
                    src_note = "Google DFD"
                elif low.startswith("sdfvd_"):
                    src_note = "SDFVD"
                elif low.startswith("yaw_"):
                    src_note = "HyperSwap/Yaw" if kind == "fake" else "Yaw/Pose"
                elif low.startswith("bench_"):
                    src_note = "HyperSwap/Bench" if kind == "fake" else "Benchmark"
                else:
                    src_note = "Báo cáo"
            else:
                src_note = tag
            items.append((kind, f"[{prefix} · {src_note}] {key.name}", key))
    def _sample_sort_key(it: tuple[str, str, Path]) -> tuple[int, int, str]:
        kind, lbl, _p = it
        low_lbl = lbl.lower()
        if kind == "fake":
            if "celeb-df" in low_lbl:
                sub = 0
            elif "google dfd" in low_lbl:
                sub = 1
            elif "sdfvd" in low_lbl:
                sub = 2
            elif "đa mặt ai" in low_lbl:
                sub = 3
            elif "báo cáo" in low_lbl:
                sub = 4
            else:
                sub = 5
            return (0, sub, low_lbl)
        return (1, 0, low_lbl)

    items.sort(key=_sample_sort_key)
    return items


def _list_sample_videos() -> list[tuple[str, Path]]:
    """Liệt kê các video mẫu cục bộ để chọn nhanh (chỉ đọc, không tạo thư mục)."""
    return [(label, path) for _kind, label, path in _list_sample_videos_typed()]


_VIDEO_METHOD_KEYS: tuple[tuple[str, str], ...] = (
    ("deepfake_physics", strings.METHOD_LABEL["deepfake_physics"]),
    ("deepfake", strings.METHOD_LABEL["deepfake"]),
    ("deepfake_ml", strings.METHOD_LABEL["deepfake_ml"]),
    ("deepfake_screen", strings.METHOD_LABEL["deepfake_screen_coc"]),
    ("deepfake_ensemble", strings.METHOD_LABEL["deepfake_ensemble"]),
    ("deepfake_sbi", strings.METHOD_LABEL["deepfake_sbi"]),
    ("deepfake_effort", strings.METHOD_LABEL["deepfake_effort"]),
)
# Method có model vẫn phải được người dùng chọn chủ động (chưa đo/hiệu chuẩn trên video).
# Effort (ICML 2025) đã vượt Promotion Gate trên video 4:2:0 (Video AUC=1,0000, 0% FPR)
# nên được bật mặc định khi file ONNX hợp lệ.
_OPT_IN_VIDEO_SPECS = frozenset(
    {"deepfake_sbi", "deepfake_ml", "deepfake_screen", "deepfake_ensemble"}
)
_ONNX_SPEC_MODULES = {
    "deepfake_ml": "imageguard.forensics.ml.deepfake_genconvit",
    "deepfake_screen": "imageguard.forensics.ml.deepfake_screen_coc",
    "deepfake_sbi": "imageguard.forensics.ml.deepfake_sbi",
    "deepfake_effort": "imageguard.forensics.ml.deepfake_effort",
}
_PREVIEW_MAX_W = 420


_VERIFIED_MODEL_CACHE: dict[tuple[str, int, int, str], bool] = {}
_VERIFY_LOCK = threading.Lock()
# Keep QRunnable Python objects alive until their native thread returns, even
# when the owning dialog has already been destroyed by close/reject.
_ACTIVE_WORKERS: dict[int, object] = {}


def _model_available(spec: str) -> bool:
    """True nếu method ONNX có model hợp lệ; method khác luôn True."""
    module = _ONNX_SPEC_MODULES.get(spec)
    if module is None:
        return True
    integrity = importlib.import_module(module).model_integrity_error
    return integrity() is None


_ORIG_MODEL_AVAILABLE = _model_available


def _fast_model_available(spec: str) -> tuple[bool, bool]:
    """Kiểm tra nhanh không băm SHA-256 trên GUI thread; trả ``(available, needs_verify)``."""
    if _model_available is not _ORIG_MODEL_AVAILABLE:
        return bool(_model_available(spec)), False
    module = _ONNX_SPEC_MODULES.get(spec)
    if module is None:
        return True, False
    mod = importlib.import_module(module)
    integrity_fn = getattr(mod, "model_integrity_error", None)
    if (
        not callable(integrity_fn)
        or getattr(integrity_fn, "__module__", None) != mod.__name__
    ):
        return (bool(integrity_fn() is None) if callable(integrity_fn) else False), False
    raw_path = getattr(mod, "MODEL_PATH", None)
    expected_bytes = getattr(mod, "MODEL_BYTES", None)
    expected_sha = getattr(mod, "MODEL_SHA256", None)
    if raw_path is None or expected_bytes is None or expected_sha is None:
        return bool(integrity_fn() is None), False
    path = Path(raw_path)
    try:
        st = path.stat()
    except OSError:
        return False, False
    if not path.is_file() or st.st_size != int(expected_bytes):
        return False, False

    from imageguard.forensics.ml import face_detect

    if getattr(mod, "sha256_file", None) is not face_detect.sha256_file:
        return True, True
    try:
        resolved = os.fspath(path.resolve())
    except OSError:
        resolved = os.fspath(path)
    key = (resolved, int(st.st_size), int(st.st_mtime_ns), str(expected_sha))
    with _VERIFY_LOCK:
        cached = _VERIFIED_MODEL_CACHE.get(key)
    if cached is not None:
        return cached, False
    return True, True


class _RetainedRunnable(QRunnable):
    """QRunnable được giữ tham chiếu Python tới khi luồng native kết thúc."""

    def run(self) -> None:
        try:
            self._run_worker()
        finally:
            _ACTIVE_WORKERS.pop(id(self), None)

    def _run_worker(self) -> None:
        raise NotImplementedError


class _ModelVerifySignals(QObject):
    verified = Signal(str, bool, int)  # spec, available, gen
    finished = Signal(object)


class _ModelVerifyWorker(_RetainedRunnable):
    """Kiểm tra SHA-256 model ONNX trên pool riêng để không chặn UI hoặc pool quét."""

    def __init__(self, specs: list[str], gen: int) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._specs = list(specs)
        self._gen = gen
        self.cancelled = threading.Event()
        self.signals = _ModelVerifySignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def _verify_spec(self, spec: str) -> bool:
        """Kiểm tra integrity có thể hủy giữa lúc đọc file model lớn."""
        if _model_available is not _ORIG_MODEL_AVAILABLE:
            return bool(_model_available(spec))
        module = _ONNX_SPEC_MODULES.get(spec)
        if module is None:
            return bool(_model_available(spec))
        mod = importlib.import_module(module)
        integrity = getattr(mod, "model_integrity_error", None)
        if (
            not callable(integrity)
            or getattr(integrity, "__module__", None) != mod.__name__
        ):
            return bool(_model_available(spec))
        hash_fn = getattr(mod, "sha256_file", None)
        raw_path = getattr(mod, "MODEL_PATH", None)
        expected_bytes = getattr(mod, "MODEL_BYTES", None)
        expected_sha = getattr(mod, "MODEL_SHA256", None)
        if (
            not callable(hash_fn)
            or raw_path is None
            or expected_bytes is None
            or expected_sha is None
        ):
            return bool(_model_available(spec))
        path = Path(raw_path)
        if not path.is_file():
            return False
        if path.stat().st_size != int(expected_bytes):
            return False
        from imageguard.forensics.ml import face_detect

        digest = face_detect.cached_sha256_file(
            path, hash_fn=hash_fn, cancel=self.cancelled
        )
        return digest == str(expected_sha)

    def _run_worker(self) -> None:
        try:
            for spec in self._specs:
                if self.cancelled.is_set():
                    return
                try:
                    ok = bool(self._verify_spec(spec))
                    completed = True
                except Exception:  # noqa: BLE001 - treat unreadable file as unavailable
                    if self.cancelled.is_set():
                        return
                    ok = False
                    completed = False
                if self.cancelled.is_set():
                    return
                if completed:
                    self._record_cache(spec, ok)
                if self.cancelled.is_set():
                    return
                self.signals.verified.emit(spec, ok, self._gen)
        finally:
            if not self.cancelled.is_set():
                self.signals.finished.emit(self)

    @staticmethod
    def _record_cache(spec: str, ok: bool) -> None:
        if _model_available is not _ORIG_MODEL_AVAILABLE:
            return
        module = _ONNX_SPEC_MODULES.get(spec)
        if module is None:
            return
        mod = importlib.import_module(module)
        from imageguard.forensics.ml import face_detect

        if getattr(mod, "sha256_file", None) is not face_detect.sha256_file:
            return
        raw_path = getattr(mod, "MODEL_PATH", None)
        expected_bytes = getattr(mod, "MODEL_BYTES", None)
        expected_sha = getattr(mod, "MODEL_SHA256", None)
        if raw_path is None or expected_bytes is None or expected_sha is None:
            return
        path = Path(raw_path)
        try:
            st = path.stat()
            resolved = os.fspath(path.resolve())
        except OSError:
            return
        if st.st_size != int(expected_bytes):
            return
        key = (resolved, int(st.st_size), int(st.st_mtime_ns), str(expected_sha))
        with _VERIFY_LOCK:
            _VERIFIED_MODEL_CACHE[key] = ok


class _VideoScanSignals(QObject):
    progress = Signal(float, str)
    frame_done = Signal(object, object)  # FrameScanResult, np.ndarray
    finished = Signal(object)  # VideoScanReport | ErrorResult
    failed = Signal(str)
    cancelled = Signal()


class _ControlSignals(QObject):
    progress = Signal(float, str)
    finished = Signal(object)  # payload dict
    failed = Signal(str)
    cancelled = Signal()


class _ControlWorker(_RetainedRunnable):
    """Chạy đối chứng khép kín (gốc vs ghép mặt) trên nền — chỉ emit signal."""

    def __init__(
        self,
        video: Path,
        out_dir: Path,
        source_bgr: np.ndarray,
        methods: list[str],
        max_frames: int,
        *,
        cfg: ThresholdSet | None = None,
        engine: str | None = None,
        swap_goal: str = "identity",
        boost: int = 1,
        enhance: bool = False,
        max_synth_frames: int | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._video = video
        self._out_dir = out_dir
        self._source = source_bgr
        self._methods = methods
        self._max_frames = max_frames
        self._cfg = cfg
        self._engine = engine
        self._swap_goal = swap_goal
        self._boost = int(boost)
        self._enhance = bool(enhance)
        self._max_synth_frames = max_synth_frames
        self.cancelled = threading.Event()
        self.signals = _ControlSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def _run_worker(self) -> None:
        from imageguard.evaluation.neural_swap import neural_swap_error
        from imageguard.evaluation.video_deepfake_demo import (
            run_video_deepfake_control,
        )

        if self._engine in ("neural", "poisson"):
            engine = self._engine
        else:
            engine = "neural" if neural_swap_error() is None else "poisson"
        try:
            payload = run_video_deepfake_control(
                self._video,
                self._out_dir,
                source_bgr=self._source,
                methods=self._methods,
                max_frames=self._max_frames,
                cfg=self._cfg,
                engine=engine,
                swap_goal=self._swap_goal,
                boost=self._boost,
                enhance=self._enhance,
                lossless=(engine == "neural"),
                isolated=True,
                max_synth_frames=self._max_synth_frames,
                cancel=self.cancelled,
                progress_cb=lambda frac, stage: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.progress.emit(frac, stage)
                ),
            )
            payload.setdefault("out_dir", str(self._out_dir))
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
            if self.cancelled.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.failed.emit(sanitize_exception_text(exc))
            return
        if self.cancelled.is_set():
            self.signals.cancelled.emit()
        else:
            self.signals.finished.emit(payload)


class _VideoScanWorker(_RetainedRunnable):
    """Chạy scanner trên nền — không chạm QWidget, chỉ emit signal."""

    def __init__(
        self,
        scanner: VideoDeepfakeScanner,
        path: Path,
        methods: list[str],
        max_frames: int,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._scanner = scanner
        self._path = path
        self._methods = methods
        self._max_frames = max_frames
        self.cancelled = threading.Event()
        self.signals = _VideoScanSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def _run_worker(self) -> None:
        try:
            result = self._scanner.scan(
                self._path,
                methods=self._methods,
                max_frames=self._max_frames,
                progress_cb=lambda frac, stage: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.progress.emit(frac, stage)
                ),
                cancel=self.cancelled,
                frame_cb=lambda fr, bgr: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.frame_done.emit(fr, bgr)
                ),
            )
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI, không crash dialog
            if self.cancelled.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.failed.emit(sanitize_exception_text(exc))
            return
        if self.cancelled.is_set() and not isinstance(result, VideoScanReport):
            self.signals.cancelled.emit()
        else:
            self.signals.finished.emit(result)


def _box_iou(
    a: tuple[int, int, int, int], b: tuple[int, int, int, int]
) -> float:
    """IoU của hai bbox ``(x, y, w, h)``; trả 0.0 nếu suy biến."""
    ax, ay, aw, ah = (float(v) for v in a)
    bx, by, bw, bh = (float(v) for v in b)
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def _select_suspicious_boxes(fr) -> list[tuple[int, int, int, int]] | None:
    """Chọn chỉ các ROI nghi vấn từ ``per_face_scores`` khi mọi method nghi vấn đều có."""
    if fr.verdict is not Verdict.SUSPICIOUS_INDICATION:
        return None
    susp_outcomes = [
        o for o in fr.outcomes if o.verdict is Verdict.SUSPICIOUS_INDICATION
    ]
    if not susp_outcomes:
        return None
    selected: list[tuple[int, int, int, int]] = []
    for outcome in susp_outcomes:
        summary = getattr(outcome, "evidence_summary", None)
        pfs = summary.get("per_face_scores") if isinstance(summary, dict) else None
        if not isinstance(pfs, list) or not pfs:
            return None
        outcome_boxes: list[tuple[int, int, int, int]] = []
        for entry in pfs:
            if not isinstance(entry, dict):
                continue
            if entry.get("verdict") != Verdict.SUSPICIOUS_INDICATION.value:
                continue
            rect = entry.get("roi_rect")
            if isinstance(rect, (list, tuple)) and len(rect) == 4:
                box = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
                if box[2] > 0 and box[3] > 0:
                    outcome_boxes.append(box)
        if not outcome_boxes:
            return None
        for box in outcome_boxes:
            # Detectors can return slightly shifted boxes for the same face;
            # keep one region per face instead of stacking duplicates.
            if not any(_box_iou(box, previous) >= 0.5 for previous in selected):
                selected.append(box)
    return selected or None


def _draw_frame_overlay(
    bgr: np.ndarray,
    boxes: list,
    suspicious: bool = False,
    suspicious_boxes: list[tuple[int, int, int, int]] | None = None,
) -> np.ndarray:
    """Khoanh vùng khuôn mặt trên bản copy khung; phủ vùng bầu dục mờ màu cam/đỏ khi nghi vấn."""
    out = bgr.copy()
    if not boxes and not (suspicious and suspicious_boxes):
        return out
    ih, iw = out.shape[:2]
    norm_boxes = [tuple(int(v) for v in b) for b in boxes]
    if suspicious:
        if suspicious_boxes is not None:
            sus_boxes = [tuple(int(v) for v in b) for b in suspicious_boxes]
            clean_boxes = (
                []
                if not sus_boxes
                else [
                    b
                    for b in norm_boxes
                    if not any(_box_iou(b, sb) >= 0.5 for sb in sus_boxes)
                ]
            )
        else:
            sus_boxes = norm_boxes
            clean_boxes = []
    else:
        sus_boxes = []
        clean_boxes = norm_boxes

    if sus_boxes:
        tint = out.copy()
        for x, y, w, h in sus_boxes:
            cx, cy = round(x + w * 0.5), round(y + h * 0.5)
            rx, ry = max(4, round(w * 0.44)), max(4, round(h * 0.50))
            cv2.ellipse(tint, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, (30, 50, 235), -1)
        out = cv2.addWeighted(out, 0.78, tint, 0.22, 0.0)
    for x, y, w, h in clean_boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (80, 190, 80), 2)
    for x, y, w, h in sus_boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (45, 110, 255), 2)
        corner = max(6, min(w, h) // 5)
        for cx0, cy0, dx, dy in (
            (x, y, 1, 1),
            (x + w, y, -1, 1),
            (x, y + h, 1, -1),
            (x + w, y + h, -1, -1),
        ):
            cv2.line(out, (cx0, cy0), (cx0 + dx * corner, cy0), (0, 220, 255), 3)
            cv2.line(out, (cx0, cy0), (cx0, cy0 + dy * corner), (0, 220, 255), 3)
        label_y = max(16, y - 6)
        if ih >= 48 and iw >= 80:
            cv2.putText(
                out,
                "NGHI VAN DEEPFAKE",
                (max(2, x), label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
    return out


class _PairCompareSignals(QObject):
    progress = Signal(float, str)
    frame_done = Signal(str, object, object)  # side ("real"|"fake"), FrameScanResult, np.ndarray
    finished = Signal(object)  # dict payload
    failed = Signal(str)
    cancelled = Signal()


class _PairCompareWorker(_RetainedRunnable):
    """Quét song song (tuần tự trên 1 luồng nền) cặp video gốc & deepfake để so sánh."""

    def __init__(
        self,
        scanner: VideoDeepfakeScanner,
        real_path: Path,
        fake_path: Path,
        methods: list[str],
        max_frames: int,
    ) -> None:
        super().__init__()
        self.setAutoDelete(False)
        self._scanner = scanner
        self._real_path = real_path
        self._fake_path = fake_path
        self._methods = list(methods)
        self._max_frames = max_frames
        self.cancelled = threading.Event()
        self.signals = _PairCompareSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def _run_worker(self) -> None:
        try:
            real_res = self._scanner.scan(
                self._real_path,
                methods=self._methods,
                max_frames=self._max_frames,
                progress_cb=lambda frac, stage: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.progress.emit(frac * 0.5, f"[Video Gốc] {stage}")
                ),
                cancel=self.cancelled,
                frame_cb=lambda fr, bgr: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.frame_done.emit("real", fr, bgr)
                ),
            )
            if self.cancelled.is_set():
                self.signals.cancelled.emit()
                return
            if isinstance(real_res, ErrorResult):
                self.signals.finished.emit(
                    {
                        "real": real_res,
                        "fake": None,
                        "real_path": str(self._real_path),
                        "fake_path": str(self._fake_path),
                    }
                )
                return

            fake_res = self._scanner.scan(
                self._fake_path,
                methods=self._methods,
                max_frames=self._max_frames,
                progress_cb=lambda frac, stage: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.progress.emit(
                        0.5 + frac * 0.5, f"[Video Deepfake] {stage}"
                    )
                ),
                cancel=self.cancelled,
                frame_cb=lambda fr, bgr: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.frame_done.emit("fake", fr, bgr)
                ),
            )
            if self.cancelled.is_set() and not isinstance(fake_res, VideoScanReport):
                self.signals.cancelled.emit()
                return
            self.signals.finished.emit(
                {
                    "real": real_res,
                    "fake": fake_res,
                    "real_path": str(self._real_path),
                    "fake_path": str(self._fake_path),
                }
            )
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
            if self.cancelled.is_set():
                self.signals.cancelled.emit()
            else:
                self.signals.failed.emit(sanitize_exception_text(exc))


_SINGLE_TABLE_HEADERS: list[str] = [
    strings.VIDEO_COL_FRAME,
    strings.VIDEO_COL_TIME,
    strings.VIDEO_COL_FACES,
    strings.VIDEO_COL_VERDICT,
    strings.VIDEO_COL_SCORES,
    strings.VIDEO_COL_WARNING,
]
_PAIR_TABLE_HEADERS: list[str] = [
    "Mốc (s)",
    "Khung (Gốc / Giả)",
    "Kết luận Gốc",
    "Kết luận Deepfake",
    "Điểm (Gốc vs Deepfake)",
    "Chênh lệch / Cảnh báo",
]


def _mean_scores_by_spec(report: VideoScanReport) -> dict[str, float]:
    buckets: dict[str, list[float]] = {}
    for fr in report.frame_results:
        for outcome in fr.outcomes:
            if outcome.score is not None:
                buckets.setdefault(outcome.spec, []).append(float(outcome.score))
    return {spec: sum(vals) / len(vals) for spec, vals in buckets.items() if vals}


def _scale_pixmap_to_label(label: QLabel, pm: QPixmap, fallback_size: QSize) -> None:
    if pm.isNull():
        return
    sz = label.contentsRect().size()
    if sz.width() <= 16 or sz.height() <= 16:
        sz = fallback_size
    label.setPixmap(
        pm.scaled(
            sz,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    )


def _make_shrinkable(widget: QWidget) -> None:
    """Cho phép nút/checkbox co theo viewport mà không bị cắt ngang."""
    widget.setMinimumWidth(0)
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    if not widget.toolTip() and hasattr(widget, "text"):
        txt = widget.text().strip()
        if txt:
            widget.setToolTip(txt)


class _ClickableVideoLabel(QLabel):
    """QLabel phát tín hiệu ``clicked`` khi người dùng nhấn chuột trái vào video."""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def _file_inode_key(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino) if st.st_ino else None


def _find_paired_video(video_path: Path) -> tuple[Path, Path] | None:
    """Tìm cặp ``(video_gốc, video_deepfake)`` tương ứng với ``video_path``."""
    try:
        target_res = video_path.resolve()
    except OSError:
        target_res = video_path
    target_ino = _file_inode_key(video_path)

    def _matches(cand: Path) -> bool:
        try:
            if cand.resolve() == target_res:
                return True
        except OSError:
            pass
        if target_ino is not None:
            c_ino = _file_inode_key(cand)
            if c_ino is not None and c_ino == target_ino:
                return True
        return False

    for _label, real_p, fake_p in _discover_paired_videos():
        if real_p.is_file() and fake_p.is_file() and (_matches(real_p) or _matches(fake_p)):
            return (real_p, fake_p)

    # Fallback: dò quy ước tên cùng thư mục hoặc cặp thư mục 01_video_goc / 02_video_deepfake.
    parent = video_path.parent
    search_dirs: list[Path] = [parent]
    if parent.name == "01_video_goc":
        peer = parent.parent / "02_video_deepfake"
        if peer.is_dir():
            search_dirs.append(peer)
    elif parent.name == "02_video_deepfake":
        peer = parent.parent / "01_video_goc"
        if peer.is_dir():
            search_dirs.append(peer)

    stem = video_path.stem
    exts = (video_path.suffix, ".mp4", ".mkv", ".avi", ".mov", ".webm")

    def _first_existing(stems: list[str], dirs: list[Path]) -> Path | None:
        seen_ext: set[str] = set()
        for ext in exts:
            low_ext = ext.lower()
            if not low_ext or low_ext in seen_ext:
                continue
            seen_ext.add(low_ext)
            for d in dirs:
                for st_name in stems:
                    cand = d / f"{st_name}{ext}"
                    if cand.is_file() and not _matches(cand):
                        return cand
        return None

    mf_self = _parse_multiface_variant(stem)
    if mf_self is not None:
        base_s, _vk, _vl = mf_self
        peer_p = _first_existing([f"{base_s}_O"], search_dirs)
        if peer_p is not None:
            return (peer_p, video_path)
    if stem.endswith("_O"):
        base_s = stem[:-2]
        for d in search_dirs:
            try:
                variants = sorted(
                    p
                    for p in d.iterdir()
                    if p.is_file()
                    and p.suffix.lower() in _VIDEO_SUFFIXES
                    and _parse_multiface_variant(p.stem) is not None
                    and _parse_multiface_variant(p.stem)[0].lower() == base_s.lower()  # type: ignore[index]
                )
            except OSError:
                variants = []
            if variants:
                return (video_path, variants[0])
        peer_p = _first_existing([base_s + "_F"], search_dirs)
        if peer_p is not None:
            return (video_path, peer_p)
    elif stem.endswith("_F"):
        peer_p = _first_existing([stem[:-2] + "_O"], search_dirs)
        if peer_p is not None:
            return (peer_p, video_path)
    elif re.match(r"^sdfvd_real_v(\d+)$", stem, re.IGNORECASE):
        num = re.match(r"^sdfvd_real_v(\d+)$", stem, re.IGNORECASE).group(1)  # type: ignore[union-attr]
        peer_p = _first_existing([f"sdfvd_fake_vs{num}"], search_dirs)
        if peer_p is not None:
            return (video_path, peer_p)
    elif re.match(r"^sdfvd_fake_vs(\d+)$", stem, re.IGNORECASE):
        num = re.match(r"^sdfvd_fake_vs(\d+)$", stem, re.IGNORECASE).group(1)  # type: ignore[union-attr]
        peer_p = _first_existing([f"sdfvd_real_v{num}"], search_dirs)
        if peer_p is not None:
            return (peer_p, video_path)
    elif stem.endswith("_deepfake"):
        peer_p = _first_existing([stem[: -len("_deepfake")]], search_dirs)
        if peer_p is not None:
            return (peer_p, video_path)
    else:
        peer_p = _first_existing([f"{stem}_deepfake"], search_dirs)
        if peer_p is not None:
            return (video_path, peer_p)
    return None


def _compose_video_wipe_frame(
    real_bgr: np.ndarray, fake_bgr: np.ndarray, split_pct: int
) -> np.ndarray:
    """Ghép hai khung video theo rèm kéo dọc: bên trái là Gốc, bên phải là Deepfake."""
    rh, rw = real_bgr.shape[:2]
    if fake_bgr.shape[0] != rh or fake_bgr.shape[1] != rw:
        fake_resized = cv2.resize(
            fake_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR
        )
    else:
        fake_resized = fake_bgr
    pct = max(0, min(100, int(split_pct)))
    x = round(rw * pct / 100)
    out = fake_resized.copy()
    if x > 0:
        out[:, :x] = real_bgr[:, :x]
    if 0 < x < rw:
        cv2.line(out, (x, 0), (x, rh - 1), (255, 255, 255), 2)
    if rw >= 160 and rh >= 60:
        # Nhãn nhỏ gọn ở hai góc trên để phân biệt rõ bên Gốc / Deepfake.
        cv2.rectangle(out, (8, 8), (62, 28), (61, 128, 21), -1)
        cv2.putText(
            out, "GOC", (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
        )
        cv2.rectangle(out, (rw - 94, 8), (rw - 8, 28), (28, 28, 185), -1)
        cv2.putText(
            out,
            "DEEPFAKE",
            (rw - 88, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return np.ascontiguousarray(out)


def _open_preview(path: Path) -> cv2.VideoCapture:
    """Avoid a full decoder thread pool and frame queue for each preview."""
    if hasattr(cv2, "CAP_PROP_N_THREADS"):
        try:
            cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
            if cap.isOpened():
                return cap
            cap.release()
        except cv2.error:
            pass  # Other OpenCV builds can still use their default backend.
    return cv2.VideoCapture(str(path))


def _read_cap_sequential(
    cap: cv2.VideoCapture | None,
    meta: dict[str, object] | None,
    t_s: float,
    last_idx: int,
    last_frame: np.ndarray | None,
) -> tuple[np.ndarray | None, int]:
    """Đọc khung video theo thời gian; ưu tiên ``grab()`` tuần tự khi phát liên tục."""
    if cap is None or not cap.isOpened():
        return None, -1
    fps = float((meta or {}).get("fps") or 0.0)
    fc = int((meta or {}).get("frame_count") or 0)
    if fps > 0.0 and fc > 0:
        idx = max(0, min(fc - 1, round(t_s * fps)))
        if idx == last_idx and last_frame is not None:
            return last_frame, last_idx
        if 0 <= last_idx < idx <= last_idx + 4 and cap.get(cv2.CAP_PROP_POS_FRAMES) == last_idx + 1:
            for _ in range(idx - last_idx - 1):
                if not cap.grab():
                    break
        elif idx or last_idx >= 0 or cap.get(cv2.CAP_PROP_POS_FRAMES) != 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return None, -1
        return frame, idx
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t_s * 1000.0))
    ok, frame = cap.read()
    if not ok or frame is None or frame.size == 0:
        return None, -1
    return frame, -1


class _Playback:
    """Bounded lookahead. Each reader owns its decoder and never touches Qt."""

    def __init__(self, sources, start, duration, fps):
        self.stop = threading.Event()
        self.queues = [queue.Queue(maxsize=2) for _ in sources]
        self.start = start
        self.duration = duration
        self.step = 1 / min(25.0, max(1.0, fps))
        self.index = 0
        self.clock = time.monotonic()
        for (path, meta), frames in zip(sources, self.queues):
            threading.Thread(
                target=self._decode, args=(path, meta, frames), daemon=True,
                name="video-preview",
            ).start()

    def _put(self, frames, item):
        while not self.stop.is_set():
            try:
                frames.put(item, timeout=0.05)
                return
            except queue.Full:
                continue

    def _decode(self, path, meta, frames):
        cap = None
        try:
            cap = _open_preview(path)
            frame, idx = None, -1
            tick = 0
            while not self.stop.is_set():
                target = min(self.duration, self.start + tick * self.step)
                frame, idx = _read_cap_sequential(cap, meta, target, idx, frame)
                if frame is None:
                    break
                self._put(frames, (frame, idx))
                if target >= self.duration:
                    return
                tick += 1
        except (cv2.error, OSError, MemoryError):
            pass
        finally:
            if cap is not None:
                cap.release()
        self._put(frames, None)

    def poll(self):
        # Only consume a timestamp once every source has decoded it. A slow
        # decoder delays playback instead of triggering repeated random seeks.
        target = min(self.duration, self.start + self.index * self.step)
        if time.monotonic() - self.clock < target - self.start or any(q.empty() for q in self.queues):
            return None
        frames = [q.get_nowait() for q in self.queues]
        self.index += 1
        return target, frames


class VideoDeepfakeDialog(QDialog):
    """Hộp thoại quét Deepfake từng khung trên file video."""

    def __init__(self, cfg: ThresholdSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(strings.VIDEO_DIALOG_TITLE)
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setSizeGripEnabled(True)
        self.setMinimumSize(860, 560)
        self.resize(1320, 840)
        self._cfg = cfg
        self._scanner = VideoDeepfakeScanner(cfg)
        self._worker: _VideoScanWorker | None = None
        self._control_worker: _ControlWorker | None = None
        self._pair_worker: _PairCompareWorker | None = None
        self._report: VideoScanReport | None = None
        self._pair_report: dict[str, object] | None = None
        self._results_dir: Path | None = None
        self._video_path: Path | None = None
        self._video_meta: dict[str, object] | None = None
        self._single_cap: cv2.VideoCapture | None = None
        self._single_duration_s: float = 0.0
        self._single_fps: float = 25.0
        self._single_current_s: float = 0.0
        self._single_playback: _Playback | None = None
        self._single_last_idx: int = -1
        self._single_last_frame: np.ndarray | None = None
        self._auto_pair: tuple[Path, Path] | None = None
        self._view_mode: str = "single"
        self._pair_real_path: Path | None = None
        self._pair_fake_path: Path | None = None
        self._pair_real_meta: dict[str, object] | None = None
        self._pair_fake_meta: dict[str, object] | None = None
        self._pair_real_cap: cv2.VideoCapture | None = None
        self._pair_fake_cap: cv2.VideoCapture | None = None
        self._pair_real_last_idx: int = -1
        self._pair_real_last_frame: np.ndarray | None = None
        self._pair_fake_last_idx: int = -1
        self._pair_fake_last_frame: np.ndarray | None = None
        self._last_pair_real_bgr: np.ndarray | None = None
        self._last_pair_fake_bgr: np.ndarray | None = None
        self._pair_duration_s: float = 0.0
        self._pair_fps: float = 15.0
        self._pair_current_s: float = 0.0
        self._pair_playback: _Playback | None = None
        self._pair_real_frames: list[tuple[object, np.ndarray, str]] = []
        self._pair_fake_frames: list[tuple[object, np.ndarray, str]] = []
        self._pair_rows: list[
            tuple[tuple[np.ndarray, str] | None, tuple[np.ndarray, str] | None]
        ] = []
        self._table_mode: str = "single"
        self._current_preview_pm: QPixmap | None = None
        self._current_real_pm: QPixmap | None = None
        self._current_fake_pm: QPixmap | None = None
        self._current_wipe_pm: QPixmap | None = None
        self._frame_previews: list[tuple[np.ndarray, str]] = []
        self._closed = False
        self._verify_gen = 0
        self._verify_workers: list[_ModelVerifyWorker] = []
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._verify_pool = QThreadPool(self)
        self._verify_pool.setMaxThreadCount(1)
        self._single_timer = QTimer(self)
        self._single_timer.setInterval(33)
        self._single_timer.timeout.connect(self._on_single_timer_tick)
        self._pair_timer = QTimer(self)
        self._pair_timer.setInterval(33)
        self._pair_timer.timeout.connect(self._on_pair_timer_tick)

        root = QVBoxLayout(self)
        top_widget = QWidget()
        top = QHBoxLayout(top_widget)
        top.setContentsMargins(0, 0, 0, 0)

        # --- Cột trái: thanh 3 chế độ + preview đơn / song song / rèm kéo + progress ---
        left = QVBoxLayout()
        vmode_row = QHBoxLayout()
        vmode_row.setContentsMargins(0, 0, 0, 0)
        vmode_row.setSpacing(4)
        self.btn_vmode_single = QPushButton("1 video")
        self.btn_vmode_single.setToolTip(
            "Quét độc lập 1 video bất kỳ (kể cả video đã ghép mặt Deepfake khi KHÔNG có video gốc)."
        )
        self.btn_vmode_single.setCheckable(True)
        self.btn_vmode_single.setChecked(True)
        self.btn_vmode_side = QPushButton("Song song")
        self.btn_vmode_side.setToolTip("Xem song song Video gốc | Video Deepfake")
        self.btn_vmode_side.setCheckable(True)
        self.btn_vmode_wipe = QPushButton("Rèm kéo")
        self.btn_vmode_wipe.setToolTip("Kéo rèm so sánh Video gốc ◀ ▶ Video Deepfake")
        self.btn_vmode_wipe.setCheckable(True)
        self._vmode_group = QButtonGroup(self)
        self._vmode_group.setExclusive(True)
        self._vmode_group.addButton(self.btn_vmode_single, 0)
        self._vmode_group.addButton(self.btn_vmode_side, 1)
        self._vmode_group.addButton(self.btn_vmode_wipe, 2)
        self.btn_vmode_single.clicked.connect(self._on_vmode_single)
        self.btn_vmode_side.clicked.connect(self._on_vmode_side)
        self.btn_vmode_wipe.clicked.connect(self._on_vmode_wipe)
        vmode_row.addWidget(self.btn_vmode_single)
        vmode_row.addWidget(self.btn_vmode_side)
        vmode_row.addWidget(self.btn_vmode_wipe)
        self.btn_vmode_pick_pair = QPushButton("Chọn cặp gốc/giả…")
        self.btn_vmode_pick_pair.clicked.connect(self._on_vmode_pick_pair)
        vmode_row.addWidget(self.btn_vmode_pick_pair)
        self.btn_preview_pair = QPushButton("▶ Xem ngay cặp gốc / ghép")
        self.btn_preview_pair.setToolTip("Phát hai video có sẵn cạnh nhau, không ghép lại hay quét AI.")
        self.btn_preview_pair.clicked.connect(self._preview_known_pair)
        self.btn_preview_pair.hide()
        vmode_row.addWidget(self.btn_preview_pair)
        self.lbl_vmode_pair_badge = QLabel("")
        self.lbl_vmode_pair_badge.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_vmode_pair_badge.setMinimumWidth(0)
        self.lbl_vmode_pair_badge.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        vmode_row.addWidget(self.lbl_vmode_pair_badge, 1)
        left.addLayout(vmode_row)

        self.preview_stack = QStackedWidget()

        single_page = QWidget()
        single_page_lay = QVBoxLayout(single_page)
        single_page_lay.setContentsMargins(0, 0, 0, 0)
        single_page_lay.setSpacing(6)
        self.lbl_preview = _ClickableVideoLabel("Chọn video để xem và quét Deepfake")
        self.lbl_preview.setMinimumSize(280, 220)
        self.lbl_preview.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.lbl_preview.setStyleSheet(
            "background: #0f172a; color: #e2e8f0; border-radius: 6px;"
        )
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setToolTip("Nhấn vào video hoặc nút Phát để xem / tạm dừng")
        self.lbl_preview.clicked.connect(self._toggle_single_playback)
        single_page_lay.addWidget(self.lbl_preview, 1)

        single_scrub_row = QHBoxLayout()
        self.btn_single_play = QPushButton("▶ Phát")
        self.btn_single_play.setEnabled(False)
        self.btn_single_play.clicked.connect(self._toggle_single_playback)
        apply_a11y(self.btn_single_play, "Phát hoặc tạm dừng video")
        self.btn_single_prev = QPushButton("◀")
        self.btn_single_prev.setFixedWidth(34)
        self.btn_single_prev.setEnabled(False)
        self.btn_single_prev.setToolTip("Lùi 1 khung")
        self.btn_single_prev.clicked.connect(self._on_single_prev)
        self.btn_single_next = QPushButton("▶")
        self.btn_single_next.setFixedWidth(34)
        self.btn_single_next.setEnabled(False)
        self.btn_single_next.setToolTip("Tiến 1 khung")
        self.btn_single_next.clicked.connect(self._on_single_next)
        self.slider_single_time = QSlider(Qt.Orientation.Horizontal)
        self.slider_single_time.setRange(0, 1000)
        self.slider_single_time.setEnabled(False)
        self.slider_single_time.valueChanged.connect(self._on_single_slider_changed)
        apply_a11y(self.slider_single_time, "Thanh tua video")
        self.lbl_single_time = QLabel("0,0s / 0,0s")
        self.lbl_single_time.setMinimumWidth(88)
        self.lbl_single_time.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        single_scrub_row.addWidget(self.btn_single_play)
        single_scrub_row.addWidget(self.btn_single_prev)
        single_scrub_row.addWidget(self.btn_single_next)
        single_scrub_row.addWidget(self.slider_single_time, 1)
        single_scrub_row.addWidget(self.lbl_single_time)
        single_page_lay.addLayout(single_scrub_row)
        self.preview_stack.addWidget(single_page)

        pair_page = QWidget()
        pair_page_lay = QVBoxLayout(pair_page)
        pair_page_lay.setContentsMargins(0, 0, 0, 0)
        pair_page_lay.setSpacing(6)
        self.pair_view_stack = QStackedWidget()

        side_widget = QWidget()
        pair_cols = QHBoxLayout(side_widget)
        pair_cols.setContentsMargins(0, 0, 0, 0)
        pair_cols.setSpacing(8)

        real_col = QVBoxLayout()
        real_hdr = QHBoxLayout()
        real_tag = QLabel("VIDEO GỐC")
        real_tag.setStyleSheet(
            "background: #15803d; color: white; font-weight: 700; "
            "padding: 2px 8px; border-radius: 4px;"
        )
        self.lbl_real_title = QLabel("—")
        self.lbl_real_title.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_real_title.setWordWrap(True)
        real_hdr.addWidget(real_tag)
        real_hdr.addWidget(self.lbl_real_title, 1)
        real_col.addLayout(real_hdr)
        self.lbl_preview_real = _ClickableVideoLabel("Video gốc")
        self.lbl_preview_real.setMinimumSize(180, 180)
        self.lbl_preview_real.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.lbl_preview_real.setStyleSheet(
            "background: #0f172a; color: #cbd5e1; border: 2px solid #16a34a; border-radius: 6px;"
        )
        self.lbl_preview_real.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview_real.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_preview_real.setToolTip("Nhấn vào video để phát / tạm dừng đồng bộ")
        self.lbl_preview_real.clicked.connect(self._toggle_pair_playback)
        real_col.addWidget(self.lbl_preview_real, 1)
        self.lbl_real_badge = QLabel("Chưa quét")
        self.lbl_real_badge.setWordWrap(True)
        self.lbl_real_badge.setStyleSheet("color: #94a3b8; font-size: 12px;")
        real_col.addWidget(self.lbl_real_badge)

        fake_col = QVBoxLayout()
        fake_hdr = QHBoxLayout()
        fake_tag = QLabel("VIDEO DEEPFAKE")
        fake_tag.setStyleSheet(
            "background: #b91c1c; color: white; font-weight: 700; "
            "padding: 2px 8px; border-radius: 4px;"
        )
        self.lbl_fake_title = QLabel("—")
        self.lbl_fake_title.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_fake_title.setWordWrap(True)
        fake_hdr.addWidget(fake_tag)
        fake_hdr.addWidget(self.lbl_fake_title, 1)
        fake_col.addLayout(fake_hdr)
        self.lbl_preview_fake = _ClickableVideoLabel("Video Deepfake")
        self.lbl_preview_fake.setMinimumSize(180, 180)
        self.lbl_preview_fake.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.lbl_preview_fake.setStyleSheet(
            "background: #0f172a; color: #cbd5e1; border: 2px solid #dc2626; border-radius: 6px;"
        )
        self.lbl_preview_fake.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview_fake.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_preview_fake.setToolTip("Nhấn vào video để phát / tạm dừng đồng bộ")
        self.lbl_preview_fake.clicked.connect(self._toggle_pair_playback)
        fake_col.addWidget(self.lbl_preview_fake, 1)
        self.lbl_fake_badge = QLabel("Chưa quét")
        self.lbl_fake_badge.setWordWrap(True)
        self.lbl_fake_badge.setStyleSheet("color: #94a3b8; font-size: 12px;")
        fake_col.addWidget(self.lbl_fake_badge)

        pair_cols.addLayout(real_col, 1)
        pair_cols.addLayout(fake_col, 1)
        self.pair_view_stack.addWidget(side_widget)

        wipe_widget = QWidget()
        wipe_lay = QVBoxLayout(wipe_widget)
        wipe_lay.setContentsMargins(0, 0, 0, 0)
        wipe_lay.setSpacing(4)
        wipe_ctrl_row = QHBoxLayout()
        wipe_ctrl_row.addWidget(QLabel("Video gốc ◀ Rèm so sánh ▶ Deepfake:"))
        self.sld_video_wipe = QSlider(Qt.Orientation.Horizontal)
        self.sld_video_wipe.setRange(0, 100)
        self.sld_video_wipe.setValue(50)
        self.sld_video_wipe.valueChanged.connect(self._on_video_wipe_changed)
        apply_a11y(self.sld_video_wipe, "Rèm kéo so sánh video gốc và deepfake")
        wipe_ctrl_row.addWidget(self.sld_video_wipe, 1)
        self.lbl_video_wipe_pct = QLabel("50%")
        self.lbl_video_wipe_pct.setMinimumWidth(38)
        wipe_ctrl_row.addWidget(self.lbl_video_wipe_pct)
        wipe_lay.addLayout(wipe_ctrl_row)
        self.lbl_preview_wipe = _ClickableVideoLabel("Video so sánh rèm kéo")
        self.lbl_preview_wipe.setMinimumSize(280, 220)
        self.lbl_preview_wipe.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.lbl_preview_wipe.setStyleSheet(
            "background: #0f172a; color: #e2e8f0; border-radius: 6px;"
        )
        self.lbl_preview_wipe.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview_wipe.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_preview_wipe.setToolTip("Nhấn vào video để phát / tạm dừng đồng bộ")
        self.lbl_preview_wipe.clicked.connect(self._toggle_pair_playback)
        wipe_lay.addWidget(self.lbl_preview_wipe, 1)
        self.pair_view_stack.addWidget(wipe_widget)

        pair_page_lay.addWidget(self.pair_view_stack, 1)

        scrub_row = QHBoxLayout()
        self.btn_pair_play = QPushButton("Phát đồng bộ")
        self.btn_pair_play.setEnabled(False)
        self.btn_pair_play.clicked.connect(self._toggle_pair_playback)
        apply_a11y(self.btn_pair_play, "Phát hoặc tạm dừng đồng bộ hai video")
        self.btn_pair_prev = QPushButton("◀")
        self.btn_pair_prev.setFixedWidth(34)
        self.btn_pair_prev.setEnabled(False)
        self.btn_pair_prev.setToolTip("Lùi 1 khung")
        self.btn_pair_prev.clicked.connect(self._on_pair_prev)
        self.btn_pair_next = QPushButton("▶")
        self.btn_pair_next.setFixedWidth(34)
        self.btn_pair_next.setEnabled(False)
        self.btn_pair_next.setToolTip("Tiến 1 khung")
        self.btn_pair_next.clicked.connect(self._on_pair_next)
        self.slider_pair_time = QSlider(Qt.Orientation.Horizontal)
        self.slider_pair_time.setRange(0, 1000)
        self.slider_pair_time.setEnabled(False)
        self.slider_pair_time.valueChanged.connect(self._on_pair_slider_changed)
        apply_a11y(self.slider_pair_time, "Thanh tua đồng bộ hai video")
        self.lbl_pair_time = QLabel("0,0s / 0,0s")
        self.lbl_pair_time.setMinimumWidth(88)
        self.lbl_pair_time.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        scrub_row.addWidget(self.btn_pair_play)
        scrub_row.addWidget(self.btn_pair_prev)
        scrub_row.addWidget(self.btn_pair_next)
        scrub_row.addWidget(self.slider_pair_time, 1)
        scrub_row.addWidget(self.lbl_pair_time)
        pair_page_lay.addLayout(scrub_row)
        self.preview_stack.addWidget(pair_page)

        left.addWidget(self.preview_stack, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        left.addWidget(self.progress)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        left.addWidget(self.lbl_status)
        top.addLayout(left, 3)

        # --- Cột phải: điều khiển ---
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        row_open = QHBoxLayout()
        self.btn_open = QPushButton(strings.VIDEO_BTN_OPEN)
        apply_a11y(self.btn_open, strings.VIDEO_BTN_OPEN)
        self.btn_open.clicked.connect(self._pick_video)
        _make_shrinkable(self.btn_open)
        row_open.addWidget(self.btn_open, 1)
        self.btn_sample_gallery = QPushButton("Chọn video mẫu…")
        self.btn_sample_gallery.setToolTip(
            "Mở kho video mẫu có ảnh đại diện và bộ lọc tách rõ Video gốc / Video Deepfake / Cặp đối chứng."
        )
        apply_a11y(self.btn_sample_gallery, "Mở kho video mẫu gốc và deepfake")
        self.btn_sample_gallery.clicked.connect(self._open_video_gallery)
        _make_shrinkable(self.btn_sample_gallery)
        row_open.addWidget(self.btn_sample_gallery, 1)
        self.btn_export = QPushButton(strings.VIDEO_EXPORT_JSON)
        apply_a11y(self.btn_export, strings.VIDEO_EXPORT_JSON)
        self.btn_export.clicked.connect(self._export_json)
        self.btn_export.setEnabled(False)
        _make_shrinkable(self.btn_export)
        row_open.addWidget(self.btn_export, 1)
        right.addLayout(row_open)
        self.btn_open_results = QPushButton("Mở thư mục kết quả")
        self.btn_open_results.setEnabled(False)
        _make_shrinkable(self.btn_open_results)
        apply_a11y(
            self.btn_open_results,
            "Mở thư mục chứa Plate, Markdown và JSON của đối chứng video",
        )
        self.btn_open_results.clicked.connect(self._open_results_folder)
        right.addWidget(self.btn_open_results)
        sample_vid_row = QHBoxLayout()
        sample_vid_row.addWidget(QLabel("Video mẫu:"))
        self._all_sample_videos: list[tuple[str, str, Path]] = _list_sample_videos_typed()
        n_real_v = sum(1 for k, _l, _p in self._all_sample_videos if k == "real")
        n_fake_v = sum(1 for k, _l, _p in self._all_sample_videos if k == "fake")
        n_fake_internet = sum(
            1
            for k, _l, p in self._all_sample_videos
            if self._matches_video_filter(k, p, "fake_internet")
        )
        n_fake_sdfvd = sum(
            1
            for k, _l, p in self._all_sample_videos
            if self._matches_video_filter(k, p, "fake_sdfvd")
        )
        n_fake_neural = sum(
            1
            for k, _l, p in self._all_sample_videos
            if self._matches_video_filter(k, p, "fake_neural")
        )
        n_fake_report = sum(
            1
            for k, _l, p in self._all_sample_videos
            if self._matches_video_filter(k, p, "fake_report")
        )
        self.cmb_video_filter = QComboBox()
        self.cmb_video_filter.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_video_filter.setMinimumContentsLength(10)
        self.cmb_video_filter.setMinimumWidth(0)
        self.cmb_video_filter.addItem(f"Tất cả ({len(self._all_sample_videos)})", "all")
        self.cmb_video_filter.addItem(f"Video Deepfake ({n_fake_v})", "fake")
        self.cmb_video_filter.addItem(f"Deepfake · Internet ({n_fake_internet})", "fake_internet")
        self.cmb_video_filter.addItem(f"Video gốc ({n_real_v})", "real")
        self.cmb_video_filter.addItem(f"Deepfake · SDFVD ({n_fake_sdfvd})", "fake_sdfvd")
        self.cmb_video_filter.addItem(f"Deepfake · Neural AI ({n_fake_neural})", "fake_neural")
        self.cmb_video_filter.addItem(f"Deepfake · Báo cáo / Demo ({n_fake_report})", "fake_report")
        self.cmb_video_filter.currentIndexChanged.connect(
            self._repopulate_sample_videos
        )
        apply_a11y(self.cmb_video_filter, "Lọc video gốc hoặc video deepfake")
        sample_vid_row.addWidget(self.cmb_video_filter)
        self.cmb_sample_video = QComboBox()
        self.cmb_sample_video.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_sample_video.setMinimumContentsLength(16)
        self.cmb_sample_video.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.cmb_sample_video.currentIndexChanged.connect(
            self._on_sample_video_chosen
        )
        apply_a11y(self.cmb_sample_video, "Chọn nhanh video mẫu có sẵn")
        sample_vid_row.addWidget(self.cmb_sample_video, 1)
        self._repopulate_sample_videos()
        right.addLayout(sample_vid_row)

        pair_box = QGroupBox("So sánh cặp Gốc ↔ Fake")
        pair_box.setToolTip("So sánh song song cặp Video gốc và Video Deepfake")
        pair_box_lay = QVBoxLayout(pair_box)
        self.cmb_video_pair = QComboBox()
        self.cmb_video_pair.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_video_pair.setMinimumContentsLength(10)
        self.cmb_video_pair.setMinimumWidth(0)
        self.cmb_video_pair.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.cmb_video_pair.addItem("— Chọn cặp Video gốc ↔ Deepfake có sẵn —", None)
        for label, real_p, fake_p in _discover_paired_videos():
            self.cmb_video_pair.addItem(label, (str(real_p), str(fake_p)))
        self.cmb_video_pair.currentIndexChanged.connect(self._on_pair_preset_chosen)
        apply_a11y(self.cmb_video_pair, "Chọn cặp video gốc và video deepfake")
        pair_box_lay.addWidget(self.cmb_video_pair)
        pair_btn_row = QHBoxLayout()
        self.btn_compare_pair = QPushButton("So sánh cặp Gốc ↔ Deepfake")
        self.btn_compare_pair.setEnabled(False)
        self.btn_compare_pair.setStyleSheet(
            "font-weight: 600; padding: 5px 8px;"
        )
        self.btn_compare_pair.setToolTip(
            "Quét cùng một bộ dò trên cả Video gốc và Video Deepfake rồi đặt song song để đối chiếu."
        )
        self.btn_compare_pair.clicked.connect(self._run_pair_compare)
        _make_shrinkable(self.btn_compare_pair)
        apply_a11y(self.btn_compare_pair, "Quét và so sánh cặp video gốc với deepfake")
        self.btn_pick_pair = QPushButton("Chọn cặp khác…")
        self.btn_pick_pair.setToolTip("Tự chọn 1 tệp video gốc và 1 tệp video deepfake để so sánh.")
        self.btn_pick_pair.clicked.connect(self._pick_custom_pair)
        _make_shrinkable(self.btn_pick_pair)
        apply_a11y(self.btn_pick_pair, "Chọn cặp video thủ công")
        pair_btn_row.addWidget(self.btn_compare_pair, 2)
        pair_btn_row.addWidget(self.btn_pick_pair, 1)
        pair_box_lay.addLayout(pair_btn_row)
        self.chk_pair_fast = QCheckBox("Quét cặp nhanh (16 khung/video)")
        self.chk_pair_fast.setChecked(True)
        self.chk_pair_fast.setToolTip(
            "Giới hạn 16 khung mỗi video khi so sánh cặp để ra kết quả nhanh gấp ~3×. "
            "Bỏ chọn để dùng đủ 'Số khung lấy mẫu' phía dưới."
        )
        _make_shrinkable(self.chk_pair_fast)
        apply_a11y(self.chk_pair_fast, "Chế độ quét cặp nhanh 16 khung mỗi video")
        pair_box_lay.addWidget(self.chk_pair_fast)
        right.addWidget(pair_box)

        self.lbl_file = QLabel(strings.VIDEO_SELECT_FILE_FIRST)
        self.lbl_file.setWordWrap(True)
        right.addWidget(self.lbl_file)

        methods_box = QGroupBox(strings.VIDEO_LBL_METHODS)
        methods_grid = QGridLayout(methods_box)
        self._method_checks: dict[str, QCheckBox] = {}
        verify_specs: list[str] = []
        for i, (spec, label) in enumerate(_VIDEO_METHOD_KEYS):
            chk = QCheckBox(label)
            available, needs_verify = _fast_model_available(spec)
            chk.setChecked(available and spec not in _OPT_IN_VIDEO_SPECS)
            chk.setEnabled(available)
            if not available:
                chk.setToolTip(strings.VIDEO_MODEL_MISSING.format(spec=spec))
            if needs_verify:
                verify_specs.append(spec)
            _make_shrinkable(chk)
            apply_a11y(chk, label)
            methods_grid.addWidget(chk, i, 0)
            self._method_checks[spec] = chk
        right.addWidget(methods_box)

        frames_row = QHBoxLayout()
        frames_row.addWidget(QLabel(strings.VIDEO_LBL_MAX_FRAMES))
        self.spin_frames = QSpinBox()
        self.spin_frames.setRange(8, 600)
        self.spin_frames.setValue(48)
        apply_a11y(self.spin_frames, strings.VIDEO_LBL_MAX_FRAMES)
        frames_row.addWidget(self.spin_frames)
        frames_row.addStretch(1)
        right.addLayout(frames_row)

        row_run = QHBoxLayout()
        self.btn_run = QPushButton(strings.VIDEO_BTN_RUN)
        apply_a11y(self.btn_run, strings.VIDEO_BTN_RUN)
        self.btn_run.clicked.connect(self._run_scan)
        self.btn_run.setEnabled(False)
        _make_shrinkable(self.btn_run)
        self.btn_cancel = QPushButton(strings.BTN_CANCEL)
        apply_a11y(self.btn_cancel, strings.BTN_CANCEL)
        self.btn_cancel.clicked.connect(self._cancel_scan)
        self.btn_cancel.setEnabled(False)
        _make_shrinkable(self.btn_cancel)
        row_run.addWidget(self.btn_run, 1)
        row_run.addWidget(self.btn_cancel, 1)
        right.addLayout(row_run)

        donor_row = QHBoxLayout()
        donor_row.addWidget(QLabel("Mặt nguồn:"))
        self.cmb_donor = QComboBox()
        self.cmb_donor.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_donor.setMinimumContentsLength(12)
        self.cmb_donor.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        from imageguard.evaluation.face_swap_demo import list_demo_source_faces

        for label, path in list_demo_source_faces():
            self.cmb_donor.addItem(label, str(path))
        donor_row.addWidget(self.cmb_donor, 1)
        self.btn_pick_donor = QPushButton("Chọn ảnh nguồn…")
        self.btn_pick_donor.clicked.connect(self._browse_control_donor)
        _make_shrinkable(self.btn_pick_donor)
        donor_row.addWidget(self.btn_pick_donor, 1)
        right.addLayout(donor_row)

        eng_row = QHBoxLayout()
        eng_row.addWidget(QLabel("Engine ghép:"))
        self.cmb_control_engine = QComboBox()
        self.cmb_control_engine.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_control_engine.setMinimumContentsLength(16)
        self.cmb_control_engine.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.cmb_control_engine.addItem(
            "Neural AI — Siêu nét (InSwapper-128 b2 + GFPGAN 1.4)",
            "neural:identity:enhance",
        )
        self.cmb_control_engine.addItem(
            "Neural AI — Tái tạo nét cao (HyperSwap-256 + GFPGAN 1.4)",
            "neural:reconstruction:enhance",
        )
        self.cmb_control_engine.addItem(
            "Neural AI — Khớp mặt tối đa (InSwapper-128)", "neural:identity"
        )
        self.cmb_control_engine.addItem(
            "Neural AI — Tái tạo nhanh (HyperSwap-256)",
            "neural:reconstruction",
        )
        self.cmb_control_engine.addItem(
            "Classical (Laplacian + Giữ kính)", "poisson:identity"
        )
        from imageguard.evaluation.neural_swap import neural_swap_error

        if neural_swap_error() is not None:
            self.cmb_control_engine.setCurrentIndex(4)
        eng_row.addWidget(self.cmb_control_engine, 1)
        right.addLayout(eng_row)

        synth_row = QHBoxLayout()
        lbl_synth = QLabel("Số khung demo:")
        lbl_synth.setToolTip("Giới hạn số khung đầu đem gắn mặt Deepfake khi đối chứng trực tiếp")
        synth_row.addWidget(lbl_synth)
        self.spin_synth_frames = QSpinBox()
        self.spin_synth_frames.setRange(0, 2000)
        self.spin_synth_frames.setValue(36)
        self.spin_synth_frames.setSpecialValueText("Toàn bộ clip")
        self.spin_synth_frames.setToolTip(
            "Giới hạn số khung đầu đem gắn mặt Deepfake khi đối chứng trực tiếp "
            "(mặc định 36 khung ≥ 24 khung rPPG; chọn 0 để chạy toàn bộ clip)."
        )
        apply_a11y(self.spin_synth_frames, "Giới hạn số khung tổng hợp demo")
        synth_row.addWidget(self.spin_synth_frames)
        synth_row.addStretch(1)
        right.addLayout(synth_row)

        self.lbl_clip_estimate = QLabel("")
        self.lbl_clip_estimate.setWordWrap(True)
        self.lbl_clip_estimate.setStyleSheet(
            "color: #b45309; font-size: 12px; font-weight: 600;"
        )
        self.lbl_clip_estimate.hide()
        right.addWidget(self.lbl_clip_estimate)

        self.cmb_control_engine.currentIndexChanged.connect(self._refresh_clip_estimate)
        self.spin_synth_frames.valueChanged.connect(self._refresh_clip_estimate)
        self.spin_frames.valueChanged.connect(self._refresh_clip_estimate)

        row_control = QHBoxLayout()
        self.btn_control = QPushButton(strings.VIDEO_BTN_CONTROL)
        apply_a11y(self.btn_control, strings.A11Y_VIDEO_CONTROL)
        self.btn_control.setToolTip(
            "Quét bản gốc → gắn mặt Deepfake từng khung → quét lại; "
            "xuất báo cáo so sánh + plate slide vào data/video_demo."
        )
        self.btn_control.clicked.connect(self._run_control)
        self.btn_control.setEnabled(False)
        _make_shrinkable(self.btn_control)
        row_control.addWidget(self.btn_control, 1)
        right.addLayout(row_control)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        right.addWidget(self.lbl_summary)
        right.addStretch(1)
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        right_scroll.setStyleSheet("QScrollArea { border: none; }")
        right_scroll.setMinimumWidth(340)
        right.setContentsMargins(2, 0, 8, 0)
        right_scroll.setWidget(right_widget)
        top.addWidget(right_scroll, 2)

        # --- Bảng khung + cảnh báo ---
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(_SINGLE_TABLE_HEADERS)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.cellClicked.connect(self._on_row_selected)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(top_widget)
        splitter.addWidget(self.table)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([540, 240])
        root.addWidget(splitter, 1)
        if verify_specs:
            self._start_model_verification(verify_specs)

    def _set_table_mode(self, mode: str) -> None:
        if self._table_mode == mode:
            return
        self._table_mode = mode
        headers = _PAIR_TABLE_HEADERS if mode == "pair" else _SINGLE_TABLE_HEADERS
        self.table.setHorizontalHeaderLabels(headers)

    def _set_preview_pixmap(self, pm: QPixmap) -> None:
        if pm.isNull():
            return
        self._current_preview_pm = pm
        _scale_pixmap_to_label(self.lbl_preview, pm, QSize(_PREVIEW_MAX_W, 320))

    def _set_pair_side_pixmap(self, side: str, pm: QPixmap) -> None:
        if pm.isNull():
            return
        if side == "real":
            self._current_real_pm = pm
            _scale_pixmap_to_label(self.lbl_preview_real, pm, QSize(320, 240))
        else:
            self._current_fake_pm = pm
            _scale_pixmap_to_label(self.lbl_preview_fake, pm, QSize(320, 240))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._current_preview_pm is not None:
            self._set_preview_pixmap(self._current_preview_pm)
        if self._current_real_pm is not None:
            self._set_pair_side_pixmap("real", self._current_real_pm)
        if self._current_fake_pm is not None:
            self._set_pair_side_pixmap("fake", self._current_fake_pm)
        if self._current_wipe_pm is not None:
            _scale_pixmap_to_label(
                self.lbl_preview_wipe, self._current_wipe_pm, QSize(_PREVIEW_MAX_W, 320)
            )

    # ----------------------------------------------------------- single playback

    def _stop_single_playback(self) -> None:
        if self._single_playback is not None:
            self._single_playback.stop.set()
            self._single_playback = None
        if hasattr(self, "_single_timer") and self._single_timer.isActive():
            self._single_timer.stop()
        if hasattr(self, "btn_single_play"):
            self.btn_single_play.setText("▶ Phát")

    def _release_single_capture(self) -> None:
        self._stop_single_playback()
        cap = getattr(self, "_single_cap", None)
        if cap is not None:
            try:
                cap.release()
            except cv2.error:
                pass
            self._single_cap = None
        self._single_last_idx = -1
        self._single_last_frame = None

    def _ensure_single_capture(self) -> bool:
        if self._single_cap is not None and self._single_cap.isOpened():
            return True
        if self._video_path is None or not self._video_path.is_file():
            return False
        cap = _open_preview(self._video_path)
        if not cap.isOpened():
            cap.release()
            return False
        self._single_cap = cap
        self._single_last_idx = -1
        self._single_last_frame = None
        return True

    def _update_single_time_ui(self, t_s: float) -> None:
        dur = self._single_duration_s
        clamped = max(0.0, min(t_s, dur)) if dur > 0.0 else 0.0
        self._single_current_s = clamped
        t_txt = f"{clamped:.1f}".replace(".", ",")
        d_txt = f"{dur:.1f}".replace(".", ",")
        self.lbl_single_time.setText(f"{t_txt}s / {d_txt}s")
        val = round(1000.0 * clamped / dur) if dur > 0.0 else 0
        self.slider_single_time.blockSignals(True)
        self.slider_single_time.setValue(max(0, min(1000, val)))
        self.slider_single_time.blockSignals(False)

    def _seek_single_to_time(self, t_s: float) -> None:
        if self._closed:
            return
        dur = self._single_duration_s
        clamped = max(0.0, min(t_s, dur)) if dur > 0.0 else 0.0
        if not self._ensure_single_capture():
            return
        frame, idx = _read_cap_sequential(
            self._single_cap,
            self._video_meta,
            clamped,
            self._single_last_idx,
            self._single_last_frame,
        )
        self._show_single_frame(clamped, frame, idx)

    def _show_single_frame(self, clamped, frame, idx) -> None:
        if frame is not None:
            self._single_last_idx = idx
            self._single_last_frame = frame
            pm = _bgr_fitted_pixmap(frame, self.lbl_preview, QSize(_PREVIEW_MAX_W, 320))
            self._current_preview_pm = pm
            if not pm.isNull():
                self.lbl_preview.setPixmap(pm)
        self._update_single_time_ui(clamped)

    def _on_single_slider_changed(self, value: int) -> None:
        if self._closed or self._single_duration_s <= 0.0 or not self.slider_single_time.isEnabled():
            return
        self._stop_single_playback()
        target_s = (value / 1000.0) * self._single_duration_s
        self._seek_single_to_time(target_s)

    def _on_single_prev(self, _checked: bool = False) -> None:
        self._step_single_frame(-1)

    def _on_single_next(self, _checked: bool = False) -> None:
        self._step_single_frame(1)

    def _step_single_frame(self, delta: int) -> None:
        if self._closed or self._video_path is None or not self.btn_single_next.isEnabled():
            return
        self._stop_single_playback()
        step_s = 1.0 / max(1.0, self._single_fps)
        self._seek_single_to_time(self._single_current_s + delta * step_s)

    def _toggle_single_playback(self) -> None:
        if self._closed or not self.btn_single_play.isEnabled() or self._video_path is None:
            return
        if self._single_timer.isActive():
            self._stop_single_playback()
            return
        if self._single_duration_s <= 0.0 or not self._ensure_single_capture():
            return
        if self._single_current_s >= self._single_duration_s - 0.05:
            self._single_current_s = 0.0
            self._single_last_idx = -1
        self._single_playback = _Playback(
            [(self._video_path, self._video_meta)], self._single_current_s,
            self._single_duration_s, self._single_fps,
        )
        self._single_timer.setInterval(16)
        self.btn_single_play.setText("⏸ Tạm dừng")
        self._single_timer.start()

    def _on_single_timer_tick(self) -> None:
        if self._closed or self._single_playback is None:
            self._stop_single_playback()
            return
        ready = self._single_playback.poll()
        if ready is None:
            return
        target, frames = ready
        if frames[0] is None:
            self._stop_single_playback()
            self.lbl_status.setText("Không đọc được khung video tiếp theo.")
            return
        self._show_single_frame(target, *frames[0])
        if target >= self._single_duration_s:
            self._stop_single_playback()

    # ------------------------------------------------------------ wipe & 3 modes

    def _render_video_wipe(self) -> None:
        if self._last_pair_real_bgr is None or self._last_pair_fake_bgr is None:
            return
        pct = self.sld_video_wipe.value()
        comp = _compose_video_wipe_frame(
            self._last_pair_real_bgr, self._last_pair_fake_bgr, pct
        )
        pm = _bgr_fitted_pixmap(comp, self.lbl_preview_wipe, QSize(_PREVIEW_MAX_W, 320))
        self._current_wipe_pm = pm
        if not pm.isNull():
            self.lbl_preview_wipe.setPixmap(pm)

    def _on_video_wipe_changed(self, value: int) -> None:
        self.lbl_video_wipe_pct.setText(f"{int(value)}%")
        if self._view_mode == "wipe":
            self._render_video_wipe()

    def _sync_vmode_buttons(self, mode: str) -> None:
        self._view_mode = mode
        for btn, target in (
            (self.btn_vmode_single, "single"),
            (self.btn_vmode_side, "side"),
            (self.btn_vmode_wipe, "wipe"),
        ):
            btn.blockSignals(True)
            btn.setChecked(mode == target)
            btn.blockSignals(False)

    def _update_auto_pair_badge(self) -> None:
        self.btn_preview_pair.setVisible(self._auto_pair is not None and self._pair_real_path is None)
        if self._pair_real_path is not None and self._pair_fake_path is not None:
            self.lbl_vmode_pair_badge.setText(
                f"{self._pair_real_path.name} ↔ {self._pair_fake_path.name}"
            )
        elif self._auto_pair is not None:
            self.lbl_vmode_pair_badge.setText(
                "Có cặp gốc ↔ giả (nhấn Song song / Rèm kéo)"
            )
        else:
            self.lbl_vmode_pair_badge.setText("")

    def _preview_known_pair(self) -> None:
        if self._closed or self._is_busy() or not self._auto_pair:
            return
        real, fake = self._auto_pair
        if not (real.is_file() and fake.is_file()):
            self.btn_preview_pair.hide()
            self.lbl_vmode_pair_badge.setText("Thiếu tệp. Hãy chọn lại cặp video.")
            return
        self._load_video_pair(real, fake)
        if self.btn_pair_play.isEnabled():
            self._toggle_pair_playback()
        else:
            self.lbl_status.setText("Không đọc được cả hai video. Hãy kiểm tra lại cặp tệp.")

    def _on_vmode_single(self) -> None:
        if self._is_busy():
            return
        self._stop_pair_playback()
        if self._pair_real_path is not None and self._pair_fake_path is not None:
            chosen = self._video_path or self._pair_real_path
            self._load_video_metadata(chosen, known_pair=self._auto_pair)
            return
        self._sync_vmode_buttons("single")
        self.preview_stack.setCurrentIndex(0)

    def _activate_pair_view_mode(self, target_mode: str) -> None:
        if self._is_busy():
            return
        self._stop_single_playback()
        if self._pair_real_path is not None and self._pair_fake_path is not None:
            self._sync_vmode_buttons(target_mode)
            self.preview_stack.setCurrentIndex(1)
            self.pair_view_stack.setCurrentIndex(1 if target_mode == "wipe" else 0)
            if target_mode == "wipe":
                self._render_video_wipe()
            self._update_auto_pair_badge()
            return
        if self._auto_pair is not None:
            real_p, fake_p = self._auto_pair
            if real_p.is_file() and fake_p.is_file():
                self._load_video_pair(real_p, fake_p, view_mode=target_mode)
                return
        picked = self._pick_custom_pair(target_mode=target_mode)
        if not picked:
            self._sync_vmode_buttons("single")

    def _on_vmode_pick_pair(self) -> None:
        self._pick_custom_pair()

    def _on_vmode_side(self) -> None:
        self._activate_pair_view_mode("side")

    def _on_vmode_wipe(self) -> None:
        self._activate_pair_view_mode("wipe")

    # ------------------------------------------------------------- pair playback

    def _stop_pair_playback(self) -> None:
        if self._pair_playback is not None:
            self._pair_playback.stop.set()
            self._pair_playback = None
        if hasattr(self, "_pair_timer") and self._pair_timer.isActive():
            self._pair_timer.stop()
        if hasattr(self, "btn_pair_play"):
            self.btn_pair_play.setText("Phát đồng bộ")

    def _release_pair_captures(self) -> None:
        self._stop_pair_playback()
        for attr in ("_pair_real_cap", "_pair_fake_cap"):
            cap = getattr(self, attr, None)
            if cap is not None:
                try:
                    cap.release()
                except cv2.error:
                    pass
                setattr(self, attr, None)
        self._pair_real_last_idx = -1
        self._pair_real_last_frame = None
        self._pair_fake_last_idx = -1
        self._pair_fake_last_frame = None

    def _format_meta_short(self, path: Path, meta: dict[str, object] | None) -> str:
        if meta and meta.get("opened") and int(meta.get("frame_count", 0)) > 0:
            fc = int(meta["frame_count"])
            dur = f"{float(meta['duration_s']):.1f}".replace(".", ",")
            dims = f"{int(meta['width'])}×{int(meta['height'])}"
            return f"{path.name} ({dims} · {dur}s · {fc} khung)"
        return path.name

    def _update_pair_time_ui(self, t_s: float) -> None:
        dur = self._pair_duration_s
        clamped = max(0.0, min(t_s, dur)) if dur > 0.0 else 0.0
        self._pair_current_s = clamped
        t_txt = f"{clamped:.1f}".replace(".", ",")
        d_txt = f"{dur:.1f}".replace(".", ",")
        self.lbl_pair_time.setText(f"{t_txt}s / {d_txt}s")
        val = round(1000.0 * clamped / dur) if dur > 0.0 else 0
        self.slider_pair_time.blockSignals(True)
        self.slider_pair_time.setValue(max(0, min(1000, val)))
        self.slider_pair_time.blockSignals(False)

    def _seek_pair_to_time(self, t_s: float) -> None:
        if self._closed:
            return
        dur = self._pair_duration_s
        clamped = max(0.0, min(t_s, dur)) if dur > 0.0 else 0.0
        r_frame, r_idx = _read_cap_sequential(
            self._pair_real_cap,
            self._pair_real_meta,
            clamped,
            self._pair_real_last_idx,
            self._pair_real_last_frame,
        )
        f_frame, f_idx = _read_cap_sequential(
            self._pair_fake_cap,
            self._pair_fake_meta,
            clamped,
            self._pair_fake_last_idx,
            self._pair_fake_last_frame,
        )
        self._show_pair_frames(clamped, (r_frame, r_idx), (f_frame, f_idx))

    def _show_pair_frames(self, clamped, real, fake) -> None:
        r_frame, r_idx = real
        f_frame, f_idx = fake
        if r_frame is not None:
            self._pair_real_last_idx = r_idx
            self._pair_real_last_frame = r_frame
            self._last_pair_real_bgr = r_frame
            pm_r = _bgr_fitted_pixmap(r_frame, self.lbl_preview_real, QSize(320, 240))
            self._current_real_pm = pm_r
            if not pm_r.isNull():
                self.lbl_preview_real.setPixmap(pm_r)
        if f_frame is not None:
            self._pair_fake_last_idx = f_idx
            self._pair_fake_last_frame = f_frame
            self._last_pair_fake_bgr = f_frame
            pm_f = _bgr_fitted_pixmap(f_frame, self.lbl_preview_fake, QSize(320, 240))
            self._current_fake_pm = pm_f
            if not pm_f.isNull():
                self.lbl_preview_fake.setPixmap(pm_f)
        if self._view_mode == "wipe":
            self._render_video_wipe()
        self._update_pair_time_ui(clamped)

    def _on_pair_slider_changed(self, value: int) -> None:
        if self._closed or self._pair_duration_s <= 0.0:
            return
        self._stop_pair_playback()
        target_s = (value / 1000.0) * self._pair_duration_s
        self._seek_pair_to_time(target_s)

    def _on_pair_prev(self, _checked: bool = False) -> None:
        self._step_pair_frame(-1)

    def _on_pair_next(self, _checked: bool = False) -> None:
        self._step_pair_frame(1)

    def _step_pair_frame(self, delta: int) -> None:
        if self._closed or self._pair_real_path is None or self._pair_fake_path is None:
            return
        self._stop_pair_playback()
        if self._table_mode == "pair" and self._pair_rows:
            cur_row = self.table.currentRow()
            next_row = max(0, min(len(self._pair_rows) - 1, max(cur_row, 0) + delta))
            self.table.selectRow(next_row)
            self._on_row_selected(next_row, 0)
            return
        step_s = 1.0 / max(1.0, self._pair_fps)
        self._seek_pair_to_time(self._pair_current_s + delta * step_s)

    def _toggle_pair_playback(self) -> None:
        if self._closed or self._pair_real_cap is None or self._pair_fake_cap is None:
            return
        if self._pair_timer.isActive():
            self._stop_pair_playback()
            return
        if self._pair_duration_s <= 0.0:
            return
        if self._pair_current_s >= self._pair_duration_s - 0.05:
            self._pair_current_s = 0.0
            self._pair_real_last_idx = -1
            self._pair_fake_last_idx = -1
        self._pair_playback = _Playback(
            [(self._pair_real_path, self._pair_real_meta),
             (self._pair_fake_path, self._pair_fake_meta)],
            self._pair_current_s, self._pair_duration_s, self._pair_fps,
        )
        self._pair_timer.setInterval(16)
        self.btn_pair_play.setText("Tạm dừng")
        self._pair_timer.start()

    def _on_pair_timer_tick(self) -> None:
        if self._closed or self._pair_playback is None:
            self._stop_pair_playback()
            return
        ready = self._pair_playback.poll()
        if ready is None:
            return
        target, frames = ready
        if any(frame is None for frame in frames):
            self._stop_pair_playback()
            self.lbl_status.setText("Không đọc được khung tiếp theo của cặp video.")
            return
        self._show_pair_frames(target, *frames)
        if target >= self._pair_duration_s:
            self._stop_pair_playback()

    def _is_busy(self) -> bool:
        return (
            self._worker is not None
            or self._control_worker is not None
            or self._pair_worker is not None
        )

    def _load_video_pair(
        self, real_path: Path, fake_path: Path, *, view_mode: str = "side"
    ) -> None:
        from imageguard.evaluation.video_deepfake_demo import capture_metadata

        self._release_single_capture()
        self._release_pair_captures()
        self._last_pair_real_bgr = None
        self._last_pair_fake_bgr = None
        self._current_wipe_pm = None
        self._pair_real_path = real_path
        self._pair_fake_path = fake_path
        self._auto_pair = (real_path, fake_path)
        self.btn_control.setText(strings.VIDEO_BTN_CONTROL)
        self._pair_report = None
        self._pair_real_frames.clear()
        self._pair_fake_frames.clear()
        self._pair_rows.clear()
        self._video_path = real_path
        self._report = None
        self.btn_export.setEnabled(False)

        r_cap = _open_preview(real_path)
        f_cap = _open_preview(fake_path)
        r_meta = capture_metadata(r_cap)
        f_meta = capture_metadata(f_cap)
        self._pair_real_meta = r_meta if r_meta.get("opened") else None
        self._pair_fake_meta = f_meta if f_meta.get("opened") else None
        self._video_meta = self._pair_real_meta

        self.lbl_real_title.setText(self._format_meta_short(real_path, self._pair_real_meta))
        self.lbl_fake_title.setText(self._format_meta_short(fake_path, self._pair_fake_meta))
        self.lbl_real_badge.setText("Chưa quét")
        self.lbl_real_badge.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_fake_badge.setText("Chưa quét")
        self.lbl_fake_badge.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self.lbl_file.setText(f"Cặp: {real_path.name} ↔ {fake_path.name}")
        self.lbl_summary.setText("")

        r_dur = float((self._pair_real_meta or {}).get("duration_s") or 0.0)
        f_dur = float((self._pair_fake_meta or {}).get("duration_s") or 0.0)
        durs = [d for d in (r_dur, f_dur) if d > 0.0]
        self._pair_duration_s = min(durs) if durs else 0.0
        r_fps = float((self._pair_real_meta or {}).get("fps") or 0.0)
        f_fps = float((self._pair_fake_meta or {}).get("fps") or 0.0)
        self._pair_fps = r_fps if r_fps > 0.0 else (f_fps if f_fps > 0.0 else 15.0)

        self._pair_real_cap = r_cap if r_cap.isOpened() else None
        self._pair_fake_cap = f_cap if f_cap.isOpened() else None
        if not r_cap.isOpened():
            r_cap.release()
        if not f_cap.isOpened():
            f_cap.release()

        # Đồng bộ dropdown cặp nếu có sẵn.
        match_pair_idx = 0
        try:
            r_res, f_res = real_path.resolve(), fake_path.resolve()
        except OSError:
            r_res, f_res = real_path, fake_path
        for i in range(1, self.cmb_video_pair.count()):
            raw = self.cmb_video_pair.itemData(i)
            if not raw or not isinstance(raw, tuple) or len(raw) != 2:
                continue
            try:
                if Path(str(raw[0])).resolve() == r_res and Path(str(raw[1])).resolve() == f_res:
                    match_pair_idx = i
                    break
            except OSError:
                continue
        self.cmb_video_pair.blockSignals(True)
        self.cmb_video_pair.setCurrentIndex(match_pair_idx)
        self.cmb_video_pair.blockSignals(False)

        mode = "wipe" if view_mode == "wipe" else "side"
        self._sync_vmode_buttons(mode)
        self._set_table_mode("pair")
        self.table.setRowCount(0)
        self.preview_stack.setCurrentIndex(1)
        self.pair_view_stack.setCurrentIndex(1 if mode == "wipe" else 0)
        self._seek_pair_to_time(0.0)
        if mode == "wipe":
            self._render_video_wipe()
        self._update_auto_pair_badge()

        can_scrub = (
            self._pair_real_cap is not None or self._pair_fake_cap is not None
        ) and self._pair_duration_s > 0.0
        self.btn_pair_play.setEnabled(
            self._pair_real_cap is not None
            and self._pair_fake_cap is not None
            and self._pair_duration_s > 0.0
        )
        self.slider_pair_time.setEnabled(can_scrub)
        self.btn_pair_prev.setEnabled(can_scrub)
        self.btn_pair_next.setEnabled(can_scrub)

        self.btn_compare_pair.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.btn_control.setEnabled(True)
        self.lbl_status.clear()
        self._refresh_clip_estimate()

    def _on_pair_preset_chosen(self, index: int) -> None:
        if self._is_busy():
            return
        raw = self.cmb_video_pair.itemData(index)
        if not raw or not isinstance(raw, tuple) or len(raw) != 2:
            return
        real_p, fake_p = Path(str(raw[0])), Path(str(raw[1]))
        if real_p.is_file() and fake_p.is_file():
            self.cmb_sample_video.blockSignals(True)
            self.cmb_sample_video.setCurrentIndex(0)
            self.cmb_sample_video.blockSignals(False)
            target_mode = "wipe" if self._view_mode == "wipe" else "side"
            self._load_video_pair(real_p, fake_p, view_mode=target_mode)

    def _pick_custom_pair(self, *, target_mode: str = "side") -> bool:
        if self._is_busy():
            return False
        start = _default_video_start_dir(self._pair_real_path or self._video_path)
        real_sel, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn VIDEO GỐC",
            start,
            "Video (*.mp4 *.avi *.mkv *.mov *.webm *.wmv *.mjpg);;Tất cả file (*.*)",
        )
        if not real_sel:
            return False
        real_p = Path(real_sel)
        fake_sel, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn VIDEO DEEPFAKE để so sánh",
            str(real_p.parent.resolve()),
            "Video (*.mp4 *.avi *.mkv *.mov *.webm *.wmv *.mjpg);;Tất cả file (*.*)",
        )
        if not fake_sel:
            return False
        fake_p = Path(fake_sel)
        self.cmb_video_pair.blockSignals(True)
        self.cmb_video_pair.setCurrentIndex(0)
        self.cmb_video_pair.blockSignals(False)
        self.cmb_sample_video.blockSignals(True)
        self.cmb_sample_video.setCurrentIndex(0)
        self.cmb_sample_video.blockSignals(False)
        self._load_video_pair(real_p, fake_p, view_mode=target_mode)
        return True

    # ------------------------------------------------------------- actions

    @staticmethod
    def _matches_video_filter(kind: str, vid_path: Path, filter_key: str) -> bool:
        if filter_key == "all":
            return True
        if filter_key == "real":
            return kind == "real"
        if filter_key == "fake":
            return kind == "fake"
        if kind != "fake":
            return False
        low = vid_path.name.lower()
        if filter_key == "fake_internet":
            return low.startswith(("celebdf_", "dfd_")) or (
                low.startswith("sdfvd_") and "deepfake" not in low
            )
        if filter_key == "fake_sdfvd":
            return low.startswith("sdfvd_") and "deepfake" not in low
        if filter_key == "fake_neural":
            return low.startswith(("inswapper_", "bench_", "yaw_"))
        if filter_key == "fake_report":
            return not (
                low.startswith(("celebdf_", "dfd_", "inswapper_", "bench_", "yaw_"))
                or (low.startswith("sdfvd_") and "deepfake" not in low)
            )
        return True

    def _repopulate_sample_videos(self) -> None:
        selected_kind = str(self.cmb_video_filter.currentData() or "all")
        self.cmb_sample_video.blockSignals(True)
        self.cmb_sample_video.clear()
        self.cmb_sample_video.addItem("— Chọn nhanh video mẫu có sẵn —", None)
        for kind, label, vid_path in self._all_sample_videos:
            if self._matches_video_filter(kind, vid_path, selected_kind):
                self.cmb_sample_video.addItem(label, str(vid_path))
        self.cmb_sample_video.blockSignals(False)

    def _open_video_gallery(self) -> None:
        if self._is_busy():
            return
        from imageguard.ui.widgets.video_sample_gallery import VideoSampleGalleryDialog

        dlg = VideoSampleGalleryDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            if dlg.open_as_pair and dlg.selected_pair is not None:
                real_p, fake_p = dlg.selected_pair
                if real_p.is_file() and fake_p.is_file():
                    self._load_video_pair(real_p, fake_p, view_mode="side")
            elif dlg.selected_path is not None and dlg.selected_path.is_file():
                self._load_video_metadata(dlg.selected_path)

    def _on_sample_video_chosen(self, index: int) -> None:
        if self._is_busy():
            return
        raw = self.cmb_sample_video.itemData(index)
        if not raw:
            return
        path = Path(str(raw))
        if path.is_file():
            self._load_video_metadata(path)

    def _pick_video(self) -> None:
        start = _default_video_start_dir(self._video_path)
        path, _sel = QFileDialog.getOpenFileName(
            self,
            strings.VIDEO_BTN_OPEN,
            start,
            "Video (*.mp4 *.avi *.mkv *.mov *.webm *.wmv *.mjpg);;Tất cả file (*.*)",
        )
        if not path:
            return
        self._load_video_metadata(Path(path))

    def _load_video_metadata(
        self, chosen: Path, *, known_pair: tuple[Path, Path] | None = None
    ) -> None:
        from imageguard.evaluation.video_deepfake_demo import probe_video_metadata

        self._release_single_capture()
        self._release_pair_captures()
        self._pair_real_path = None
        self._pair_fake_path = None
        self._pair_report = None
        self._pair_rows.clear()
        self._last_pair_real_bgr = None
        self._last_pair_fake_bgr = None
        self._current_wipe_pm = None
        self.cmb_video_pair.blockSignals(True)
        self.cmb_video_pair.setCurrentIndex(0)
        self.cmb_video_pair.blockSignals(False)
        self.btn_compare_pair.setEnabled(False)
        self.btn_pair_play.setEnabled(False)
        self.slider_pair_time.setEnabled(False)
        self.btn_pair_prev.setEnabled(False)
        self.btn_pair_next.setEnabled(False)
        self._sync_vmode_buttons("single")
        self.preview_stack.setCurrentIndex(0)
        self._set_table_mode("single")

        self._video_path = chosen
        self._auto_pair = known_pair or _find_paired_video(chosen)
        self.btn_control.setText(
            f"Đối chứng từ video gốc · {self._auto_pair[0].name}"
            if self._auto_pair and self._auto_pair[0] != chosen else strings.VIDEO_BTN_CONTROL
        )
        self._update_auto_pair_badge()
        meta = probe_video_metadata(chosen)
        self._video_meta = meta if meta.get("opened") else None
        if meta.get("opened") and int(meta.get("frame_count", 0)) > 0:
            fc = int(meta["frame_count"])
            dur = f"{float(meta['duration_s']):.1f}".replace(".", ",")
            fps = f"{float(meta['fps']):.1f}".replace(".", ",")
            dims = f"{int(meta['width'])}×{int(meta['height'])}"
            self.lbl_file.setText(
                f"{chosen.name} ({fc} khung · {dur}s @ {fps} fps · {dims})"
            )
            self._single_duration_s = float(meta["duration_s"])
            self._single_fps = float(meta["fps"]) if float(meta["fps"]) > 0.0 else 25.0
        else:
            self.lbl_file.setText(chosen.name)
            self._single_duration_s = 0.0
            self._single_fps = 25.0
        # Gallery entries already carry their paths. Avoid a filesystem walk
        # over the whole library on the UI thread when switching to the original.
        match_idx = self.cmb_sample_video.findData(str(chosen))
        if match_idx < 0:
            try:
                match_idx = self.cmb_sample_video.findData(str(chosen.resolve()))
            except OSError:
                match_idx = 0
        self.cmb_sample_video.blockSignals(True)
        self.cmb_sample_video.setCurrentIndex(max(0, match_idx))
        self.cmb_sample_video.blockSignals(False)
        cap = _open_preview(chosen)
        ok, first_frame = cap.read() if cap.isOpened() else (False, None)
        if cap.isOpened() and ok and first_frame is not None and first_frame.size > 0:
            self._single_cap = cap
            self._single_last_idx = 0
            self._single_last_frame = first_frame
            self._set_preview_pixmap(ndarray_to_qpixmap(first_frame))
            self.lbl_preview.setCursor(Qt.CursorShape.PointingHandCursor)
            self.lbl_status.clear()
        else:
            cap.release()
            self._single_cap = None
            self.lbl_preview.unsetCursor()
        can_play = self._single_cap is not None and self._single_duration_s > 0.0
        self.btn_single_play.setEnabled(can_play)
        self.btn_single_prev.setEnabled(can_play)
        self.btn_single_next.setEnabled(can_play)
        self.slider_single_time.setEnabled(can_play)
        self._update_single_time_ui(0.0)
        self.btn_run.setEnabled(True)
        self.btn_control.setEnabled(True)
        self._refresh_clip_estimate()

    @staticmethod
    def _format_est_duration(est_s: float) -> str:
        if est_s >= 60.0:
            return f"~{est_s / 60.0:.1f} phút".replace(".", ",")
        return f"~{round(est_s)} giây"

    def _set_clip_estimate_label(self, text: str, *, warn: bool) -> None:
        self.lbl_clip_estimate.setText(text)
        self.lbl_clip_estimate.setVisible(warn)

    def _refresh_clip_estimate(self) -> None:
        meta = self._video_meta
        if not meta or not meta.get("opened"):
            self.lbl_clip_estimate.hide()
            return
        from imageguard.evaluation.video_deepfake_demo import (
            estimate_video_control_seconds,
        )

        total_frames = int(meta.get("frame_count", 0))
        raw_mode = str(self.cmb_control_engine.currentData() or "neural:identity")
        eng = raw_mode.partition(":")[0] or "neural"
        cap_val = int(self.spin_synth_frames.value())
        cap_opt = cap_val if cap_val > 0 else None
        if total_frames <= 0:
            if cap_opt is None:
                self._set_clip_estimate_label(
                    "⚠ Cảnh báo thời lượng: không đọc được tổng số khung của clip "
                    "khi chọn Toàn bộ clip.",
                    warn=True,
                )
                return
            _eff_n, est_s = estimate_video_control_seconds(
                0,
                engine=eng,
                max_synth_frames=cap_opt,
                max_scan_frames=int(self.spin_frames.value()),
            )
            time_txt = self._format_est_duration(est_s)
            self._set_clip_estimate_label(
                f"Không đọc được tổng số khung clip; đối chứng sẽ giới hạn tối đa "
                f"{cap_opt} khung đầu (ước tính {time_txt} trên CPU).",
                warn=est_s >= 120.0,
            )
            return

        eff_n, est_s = estimate_video_control_seconds(
            total_frames,
            engine=eng,
            max_synth_frames=cap_opt,
            max_scan_frames=int(self.spin_frames.value()),
        )
        time_txt = self._format_est_duration(est_s)
        scope_txt = (
            f"{eff_n}/{total_frames} khung đầu"
            if (cap_opt is not None and total_frames > cap_opt)
            else f"toàn bộ {eff_n} khung"
        )
        if est_s >= 120.0:
            self._set_clip_estimate_label(
                f"⚠ Cảnh báo thời lượng: đối chứng {scope_txt} ước tính "
                f"{time_txt} trên CPU.",
                warn=True,
            )
        else:
            self._set_clip_estimate_label(
                f"Đối chứng sẽ ghép {scope_txt} (ước tính {time_txt} trên CPU).",
                warn=False,
            )

    def _selected_methods(self) -> list[str]:
        return [
            spec
            for spec, chk in self._method_checks.items()
            if chk.isChecked() and chk.isEnabled()
        ]

    def _disable_controls_for_run(self) -> None:
        # The control process has its own decoder and never paints into the preview.
        preview = self._control_worker is not None and self._single_duration_s > 0
        if not preview:
            self._release_single_capture()
        self._stop_pair_playback()
        self.btn_single_play.setEnabled(preview)
        self.btn_single_prev.setEnabled(preview)
        self.btn_single_next.setEnabled(preview)
        self.slider_single_time.setEnabled(preview)
        self.btn_vmode_single.setEnabled(False)
        self.btn_vmode_side.setEnabled(False)
        self.btn_vmode_wipe.setEnabled(False)
        self.btn_vmode_pick_pair.setEnabled(False)
        self.btn_preview_pair.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_sample_gallery.setEnabled(False)
        self.btn_control.setEnabled(False)
        self.btn_compare_pair.setEnabled(False)
        self.btn_pick_pair.setEnabled(False)
        self.chk_pair_fast.setEnabled(False)
        self.cmb_video_pair.setEnabled(False)
        self.btn_pair_play.setEnabled(False)
        self.btn_pair_prev.setEnabled(False)
        self.btn_pair_next.setEnabled(False)
        self.slider_pair_time.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        for chk in self._method_checks.values():
            chk.setEnabled(False)
        self.spin_frames.setEnabled(False)
        self.spin_synth_frames.setEnabled(False)
        self.cmb_control_engine.setEnabled(False)
        self.cmb_donor.setEnabled(False)
        self.btn_pick_donor.setEnabled(False)
        self.cmb_video_filter.setEnabled(False)
        self.cmb_sample_video.setEnabled(False)

    def _run_scan(self) -> None:
        if self._is_busy():
            return
        path = getattr(self, "_video_path", None)
        if path is None:
            self.lbl_status.setText(strings.VIDEO_SELECT_FILE_FIRST)
            return
        methods = self._selected_methods()
        if not methods:
            methods = ["deepfake"]
        self._report = None
        self._pair_report = None
        self._pair_rows.clear()
        self._frame_previews.clear()
        self.preview_stack.setCurrentIndex(0)
        self._set_table_mode("single")
        self.btn_export.setEnabled(False)
        self.table.setRowCount(0)
        self.lbl_summary.setText("")
        self.lbl_status.setText("")
        self.progress.setValue(0)
        self._disable_controls_for_run()
        self._worker = _VideoScanWorker(
            self._scanner,
            path,
            methods,
            int(self.spin_frames.value()),
        )
        self._worker.signals.progress.connect(self._on_progress)
        self._worker.signals.frame_done.connect(self._on_frame_done)
        self._worker.signals.finished.connect(self._on_finished)
        self._worker.signals.failed.connect(self._on_failed)
        self._worker.signals.cancelled.connect(self._on_cancelled)
        _ACTIVE_WORKERS[id(self._worker)] = self._worker
        self._pool.start(self._worker)

    def _run_pair_compare(self) -> None:
        if self._is_busy():
            return
        real_p = self._pair_real_path
        fake_p = self._pair_fake_path
        if real_p is None or fake_p is None:
            self.lbl_status.setText("Chưa chọn cặp Video gốc ↔ Deepfake để so sánh.")
            return
        methods = self._selected_methods() or ["deepfake"]
        self._report = None
        self._pair_report = None
        self._frame_previews.clear()
        self._pair_real_frames.clear()
        self._pair_fake_frames.clear()
        self._pair_rows.clear()
        self.preview_stack.setCurrentIndex(1)
        self._set_table_mode("pair")
        self.table.setRowCount(0)
        self.btn_export.setEnabled(False)
        self.lbl_summary.setText("")
        self.lbl_real_badge.setText("Đang quét…")
        self.lbl_fake_badge.setText("Chờ đến lượt…")
        self.lbl_status.setText(
            f"Đang quét so sánh cặp {real_p.name} ↔ {fake_p.name}…"
        )
        self.progress.setValue(0)
        self._disable_controls_for_run()
        pair_frames = (
            min(int(self.spin_frames.value()), 16)
            if self.chk_pair_fast.isChecked()
            else int(self.spin_frames.value())
        )
        self._pair_worker = _PairCompareWorker(
            self._scanner,
            real_p,
            fake_p,
            methods,
            pair_frames,
        )
        self._pair_worker.signals.progress.connect(self._on_progress)
        self._pair_worker.signals.frame_done.connect(self._on_pair_frame_done)
        self._pair_worker.signals.finished.connect(self._on_pair_compare_done)
        self._pair_worker.signals.failed.connect(self._on_pair_compare_failed)
        self._pair_worker.signals.cancelled.connect(self._on_cancelled)
        _ACTIVE_WORKERS[id(self._pair_worker)] = self._pair_worker
        self._pool.start(self._pair_worker)

    def _cancel_scan(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        if self._control_worker is not None:
            self._control_worker.cancel()
        if self._pair_worker is not None:
            self._pair_worker.cancel()
        self.lbl_status.setText("Đang hủy…")

    def _start_model_verification(self, specs: list[str]) -> None:
        if not specs or self._closed:
            return
        self._verify_gen += 1
        for prev in list(self._verify_workers):
            prev.cancel()
        self._verify_workers.clear()
        worker = _ModelVerifyWorker(specs, self._verify_gen)
        worker.signals.verified.connect(self._on_model_verified)
        worker.signals.finished.connect(self._on_verify_finished)
        self._verify_workers.append(worker)
        _ACTIVE_WORKERS[id(worker)] = worker
        self._verify_pool.start(worker)

    def _on_verify_finished(self, worker: object) -> None:
        if worker in self._verify_workers:
            self._verify_workers.remove(worker)  # type: ignore[arg-type]

    def _on_model_verified(self, spec: str, available: bool, gen: int) -> None:
        if self._closed or gen != self._verify_gen:
            return
        if not available:
            chk = self._method_checks.get(spec)
            if chk is not None:
                chk.setChecked(False)
                chk.setEnabled(False)
                chk.setToolTip(strings.VIDEO_MODEL_MISSING.format(spec=spec))

    def _shutdown_workers(self) -> None:
        self._closed = True
        self._verify_gen += 1
        self._release_single_capture()
        self._release_pair_captures()
        if self._worker is not None:
            self._worker.cancel()
        if self._control_worker is not None:
            self._control_worker.cancel()
        if self._pair_worker is not None:
            self._pair_worker.cancel()
        for vw in list(self._verify_workers):
            vw.cancel()
        self._pool.waitForDone(3000)
        self._verify_pool.waitForDone(3000)

    def done(self, result: int) -> None:
        self._shutdown_workers()
        super().done(result)

    def reject(self) -> None:
        self._shutdown_workers()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown_workers()
        super().closeEvent(event)

    # ------------------------------------------------------------- control

    def _browse_control_donor(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            strings.VIDEO_CONTROL_PICK_FACE,
            _default_face_start_dir(),
            "Ảnh (*.png *.jpg *.jpeg *.webp);;Tất cả file (*.*)",
        )
        if selected:
            p = Path(selected)
            self.cmb_donor.addItem(f"Tệp đã chọn ({p.name})", str(p))
            self.cmb_donor.setCurrentIndex(self.cmb_donor.count() - 1)

    def _default_control_face(self) -> np.ndarray | None:
        """Ảnh mặt nguồn đã chọn (hoặc mặc định CoC case-04/03) nếu có trên máy."""
        donor_str = self.cmb_donor.currentData() if hasattr(self, "cmb_donor") else None
        if isinstance(donor_str, str) and Path(donor_str).is_file():
            raw = np.fromfile(donor_str, dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is not None:
                return img
        from imageguard.core.paths import data_root
        from imageguard.evaluation.face_swap_demo import default_demo_face_paths

        _target, source = default_demo_face_paths(data_root())
        if source is None:
            return None
        raw = np.fromfile(str(source), dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)

    def _pick_control_face(self) -> np.ndarray | None:
        path, _sel = QFileDialog.getOpenFileName(
            self,
            strings.VIDEO_CONTROL_PICK_FACE,
            _default_face_start_dir(),
            "Ảnh (*.png *.jpg *.jpeg *.webp);;Tất cả file (*.*)",
        )
        if not path:
            return None
        raw = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)

    def _run_control(self) -> None:
        if self._is_busy():
            return
        video = getattr(self, "_video_path", None)
        if video is None:
            self.lbl_status.setText(strings.VIDEO_SELECT_FILE_FIRST)
            return
        source = self._default_control_face()
        if source is None:
            source = self._pick_control_face()
        if source is None:
            self.lbl_status.setText(
                strings.VIDEO_CONTROL_FACE_MISSING.format(btn=strings.VIDEO_BTN_CONTROL)
            )
            return
        if self._auto_pair is not None and self._auto_pair[0] != video:
            # A selected export is already swapped. Use the original named on the button.
            video = self._auto_pair[0]
            if not video.is_file():
                self.lbl_status.setText("Không tìm thấy video gốc của cặp đã chọn.")
                return
            self._load_video_metadata(video, known_pair=self._auto_pair)
        elif self._pair_real_path is not None:
            self._load_video_metadata(video, known_pair=self._auto_pair)
        from imageguard.core.paths import data_root

        raw_mode = str(self.cmb_control_engine.currentData() or "neural:identity:enhance")
        parts = raw_mode.split(":")
        eng = parts[0] or "neural"
        goal = parts[1] if len(parts) > 1 and parts[1] else "identity"
        enhance_flag = len(parts) > 2 and parts[2] == "enhance"
        boost_val = 2 if (eng == "neural" and goal == "identity" and enhance_flag) else 1
        cap_val = int(self.spin_synth_frames.value())
        max_synth = cap_val if cap_val > 0 else None
        self._report = None
        self._pair_report = None
        self._pair_rows.clear()
        self._frame_previews.clear()
        self.preview_stack.setCurrentIndex(0)
        self._set_table_mode("single")
        self._control_worker = _ControlWorker(
            video,
            data_root() / "video_demo",
            source,
            self._selected_methods() or ["deepfake"],
            int(self.spin_frames.value()),
            cfg=self._cfg,
            engine=eng,
            swap_goal=goal,
            boost=boost_val,
            enhance=enhance_flag,
            max_synth_frames=max_synth,
        )
        self._disable_controls_for_run()
        self.progress.setValue(0)
        self.btn_export.setEnabled(False)
        self.table.setRowCount(0)
        self.lbl_summary.setText("")
        self.lbl_status.setText("Đang chạy đối chứng khép kín…")
        self._control_worker.signals.progress.connect(self._on_progress)
        self._control_worker.signals.finished.connect(self._on_control_done)
        self._control_worker.signals.failed.connect(self._on_control_failed)
        self._control_worker.signals.cancelled.connect(self._on_cancelled)
        _ACTIVE_WORKERS[id(self._control_worker)] = self._control_worker
        self._pool.start(self._control_worker)

    def _on_control_done(self, payload) -> None:
        if self._closed:
            self._control_worker = None
            return
        self._stop_single_playback()
        self._reset_controls()
        self.progress.setValue(100)
        legs = payload["legs"]
        clean, fake = legs[0], legs[1]

        def _pct(leg: dict) -> str:
            return f"{100 * leg['suspicious_ratio']:.1f}%".replace(".", ",")

        summary = strings.VIDEO_CONTROL_DONE_FMT.format(
            a=clean["suspicious_frames"],
            na=clean["sampled_frames"],
            pa=_pct(clean),
            b=fake["suspicious_frames"],
            nb=fake["sampled_frames"],
            pb=_pct(fake),
        )
        synth_info = payload.get("synth")
        if isinstance(synth_info, dict) and synth_info.get("truncated"):
            n_tot = synth_info.get("frames_total", "?")
            src_n = synth_info.get("source_frames_est") or "?"
            summary += f"\nGiới hạn tổng hợp: {n_tot}/{src_n} khung đầu."
        fit = payload.get("face_fit")
        if isinstance(fit, dict) and fit.get("cos_src") is not None:
            cs = f"{fit['cos_src']:.3f}".replace(".", ",")
            ct = (
                "—"
                if fit.get("cos_tgt") is None
                else f"{fit['cos_tgt']:.3f}".replace(".", ",")
            )
            summary += f"\nKhớp mặt ArcFace: cos_src={cs} / cos_tgt={ct}"
        self.lbl_summary.setText(summary)
        self.lbl_summary.setStyleSheet("font-weight: 600;")
        files = payload["evidence_files"]
        self.lbl_status.setText(
            strings.VIDEO_CONTROL_EVIDENCE_FMT.format(
                md=files["markdown"],
                plate=files["plate"] or "—",
            )
        )
        # Hiển thị trực tiếp ảnh plate đối chứng trên khung preview.
        plate_name = files.get("plate")
        base_dir = Path(
            payload.get("out_dir")
            or payload.get("evidence_dir")
            or "data/video_demo"
        )
        self._remember_results_dir(base_dir)
        # A fresh export can share a basename with an old demo. Bind the
        # comparison to this run, even if it did not produce a plate.
        generated = files.get("fake_video")
        if self._video_path is not None and generated and Path(generated).name == generated:
            candidate = base_dir / generated
            if candidate.is_file() and candidate != self._video_path:
                self._auto_pair = (self._video_path, candidate)
                self._update_auto_pair_badge()
        if plate_name:
            plate_path = base_dir / plate_name
            if plate_path.is_file():
                bgr_p = cv2.imdecode(
                    np.fromfile(str(plate_path), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if bgr_p is not None:
                    pm = ndarray_to_qpixmap(bgr_p)
                    self._set_preview_pixmap(pm)
        # bảng hiển thị 2 chân đối chứng
        self.table.setRowCount(0)
        for leg in legs:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(leg["video_name"]))
            self.table.setItem(
                row,
                1,
                QTableWidgetItem(f"{leg['suspicious_frames']}/{leg['sampled_frames']}"),
            )
            self.table.setItem(row, 2, QTableWidgetItem("—"))
            verdict_key = str(leg["overall"])
            verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
            self.table.setItem(row, 3, QTableWidgetItem(verdict_txt))
            score_txt = " · ".join(
                f"{spec}={score:.2f}".replace(".", ",")
                for spec, score in leg["mean_scores"].items()
                if score is not None
            )
            self.table.setItem(row, 4, QTableWidgetItem(score_txt))
            warn_ts = ", ".join(
                f"{t:.1f}s".replace(".", ",") for t in leg["warning_timestamps_s"][:6]
            )
            self.table.setItem(row, 5, QTableWidgetItem(warn_ts or "—"))

    def _remember_results_dir(self, folder: Path | str | None) -> None:
        if folder is None:
            self.btn_open_results.setEnabled(False)
            return
        path = Path(folder)
        if not path.is_dir():
            self.btn_open_results.setEnabled(False)
            return
        self._results_dir = path
        self.btn_open_results.setEnabled(True)

    def _open_results_folder(self) -> None:
        folder = self._results_dir
        if folder is None or not open_results_directory(folder):
            self.lbl_status.setText("Chưa có thư mục kết quả để mở.")
            return
        self.lbl_status.setText(f"Đã mở thư mục kết quả: {folder.name}")

    def _on_row_selected(self, row: int, _col: int) -> None:
        if self._table_mode == "pair" and 0 <= row < len(self._pair_rows):
            self._stop_pair_playback()
            real_entry, fake_entry = self._pair_rows[row]
            parts: list[str] = []
            if real_entry is not None:
                r_ov, r_det = real_entry
                self._last_pair_real_bgr = r_ov
                self._set_pair_side_pixmap("real", ndarray_to_qpixmap(r_ov))
                self.lbl_real_badge.setText(r_det)
                parts.append(f"Gốc: {r_det}")
            if fake_entry is not None:
                f_ov, f_det = fake_entry
                self._last_pair_fake_bgr = f_ov
                self._set_pair_side_pixmap("fake", ndarray_to_qpixmap(f_ov))
                self.lbl_fake_badge.setText(f_det)
                parts.append(f"Deepfake: {f_det}")
            if self._view_mode == "wipe":
                self._render_video_wipe()
            if parts:
                self.lbl_status.setText(" | ".join(parts))
            return
        if 0 <= row < len(self._frame_previews):
            self._stop_single_playback()
            overlay, detail = self._frame_previews[row]
            pm = ndarray_to_qpixmap(overlay)
            self._set_preview_pixmap(pm)
            self.lbl_status.setText(detail)

    def _on_pair_frame_done(self, side: str, fr, bgr) -> None:
        if self._closed:
            return
        verdict_key = fr.verdict.value
        verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
        score_parts = [
            f"{o.spec}={o.score:.2f}".replace(".", ",")
            for o in fr.outcomes
            if o.score is not None
        ]
        sus_boxes = _select_suspicious_boxes(fr)
        overlay = _draw_frame_overlay(
            bgr,
            fr.face_boxes,
            fr.verdict is Verdict.SUSPICIOUS_INDICATION,
            suspicious_boxes=sus_boxes,
        )
        detail = (
            f"#{fr.frame_index} ({fr.timestamp_s:.1f}s) · {verdict_txt} · "
            f"{' · '.join(score_parts) or '—'}"
        ).replace(".", ",")
        stored = _downscale_for_store(overlay)
        if side == "real":
            self._pair_real_frames.append((fr, stored, detail))
            self._last_pair_real_bgr = stored
            pm_r = _bgr_fitted_pixmap(stored, self.lbl_preview_real, QSize(320, 240))
            self._current_real_pm = pm_r
            if not pm_r.isNull():
                self.lbl_preview_real.setPixmap(pm_r)
            self.lbl_real_badge.setText(detail)
        else:
            self._pair_fake_frames.append((fr, stored, detail))
            self._last_pair_fake_bgr = stored
            pm_f = _bgr_fitted_pixmap(stored, self.lbl_preview_fake, QSize(320, 240))
            self._current_fake_pm = pm_f
            if not pm_f.isNull():
                self.lbl_preview_fake.setPixmap(pm_f)
            self.lbl_fake_badge.setText(detail)
        if self._view_mode == "wipe":
            self._render_video_wipe()

    def _on_pair_compare_done(self, payload: object) -> None:
        if self._closed:
            self._pair_worker = None
            return
        self._reset_controls()
        if not isinstance(payload, dict):
            self.lbl_status.setText("Kết quả so sánh cặp không hợp lệ.")
            return
        real_res = payload.get("real")
        fake_res = payload.get("fake")
        if isinstance(real_res, ErrorResult):
            self.lbl_status.setText(f"[Video Gốc] {real_res.code.value}: {real_res.message}")
            return
        if isinstance(fake_res, ErrorResult):
            self.lbl_status.setText(f"[Video Deepfake] {fake_res.code.value}: {fake_res.message}")
            return
        if not isinstance(real_res, VideoScanReport) or not isinstance(
            fake_res, VideoScanReport
        ):
            self.lbl_status.setText("Không nhận được báo cáo so sánh đầy đủ.")
            return

        r_means = _mean_scores_by_spec(real_res)
        f_means = _mean_scores_by_spec(fake_res)
        deltas = {
            spec: f_means[spec] - r_means[spec]
            for spec in sorted(set(r_means) & set(f_means))
        }
        self._pair_report = {
            "kind": "video_deepfake_pair_compare",
            "real_path": str(payload.get("real_path") or ""),
            "fake_path": str(payload.get("fake_path") or ""),
            "real": video_scan_report_to_dict(real_res),
            "fake": video_scan_report_to_dict(fake_res),
            "mean_scores_real": r_means,
            "mean_scores_fake": f_means,
            "mean_score_deltas": deltas,
        }
        self.btn_export.setEnabled(True)

        self._set_table_mode("pair")
        self.table.setRowCount(0)
        self._pair_rows.clear()
        n_rows = max(len(self._pair_real_frames), len(self._pair_fake_frames))
        first_diff_row: int | None = None

        for idx in range(n_rows):
            r_item = self._pair_real_frames[idx] if idx < len(self._pair_real_frames) else None
            f_item = self._pair_fake_frames[idx] if idx < len(self._pair_fake_frames) else None
            r_fr = r_item[0] if r_item is not None else None
            f_fr = f_item[0] if f_item is not None else None
            self._pair_rows.append(
                (
                    (r_item[1], r_item[2]) if r_item is not None else None,
                    (f_item[1], f_item[2]) if f_item is not None else None,
                )
            )
            row = self.table.rowCount()
            self.table.insertRow(row)

            ref_fr = f_fr if f_fr is not None else r_fr
            ts_txt = f"{ref_fr.timestamp_s:.1f}s".replace(".", ",") if ref_fr is not None else "—"
            frame_txt = (
                f"#{r_fr.frame_index if r_fr is not None else '—'} / "
                f"#{f_fr.frame_index if f_fr is not None else '—'}"
            )
            r_vkey = r_fr.verdict.value if r_fr is not None else ""
            f_vkey = f_fr.verdict.value if f_fr is not None else ""
            r_vtxt = strings.VERDICT_LABEL.get(r_vkey, r_vkey or "—")
            f_vtxt = strings.VERDICT_LABEL.get(f_vkey, f_vkey or "—")

            r_scores = {
                o.spec: float(o.score)
                for o in (r_fr.outcomes if r_fr is not None else ())
                if o.score is not None
            }
            f_scores = {
                o.spec: float(o.score)
                for o in (f_fr.outcomes if f_fr is not None else ())
                if o.score is not None
            }
            score_chunks = []
            delta_chunks = []
            for spec in sorted(set(r_scores) | set(f_scores)):
                rs = r_scores.get(spec)
                fs = f_scores.get(spec)
                r_s = f"{rs:.2f}".replace(".", ",") if rs is not None else "—"
                f_s = f"{fs:.2f}".replace(".", ",") if fs is not None else "—"
                score_chunks.append(f"{spec}: {r_s} → {f_s}")
                if rs is not None and fs is not None:
                    delta_chunks.append(f"{spec} Δ={fs - rs:+.2f}".replace(".", ","))

            is_diff = (
                f_fr is not None
                and f_fr.verdict is Verdict.SUSPICIOUS_INDICATION
                and (r_fr is None or r_fr.verdict is not Verdict.SUSPICIOUS_INDICATION)
            )
            if is_diff and first_diff_row is None:
                first_diff_row = row

            note_parts = []
            if is_diff:
                note_parts.append("Khác biệt rõ (Giả bị gắn cờ)")
            if delta_chunks:
                note_parts.append(" · ".join(delta_chunks))
            elif f_fr is not None and f_fr.warnings:
                note_parts.append("; ".join(f_fr.warnings))

            self.table.setItem(row, 0, QTableWidgetItem(ts_txt))
            self.table.setItem(row, 1, QTableWidgetItem(frame_txt))
            it_r = QTableWidgetItem(r_vtxt)
            if r_vkey in strings.VERDICT_COLOR:
                it_r.setForeground(QColor(strings.VERDICT_COLOR[r_vkey]))
            self.table.setItem(row, 2, it_r)
            it_f = QTableWidgetItem(f_vtxt)
            if f_vkey in strings.VERDICT_COLOR:
                it_f.setForeground(QColor(strings.VERDICT_COLOR[f_vkey]))
            self.table.setItem(row, 3, it_f)
            self.table.setItem(row, 4, QTableWidgetItem(" | ".join(score_chunks) or "—"))
            it_n = QTableWidgetItem(" · ".join(note_parts) or "—")
            if is_diff:
                it_n.setForeground(QColor("#b91c1c"))
            self.table.setItem(row, 5, it_n)

        rn = real_res.sampled_frames
        rsusp = len(real_res.suspicious_frame_indices)
        rpct = f"{100 * rsusp / rn:.1f}%".replace(".", ",") if rn else "—"
        fn = fake_res.sampled_frames
        fsusp = len(fake_res.suspicious_frame_indices)
        fpct = f"{100 * fsusp / fn:.1f}%".replace(".", ",") if fn else "—"
        rv_txt = strings.VERDICT_LABEL.get(
            real_res.overall_screening.value, real_res.overall_screening.value
        )
        fv_txt = strings.VERDICT_LABEL.get(
            fake_res.overall_screening.value, fake_res.overall_screening.value
        )
        delta_summary = " · ".join(
            f"{spec}: {r_means[spec]:.2f} → {f_means[spec]:.2f} ({deltas[spec]:+.2f})".replace(".", ",")
            for spec in sorted(deltas)
        )
        summary_lines = [
            f"VIDEO GỐC ({real_res.video_name}): {rsusp}/{rn} khung nghi vấn ({rpct}) — {rv_txt}",
            f"VIDEO DEEPFAKE ({fake_res.video_name}): {fsusp}/{fn} khung nghi vấn ({fpct}) — {fv_txt}",
        ]
        if delta_summary:
            summary_lines.append(f"Điểm TB (Gốc → Deepfake): {delta_summary}")
        self.lbl_summary.setText("\n".join(summary_lines))
        self.lbl_summary.setStyleSheet("font-weight: 600;")
        self.lbl_real_badge.setText(f"{rsusp}/{rn} khung nghi vấn ({rpct}) — {rv_txt}")
        self.lbl_fake_badge.setText(f"{fsusp}/{fn} khung nghi vấn ({fpct}) — {fv_txt}")
        r_color = strings.VERDICT_COLOR.get(real_res.overall_screening.value)
        f_color = strings.VERDICT_COLOR.get(fake_res.overall_screening.value)
        if r_color:
            self.lbl_real_badge.setStyleSheet(f"color: {r_color}; font-weight: 600; font-size: 12px;")
        if f_color:
            self.lbl_fake_badge.setStyleSheet(f"color: {f_color}; font-weight: 600; font-size: 12px;")

        total_wall = (real_res.wall_ms + fake_res.wall_ms) / 1000.0
        self.lbl_status.setText(
            f"Đã so sánh xong cặp video ({rn} khung gốc / {fn} khung deepfake) trong "
            f"{total_wall:.1f}s.".replace(".", ",")
        )
        if self._pair_rows:
            focus_row = first_diff_row if first_diff_row is not None else 0
            self.table.selectRow(focus_row)
            self._on_row_selected(focus_row, 0)

    def _on_pair_compare_failed(self, message: str) -> None:
        if self._closed:
            self._pair_worker = None
            return
        self._reset_controls()
        self.lbl_status.setText(message)

    def _on_control_failed(self, message: str) -> None:
        if self._closed:
            self._control_worker = None
            return
        self._reset_controls()
        self.lbl_status.setText(message)

    # ------------------------------------------------------------- updates

    def _on_progress(self, frac: float, stage: str) -> None:
        if self._closed:
            return
        if self._control_worker is not None and self._control_worker.cancelled.is_set():
            return
        self.progress.setValue(int(frac * 100))
        self.lbl_status.setText(stage)

    def _on_frame_done(self, fr, bgr) -> None:
        """Thêm hàng bảng + vẽ preview khung vừa quét (GUI thread)."""
        if self._closed:
            return
        row = self.table.rowCount()
        self.table.insertRow(row)

        def item(text: str, color: str | None = None) -> QTableWidgetItem:
            it = QTableWidgetItem(text)
            if color is not None:
                it.setForeground(QColor(color))
            return it

        verdict_key = fr.verdict.value
        verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
        verdict_color = strings.VERDICT_COLOR.get(verdict_key)
        self.table.setItem(row, 0, item(str(fr.frame_index)))
        self.table.setItem(row, 1, item(f"{fr.timestamp_s:.1f}".replace(".", ",")))
        self.table.setItem(row, 2, item(str(fr.face_count)))
        self.table.setItem(row, 3, item(verdict_txt, verdict_color))
        score_parts = [
            f"{o.spec}={o.score:.2f}".replace(".", ",")
            for o in fr.outcomes
            if o.score is not None
        ]
        self.table.setItem(row, 4, item(" · ".join(score_parts)))
        warn_txt = "; ".join(fr.warnings) if fr.warnings else "—"
        self.table.setItem(
            row,
            5,
            item(warn_txt, verdict_color if fr.warnings else None),
        )

        sus_boxes = _select_suspicious_boxes(fr)
        overlay = _draw_frame_overlay(
            bgr,
            fr.face_boxes,
            fr.verdict is Verdict.SUSPICIOUS_INDICATION,
            suspicious_boxes=sus_boxes,
        )
        detail = (
            f"Khung #{fr.frame_index} ({fr.timestamp_s:.1f}s) · {verdict_txt} · "
            f"Nét={fr.sharpness:.0f} · {' · '.join(score_parts) or '—'}"
        ).replace(".", ",")
        stored = _downscale_for_store(overlay)
        self._frame_previews.append((stored, detail))
        pm = _bgr_fitted_pixmap(stored, self.lbl_preview, QSize(_PREVIEW_MAX_W, 320))
        self._current_preview_pm = pm
        if not pm.isNull():
            self.lbl_preview.setPixmap(pm)
        self.table.scrollToBottom()

    def _on_finished(self, result) -> None:
        if self._closed:
            self._worker = None
            return
        self._reset_controls()
        if isinstance(result, ErrorResult):
            self.lbl_status.setText(f"{result.code.value}: {result.message}")
            return
        self._report = result
        self.btn_export.setEnabled(True)
        n = result.sampled_frames
        susp = len(result.suspicious_frame_indices)
        pct = f"{100 * susp / n:.1f}%".replace(".", ",") if n else "—"
        verdict_key = result.overall_screening.value
        verdict_txt = strings.VERDICT_LABEL.get(verdict_key, verdict_key)
        self.lbl_summary.setText(
            strings.VIDEO_SUMMARY_FMT.format(
                susp=susp,
                n=n,
                pct=pct,
                verdict=verdict_txt,
            )
        )
        color = strings.VERDICT_COLOR.get(verdict_key)
        if color:
            self.lbl_summary.setStyleSheet(f"color: {color}; font-weight: 600;")
        wall = result.wall_ms / 1000.0
        self.lbl_status.setText(
            strings.VIDEO_STATUS_DONE.format(n=n, ms=f"{wall:.1f}".replace(".", ","))
            + ("" if not result.cancelled else " (đã hủy sớm)")
        )
        for lim in result.limitations[:3]:
            row = self.table.rowCount()
            self.table.insertRow(row)
            it = QTableWidgetItem(f"· {lim}")
            it.setForeground(QColor("#9ca3af"))
            self.table.setItem(row, 0, it)
            self.table.setSpan(row, 0, 1, 6)

    def _on_failed(self, message: str) -> None:
        if self._closed:
            self._worker = None
            return
        self._reset_controls()
        self.lbl_status.setText(message)

    def _on_cancelled(self) -> None:
        if self._closed:
            self._worker = None
            self._control_worker = None
            self._pair_worker = None
            return
        self._reset_controls()
        self.lbl_status.setText("Đã hủy thao tác.")

    def _reset_controls(self) -> None:
        if self._closed:
            self._worker = None
            self._control_worker = None
            self._pair_worker = None
            return
        self._worker = None
        self._control_worker = None
        self._pair_worker = None
        has_video = getattr(self, "_video_path", None) is not None
        can_play_single = has_video and self._single_duration_s > 0.0
        has_pair = self._pair_real_path is not None and self._pair_fake_path is not None
        can_scrub = has_pair and self._pair_duration_s > 0.0 and (
            self._pair_real_cap is not None or self._pair_fake_cap is not None
        )
        self.btn_vmode_single.setEnabled(True)
        self.btn_vmode_side.setEnabled(True)
        self.btn_vmode_wipe.setEnabled(True)
        self.btn_vmode_pick_pair.setEnabled(True)
        self.btn_preview_pair.setEnabled(True)
        self.btn_single_play.setEnabled(can_play_single)
        self.btn_single_prev.setEnabled(can_play_single)
        self.btn_single_next.setEnabled(can_play_single)
        self.slider_single_time.setEnabled(can_play_single)
        self.btn_run.setEnabled(has_video)
        self.btn_control.setEnabled(has_video)
        self.btn_compare_pair.setEnabled(has_pair)
        self.btn_pick_pair.setEnabled(True)
        self.chk_pair_fast.setEnabled(True)
        self.cmb_video_pair.setEnabled(True)
        self.btn_pair_play.setEnabled(
            has_pair
            and self._pair_real_cap is not None
            and self._pair_fake_cap is not None
            and self._pair_duration_s > 0.0
        )
        self.btn_pair_prev.setEnabled(can_scrub)
        self.btn_pair_next.setEnabled(can_scrub)
        self.slider_pair_time.setEnabled(can_scrub)
        self.btn_open.setEnabled(True)
        self.btn_sample_gallery.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.spin_frames.setEnabled(True)
        self.spin_synth_frames.setEnabled(True)
        self.cmb_control_engine.setEnabled(True)
        self.cmb_donor.setEnabled(True)
        self.btn_pick_donor.setEnabled(True)
        self.cmb_video_filter.setEnabled(True)
        self.cmb_sample_video.setEnabled(True)
        verify_specs: list[str] = []
        for spec, chk in self._method_checks.items():
            available, needs_verify = _fast_model_available(spec)
            chk.setEnabled(available)
            if not available:
                chk.setChecked(False)
                chk.setToolTip(strings.VIDEO_MODEL_MISSING.format(spec=spec))
            else:
                chk.setToolTip("")
            if needs_verify:
                verify_specs.append(spec)
        if verify_specs:
            self._start_model_verification(verify_specs)

    # ------------------------------------------------------------- export

    def _export_json(self) -> None:
        if self._pair_report is not None:
            r_name = Path(str(self._pair_report.get("real_path") or "real")).stem
            f_name = Path(str(self._pair_report.get("fake_path") or "fake")).stem
            default = f"{r_name}_vs_{f_name}.pair_compare.json"
            path, _sel = QFileDialog.getSaveFileName(
                self,
                strings.VIDEO_EXPORT_JSON,
                default,
                "JSON (*.json)",
            )
            if not path:
                return
            Path(path).write_text(
                json.dumps(self._pair_report, ensure_ascii=False, indent=1),
                encoding="utf-8",
            )
            return
        if self._report is None:
            return
        default = f"{self._report.video_name}.deepfake_scan.json"
        path, _sel = QFileDialog.getSaveFileName(
            self,
            strings.VIDEO_EXPORT_JSON,
            default,
            "JSON (*.json)",
        )
        if not path:
            return
        payload = video_scan_report_to_dict(self._report)
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
