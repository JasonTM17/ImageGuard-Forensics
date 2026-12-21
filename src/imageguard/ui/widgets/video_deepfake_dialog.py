"""VideoDeepfakeDialog — quét deepfake từng khung trên file video.

Luồng GUI: Chọn video → chọn bộ dò + số khung → Quét. Worker chạy
``VideoDeepfakeScanner`` trên QThreadPool; mỗi khung hoàn tất thì signal
về GUI thread vẽ preview (khung + hộp mặt, viền theo verdict) và thêm hàng
bảng cảnh báo. Kết thúc: banner tổng hợp + Xuất JSON.

RULE CỨNG như workers.py: worker không chạm QWidget; mọi cập nhật qua
signal; cancel = cooperative threading.Event.
"""

from __future__ import annotations

import importlib
import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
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
    QSpinBox,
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


def _default_video_start_dir(current_video: Path | None = None) -> str:
    """Chọn thư mục mặc định chứa video mẫu khi mở hộp thoại chọn video."""
    if current_video is not None and current_video.parent.is_dir():
        return str(current_video.parent)
    from imageguard.core.paths import data_root

    root = data_root()
    candidates = (
        root / "external" / "deepfake_videos",
        root / "video_demo",
        root / "live_benchmark_inputs",
        Path("demo_backup"),
    )
    for candidate in candidates:
        if _dir_has_suffix(candidate, _VIDEO_SUFFIXES):
            return str(candidate)
    videos_home = Path.home() / "Videos"
    return str(videos_home) if videos_home.is_dir() else ""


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
_OPT_IN_VIDEO_SPECS = frozenset({"deepfake_sbi"})
_ONNX_SPEC_MODULES = {
    "deepfake_ml": "imageguard.forensics.ml.deepfake_genconvit",
    "deepfake_screen": "imageguard.forensics.ml.deepfake_screen_coc",
    "deepfake_sbi": "imageguard.forensics.ml.deepfake_sbi",
    "deepfake_effort": "imageguard.forensics.ml.deepfake_effort",
}
_PREVIEW_MAX_W = 420


_VERIFIED_MODEL_CACHE: dict[tuple[str, int, int, str], bool] = {}
_VERIFY_LOCK = threading.Lock()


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


class _ModelVerifySignals(QObject):
    verified = Signal(str, bool, int)  # spec, available, gen
    finished = Signal(object)


class _ModelVerifyWorker(QRunnable):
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

    def run(self) -> None:
        try:
            for spec in self._specs:
                if self.cancelled.is_set():
                    return
                try:
                    ok = bool(_model_available(spec))
                    completed = True
                except Exception:  # noqa: BLE001 - treat unreadable file as unavailable
                    ok = False
                    completed = False
                if completed:
                    self._record_cache(spec, ok)
                if self.cancelled.is_set():
                    return
                self.signals.verified.emit(spec, ok, self._gen)
        finally:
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


class _ControlWorker(QRunnable):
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
        self._max_synth_frames = max_synth_frames
        self.cancelled = threading.Event()
        self.signals = _ControlSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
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
                boost=1,
                enhance=False,
                lossless=(engine == "neural"),
                max_synth_frames=self._max_synth_frames,
                cancel=self.cancelled,
                progress_cb=lambda frac, stage: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.progress.emit(frac, stage)
                ),
            )
            payload["out_dir"] = str(self._out_dir)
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


class _VideoScanWorker(QRunnable):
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

    def run(self) -> None:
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
    seen: set[tuple[int, int, int, int]] = set()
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
            if box not in seen:
                seen.add(box)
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
        if suspicious_boxes:
            sus_boxes = [tuple(int(v) for v in b) for b in suspicious_boxes]
            clean_boxes = [
                b
                for b in norm_boxes
                if not any(_box_iou(b, sb) >= 0.5 for sb in sus_boxes)
            ]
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


class VideoDeepfakeDialog(QDialog):
    """Hộp thoại quét Deepfake từng khung trên file video."""

    def __init__(self, cfg: ThresholdSet, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(strings.VIDEO_DIALOG_TITLE)
        self.resize(900, 640)
        self._cfg = cfg
        self._scanner = VideoDeepfakeScanner(cfg)
        self._worker: _VideoScanWorker | None = None
        self._control_worker: _ControlWorker | None = None
        self._report: VideoScanReport | None = None
        self._results_dir: Path | None = None
        self._video_meta: dict[str, object] | None = None
        self._frame_previews: list[tuple[np.ndarray, str]] = []
        self._closed = False
        self._verify_gen = 0
        self._verify_workers: list[_ModelVerifyWorker] = []
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._verify_pool = QThreadPool(self)
        self._verify_pool.setMaxThreadCount(1)

        root = QVBoxLayout(self)
        top = QHBoxLayout()
        root.addLayout(top, 1)

        # --- Cột trái: preview + progress ---
        left = QVBoxLayout()
        self.lbl_preview = QLabel("")
        self.lbl_preview.setMinimumSize(_PREVIEW_MAX_W, 300)
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left.addWidget(self.lbl_preview, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        left.addWidget(self.progress)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        left.addWidget(self.lbl_status)
        top.addLayout(left, 3)

        # --- Cột phải: điều khiển ---
        right = QVBoxLayout()
        row_open = QHBoxLayout()
        self.btn_open = QPushButton(strings.VIDEO_BTN_OPEN)
        apply_a11y(self.btn_open, strings.VIDEO_BTN_OPEN)
        self.btn_open.clicked.connect(self._pick_video)
        row_open.addWidget(self.btn_open, 1)
        self.btn_export = QPushButton(strings.VIDEO_EXPORT_JSON)
        apply_a11y(self.btn_export, strings.VIDEO_EXPORT_JSON)
        self.btn_export.clicked.connect(self._export_json)
        self.btn_export.setEnabled(False)
        row_open.addWidget(self.btn_export, 1)
        self.btn_open_results = QPushButton("Mở thư mục kết quả")
        self.btn_open_results.setEnabled(False)
        apply_a11y(
            self.btn_open_results,
            "Mở thư mục chứa Plate, Markdown và JSON của đối chứng video",
        )
        self.btn_open_results.clicked.connect(self._open_results_folder)
        row_open.addWidget(self.btn_open_results, 1)
        right.addLayout(row_open)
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
            apply_a11y(chk, label)
            methods_grid.addWidget(chk, i, 0)
            self._method_checks[spec] = chk
        right.addWidget(methods_box)
        if verify_specs:
            self._start_model_verification(verify_specs)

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
        self.btn_cancel = QPushButton(strings.BTN_CANCEL)
        apply_a11y(self.btn_cancel, strings.BTN_CANCEL)
        self.btn_cancel.clicked.connect(self._cancel_scan)
        self.btn_cancel.setEnabled(False)
        row_run.addWidget(self.btn_run, 1)
        row_run.addWidget(self.btn_cancel, 1)
        right.addLayout(row_run)

        donor_row = QHBoxLayout()
        donor_row.addWidget(QLabel("Mặt nguồn:"))
        self.cmb_donor = QComboBox()
        from imageguard.evaluation.face_swap_demo import list_demo_source_faces

        for label, path in list_demo_source_faces():
            self.cmb_donor.addItem(label, str(path))
        donor_row.addWidget(self.cmb_donor, 1)
        self.btn_pick_donor = QPushButton("Chọn ảnh nguồn…")
        self.btn_pick_donor.clicked.connect(self._browse_control_donor)
        donor_row.addWidget(self.btn_pick_donor)
        right.addLayout(donor_row)

        eng_row = QHBoxLayout()
        eng_row.addWidget(QLabel("Engine ghép:"))
        self.cmb_control_engine = QComboBox()
        self.cmb_control_engine.addItem(
            "Neural AI — Khớp mặt tối đa (InSwapper-128)", "neural:identity"
        )
        self.cmb_control_engine.addItem(
            "Neural AI — Tái tạo nét cao (HyperSwap-256)",
            "neural:reconstruction",
        )
        self.cmb_control_engine.addItem(
            "Classical (Laplacian + Giữ kính)", "poisson:identity"
        )
        from imageguard.evaluation.neural_swap import neural_swap_error

        if neural_swap_error() is not None:
            self.cmb_control_engine.setCurrentIndex(2)
        eng_row.addWidget(self.cmb_control_engine, 1)
        right.addLayout(eng_row)

        synth_row = QHBoxLayout()
        synth_row.addWidget(QLabel("Giới hạn khung demo:"))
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
        self.lbl_clip_estimate.setStyleSheet("color: #475569; font-size: 12px;")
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
        row_control.addWidget(self.btn_control, 1)
        right.addLayout(row_control)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        right.addWidget(self.lbl_summary)
        right.addStretch(1)
        top.addLayout(right, 2)

        # --- Bảng khung + cảnh báo ---
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                strings.VIDEO_COL_FRAME,
                strings.VIDEO_COL_TIME,
                strings.VIDEO_COL_FACES,
                strings.VIDEO_COL_VERDICT,
                strings.VIDEO_COL_SCORES,
                strings.VIDEO_COL_WARNING,
            ]
        )
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.cellClicked.connect(self._on_row_selected)
        root.addWidget(self.table, 2)

    # ------------------------------------------------------------- actions

    def _pick_video(self) -> None:
        start = _default_video_start_dir(self._video_path)
        path, _sel = QFileDialog.getOpenFileNames(
            self,
            strings.VIDEO_BTN_OPEN,
            start,
            "Video (*.mp4 *.avi *.mkv *.mov *.webm *.wmv *.mjpg);;Tất cả file (*.*)",
        )
        if not path:
            return
        chosen = Path(path[0])
        self._load_video_metadata(chosen)

    def _load_video_metadata(self, chosen: Path) -> None:
        from imageguard.evaluation.video_deepfake_demo import probe_video_metadata

        self._video_path = chosen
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
        else:
            self.lbl_file.setText(chosen.name)
        self.btn_run.setEnabled(True)
        self.btn_control.setEnabled(True)
        self._refresh_clip_estimate()

    @staticmethod
    def _format_est_duration(est_s: float) -> str:
        if est_s >= 60.0:
            return f"~{est_s / 60.0:.1f} phút".replace(".", ",")
        return f"~{round(est_s)} giây"

    def _set_clip_estimate_label(self, text: str, *, warn: bool) -> None:
        style = (
            "color: #b45309; font-size: 12px; font-weight: 600;"
            if warn
            else "color: #475569; font-size: 12px;"
        )
        self.lbl_clip_estimate.setStyleSheet(style)
        self.lbl_clip_estimate.setText(text)
        self.lbl_clip_estimate.show()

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
                    "và đang chọn Toàn bộ clip. Nên đặt Giới hạn khung demo 24–48 "
                    "khung để tránh chờ lâu khi bảo vệ.",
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
                f"{time_txt} trên CPU. Nên đặt Giới hạn khung demo 24–48 khung "
                "để tránh chờ lâu khi bảo vệ.",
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
        self.btn_run.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_control.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        for chk in self._method_checks.values():
            chk.setEnabled(False)
        self.spin_frames.setEnabled(False)
        self.spin_synth_frames.setEnabled(False)
        self.cmb_control_engine.setEnabled(False)
        self.cmb_donor.setEnabled(False)
        self.btn_pick_donor.setEnabled(False)

    def _run_scan(self) -> None:
        if self._worker is not None or self._control_worker is not None:
            return
        path = getattr(self, "_video_path", None)
        if path is None:
            self.lbl_status.setText(strings.VIDEO_SELECT_FILE_FIRST)
            return
        methods = self._selected_methods()
        if not methods:
            methods = ["deepfake"]
        self._report = None
        self._frame_previews.clear()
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
        self._pool.start(self._worker)

    def _cancel_scan(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        if self._control_worker is not None:
            self._control_worker.cancel()
        self.lbl_status.setText("Đang hủy…")

    def _start_model_verification(self, specs: list[str]) -> None:
        if not specs or self._closed:
            return
        self._verify_gen += 1
        for prev in list(self._verify_workers):
            prev.cancel()
        worker = _ModelVerifyWorker(specs, self._verify_gen)
        worker.signals.verified.connect(self._on_model_verified)
        worker.signals.finished.connect(self._on_verify_finished)
        self._verify_workers.append(worker)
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
        if self._worker is not None:
            self._worker.cancel()
        if self._control_worker is not None:
            self._control_worker.cancel()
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
            "",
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
            "",
            "Ảnh (*.png *.jpg *.jpeg *.webp);;Tất cả file (*.*)",
        )
        if not path:
            return None
        raw = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)

    def _run_control(self) -> None:
        if self._worker is not None or self._control_worker is not None:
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
        from imageguard.core.paths import data_root

        raw_mode = str(self.cmb_control_engine.currentData() or "neural:identity")
        eng, _, goal = raw_mode.partition(":")
        goal = goal or "identity"
        cap_val = int(self.spin_synth_frames.value())
        max_synth = cap_val if cap_val > 0 else None
        self._frame_previews.clear()
        self._control_worker = _ControlWorker(
            video,
            data_root() / "video_demo",
            source,
            self._selected_methods() or ["deepfake"],
            int(self.spin_frames.value()),
            cfg=self._cfg,
            engine=eng,
            swap_goal=goal,
            max_synth_frames=max_synth,
        )
        self._disable_controls_for_run()
        self.progress.setValue(0)
        self.lbl_summary.setText("")
        self.lbl_status.setText("Đang chạy đối chứng khép kín…")
        self._control_worker.signals.progress.connect(self._on_progress)
        self._control_worker.signals.finished.connect(self._on_control_done)
        self._control_worker.signals.failed.connect(self._on_control_failed)
        self._control_worker.signals.cancelled.connect(self._on_cancelled)
        self._pool.start(self._control_worker)

    def _on_control_done(self, payload) -> None:
        if self._closed:
            self._control_worker = None
            return
        self._reset_controls()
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
        if plate_name:
            base_dir = Path(
                payload.get("out_dir")
                or payload.get("evidence_dir")
                or "data/video_demo"
            )
            self._remember_results_dir(base_dir)
            plate_path = base_dir / plate_name
            if plate_path.is_file():
                bgr_p = cv2.imdecode(
                    np.fromfile(str(plate_path), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if bgr_p is not None:
                    pm = ndarray_to_qpixmap(bgr_p)
                    if not pm.isNull():
                        tw = (
                            max(_PREVIEW_MAX_W, self.lbl_preview.width() - 4)
                            if self.lbl_preview.isVisible()
                            else _PREVIEW_MAX_W
                        )
                        th = (
                            max(280, self.lbl_preview.height() - 4)
                            if self.lbl_preview.isVisible()
                            else 300
                        )
                        self.lbl_preview.setPixmap(
                            pm.scaled(
                                tw,
                                th,
                                Qt.AspectRatioMode.KeepAspectRatio,
                                Qt.TransformationMode.SmoothTransformation,
                            )
                        )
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
        if 0 <= row < len(self._frame_previews):
            overlay, detail = self._frame_previews[row]
            pm = ndarray_to_qpixmap(overlay)
            if pm.width() > _PREVIEW_MAX_W:
                pm = pm.scaledToWidth(_PREVIEW_MAX_W)
            self.lbl_preview.setPixmap(pm)
            self.lbl_status.setText(detail)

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
        self._frame_previews.append((overlay, detail))
        pm = ndarray_to_qpixmap(overlay)
        if pm.width() > _PREVIEW_MAX_W:
            pm = pm.scaledToWidth(_PREVIEW_MAX_W)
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
            return
        self._reset_controls()
        self.lbl_status.setText("Đã hủy thao tác.")

    def _reset_controls(self) -> None:
        if self._closed:
            self._worker = None
            self._control_worker = None
            return
        self._worker = None
        self._control_worker = None
        has_video = getattr(self, "_video_path", None) is not None
        self.btn_run.setEnabled(has_video)
        self.btn_control.setEnabled(has_video)
        self.btn_open.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.spin_frames.setEnabled(True)
        self.spin_synth_frames.setEnabled(True)
        self.cmb_control_engine.setEnabled(True)
        self.cmb_donor.setEnabled(True)
        self.btn_pick_donor.setEnabled(True)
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
