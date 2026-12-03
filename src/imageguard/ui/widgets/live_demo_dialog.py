"""LiveDemoStudioDialog — phòng trình diễn trực tiếp Camera USB & đối chứng Deepfake khép kín."""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from imageguard.core.errors import ErrorResult
from imageguard.core.io import _capture_layout
from imageguard.core.models import AlgorithmResult, ForensicReport
from imageguard.core.paths import data_root
from imageguard.evaluation.face_swap_demo import (
    PreparedSourceFace,
    list_demo_source_faces,
    prepare_source_face,
    render_before_after_comparison_plate,
    synthesize_face_swap_file,
    synthesize_face_swap_prepared,
)
from imageguard.evaluation.live_tamper_demo import synthesize_live_copymove_file
from imageguard.forensics.localize.heatmap import overlay_mask, render_heatmap
from imageguard.ingest.camera import (
    _open_capture,
    _read_frame_from_device,
    capture_dual_device_frames,
    detect_exposure_warning,
    probe_camera_details,
)
from imageguard.services.analysis_service import AnalysisRequest, AnalysisService
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import (
    redact_paths_in_message,
    sanitize_exception_text,
)
from imageguard.ui.method_presets import CAMERA_AI_METHODS, DEMO_COPYMOVE_METHODS
from imageguard.ui.widgets.camera_dialog import analyze_camera_frame_ipkit
from imageguard.ui.widgets.camera_utils import (
    draw_live_hud,
    format_camera_label,
    friendly_camera_names,
)
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap

_DEMO_COMPARE_METHODS = [
    "deepfake_physics",
    "deepfake",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_ensemble",
]
_DEMO_SCREEN_METHODS = [
    "freq",
    "deepfake_physics",
    "deepfake",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_ensemble",
]
_DEMO_COPYMOVE_METHODS = ["keypoint", "block", "ela"]

_METHOD_SHORT = (
    ("deepfake_physics", "Physics CFA/SRM & FFT"),
    ("deepfake_cues", "DeepfakeCues (6 trụ cột)"),
    ("deepfake_ml", "GenConViT-ED (ML)"),
    ("deepfake_screen_coc", "CoC Xception (Màn hình)"),
    ("deepfake_ensemble", "Ensemble hợp nhất"),
)
_COPYMOVE_SHORT = (
    ("copy_move_keypoint", "Copy-Move SIFT (cặp)"),
    ("copy_move_block", "Copy-Move Block-DCT"),
    ("ela", "ELA (Nén lại JPEG)"),
)
_SCREEN_SHORT = (
    ("deepfake_screen_coc", "CoC Xception (Màn hình)"),
    ("deepfake_physics", "Physics CFA/SRM & FFT"),
    ("deepfake_ml", "GenConViT-ED (ML)"),
    ("frequency_analysis", "Phân tích 2D FFT"),
    ("deepfake_cues", "DeepfakeCues (6 trụ cột)"),
    ("deepfake_ensemble", "Ensemble hợp nhất"),
)


class _StudioSignals(QObject):
    progress = Signal(int, str)
    completed = Signal(str, object, str)


class _StudioWorker(QRunnable):
    """Chạy tác vụ camera/Face-Swap/phân tích trên nền để không đơ giao diện."""

    def __init__(
        self,
        op: str,
        task: Callable[[Callable[[int, str], None], threading.Event], object],
    ) -> None:
        super().__init__()
        self._op = op
        self._task = task
        self.cancelled = threading.Event()
        self.signals = _StudioSignals()

    def _emit_progress(self, pct: int, msg: str) -> None:
        if not self.cancelled.is_set():
            self.signals.progress.emit(int(pct), str(msg))

    def run(self) -> None:
        value, error = None, ""
        try:
            if not self.cancelled.is_set():
                value = self._task(self._emit_progress, self.cancelled)
        except Exception as exc:  # noqa: BLE001 - khoanh lỗi thiết bị/mô hình gọn cho UI
            error = sanitize_exception_text(exc)
        finally:
            self.signals.completed.emit(self._op, value, error)


def _method_map(report: ForensicReport) -> dict[str, AlgorithmResult]:
    return {m.method.value: m for m in report.methods}


def _fmt_score(res: AlgorithmResult | None) -> str:
    if res is None:
        return "—"
    if res.score is None:
        return (
            f"null ({strings.VERDICT_LABEL.get(res.verdict.value, res.verdict.value)})"
        )
    return f"{res.score:.4f}".replace(".", ",")


def _score_lines(report: ForensicReport, mode: str = "faceswap") -> list[str]:
    by_m = _method_map(report)
    vtxt = strings.VERDICT_LABEL.get(
        report.overall_verdict.value, report.overall_verdict.value
    )
    lines = [f"Tổng thể: {vtxt}"]
    items = (
        _COPYMOVE_SHORT
        if mode == "copymove"
        else (_SCREEN_SHORT if mode == "screen" else _METHOD_SHORT)
    )
    for key, label in items:
        lines.append(f"{label}: {_fmt_score(by_m.get(key))}")
    return lines


def _extract_primary_mask(
    report: ForensicReport, mode: str = "faceswap"
) -> np.ndarray | None:
    by_m = _method_map(report)
    keys = (
        ("copy_move_keypoint", "copy_move_block", "ela")
        if mode == "copymove"
        else (
            "deepfake_physics",
            "deepfake_ensemble",
            "deepfake_screen_coc",
            "deepfake_ml",
            "deepfake_cues",
        )
    )
    for key in keys:
        res = by_m.get(key)
        if res is not None and res.mask is not None and bool(np.any(res.mask)):
            return res.mask
    return None


class LiveDemoStudioDialog(QDialog):
    """Phòng trình diễn khép kín: Camera USB/Webcam trực tiếp -> Gắn Deepfake -> Đối chứng."""

    def __init__(
        self,
        analysis_service: AnalysisService,
        parent=None,
        *,
        out_dir: Path | None = None,
        capture_fn: Callable[[int], np.ndarray] | None = None,
    ) -> None:
        super().__init__(parent)
        self._svc = analysis_service
        self._demo_svc = AnalysisService(cfg=analysis_service.cfg)
        self._out_dir = (
            Path(out_dir) if out_dir is not None else data_root() / "demo_samples"
        )
        self._capture_fn = capture_fn
        self._worker: _StudioWorker | None = None
        self._closed = False

        self._live_timer = QTimer(self)
        self._live_timer.setInterval(85)
        self._live_timer.timeout.connect(self._on_live_tick)
        self._live_cap = None
        self._live_tick_count = 0
        self._live_last_ts = 0.0
        self._live_fps = 0.0
        self._live_face: tuple[tuple[int, int, int, int], np.ndarray] | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._donor_cache: dict[tuple[str, int], PreparedSourceFace] = {}
        self._neural_swapper: Any = None
        self._neural_donor_cache: dict[tuple[str, int], dict[str, Any]] = {}
        self._live_neural_lock = threading.Lock()
        self._live_neural_busy = False
        self._live_neural_result: np.ndarray | None = None
        self._live_neural_prev_pts: np.ndarray | None = None
        self._live_euro_filter: Any = None
        self._live_neural_error = ""

        self._compare_result: dict[str, Any] | None = None
        self._compare_mode: str = "faceswap"
        self._dual_result_path: Path | None = None
        self._temp_paths: set[Path] = set()
        self._temp_lock = threading.Lock()
        self._swap_error_msg: str = ""

        self.selected_path: Path | None = None
        self.recommended_methods: list[str] = []
        self.send_to_enhance: bool = False

        self.setWindowTitle(strings.LIVE_DEMO_TITLE)
        self.resize(1120, 740)
        self._build()

    def _build(self) -> None:
        root = QVBoxLayout(self)

        disclaimer_box = QFrame()
        disclaimer_box.setFrameShape(QFrame.Shape.StyledPanel)
        disclaimer_box.setStyleSheet(
            "background:#eff6ff; color:#1e3a8a; border:1px solid #bfdbfe;"
        )
        dl = QVBoxLayout(disclaimer_box)
        dl.setContentsMargins(10, 6, 10, 6)
        lbl_disc = QLabel(strings.LIVE_DEMO_DISCLAIMER)
        lbl_disc.setWordWrap(True)
        dl.addWidget(lbl_disc)
        root.addWidget(disclaimer_box)

        # Hàng 1: chọn camera + live + dual camera
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Thiết bị Camera:"))
        self.cmb_camera = QComboBox()
        self._populate_initial_cameras()
        self.cmb_camera.currentIndexChanged.connect(self._on_camera_changed)
        cam_row.addWidget(self.cmb_camera, 1)

        self.btn_refresh_cams = QPushButton("Dò thiết bị")
        self.btn_refresh_cams.clicked.connect(self.refresh_cameras)
        cam_row.addWidget(self.btn_refresh_cams)

        self.btn_live = QPushButton(strings.LIVE_DEMO_START)
        self.btn_live.setToolTip("Phím tắt: F8")
        self.btn_live.clicked.connect(self._toggle_live)
        cam_row.addWidget(self.btn_live)

        self.btn_dual_demo = QPushButton(strings.LIVE_DEMO_DUAL_BTN)
        self.btn_dual_demo.clicked.connect(self.run_dual_camera_capture)
        cam_row.addWidget(self.btn_dual_demo)
        root.addLayout(cam_row)

        # Hàng 2: cấu hình Face-Swap trực tiếp + HUD
        swap_row = QHBoxLayout()
        self.chk_live_swap = QCheckBox(strings.LIVE_DEMO_SWAP_CHK)
        swap_row.addWidget(self.chk_live_swap)

        swap_row.addWidget(QLabel("Khuôn mặt nguồn:"))
        self.cmb_donor = QComboBox()
        for label, path in list_demo_source_faces():
            self.cmb_donor.addItem(label, str(path))
        swap_row.addWidget(self.cmb_donor, 1)

        self.btn_browse_donor = QPushButton("Chọn tệp…")
        self.btn_browse_donor.clicked.connect(self._browse_donor_file)
        swap_row.addWidget(self.btn_browse_donor)

        swap_row.addWidget(QLabel("Hòa trộn:"))
        self.cmb_blend = QComboBox()
        self.cmb_blend.addItem("Poisson + Làm mịn da", ("poisson", True))
        self.cmb_blend.addItem("Poisson chuẩn", ("poisson", False))
        self.cmb_blend.addItem("Pha biên mềm (Feather)", ("feather", False))
        swap_row.addWidget(self.cmb_blend)

        self.chk_hud = QCheckBox(strings.LIVE_DEMO_HUD_CHK)
        self.chk_hud.setChecked(True)
        swap_row.addWidget(self.chk_hud)
        root.addLayout(swap_row)

        # Thân chính chia đôi: Trái = Viewfinder + Telemetry | Phải = Đối chứng Khép kín
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left = QWidget()
        ll = QVBoxLayout(left)
        self.lbl_live = QLabel(
            "Nhấn 'Bật Camera trực tiếp' hoặc 'Chụp & Đối chứng Khép kín'"
        )
        self.lbl_live.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_live.setMinimumSize(480, 360)
        self.lbl_live.setStyleSheet(
            "background:#0f172a; color:#cbd5e1; border:1px solid #334155; border-radius:4px;"
        )
        ll.addWidget(self.lbl_live, 1)

        self.lbl_telemetry = QLabel(strings.CAMERA_LIVE_IDLE)
        self.lbl_telemetry.setWordWrap(True)
        self.lbl_telemetry.setStyleSheet(
            "background:#f1f5f9; color:#1e3a8a; font-size:12px; padding:4px 6px; border-radius:4px;"
        )
        ll.addWidget(self.lbl_telemetry)

        self.lbl_warning = QLabel("")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setStyleSheet(
            "background:#fef3c7; color:#92400e; border:1px solid #f59e0b; padding:5px; border-radius:4px;"
        )
        self.lbl_warning.hide()
        ll.addWidget(self.lbl_warning)

        self.lbl_err = QLabel("")
        self.lbl_err.setWordWrap(True)
        self.lbl_err.setStyleSheet("color:#b91c1c;")
        self.lbl_err.hide()
        ll.addWidget(self.lbl_err)
        splitter.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)

        self.btn_compare = QPushButton(strings.LIVE_DEMO_COMPARE_BTN)
        self.btn_compare.setToolTip("Phím tắt: F5")
        self.btn_compare.setStyleSheet(
            "font-weight:bold; padding:8px; background:#1d4ed8; color:white; border-radius:4px;"
        )
        self.btn_compare.clicked.connect(lambda: self.run_closed_loop_comparison())
        rl.addWidget(self.btn_compare)

        extra_demo_row = QHBoxLayout()
        self.btn_screen_recap = QPushButton(strings.LIVE_DEMO_SCREEN_BTN)
        self.btn_screen_recap.setToolTip("Phím tắt: F6")
        self.btn_screen_recap.clicked.connect(lambda: self.run_screen_recapture_check())
        self.btn_live_copymove = QPushButton(strings.LIVE_DEMO_COPYMOVE_BTN)
        self.btn_live_copymove.setToolTip("Phím tắt: F7")
        self.btn_live_copymove.clicked.connect(
            lambda: self.run_live_copymove_comparison()
        )
        extra_demo_row.addWidget(self.btn_screen_recap, 1)
        extra_demo_row.addWidget(self.btn_live_copymove, 1)
        rl.addLayout(extra_demo_row)

        burst_row = QHBoxLayout()
        self.btn_burst_control = QPushButton(strings.LIVE_DEMO_BURST_BTN)
        self.btn_burst_control.setToolTip(
            "Phím tắt: F9 — mọi camera đang mở được đều chạy một vòng burst "
            "gắn Deepfake rồi dò lại từng khung; evidence lưu data/camera_demo."
        )
        apply_a11y(self.btn_burst_control, strings.A11Y_LIVE_DEMO_BURST)
        self.btn_burst_control.clicked.connect(self.run_burst_multi_camera_control)
        burst_row.addWidget(self.btn_burst_control, 1)
        burst_row.addWidget(QLabel(strings.LIVE_DEMO_BURST_FRAMES_LBL))
        self.spin_burst_frames = QSpinBox()
        self.spin_burst_frames.setRange(3, 12)
        self.spin_burst_frames.setValue(5)
        apply_a11y(self.spin_burst_frames, strings.LIVE_DEMO_BURST_FRAMES_LBL)
        burst_row.addWidget(self.spin_burst_frames)
        burst_row.addWidget(QLabel("Engine:"))
        self.cmb_burst_engine = QComboBox()
        self.cmb_burst_engine.addItem("Neural AI (HyperSwap Full-Face)", "neural")
        self.cmb_burst_engine.addItem("Classical (Laplacian)", "poisson")
        from imageguard.evaluation.neural_swap import neural_swap_error

        if neural_swap_error() is None:
            self.cmb_burst_engine.setCurrentIndex(0)
        else:
            self.cmb_burst_engine.setCurrentIndex(1)
        self.cmb_burst_engine.setToolTip(
            "Dùng cho Live Viewfinder, F5 Face-Swap và F9 Burst. Neural AI phủ trọn "
            "khuôn mặt (giữ kính/tóc bằng BiSeNet + XSeg); cần scripts/download_neural_swap.py."
        )
        burst_row.addWidget(self.cmb_burst_engine)
        rl.addLayout(burst_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        rl.addWidget(self.progress)

        self.lbl_compare_status = QLabel(
            "Phím tắt nhanh: F8 Bật/Dừng Camera · F5 Face-Swap · F6 Quay màn hình USB · F7 Copy-Move"
        )
        self.lbl_compare_status.setWordWrap(True)
        self.lbl_compare_status.setStyleSheet("color:#4b5563;")
        rl.addWidget(self.lbl_compare_status)

        cards_row = QHBoxLayout()
        (
            self.card_orig,
            self.lbl_orig_head,
            self.lbl_orig_thumb,
            self.lbl_orig_verdict,
            self.lbl_orig_scores,
        ) = self._make_compare_card("1. Ảnh gốc từ Camera")
        (
            self.card_fake,
            self.lbl_fake_head,
            self.lbl_fake_thumb,
            self.lbl_fake_verdict,
            self.lbl_fake_scores,
        ) = self._make_compare_card("2. Ảnh sau gắn Deepfake")
        cards_row.addWidget(self.card_orig, 1)
        cards_row.addWidget(self.card_fake, 1)
        rl.addLayout(cards_row, 1)

        self.chk_show_mask = QCheckBox(
            "Hiện lớp phủ đỏ định vị vùng mặt nghi vấn trên ảnh ghép"
        )
        self.chk_show_mask.setChecked(True)
        self.chk_show_mask.toggled.connect(self._refresh_compare_views)
        rl.addWidget(self.chk_show_mask)

        self.lbl_delta = QLabel("")
        self.lbl_delta.setWordWrap(True)
        self.lbl_delta.setStyleSheet(
            "background:#f3f4f6; color:#111827; padding:6px; border:1px solid #d1d5db; border-radius:4px;"
        )
        self.lbl_delta.hide()
        rl.addWidget(self.lbl_delta)

        action_row = QHBoxLayout()
        self.btn_open_orig = QPushButton(strings.LIVE_DEMO_OPEN_ORIG)
        self.btn_open_orig.setEnabled(False)
        self.btn_open_orig.clicked.connect(self._accept_orig)

        self.btn_open_fake = QPushButton(strings.LIVE_DEMO_OPEN_FAKE)
        self.btn_open_fake.setEnabled(False)
        self.btn_open_fake.clicked.connect(self._accept_fake)

        self.btn_open_enhance = QPushButton("Hiệu chuẩn Camera (Tăng cường)")
        self.btn_open_enhance.setVisible(False)
        self.btn_open_enhance.clicked.connect(self._accept_dual_enhance)

        self.btn_save_plate = QPushButton(strings.LIVE_DEMO_SAVE_PLATE)
        self.btn_save_plate.setEnabled(False)
        self.btn_save_plate.clicked.connect(self._save_comparison_plate)

        self.btn_close = QPushButton("Đóng")
        self.btn_close.clicked.connect(self.reject)

        action_row.addWidget(self.btn_open_orig)
        action_row.addWidget(self.btn_open_fake)
        action_row.addWidget(self.btn_open_enhance)
        action_row.addWidget(self.btn_save_plate)
        action_row.addStretch(1)
        action_row.addWidget(self.btn_close)
        rl.addLayout(action_row)

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)
        apply_a11y(self, strings.LIVE_DEMO_TITLE)
        self._init_shortcuts()

    def _init_shortcuts(self) -> None:
        self._sc_compare = QShortcut(QKeySequence("F5"), self)
        self._sc_compare.activated.connect(
            lambda: (
                self.run_closed_loop_comparison()
                if self.btn_compare.isEnabled()
                else None
            )
        )
        self._sc_screen = QShortcut(QKeySequence("F6"), self)
        self._sc_screen.activated.connect(
            lambda: (
                self.run_screen_recapture_check()
                if self.btn_screen_recap.isEnabled()
                else None
            )
        )
        self._sc_copymove = QShortcut(QKeySequence("F7"), self)
        self._sc_copymove.activated.connect(
            lambda: (
                self.run_live_copymove_comparison()
                if self.btn_live_copymove.isEnabled()
                else None
            )
        )
        self._sc_live = QShortcut(QKeySequence("F8"), self)
        self._sc_live.activated.connect(
            lambda: self._toggle_live() if self.btn_live.isEnabled() else None
        )
        self._sc_burst = QShortcut(QKeySequence("F9"), self)
        self._sc_burst.activated.connect(
            lambda: (
                self.run_burst_multi_camera_control()
                if self.btn_burst_control.isEnabled()
                else None
            )
        )

    def _make_compare_card(
        self, title: str
    ) -> tuple[QFrame, QLabel, QLabel, QLabel, QLabel]:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet(
            "QFrame { background:#ffffff; border:1px solid #d1d5db; border-radius:4px; }"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(8, 8, 8, 8)
        head = QLabel(f"<b>{title}</b>")
        head.setStyleSheet("border:none;")
        lay.addWidget(head)

        thumb = QLabel("Chưa có ảnh")
        thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb.setMinimumSize(210, 160)
        thumb.setStyleSheet(
            "background:#f8fafc; color:#64748b; border:1px solid #e2e8f0;"
        )
        lay.addWidget(thumb)

        verdict = QLabel("—")
        verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        verdict.setWordWrap(True)
        verdict.setStyleSheet("border:none; font-weight:bold; padding:4px;")
        lay.addWidget(verdict)

        scores = QLabel("")
        scores.setWordWrap(True)
        scores.setStyleSheet("border:none; color:#1f2937; font-size:12px;")
        lay.addWidget(scores, 1)
        return frame, head, thumb, verdict, scores

    def _populate_initial_cameras(self) -> None:
        self.cmb_camera.clear()
        names = friendly_camera_names()
        indices = list(range(max(2, len(names))))[:4]
        for idx in indices:
            self.cmb_camera.addItem(format_camera_label(idx, names), idx)

    def _current_camera_index(self) -> int:
        data = self.cmb_camera.currentData()
        return int(data) if isinstance(data, int) else 0

    def _on_camera_changed(self, *_args) -> None:
        self.stop_live_preview()

    def _browse_donor_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh khuôn mặt nguồn (Face-Swap)",
            "",
            "Ảnh (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if selected:
            p = Path(selected)
            label = f"Tệp đã chọn ({p.name})"
            self.cmb_donor.addItem(label, str(p))
            self.cmb_donor.setCurrentIndex(self.cmb_donor.count() - 1)

    def _get_prepared_donor(self) -> PreparedSourceFace | None:
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not donor_str:
            return None
        path = Path(donor_str)
        if not path.is_file():
            return None
        key = (str(path.resolve()), int(path.stat().st_mtime_ns))
        cached = self._donor_cache.get(key)
        if cached is not None:
            return cached
        raw = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        prep = prepare_source_face(bgr, label=self.cmb_donor.currentText())
        self._donor_cache[key] = prep
        return prep

    def _selected_engine(self) -> str:
        val = str(self.cmb_burst_engine.currentData() or "poisson")
        if val == "neural":
            from imageguard.evaluation.neural_swap import neural_swap_error

            if neural_swap_error() is None:
                return "neural"
        return "poisson"

    def _get_neural_swapper_and_source(
        self, source_path: Path
    ) -> tuple[Any, dict[str, Any]]:
        from imageguard.evaluation.neural_swap import NeuralFaceSwapper

        if self._neural_swapper is None:
            self._neural_swapper = NeuralFaceSwapper()
        key = (str(source_path.resolve()), int(source_path.stat().st_mtime_ns))
        prepared = self._neural_donor_cache.get(key)
        if prepared is None:
            raw = np.fromfile(str(source_path), dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Không giải mã được tệp ảnh mặt nguồn.")
            prepared = self._neural_swapper.prepare_source(bgr)
            self._neural_donor_cache[key] = prepared
        return self._neural_swapper, prepared

    # --- Live Viewfinder ---
    def _toggle_live(self) -> None:
        if self._live_timer.isActive():
            self.stop_live_preview()
        else:
            self.start_live_preview()

    def start_live_preview(self) -> None:
        if self._worker is not None or self._closed or self._live_timer.isActive():
            return
        self.lbl_err.hide()
        idx = self._current_camera_index()
        cap = _open_capture(idx)
        if not cap.isOpened():
            cap.release()
            self._show_error(f"Không mở được camera index={idx} để xem trực tiếp.")
            return
        self._live_cap = cap
        self._live_tick_count = 0
        self._live_last_ts = time.perf_counter()
        self._live_fps = 0.0
        self._live_face = None
        self.btn_live.setText(strings.LIVE_DEMO_STOP)
        self._live_timer.start()

    def stop_live_preview(self) -> None:
        if self._live_timer.isActive():
            self._live_timer.stop()
        if self._live_cap is not None:
            try:
                self._live_cap.release()
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("live_cap release ignored: %s", exc)
            self._live_cap = None
        self._live_face = None
        with self._live_neural_lock:
            self._live_neural_result = None
            self._live_neural_prev_pts = None
            self._live_euro_filter = None
            self._live_neural_error = ""
        if hasattr(self, "btn_live"):
            self.btn_live.setText(strings.LIVE_DEMO_START)

    def _schedule_live_neural_swap(
        self, frame_bgr: np.ndarray, source_path: Path
    ) -> None:
        from imageguard.evaluation.neural_swap import OneEuroLandmarkFilter

        with self._live_neural_lock:
            if self._live_neural_busy:
                return
            self._live_neural_busy = True
            if self._live_euro_filter is None:
                self._live_euro_filter = OneEuroLandmarkFilter(fps=12.0)
            euro = self._live_euro_filter

        snap = frame_bgr.copy()

        def _run() -> None:
            err_msg = ""
            swapped_out: np.ndarray | None = None
            new_pts: np.ndarray | None = None
            try:
                if self._closed:
                    return
                swapper, prepared = self._get_neural_swapper_and_source(source_path)
                swapped_out, meta = swapper.swap(snap, prepared, landmark_filter=euro)
                if meta.get("landmarks"):
                    new_pts = np.asarray(meta["landmarks"], dtype=np.float32)
            except Exception as exc:  # noqa: BLE001 - không làm đơ luồng live
                err_msg = str(exc)
            finally:
                with self._live_neural_lock:
                    if not self._closed and self._live_timer.isActive():
                        if swapped_out is not None:
                            self._live_neural_result = swapped_out
                            self._live_neural_prev_pts = new_pts
                        self._live_neural_error = err_msg
                    self._live_neural_busy = False

        threading.Thread(target=_run, daemon=True).start()

    def _on_live_tick(self) -> None:
        cap = self._live_cap
        if cap is None or self._closed:
            self.stop_live_preview()
            return
        ok, frame = cap.read()
        if (
            not ok
            or frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
        ):
            return
        self._last_raw_frame = frame.copy()
        self._live_tick_count += 1

        now = time.perf_counter()
        dt = now - self._live_last_ts
        self._live_last_ts = now
        if dt > 0:
            inst = 1.0 / dt
            self._live_fps = (
                inst if self._live_fps <= 0 else 0.75 * self._live_fps + 0.25 * inst
            )

        self._swap_error_msg = ""
        display_bgr = frame
        if self.chk_live_swap.isChecked():
            donor_str = self.cmb_donor.currentData()
            if (
                self._selected_engine() == "neural"
                and isinstance(donor_str, str)
                and Path(donor_str).is_file()
            ):
                self._schedule_live_neural_swap(frame, Path(donor_str))
                with self._live_neural_lock:
                    if self._live_neural_result is not None:
                        display_bgr = self._live_neural_result
                    self._swap_error_msg = self._live_neural_error
            else:
                try:
                    prep = self._get_prepared_donor()
                    if prep is not None:
                        mode, smooth = self.cmb_blend.currentData()
                        display_bgr, _ = synthesize_face_swap_prepared(
                            frame,
                            prep,
                            blend_mode=mode,
                            smooth_skin=smooth,
                            detect_max_side=640,
                        )
                except ValueError as exc:
                    self._swap_error_msg = str(exc)

        if self.chk_hud.isChecked() and self._live_tick_count % 3 == 1:
            try:
                from imageguard.forensics.ml.face_detect import (
                    detect_primary_face_details,
                )

                det = detect_primary_face_details(display_bgr, detect_max_side=640)
                self._live_face = (det[0], det[2]) if det is not None else None
            except Exception:  # noqa: BLE001
                self._live_face = None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        luma = float(np.mean(gray))
        clip_hi = float(np.mean(gray >= 240) * 100.0)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        warn = detect_exposure_warning(frame)
        banner_warn = warn or self._swap_error_msg
        if banner_warn:
            self.lbl_warning.setText(banner_warn)
            self.lbl_warning.show()
        else:
            self.lbl_warning.hide()

        if self.chk_hud.isChecked():
            bbox, lms = self._live_face if self._live_face is not None else (None, None)
            tag = "FACE-SWAP LIVE" if self.chk_live_swap.isChecked() else "RAW CAMERA"
            status_line = f"{tag} · {self._live_fps:.1f} FPS · Sáng {luma:.0f}/255 · Nét {sharp:.0f}"
            display_bgr = draw_live_hud(
                display_bgr,
                face_bbox=bbox,
                landmarks=lms,
                status_line=status_line,
                warning_line=warn or "",
            )

        self._set_pixmap_fit(self.lbl_live, display_bgr, 500, 375)
        self.lbl_telemetry.setText(
            f"Thiết bị [{self._current_camera_index()}] · {frame.shape[1]}×{frame.shape[0]} · "
            f"{self._live_fps:.1f} FPS · Luma: {luma:.1f}/255 · Bão hòa: {clip_hi:.1f}% · "
            f"Độ nét Laplacian: {sharp:.0f} · Khuôn mặt YuNet: {'Có' if self._live_face else 'Đang tìm'}"
        )

    # --- Background tasks ---
    def _set_busy(self, busy: bool) -> None:
        for w in (
            self.cmb_camera,
            self.btn_refresh_cams,
            self.btn_live,
            self.btn_dual_demo,
            self.btn_compare,
            self.btn_screen_recap,
            self.btn_live_copymove,
            self.btn_browse_donor,
        ):
            w.setEnabled(not busy)
        if busy:
            self.btn_open_orig.setEnabled(False)
            self.btn_open_fake.setEnabled(False)
            self.btn_save_plate.setEnabled(False)
        else:
            has_comp = self._compare_result is not None
            self.btn_open_orig.setEnabled(
                has_comp or self._dual_result_path is not None
            )
            self.btn_open_fake.setEnabled(
                has_comp and self._compare_mode in ("faceswap", "copymove")
            )
            self.btn_save_plate.setEnabled(
                has_comp and self._compare_mode in ("faceswap", "copymove")
            )

    def _show_error(self, msg: str) -> None:
        self.lbl_err.setText(redact_paths_in_message(msg))
        self.lbl_err.show()

    def _start_worker(
        self,
        op: str,
        task: Callable[[Callable[[int, str], None], threading.Event], object],
    ) -> None:
        if self._worker is not None or self._closed:
            return
        self.lbl_err.hide()
        worker = _StudioWorker(op, task)
        self._worker = worker
        worker.signals.progress.connect(self._on_worker_progress)
        worker.signals.completed.connect(self._on_worker_done)
        self._set_busy(True)
        QThreadPool.globalInstance().start(worker)

    @Slot(int, str)
    def _on_worker_progress(self, pct: int, msg: str) -> None:
        if self._closed:
            return
        self.progress.setValue(pct)
        self.lbl_compare_status.setText(msg)

    def _track_temp_path(self, path: Path) -> None:
        with self._temp_lock:
            self._temp_paths.add(path)

    def _cleanup_unselected_temp_paths(self) -> None:
        keep = self.selected_path.resolve() if self.selected_path is not None else None
        with self._temp_lock:
            paths = list(self._temp_paths)
            self._temp_paths.clear()
        for p in paths:
            try:
                if keep is not None and p.resolve() == keep:
                    continue
                if p.is_file():
                    p.unlink()
            except OSError:
                continue

    def refresh_cameras(self) -> None:
        self.stop_live_preview()
        self.lbl_telemetry.setText("Đang dò các cổng camera (index 0..3)…")
        self._start_worker(
            "probe", lambda _p, _c: probe_camera_details(max_index=4, warmup_frames=4)
        )

    def run_burst_multi_camera_control(self) -> None:
        """Burst N khung trên MỌI camera đang mở: gắn Deepfake từng khung rồi dò lại."""
        if self._worker is not None or self._closed:
            return
        prepared = self._get_prepared_donor()
        if prepared is None:
            self._show_error("Chưa chọn ảnh khuôn mặt nguồn hợp lệ để ghép Deepfake.")
            return
        self.stop_live_preview()
        frame_count = int(self.spin_burst_frames.value())
        engine = str(self.cmb_burst_engine.currentData() or "poisson")
        if engine == "neural":
            from imageguard.evaluation.neural_swap import neural_swap_error

            issue = neural_swap_error()
            if issue is not None:
                self._show_error(
                    f"Engine neural chưa sẵn sàng ({issue}) — chạy "
                    "scripts/download_neural_swap.py rồi thử lại."
                )
                return
        self.progress.setValue(3)
        self.lbl_compare_status.setText("Đang dò camera khả dụng…")
        source_bgr = prepared.bgr
        source_label = prepared.label or "donor"

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            from imageguard.evaluation.camera_deepfake_demo import (
                run_multi_camera_deepfake_control,
            )
            from imageguard.ingest.camera import probe_camera_indices

            devices = probe_camera_indices(max_index=4)
            if not devices:
                devices = [self._current_camera_index()]
            emit_prog(
                4,
                strings.LIVE_DEMO_BURST_RUNNING.format(
                    devices=", ".join(f"dev {i}" for i in devices),
                ),
            )
            return run_multi_camera_deepfake_control(
                devices,
                source_bgr,
                data_root() / "camera_demo",
                frame_count=frame_count,
                frame_interval_s=0.5,
                warmup_frames=3,
                methods=[
                    "deepfake_physics",
                    "deepfake",
                    "deepfake_ml",
                    "deepfake_screen",
                ],
                engine=engine,
                source_face_label=source_label,
                progress_cb=lambda frac, stage: (
                    None
                    if cancel_ev.is_set()
                    else emit_prog(max(5, int(frac * 99)), stage)
                ),
                cancel=cancel_ev,
            )

        self._start_worker("burst", _task)

    def run_closed_loop_comparison(self, frame_bgr: np.ndarray | None = None) -> None:
        if self._worker is not None or self._closed:
            return
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not Path(donor_str).is_file():
            self._show_error("Chưa chọn ảnh khuôn mặt nguồn hợp lệ để ghép Deepfake.")
            return
        source_path = Path(donor_str)
        blend_mode, smooth_skin = self.cmb_blend.currentData()
        engine = self._selected_engine()
        cam_idx = self._current_camera_index()

        # Lấy frame hiện tại nếu camera đang mở, rồi nhả camera trước khi chạy ONNX.
        seed_frame = (
            frame_bgr.copy()
            if frame_bgr is not None
            else (
                self._last_raw_frame.copy()
                if self._live_timer.isActive() and self._last_raw_frame is not None
                else None
            )
        )
        self.stop_live_preview()
        self.progress.setValue(5)
        self.lbl_compare_status.setText("Đang chuẩn bị đối chứng khép kín…")

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            emit_prog(15, "Bước 1/4 — Thu khung hình gốc từ Camera…")
            if seed_frame is not None:
                orig_bgr = seed_frame
            elif self._capture_fn is not None:
                orig_bgr = self._capture_fn(cam_idx)
            else:
                orig_bgr = _read_frame_from_device(cam_idx, warmup_frames=4)

            self._out_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".png", orig_bgr)
            if not ok:
                raise RuntimeError("Không mã hóa được ảnh gốc PNG.")
            orig_path = self._out_dir / f"demo_live_orig_{secrets.token_hex(4)}.png"
            orig_path.write_bytes(enc.tobytes())
            self._track_temp_path(orig_path)

            if engine == "neural":
                from imageguard.evaluation.neural_swap import gfpgan_available

                emit_prog(
                    35,
                    "Bước 2/4 — Tổng hợp gắn khuôn mặt Deepfake Neural 512px (Full-Face)…",
                )
                swapper, prepared = self._get_neural_swapper_and_source(source_path)
                fake_bgr, meta = swapper.swap(
                    orig_bgr, prepared, enhance=gfpgan_available()
                )
                ok_f, enc_f = cv2.imencode(".png", fake_bgr)
                if not ok_f:
                    raise RuntimeError("Không mã hóa được ảnh Face-Swap Neural PNG.")
                fake_path = self._out_dir / f"demo_faceswap_{secrets.token_hex(4)}.png"
                fake_path.write_bytes(enc_f.tobytes())
                self._track_temp_path(fake_path)
            else:
                emit_prog(35, "Bước 2/4 — Tổng hợp gắn khuôn mặt Deepfake (Face-Swap)…")
                fake_path, meta = synthesize_face_swap_file(
                    orig_path,
                    source_path,
                    self._out_dir,
                    blend_mode=blend_mode,
                    smooth_skin=smooth_skin,
                    preserve_glasses=True,
                )
                self._track_temp_path(fake_path)
                fake_raw = np.fromfile(str(fake_path), dtype=np.uint8)
                fake_bgr = cv2.imdecode(fake_raw, cv2.IMREAD_COLOR)
                if fake_bgr is None:
                    raise RuntimeError("Không đọc lại được ảnh Face-Swap vừa tạo.")

            emit_prog(55, "Bước 3/4 — Kiểm chứng 4 bộ dò Deepfake trên ảnh gốc…")
            orig_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=orig_path,
                    methods=list(_DEMO_COMPARE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(orig_report, ErrorResult):
                raise RuntimeError(f"{orig_report.code.value}: {orig_report.message}")  # noqa: TRY004

            emit_prog(
                80, "Bước 4/4 — Kiểm chứng 4 bộ dò Deepfake trên ảnh sau gắn mặt…"
            )
            fake_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=fake_path,
                    methods=list(_DEMO_COMPARE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(fake_report, ErrorResult):
                raise RuntimeError(f"{fake_report.code.value}: {fake_report.message}")  # noqa: TRY004

            emit_prog(
                100, "Hoàn tất đối chứng khép kín giữa ảnh gốc và ảnh gắn Deepfake."
            )
            return {
                "orig_path": orig_path,
                "orig_bgr": orig_bgr,
                "orig_report": orig_report,
                "fake_path": fake_path,
                "fake_bgr": fake_bgr,
                "fake_report": fake_report,
                "swap_meta": meta,
            }

        self._start_worker("compare", _task)

    def run_dual_camera_capture(self) -> None:
        if self._worker is not None or self._closed:
            return
        self.stop_live_preview()
        usb_idx = self._current_camera_index()
        if usb_idx == 0:
            usb_idx = 1
        self.progress.setValue(10)
        self.lbl_compare_status.setText(
            f"Đang chụp đồng bộ 2 camera (Webcam 0 + Camera {usb_idx})…"
        )

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            from imageguard.forensics.ml.multi_camera_forensics import (
                analyze_dual_camera_pair,
            )

            emit_prog(35, f"Đang thu khung hình đồng bộ Webcam 0 và Camera {usb_idx}…")
            dual_path = capture_dual_device_frames(0, usb_idx, out_dir=self._out_dir)
            self._track_temp_path(dual_path)
            raw = dual_path.read_bytes()
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("Không giải mã được ảnh Dual-Camera.")
            split_x = bgr.shape[1] // 2
            with Image.open(BytesIO(raw)) as im:
                _layout, parsed_split = _capture_layout(
                    im.info, im.size, im.getexif().get(274, 1)
                )
                if isinstance(parsed_split, int) and 0 < parsed_split < bgr.shape[1]:
                    split_x = parsed_split
            diag = analyze_camera_frame_ipkit(bgr, is_dual=True, split_x=split_x)
            emit_prog(
                70,
                "Đang đối chiếu danh tính chéo ArcFace & Physics CFA/SRM giữa 2 cảm biến…",
            )
            left_bgr = bgr[:, :split_x]
            right_bgr = bgr[:, split_x:]
            multicam = analyze_dual_camera_pair(
                left_bgr,
                right_bgr,
                self._demo_svc.cfg,
                cancel_ev,
                left_label="Camera 0",
                right_label=f"Camera {usb_idx}",
            )
            emit_prog(100, "Đã chụp & đối chiếu xong 2 Camera.")
            return {
                "path": dual_path,
                "bgr": bgr,
                "left_bgr": left_bgr,
                "right_bgr": right_bgr,
                "diag": diag,
                "multicam": multicam,
            }

        self._start_worker("dual", _task)

    def run_screen_recapture_check(self, frame_bgr: np.ndarray | None = None) -> None:
        """Chụp 1 khung qua Camera USB (chiếu vào màn hình) và chạy CoC Xception + 2D FFT."""
        if self._worker is not None or self._closed:
            return
        cam_idx = self._current_camera_index()
        seed_frame = (
            frame_bgr.copy()
            if frame_bgr is not None
            else (
                self._last_raw_frame.copy()
                if self._live_timer.isActive() and self._last_raw_frame is not None
                else None
            )
        )
        self.stop_live_preview()
        self.progress.setValue(10)
        self.lbl_compare_status.setText(
            "Đang chụp qua Camera USB để kiểm chứng quay lại màn hình…"
        )

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            emit_prog(25, "Bước 1/2 — Thu khung hình từ Camera USB…")
            if seed_frame is not None:
                orig_bgr = seed_frame
            elif self._capture_fn is not None:
                orig_bgr = self._capture_fn(cam_idx)
            else:
                orig_bgr = _read_frame_from_device(cam_idx, warmup_frames=4)

            self._out_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".png", orig_bgr)
            if not ok:
                raise RuntimeError("Không mã hóa được khung hình quay màn hình PNG.")
            cap_path = self._out_dir / f"demo_usb_screen_{secrets.token_hex(4)}.png"
            cap_path.write_bytes(enc.tobytes())
            self._track_temp_path(cap_path)

            emit_prog(60, "Bước 2/2 — Phân tích CoC Xception, 2D FFT & 6 trụ cột…")
            rep = self._demo_svc.analyze(
                AnalysisRequest(
                    path=cap_path, methods=list(_DEMO_SCREEN_METHODS), cancel=cancel_ev
                )
            )
            if isinstance(rep, ErrorResult):
                raise RuntimeError(f"{rep.code.value}: {rep.message}")  # noqa: TRY004
            emit_prog(100, "Hoàn tất kiểm chứng quay lại màn hình qua Camera USB.")
            return {
                "mode": "screen",
                "orig_path": cap_path,
                "orig_bgr": orig_bgr,
                "report": rep,
            }

        self._start_worker("screen", _task)

    def run_live_copymove_comparison(self, frame_bgr: np.ndarray | None = None) -> None:
        """Chụp 1 khung thật, tạo Copy-Move tự động và kiểm chứng SIFT/Block-DCT trước & sau."""
        if self._worker is not None or self._closed:
            return
        cam_idx = self._current_camera_index()
        seed_frame = (
            frame_bgr.copy()
            if frame_bgr is not None
            else (
                self._last_raw_frame.copy()
                if self._live_timer.isActive() and self._last_raw_frame is not None
                else None
            )
        )
        self.stop_live_preview()
        self.progress.setValue(5)
        self.lbl_compare_status.setText("Đang chuẩn bị đối chứng Copy-Move trực tiếp…")

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            emit_prog(15, "Bước 1/4 — Thu khung hình gốc từ Camera…")
            if seed_frame is not None:
                orig_bgr = seed_frame
            elif self._capture_fn is not None:
                orig_bgr = self._capture_fn(cam_idx)
            else:
                orig_bgr = _read_frame_from_device(cam_idx, warmup_frames=4)

            self._out_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".png", orig_bgr)
            if not ok:
                raise RuntimeError("Không mã hóa được ảnh gốc PNG.")
            orig_path = self._out_dir / f"demo_cm_orig_{secrets.token_hex(4)}.png"
            orig_path.write_bytes(enc.tobytes())
            self._track_temp_path(orig_path)

            emit_prog(35, "Bước 2/4 — Tự động nhân bản vùng Copy-Move trên ảnh…")
            fake_path, meta = synthesize_live_copymove_file(orig_path, self._out_dir)
            self._track_temp_path(fake_path)
            fake_raw = np.fromfile(str(fake_path), dtype=np.uint8)
            fake_bgr = cv2.imdecode(fake_raw, cv2.IMREAD_COLOR)
            if fake_bgr is None:
                raise RuntimeError("Không đọc lại được ảnh Copy-Move vừa tạo.")

            emit_prog(
                55, "Bước 3/4 — Chạy SIFT Keypoint / Block-DCT / ELA trên ảnh gốc…"
            )
            orig_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=orig_path,
                    methods=list(_DEMO_COPYMOVE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(orig_report, ErrorResult):
                raise RuntimeError(f"{orig_report.code.value}: {orig_report.message}")  # noqa: TRY004

            emit_prog(
                80,
                "Bước 4/4 — Chạy SIFT Keypoint / Block-DCT / ELA trên ảnh Copy-Move…",
            )
            fake_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=fake_path,
                    methods=list(_DEMO_COPYMOVE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(fake_report, ErrorResult):
                raise RuntimeError(f"{fake_report.code.value}: {fake_report.message}")  # noqa: TRY004

            emit_prog(100, "Hoàn tất đối chứng Copy-Move trực tiếp trên ảnh Camera.")
            return {
                "mode": "copymove",
                "orig_path": orig_path,
                "orig_bgr": orig_bgr,
                "orig_report": orig_report,
                "fake_path": fake_path,
                "fake_bgr": fake_bgr,
                "fake_report": fake_report,
                "cm_meta": meta,
            }

        self._start_worker("copymove", _task)

    @Slot(str, object, str)
    def _on_worker_done(self, op: str, value: object, error: str) -> None:
        worker = self._worker
        self._worker = None
        if self._closed:
            return
        self._set_busy(False)
        if worker is None or worker.cancelled.is_set():
            return
        if error:
            self._show_error(error)
            self.lbl_compare_status.setText("Tác vụ dừng do lỗi.")
            return

        if op == "probe" and isinstance(value, list):
            self._apply_probe_details(value)
        elif op in ("compare", "copymove") and isinstance(value, dict):
            self._compare_result = value
            self._compare_mode = "copymove" if op == "copymove" else "faceswap"
            self._dual_result_path = None
            self.btn_open_enhance.setVisible(False)
            self.btn_open_orig.setText(strings.LIVE_DEMO_OPEN_ORIG)
            self.btn_open_fake.setText(
                "Mở ảnh Copy-Move vào Phân tích"
                if self._compare_mode == "copymove"
                else strings.LIVE_DEMO_OPEN_FAKE
            )
            self._set_pixmap_fit(self.lbl_live, value["orig_bgr"], 500, 375)
            self._refresh_compare_views()
            self._set_busy(False)
        elif op == "screen" and isinstance(value, dict):
            self._compare_result = value
            self._compare_mode = "screen"
            self._dual_result_path = None
            self.btn_open_enhance.setVisible(False)
            self.btn_open_orig.setText("Mở ảnh Quay màn hình vào Phân tích")
            self._set_pixmap_fit(self.lbl_live, value["orig_bgr"], 500, 375)
            self._refresh_compare_views()
            self._set_busy(False)
        elif op == "dual" and isinstance(value, dict):
            self._dual_result_path = Path(value["path"])
            self._set_pixmap_fit(self.lbl_live, value["bgr"], 500, 375)
            self.lbl_telemetry.setText(str(value["diag"]))
            self.lbl_warning.hide()
            mc = value.get("multicam")
            if isinstance(mc, dict):
                cos_val = mc.get("cos_id")
                cos_txt = "—" if cos_val is None else f"{cos_val:.3f}".replace(".", ",")
                verdict_obj = mc.get("verdict")
                v_val = (
                    verdict_obj.value
                    if hasattr(verdict_obj, "value")
                    else str(verdict_obj)
                )
                v_txt = strings.VERDICT_LABEL.get(v_val, v_val)
                left_i, right_i = mc["left"], mc["right"]
                self.lbl_orig_head.setText(f"<b>{left_i['label']}</b>")
                self.lbl_fake_head.setText(f"<b>{right_i['label']}</b>")
                if "left_bgr" in value:
                    self._set_pixmap_fit(
                        self.lbl_orig_thumb, value["left_bgr"], 300, 225
                    )
                if "right_bgr" in value:
                    self._set_pixmap_fit(
                        self.lbl_fake_thumb, value["right_bgr"], 300, 225
                    )
                self.lbl_orig_verdict.setText(
                    strings.VERDICT_LABEL.get(
                        left_i["physics_verdict"], left_i["physics_verdict"]
                    )
                )
                self.lbl_fake_verdict.setText(
                    strings.VERDICT_LABEL.get(
                        right_i["physics_verdict"], right_i["physics_verdict"]
                    )
                )
                lp = (
                    "—"
                    if left_i["physics_score"] is None
                    else f"{left_i['physics_score']:.3f}".replace(".", ",")
                )
                lm = (
                    "—"
                    if left_i["ml_score"] is None
                    else f"{left_i['ml_score']:.3f}".replace(".", ",")
                )
                rp = (
                    "—"
                    if right_i["physics_score"] is None
                    else f"{right_i['physics_score']:.3f}".replace(".", ",")
                )
                rm = (
                    "—"
                    if right_i["ml_score"] is None
                    else f"{right_i['ml_score']:.3f}".replace(".", ",")
                )
                self.lbl_orig_scores.setText(
                    f"Physics CFA/SRM: {lp}<br>GenConViT ML: {lm}"
                )
                self.lbl_fake_scores.setText(
                    f"Physics CFA/SRM: {rp}<br>GenConViT ML: {rm}"
                )
                self.lbl_delta.setText(
                    f"<b>Đối chiếu Đa Camera:</b> {v_txt} · ArcFace Cosine = <b>{cos_txt}</b> · "
                    f"Nghi vấn cảm biến: <b>{mc.get('suspect_camera', 'none')}</b>"
                )
                self.lbl_delta.show()
            self.lbl_compare_status.setText(
                f"Đã chụp ảnh Dual-Camera ({self._dual_result_path.name}). "
                "Đã chấm đối chiếu ArcFace + CFA/SRM 2 cảm biến; có thể mở vào Phân tích."
            )
            self.btn_open_orig.setText("Mở ảnh Dual-Camera vào Phân tích")
            self.btn_open_enhance.setVisible(True)
            self._set_busy(False)
        elif op == "burst" and isinstance(value, dict):
            self._render_burst_control(value)

    def _render_burst_control(self, combined: dict[str, Any]) -> None:
        """Hiển thị kết quả burst đa camera: bảng từng thiết bị + cards."""
        legs_text: list[str] = []
        for dev in combined.get("devices", []):
            clean, fake = dev["legs"][0], dev["legs"][1]

            def _pct(leg: dict) -> str:
                return f"{100 * leg['suspicious_ratio']:.1f}%".replace(".", ",")

            legs_text.append(
                strings.LIVE_DEMO_BURST_LEG_FMT.format(
                    idx=dev["device_index"],
                    a=clean["suspicious_frames"],
                    na=clean["frames"],
                    pa=_pct(clean),
                    b=fake["suspicious_frames"],
                    nb=fake["frames"],
                    pb=_pct(fake),
                )
            )
        for fail in combined.get("failures", []):
            legs_text.append(f"dev {fail['device_index']}: lỗi — {fail['message']}")
        evidence = data_root() / "camera_demo"
        n_total = len(combined.get("devices", [])) + len(combined.get("failures", []))
        self.lbl_delta.setText(
            strings.LIVE_DEMO_BURST_DONE_FMT.format(
                ok=len(combined.get("devices", [])),
                n=n_total,
                evidence=str(evidence),
            )
            + "<br>"
            + strings.LIVE_DEMO_BURST_STATUS_FMT.format(
                legs=" · ".join(legs_text),
            )
        )
        self.lbl_delta.show()
        self.lbl_compare_status.setText(
            strings.LIVE_DEMO_BURST_STATUS_FMT.format(
                legs=" · ".join(legs_text),
            )
        )

        # Cards: khung gốc/ghép đầu tiên của camera đầu thành công.
        devices = combined.get("devices", [])
        if devices:
            dev_dir = evidence / f"dev{devices[0]['device_index']}"
            orig_png = dev_dir / "camera_orig_f00.png"
            fake_png = dev_dir / "camera_deepfake_f00.png"
            self.lbl_orig_head.setText(
                f"1. Khung gốc — dev {devices[0]['device_index']}"
            )
            self.lbl_fake_head.setText("2. Khung sau gắn Deepfake (burst)")
            if orig_png.is_file() and fake_png.is_file():
                raw_o = np.fromfile(str(orig_png), dtype=np.uint8)
                raw_f = np.fromfile(str(fake_png), dtype=np.uint8)
                bgr_o = cv2.imdecode(raw_o, cv2.IMREAD_COLOR)
                bgr_f = cv2.imdecode(raw_f, cv2.IMREAD_COLOR)
                if bgr_o is not None and bgr_f is not None:
                    self.lbl_orig_thumb.setPixmap(ndarray_to_qpixmap(bgr_o))
                    self.lbl_fake_thumb.setPixmap(ndarray_to_qpixmap(bgr_f))
                clean, fake = devices[0]["legs"]
                self.lbl_orig_verdict.setText(
                    f"{clean['suspicious_frames']}/{clean['frames']} khung nghi vấn"
                )
                self.lbl_fake_verdict.setText(
                    f"{fake['suspicious_frames']}/{fake['frames']} khung nghi vấn"
                )
                ml_clean = clean["mean_scores"].get("deepfake_ml")
                ml_fake = fake["mean_scores"].get("deepfake_ml")
                self.lbl_orig_scores.setText(
                    "GenConViT TB: "
                    + ("—" if ml_clean is None else f"{ml_clean:.3f}".replace(".", ","))
                )
                self.lbl_fake_scores.setText(
                    "GenConViT TB: "
                    + ("—" if ml_fake is None else f"{ml_fake:.3f}".replace(".", ","))
                )
        if not devices:
            self._show_error(
                "; ".join(f["message"] for f in combined.get("failures", []))
                or strings.LIVE_DEMO_BURST_NO_CAMERA,
            )

    def _apply_probe_details(self, infos: list) -> None:
        names = friendly_camera_names()
        prev_idx = self._current_camera_index()
        self.cmb_camera.blockSignals(True)
        self.cmb_camera.clear()
        summary_parts: list[str] = []
        active_indices: list[int] = []
        for info in infos:
            if not getattr(info, "opened", False):
                continue
            active_indices.append(info.index)
            label = format_camera_label(info.index, names)
            if info.has_signal:
                item_txt = (
                    f"{label} ({info.width}×{info.height}, Luma {info.mean_luma:.0f})"
                )
            else:
                item_txt = f"{label} (Chưa có tín hiệu sáng)"
            self.cmb_camera.addItem(item_txt, info.index)
            summary_parts.append(item_txt)
        if self.cmb_camera.count() == 0:
            self._populate_initial_cameras()
        else:
            pos = self.cmb_camera.findData(prev_idx)
            if pos >= 0:
                self.cmb_camera.setCurrentIndex(pos)
            elif len(active_indices) >= 1:
                self.cmb_camera.setCurrentIndex(0)
        self.cmb_camera.blockSignals(False)
        self.lbl_telemetry.setText(
            "Thiết bị phát hiện: "
            + (" | ".join(summary_parts) if summary_parts else "Không tìm thấy camera.")
        )

    def _refresh_compare_views(self) -> None:
        comp = self._compare_result
        if not comp:
            return
        mode = self._compare_mode
        if mode == "screen":
            orig_bgr: np.ndarray = comp["orig_bgr"]
            rep: ForensicReport = comp["report"]
            self.lbl_orig_head.setText("<b>1. Ảnh chụp qua Camera USB</b>")
            self.lbl_fake_head.setText(
                "<b>2. Phân tích Quay màn hình (CoC &amp; FFT)</b>"
            )
            self._set_pixmap_fit(self.lbl_orig_thumb, orig_bgr, 240, 170)

            right_vis = orig_bgr
            by_m = _method_map(rep)
            mask = _extract_primary_mask(rep, mode="faceswap")
            freq_res = by_m.get("frequency_analysis")
            if (
                self.chk_show_mask.isChecked()
                and mask is not None
                and mask.shape[:2] == orig_bgr.shape[:2]
            ):
                right_vis = overlay_mask(orig_bgr, mask, color=(0, 0, 255), alpha=0.40)
            elif freq_res is not None and freq_res.heatmap is not None:
                hm = render_heatmap(freq_res.heatmap)
                if hm.size > 0:
                    right_vis = hm
            self._set_pixmap_fit(self.lbl_fake_thumb, right_vis, 240, 170)

            vv = rep.overall_verdict.value
            vtxt = strings.VERDICT_LABEL.get(vv, vv)
            color = strings.VERDICT_COLOR.get(vv, "#374151")
            for v_lbl in (self.lbl_orig_verdict, self.lbl_fake_verdict):
                v_lbl.setText(vtxt)
                v_lbl.setStyleSheet(
                    f"border:1px solid {color}; color:{color}; background:#f8fafc; font-weight:bold; padding:4px;"
                )
            lines = _score_lines(rep, mode="screen")[1:]
            self.lbl_orig_scores.setText("\n".join(lines[:3]))
            self.lbl_fake_scores.setText("\n".join(lines[3:]))
            coc_sc = _fmt_score(by_m.get("deepfake_screen_coc"))
            ml_sc = _fmt_score(by_m.get("deepfake_ml"))
            fft_sc = _fmt_score(by_m.get("frequency_analysis"))
            self.lbl_delta.setText(
                f"Kiểm chứng Quay màn hình USB: CoC Xception = {coc_sc} · "
                f"GenConViT-ED = {ml_sc} · 2D FFT = {fft_sc} · Kết luận: {vtxt}"
            )
            self.lbl_delta.show()
            return

        orig_bgr = comp["orig_bgr"]
        fake_bgr: np.ndarray = comp["fake_bgr"]
        orig_report: ForensicReport = comp["orig_report"]
        fake_report: ForensicReport = comp["fake_report"]
        self.lbl_orig_head.setText("<b>1. Ảnh gốc từ Camera</b>")
        self.lbl_fake_head.setText(
            "<b>2. Ảnh sau nhân bản Copy-Move</b>"
            if mode == "copymove"
            else "<b>2. Ảnh sau gắn Deepfake</b>"
        )

        self._set_pixmap_fit(self.lbl_orig_thumb, orig_bgr, 240, 170)
        mask = _extract_primary_mask(fake_report, mode=mode)
        shown_fake = fake_bgr
        kp_res = (
            _method_map(fake_report).get("copy_move_keypoint")
            if mode == "copymove"
            else None
        )
        if (
            self.chk_show_mask.isChecked()
            and kp_res is not None
            and kp_res.evidence.get("pairs_image") is not None
        ):
            shown_fake = kp_res.evidence["pairs_image"]
        elif (
            self.chk_show_mask.isChecked()
            and mask is not None
            and mask.shape[:2] == fake_bgr.shape[:2]
        ):
            try:
                shown_fake = overlay_mask(fake_bgr, mask, color=(0, 0, 255), alpha=0.40)
            except ValueError:
                shown_fake = fake_bgr
        self._set_pixmap_fit(self.lbl_fake_thumb, shown_fake, 240, 170)

        for v_lbl, s_lbl, rep in (
            (self.lbl_orig_verdict, self.lbl_orig_scores, orig_report),
            (self.lbl_fake_verdict, self.lbl_fake_scores, fake_report),
        ):
            vv = rep.overall_verdict.value
            vtxt = strings.VERDICT_LABEL.get(vv, vv)
            color = strings.VERDICT_COLOR.get(vv, "#374151")
            v_lbl.setText(vtxt)
            v_lbl.setStyleSheet(
                f"border:1px solid {color}; color:{color}; background:#f8fafc; font-weight:bold; padding:4px;"
            )
            lines = _score_lines(rep, mode=mode)[1:]
            s_lbl.setText("\n".join(lines))

        v0 = strings.VERDICT_LABEL.get(
            orig_report.overall_verdict.value, orig_report.overall_verdict.value
        )
        v1 = strings.VERDICT_LABEL.get(
            fake_report.overall_verdict.value, fake_report.overall_verdict.value
        )
        if mode == "copymove":
            kp0 = _fmt_score(_method_map(orig_report).get("copy_move_keypoint"))
            kp1 = _fmt_score(_method_map(fake_report).get("copy_move_keypoint"))
            bl1 = _fmt_score(_method_map(fake_report).get("copy_move_block"))
            cm_meta = comp.get("cm_meta", {})
            self.lbl_delta.setText(
                f"Biến thiên Copy-Move: SIFT = {kp0} → {kp1} cặp · Block-DCT = {bl1} · "
                f"Ô ghép {cm_meta.get('patch_side', '?')} px (d={cm_meta.get('displacement', '?')} px) · "
                f"Trạng thái: {v0} → {v1}"
            )
            self.lbl_delta.show()
            return

        m_orig = _method_map(orig_report).get("deepfake_ensemble")
        m_fake = _method_map(fake_report).get("deepfake_ensemble")
        ml_fake = _method_map(fake_report).get("deepfake_ml")
        if m_orig and m_orig.score is not None and m_fake and m_fake.score is not None:
            delta = float(m_fake.score) - float(m_orig.score)
            area_frac = float(comp["swap_meta"].get("mask_area_frac", 0.0)) * 100.0
            ml_note = (
                f" · GenConViT-ED: {ml_fake.score:.4f}"
                if ml_fake is not None and ml_fake.score is not None
                else ""
            )
            self.lbl_delta.setText(
                f"Biến thiên Ensemble: {m_orig.score:.4f} → {m_fake.score:.4f} (Δ = {delta:+.4f}){ml_note} · "
                f"Vùng ghép mặt: {area_frac:.2f}% khung hình · Trạng thái: {v0} → {v1}"
            )
            self.lbl_delta.show()

    def _set_pixmap_fit(
        self, label: QLabel, bgr: np.ndarray, max_w: int, max_h: int
    ) -> None:
        pix = ndarray_to_qpixmap(bgr)
        if pix.isNull():
            return
        target_w = max(max_w, label.width() or max_w)
        target_h = max(max_h, label.height() or max_h)
        label.setPixmap(
            pix.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def _save_comparison_plate(self) -> None:
        comp = self._compare_result
        if not comp or self._compare_mode not in ("faceswap", "copymove"):
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            strings.LIVE_DEMO_SAVE_PLATE,
            f"demo_comparison_{secrets.token_hex(3)}.png",
            "PNG (*.png)",
        )
        if not save_path:
            return
        mode = self._compare_mode
        fake_report: ForensicReport = comp["fake_report"]
        mask = (
            _extract_primary_mask(fake_report, mode=mode)
            if self.chk_show_mask.isChecked()
            else None
        )
        title = (
            "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Copy-Move Camera)"
            if mode == "copymove"
            else "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Gắn Deepfake)"
        )
        plate = render_before_after_comparison_plate(
            comp["orig_bgr"],
            comp["fake_bgr"],
            _score_lines(comp["orig_report"], mode=mode),
            _score_lines(fake_report, mode=mode),
            swapped_mask=mask,
            title=title,
        )
        ok, buf = cv2.imencode(".png", plate)
        if not ok:
            self._show_error("Không mã hóa được tệp ảnh đối chứng PNG.")
            return
        try:
            Path(save_path).write_bytes(buf.tobytes())
        except OSError as exc:
            self._show_error(
                f"Không lưu được ảnh ghép đối chứng: {sanitize_exception_text(exc)}"
            )
            return
        self.lbl_compare_status.setText(
            f"Đã lưu ảnh ghép đối chứng: {Path(save_path).name}"
        )

    def _accept_orig(self) -> None:
        if self._dual_result_path is not None:
            self.selected_path = self._dual_result_path
            self.recommended_methods = list(CAMERA_AI_METHODS)
        elif self._compare_result is not None:
            self.selected_path = Path(self._compare_result["orig_path"])
            self.recommended_methods = (
                list(DEMO_COPYMOVE_METHODS)
                if self._compare_mode == "copymove"
                else list(CAMERA_AI_METHODS)
            )
        else:
            return
        self.send_to_enhance = False
        self.accept()

    def _accept_fake(self) -> None:
        if self._compare_result is None or "fake_path" not in self._compare_result:
            return
        self.selected_path = Path(self._compare_result["fake_path"])
        self.recommended_methods = (
            list(DEMO_COPYMOVE_METHODS)
            if self._compare_mode == "copymove"
            else list(CAMERA_AI_METHODS)
        )
        self.send_to_enhance = False
        self.accept()

    def _accept_dual_enhance(self) -> None:
        if self._dual_result_path is None:
            return
        self.selected_path = self._dual_result_path
        self.recommended_methods = []
        self.send_to_enhance = True
        self.accept()

    def done(self, result: int) -> None:
        self._closed = True
        self.stop_live_preview()
        if self._worker is not None:
            self._worker.cancelled.set()
        self._cleanup_unselected_temp_paths()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._closed = True
        self.stop_live_preview()
        if self._worker is not None:
            self._worker.cancelled.set()
        self._cleanup_unselected_temp_paths()
        super().closeEvent(event)
