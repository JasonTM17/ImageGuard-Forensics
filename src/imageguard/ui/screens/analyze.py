"""Analyze screen — open ảnh → chọn methods → run/cancel → results inline.

Layout: trái = canvas preview + overlay toggle; phải = controls (file,
metadata, methods, progress, verdict banner + method cards khi xong).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from imageguard.core.errors import ErrorResult
from imageguard.core.models import ForensicReport, ImageDocument
from imageguard.forensics.fusion import deepfake_screening_detail
from imageguard.forensics.localize.fusion_masks import fuse_masks
from imageguard.forensics.localize.heatmap import overlay_mask
from imageguard.ingest.session_reference import SessionReferenceStore
from imageguard.services.analysis_service import AnalysisRequest, AnalysisService
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import (
    redact_paths_in_message,
    sanitize_exception_text,
)
from imageguard.ui.method_presets import (
    ALL_ANALYZE_METHODS,
    CAMERA_AI_METHODS,
    DEEPFAKE_SCREENING_METHODS,
    AnalyzeDefaults,
)
from imageguard.ui.widgets.camera_dialog import CameraCaptureDialog
from imageguard.ui.widgets.colorbar import ProbabilityColorbar
from imageguard.ui.widgets.image_canvas import (
    ImageCanvas,
    heat_to_qpixmap,
    ndarray_to_qpixmap,
)
from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog
from imageguard.ui.widgets.sample_dialog import SampleGeneratorDialog
from imageguard.ui.widgets.verdict_panel import MethodCard, VerdictBanner
from imageguard.ui.workers import AnalysisWorker, make_pool

_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})


def _default_image_start_dir(current_path: Path | None = None) -> str:
    """Chọn thư mục mặc định chứa ảnh mẫu khi mở hộp thoại mở ảnh."""
    if current_path is not None and current_path.parent.is_dir():
        return str(current_path.parent.resolve())
    from imageguard.core.paths import data_root

    root = data_root()
    candidates = (
        root / "comofod_examples",
        root / "synth_eval",
        root / "deepfake_test_pack" / "fake",
        root / "coc_samples" / "fake",
        root / "fau_samples",
        root / "modelforge_audit_holdout_fixed",
        root / "demo_output" / "sources",
        root / "demo_samples",
    )
    for candidate in candidates:
        try:
            if candidate.is_dir() and any(
                entry.is_file() and entry.suffix.lower() in _IMAGE_SUFFIXES
                for entry in candidate.iterdir()
            ):
                return str(candidate.resolve())
        except OSError:
            continue
    return ""


class _ProbeSignals(QObject):
    finished = Signal(int, object)  # (gen, error_or_none)


class _IntegrityProbeWorker(QRunnable):
    """Kiểm tra SHA-256 model lạnh ở thread nền; không chạm QWidget."""

    def __init__(
        self,
        gen: int,
        probe_fn: Callable[[], str | None],
        cancel: threading.Event,
    ) -> None:
        super().__init__()
        self._gen = gen
        self._probe_fn = probe_fn
        self._cancel = cancel
        self.signals = _ProbeSignals()

    def run(self) -> None:
        if self._cancel.is_set():
            return
        try:
            err = self._probe_fn()
        except Exception as exc:  # noqa: BLE001 - worker boundary
            err = type(exc).__name__
        if not self._cancel.is_set():
            self.signals.finished.emit(self._gen, err)


class AnalyzeScreen(QWidget):
    send_to_enhance = Signal(Path)
    analysis_requested = Signal()

    def __init__(self, service: AnalysisService, parent=None) -> None:
        super().__init__(parent)
        self._svc = service
        self._pool = make_pool()
        self._worker: AnalysisWorker | None = None
        self._cancel_event: threading.Event | None = None
        self._probe_gen: int = 0
        self._probe_cancel: threading.Event | None = None
        self._closed: bool = False
        self._path: Path | None = None
        self._report: ForensicReport | None = None
        self._doc = None
        self._ref_store = SessionReferenceStore()
        self._deepfake_model_path: Path | None = None
        self._deepfake_model_sha256: str | None = None
        self._automatic_deepfake_checks: set[QCheckBox] = set()
        self._saved_defaults = AnalyzeDefaults()
        self._apply_defaults_when_idle = False
        self._video_deepfake_dlg: QDialog | None = None
        self._meeting_guard_dlg: QDialog | None = None
        self._live_demo_dlg: LiveDemoStudioDialog | None = None
        self.can_open_enhance: Callable[[], bool] = lambda: True
        self._build()

    def _build(self) -> None:
        split = QSplitter(self)
        lay = QVBoxLayout(self)
        lay.addWidget(split)

        self.canvas = ImageCanvas()
        self.canvas.image_dropped.connect(self.load_path)
        split.addWidget(self.canvas)

        right = QWidget()
        rl = QVBoxLayout(right)
        file_row = QHBoxLayout()
        self.btn_open = QPushButton(strings.BTN_OPEN)
        apply_a11y(self.btn_open, strings.A11Y_ANALYZE_OPEN)
        self.btn_open.clicked.connect(self._pick_file)
        self.btn_open_sample = QPushButton(strings.BTN_OPEN_SAMPLE)
        apply_a11y(self.btn_open_sample, strings.BTN_OPEN_SAMPLE)
        self.btn_open_sample.clicked.connect(self._open_quick_sample)
        file_row.addWidget(self.btn_open, 1)
        file_row.addWidget(self.btn_open_sample, 1)
        rl.addLayout(file_row)

        capture_row = QHBoxLayout()
        self.btn_camera = QPushButton(strings.CAMERA_BTN_OPEN)
        self.btn_camera.setToolTip("Phím tắt: Ctrl+Shift+C")
        apply_a11y(self.btn_camera, strings.A11Y_CAMERA_OPEN)
        self.btn_camera.clicked.connect(self._capture_camera)
        self.btn_video = QPushButton(strings.BTN_VIDEO_SCAN)
        apply_a11y(self.btn_video, strings.A11Y_VIDEO_SCAN)
        self.btn_video.clicked.connect(self._open_video_scan)
        capture_row.addWidget(self.btn_camera, 1)
        capture_row.addWidget(self.btn_video, 1)
        rl.addLayout(capture_row)

        demo_row = QHBoxLayout()
        self.btn_demo_sample = QPushButton(strings.BTN_DEMO_SAMPLE)
        apply_a11y(self.btn_demo_sample, strings.A11Y_DEMO_SAMPLE)
        self.btn_demo_sample.clicked.connect(self._open_demo_sample)
        self.btn_live_demo = QPushButton(strings.BTN_LIVE_DEMO)
        self.btn_live_demo.setToolTip("Phím tắt: Ctrl+Shift+D")
        apply_a11y(self.btn_live_demo, strings.A11Y_LIVE_DEMO)
        self.btn_live_demo.clicked.connect(self._open_live_demo)
        demo_row.addWidget(self.btn_demo_sample, 1)
        demo_row.addWidget(self.btn_live_demo, 1)
        self.btn_batch_folder = QPushButton(strings.BTN_BATCH_FOLDER)
        apply_a11y(self.btn_batch_folder, strings.A11Y_BATCH_FOLDER)
        self.btn_batch_folder.clicked.connect(self._open_batch_folder)
        demo_row.addWidget(self.btn_batch_folder, 1)
        rl.addLayout(demo_row)

        meeting_row = QHBoxLayout()
        self.btn_meeting_guard = QPushButton(strings.BTN_MEETING_GUARD)
        self.btn_meeting_guard.setToolTip("Phím tắt: Ctrl+Shift+M")
        apply_a11y(self.btn_meeting_guard, strings.A11Y_MEETING_GUARD)
        self.btn_meeting_guard.clicked.connect(self._open_meeting_guard)
        meeting_row.addWidget(self.btn_meeting_guard, 1)
        rl.addLayout(meeting_row)

        ref_row = QHBoxLayout()
        self.btn_set_ref = QPushButton(strings.ANALYZE_BTN_SET_REFERENCE)
        apply_a11y(self.btn_set_ref, strings.ANALYZE_BTN_SET_REFERENCE)
        self.btn_set_ref.setToolTip(strings.ANALYZE_CAMERA_NEXT_STEP)
        self.btn_set_ref.clicked.connect(self._set_reference)
        self.btn_clear_ref = QPushButton(strings.ANALYZE_BTN_CLEAR_REFERENCE)
        apply_a11y(self.btn_clear_ref, strings.ANALYZE_BTN_CLEAR_REFERENCE)
        self.btn_clear_ref.clicked.connect(self._clear_reference)
        ref_row.addWidget(self.btn_set_ref, 1)
        ref_row.addWidget(self.btn_clear_ref, 1)
        rl.addLayout(ref_row)
        self.lbl_ref = QLabel("")
        self.lbl_ref.setWordWrap(True)
        rl.addWidget(self.lbl_ref)

        self.btn_open.setToolTip(strings.FMT_HINT)
        self.lbl_file = QLabel()
        self.lbl_file.hide()
        self.lbl_file.setWordWrap(True)
        rl.addWidget(self.lbl_file)
        self.lbl_meta = QLabel("")
        self.lbl_meta.setWordWrap(True)
        rl.addWidget(self.lbl_meta)

        methods_box = QGroupBox(strings.LBL_METHODS)
        self.methods_box = methods_box
        methods_outer = QVBoxLayout(methods_box)
        preset_row = QHBoxLayout()
        self.btn_preset_default = QPushButton(strings.BTN_PRESET_DEFAULT)
        self.btn_preset_camera = QPushButton(strings.BTN_PRESET_CAMERA)
        self.btn_preset_all = QPushButton(strings.BTN_PRESET_ALL)
        self.btn_preset_default.clicked.connect(self._apply_saved_defaults)
        self.btn_preset_camera.clicked.connect(
            lambda: self._apply_method_preset(list(CAMERA_AI_METHODS))
        )
        self.btn_preset_all.clicked.connect(
            lambda: self._apply_method_preset(list(ALL_ANALYZE_METHODS))
        )
        preset_row.addWidget(self.btn_preset_default)
        preset_row.addWidget(self.btn_preset_camera)
        preset_row.addWidget(self.btn_preset_all)
        methods_outer.addLayout(preset_row)

        methods_grid = QGridLayout()
        self.chk_kp = QCheckBox(strings.METHOD_LABEL["copy_move_keypoint"])
        self.chk_kp.setChecked(True)
        self.chk_bl = QCheckBox(strings.METHOD_LABEL["copy_move_block"])
        self.chk_bl.setChecked(True)
        self.chk_ela = QCheckBox(strings.METHOD_LABEL["ela"])
        self.chk_ela.setChecked(True)
        self.chk_noise = QCheckBox(strings.METHOD_LABEL["noise_inconsistency"])
        self.chk_nloc = QCheckBox(strings.METHOD_LABEL["noise_local"])
        self.chk_freq = QCheckBox(strings.METHOD_LABEL["frequency_analysis"])
        self.chk_spl = QCheckBox(strings.METHOD_LABEL["splicing_cues"])
        self.chk_trufor = QCheckBox(strings.METHOD_LABEL["splicing_trufor"])
        self.chk_trufor.setChecked(False)
        self.chk_df = QCheckBox(strings.METHOD_LABEL["deepfake_cues"])
        self.chk_df.setChecked(False)
        self.chk_dfphys = QCheckBox(strings.METHOD_LABEL["deepfake_physics"])
        self.chk_dfphys.setChecked(False)
        self.chk_dfml = QCheckBox(strings.METHOD_LABEL["deepfake_ml"])
        self.chk_dfml.setChecked(False)
        self.chk_dfscreen = QCheckBox(strings.METHOD_LABEL["deepfake_screen_coc"])
        self.chk_dfscreen.setChecked(False)
        self.chk_dfmc = QCheckBox(strings.METHOD_LABEL["deepfake_multicam"])
        self.chk_dfmc.setChecked(False)
        self.chk_dfens = QCheckBox(strings.METHOD_LABEL["deepfake_ensemble"])
        self.chk_dfens.setChecked(False)
        self.chk_dfsbi = QCheckBox(strings.METHOD_LABEL["deepfake_sbi"])
        self.chk_dfsbi.setChecked(False)
        self.chk_dfeffort = QCheckBox(strings.METHOD_LABEL["deepfake_effort"])
        self.chk_dfeffort.setChecked(False)
        self.chk_aigen = QCheckBox(strings.METHOD_LABEL["aigen_cues"])
        self.chk_aigen.setChecked(False)
        self._deepfake_screening_checks = {
            "deepfake_physics": self.chk_dfphys,
            "deepfake_ml": self.chk_dfml,
            "deepfake_screen": self.chk_dfscreen,
            "deepfake_ensemble": self.chk_dfens,
            "deepfake_effort": self.chk_dfeffort,
        }
        for check in (
            *self._deepfake_screening_checks.values(),
            self.chk_dfmc,
        ):
            check.toggled.connect(
                lambda _checked, check=check: self._automatic_deepfake_checks.discard(
                    check
                )
            )
        method_checks = (
            ("copy_move_keypoint", self.chk_kp),
            ("copy_move_block", self.chk_bl),
            ("ela", self.chk_ela),
            ("noise_inconsistency", self.chk_noise),
            ("noise_local", self.chk_nloc),
            ("frequency_analysis", self.chk_freq),
            ("splicing_cues", self.chk_spl),
            ("splicing_trufor", self.chk_trufor),
            ("deepfake_cues", self.chk_df),
            ("deepfake_physics", self.chk_dfphys),
            ("deepfake_ml", self.chk_dfml),
            ("deepfake_screen_coc", self.chk_dfscreen),
            ("deepfake_multicam", self.chk_dfmc),
            ("deepfake_ensemble", self.chk_dfens),
            ("deepfake_sbi", self.chk_dfsbi),
            ("deepfake_effort", self.chk_dfeffort),
            ("aigen_cues", self.chk_aigen),
        )
        for i, (method_key, c) in enumerate(method_checks):
            label = strings.METHOD_LABEL[method_key]
            a11y_name = strings.FMT_A11Y_ANALYZE_METHOD.format(
                group=strings.A11Y_ANALYZE_METHODS,
                label=label,
            )
            description = strings.METHOD_HELP[method_key]
            c.setToolTip(description)
            apply_a11y(c, a11y_name, description)
            methods_grid.addWidget(c, i, 0)
        methods_outer.addLayout(methods_grid)
        model_row = QHBoxLayout()
        self.btn_deepfake_model = QPushButton(strings.BTN_DEEPFAKE_MODEL)
        self.btn_deepfake_model_clear = QPushButton(strings.BTN_DEEPFAKE_MODEL_CLEAR)
        self.btn_deepfake_model.setToolTip(strings.HELP_DEEPFAKE_MODEL)
        self.btn_deepfake_model_clear.setToolTip(strings.HELP_DEEPFAKE_MODEL_CLEAR)
        apply_a11y(
            self.btn_deepfake_model, strings.BTN_DEEPFAKE_MODEL, strings.HELP_DEEPFAKE_MODEL,
        )
        apply_a11y(
            self.btn_deepfake_model_clear,
            strings.BTN_DEEPFAKE_MODEL_CLEAR,
            strings.HELP_DEEPFAKE_MODEL_CLEAR,
        )
        self.btn_deepfake_model.clicked.connect(self._pick_deepfake_model)
        self.btn_deepfake_model_clear.clicked.connect(self._clear_deepfake_model)
        self.btn_deepfake_model_clear.setEnabled(False)
        model_row.addWidget(self.btn_deepfake_model)
        model_row.addWidget(self.btn_deepfake_model_clear)
        methods_outer.addLayout(model_row)
        self.lbl_deepfake_model = QLabel(strings.DEEPFAKE_MODEL_DEFAULT)
        self.lbl_deepfake_model.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_deepfake_model.setWordWrap(True)
        self.lbl_deepfake_model.hide()
        methods_outer.addWidget(self.lbl_deepfake_model)
        self.chk_corroborated_fusion = QCheckBox(strings.CHK_CORROBORATED_FUSION)
        self.chk_corroborated_fusion.setChecked(False)
        self.chk_corroborated_fusion.setToolTip(strings.HELP_CORROBORATED_FUSION)
        apply_a11y(
            self.chk_corroborated_fusion,
            strings.CHK_CORROBORATED_FUSION,
            strings.HELP_CORROBORATED_FUSION,
        )
        methods_outer.addWidget(self.chk_corroborated_fusion)
        rl.addWidget(methods_box)

        self.btn_run = QPushButton(strings.BTN_RUN)
        self.btn_run.setToolTip("Phím tắt: F5")
        apply_a11y(self.btn_run, strings.A11Y_ANALYZE_RUN)
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self._run)
        self.btn_cancel = QPushButton(strings.BTN_CANCEL)
        apply_a11y(self.btn_cancel, strings.A11Y_ANALYZE_CANCEL)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        rl.addWidget(self.btn_run)
        rl.addWidget(self.btn_cancel)
        self.progress = QProgressBar()
        apply_a11y(self.progress, strings.A11Y_ANALYZE_PROGRESS)
        self.progress.setRange(0, 100)
        rl.addWidget(self.progress)
        self.lbl_err = QLabel("")
        self.lbl_err.setStyleSheet("color:#b91c1c;")
        self.lbl_err.setWordWrap(True)
        rl.addWidget(self.lbl_err)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#4b5563;")
        rl.addWidget(self.lbl_status)

        self.banner = VerdictBanner()
        self.banner.hide()
        rl.addWidget(self.banner)
        self.overlay_box = QComboBox()
        apply_a11y(self.overlay_box, strings.A11Y_ANALYZE_OVERLAY)
        self.overlay_box.addItem(strings.OVERLAY_NONE, None)
        self.overlay_box.currentIndexChanged.connect(self._apply_overlay)
        self.overlay_box.hide()
        rl.addWidget(self.overlay_box)
        self.split_row = QWidget()
        split_lay = QHBoxLayout(self.split_row)
        split_lay.setContentsMargins(0, 0, 0, 0)
        split_lay.addWidget(QLabel(strings.LBL_OVERLAY_SPLIT))
        self.sld_split = QSlider(Qt.Orientation.Horizontal)
        self.sld_split.setRange(0, 100)
        self.sld_split.setValue(100)
        self.sld_split.valueChanged.connect(lambda v: self.canvas.set_overlay_split(v / 100.0))
        split_lay.addWidget(self.sld_split, 1)
        self.split_row.hide()
        rl.addWidget(self.split_row)
        self.trufor_colorbar = ProbabilityColorbar()
        self.trufor_colorbar.hide()
        rl.addWidget(self.trufor_colorbar)
        export_row = QHBoxLayout()
        self.btn_export = QPushButton(strings.BTN_EXPORT_REPORT)
        apply_a11y(self.btn_export, strings.A11Y_ANALYZE_EXPORT)
        self.btn_export.clicked.connect(self._export_report)
        self.btn_export.hide()
        self.btn_export_json = QPushButton(strings.BTN_EXPORT_JSON)
        apply_a11y(self.btn_export_json, strings.A11Y_EXPORT_JSON)
        self.btn_export_json.clicked.connect(self._export_json)
        self.btn_export_json.hide()
        export_row.addWidget(self.btn_export, 1)
        export_row.addWidget(self.btn_export_json, 1)
        rl.addLayout(export_row)

        self.btn_send_enhance = QPushButton(strings.BTN_SEND_TO_ENHANCE)
        self.btn_send_enhance.setEnabled(False)
        self.btn_send_enhance.clicked.connect(self._emit_send_to_enhance)
        rl.addWidget(self.btn_send_enhance)

        self.cards_area = QScrollArea()
        apply_a11y(self.cards_area, strings.A11Y_ANALYZE_CARDS)
        self.cards_area.setMinimumHeight(220)
        self.cards_area.setWidgetResizable(True)
        self.cards_inner = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_inner)
        self.cards_area.setWidget(self.cards_inner)
        rl.addWidget(self.cards_area, 1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setWidget(right)
        split.addWidget(right_scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([720, 480])

        self._refresh_ref_status()
        self.setAcceptDrops(True)
        self._init_shortcuts()

    def _init_shortcuts(self) -> None:
        self._sc_run = QShortcut(QKeySequence("F5"), self)
        self._sc_run.activated.connect(
            lambda: self._run() if self.btn_run.isEnabled() else None
        )
        self._sc_live_demo = QShortcut(QKeySequence("Ctrl+Shift+D"), self)
        self._sc_live_demo.activated.connect(
            lambda: self._open_live_demo() if self.btn_live_demo.isEnabled() else None
        )
        self._sc_meeting_guard = QShortcut(QKeySequence("Ctrl+Shift+M"), self)
        self._sc_meeting_guard.activated.connect(
            lambda: (
                self._open_meeting_guard()
                if self.btn_meeting_guard.isEnabled()
                else None
            )
        )
        self._sc_camera = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self._sc_camera.activated.connect(
            lambda: self._capture_camera() if self.btn_camera.isEnabled() else None
        )

    # --- session reference ---
    def _refresh_ref_status(self) -> None:
        has_ref = self._ref_store.get_reference() is not None
        single_layout = self._doc is None or self._doc.capture_layout == "single"
        if not single_layout:
            self.lbl_ref.setText(strings.ANALYZE_REFERENCE_DUAL_UNSUPPORTED)
        else:
            self.lbl_ref.setText(strings.ANALYZE_REFERENCE_READY if has_ref else "")
        self.lbl_ref.setVisible(not single_layout or has_ref)
        idle = self._worker is None
        self.btn_set_ref.setEnabled(idle and self._path is not None and single_layout)
        self.btn_clear_ref.setEnabled(idle and has_ref)

    def _set_reference(self) -> None:
        if self._worker is not None or self._path is None:
            return
        if self._doc is not None and self._doc.capture_layout != "single":
            self._refresh_ref_status()
            return
        try:
            self._ref_store.set_reference(self._path)
        except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi ẩn path, không crash
            self.lbl_err.setText(
                f"{strings.MSG_EXCEPTION_PATH_REDACTED} ({type(e).__name__})"
            )
        self._refresh_ref_status()

    def _clear_reference(self) -> None:
        if self._worker is not None:
            return
        try:
            self._ref_store.clear()
        except Exception as e:  # noqa: BLE001
            self.lbl_err.setText(
                f"{strings.MSG_EXCEPTION_PATH_REDACTED} ({type(e).__name__})"
            )
        self._refresh_ref_status()

    def _show_busy_open(self) -> None:
        self.lbl_status.setText(strings.MSG_BUSY_CANNOT_OPEN)

    def _pick_deepfake_model(self) -> None:
        if self._worker is not None:
            return
        selected, _ = QFileDialog.getOpenFileName(
            self, strings.BTN_DEEPFAKE_MODEL, "", "ImageGuard DIP model (*.json)"
        )
        if not selected:
            return
        from imageguard.forensics.auxiliary.deepfake_model import (
            config_digest,
            load_model,
        )

        path = Path(selected)
        try:
            model = load_model(
                path, expected_config_sha256=config_digest(self._svc.cfg.raw)
            )
        except (OSError, ValueError) as error:
            self.lbl_err.setText(
                strings.DEEPFAKE_MODEL_LOAD_ERROR.format(
                    reason=redact_paths_in_message(str(error))
                )
            )
            return
        self._deepfake_model_path = path
        self._deepfake_model_sha256 = model["model_sha256"]
        self.lbl_deepfake_model.setText(
            strings.DEEPFAKE_MODEL_SELECTED.format(name=path.name)
        )
        self.lbl_deepfake_model.show()
        self.btn_deepfake_model_clear.setEnabled(True)
        self.chk_df.setChecked(True)
        self.lbl_err.setText("")
        self._clear_results()

    def _clear_deepfake_model(self) -> None:
        if self._worker is not None:
            return
        self._deepfake_model_path = None
        self._deepfake_model_sha256 = None
        self.lbl_deepfake_model.setText(strings.DEEPFAKE_MODEL_DEFAULT)
        self.lbl_deepfake_model.hide()
        self.btn_deepfake_model_clear.setEnabled(False)
        self._clear_results()

    # --- file ---
    def _pick_file(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return  # không mở file mới khi analysis đang chạy
        f, _ = QFileDialog.getOpenFileName(
            self,
            strings.BTN_OPEN,
            _default_image_start_dir(self._path),
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)",
        )
        if f:
            self.load_path(Path(f))

    def _capture_camera(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return
        dlg = CameraCaptureDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.captured_path is not None:
            # Camera frames run the Camera/AI screening set (includes ML detectors).
            self._apply_method_preset(list(CAMERA_AI_METHODS))
            self.load_path(dlg.captured_path)

    def _open_demo_sample(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return
        dlg = SampleGeneratorDialog(self, current_target_path=self._path)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.generated_path is not None:
            self.load_path(dlg.generated_path)
            if dlg.recommended_methods:
                self._apply_method_preset(dlg.recommended_methods)

    def _open_quick_sample(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return
        from imageguard.ui.widgets.sample_gallery import SampleGalleryDialog

        dlg = SampleGalleryDialog(self)
        accepted = dlg.exec() == QDialog.DialogCode.Accepted
        path, methods = dlg.selected_path, dlg.recommended_methods
        dlg.deleteLater()
        if accepted and path is not None:
            self.load_path(path)
            if self._path is not None:
                self._apply_method_preset(methods)

    def _open_live_demo(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return

        def create_studio() -> LiveDemoStudioDialog:
            dlg = LiveDemoStudioDialog(self._svc)
            dlg.can_send_image = lambda enhance: (
                not self._closed and self._worker is None
                and (not enhance or self.can_open_enhance())
            )
            dlg.accepted.connect(self._receive_studio_image)
            return dlg

        self._show_tool_window("_live_demo_dlg", create_studio)

    def _receive_studio_image(self) -> None:
        dlg = self._live_demo_dlg
        if dlg is None or dlg.selected_path is None or self._closed:
            return
        self.analysis_requested.emit()
        if self._worker is not None:
            self._show_busy_open()
            return
        self.load_path(dlg.selected_path)
        if self._path is None:
            return
        if dlg.send_to_enhance:
            self.send_to_enhance.emit(dlg.selected_path)
        elif dlg.recommended_methods:
            self._apply_method_preset(dlg.recommended_methods)

    def _show_tool_window(self, attr: str, factory: Callable[[], QDialog]) -> None:
        existing = getattr(self, attr, None)
        if existing is not None and not getattr(existing, "_closed", False):
            try:
                if existing.isMinimized():
                    existing.setWindowState(
                        existing.windowState() & ~Qt.WindowState.WindowMinimized
                    )
                existing.show()
                existing.raise_()
                existing.activateWindow()
                return
            except RuntimeError:
                setattr(self, attr, None)
        dlg = factory()
        dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        def _clear_ref(*_args) -> None:
            if getattr(self, attr, None) is dlg:
                setattr(self, attr, None)

        dlg.finished.connect(_clear_ref)
        dlg.destroyed.connect(_clear_ref)
        setattr(self, attr, dlg)
        dlg.show()

    def _open_video_scan(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return
        from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

        self._show_tool_window(
            "_video_deepfake_dlg", lambda: VideoDeepfakeDialog(self._svc.cfg)
        )

    def _open_meeting_guard(self) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return
        from imageguard.ui.widgets.meeting_guard_dialog import MeetingGuardDialog

        self._show_tool_window(
            "_meeting_guard_dlg", lambda: MeetingGuardDialog(self._svc.cfg)
        )

    def set_saved_defaults(self, defaults: AnalyzeDefaults) -> None:
        self._saved_defaults = defaults
        self._apply_defaults_when_idle = self._worker is not None
        if not self._apply_defaults_when_idle:
            self._apply_saved_defaults()

    def _apply_saved_defaults(self) -> None:
        self._apply_defaults_when_idle = False
        self._apply_method_preset(list(self._saved_defaults.methods))
        self.chk_corroborated_fusion.setChecked(self._saved_defaults.corroborated)

    def _apply_method_preset(self, method_specs: list[str]) -> None:
        selected = set(method_specs)
        self._automatic_deepfake_checks.clear()
        mapping = {
            "keypoint": self.chk_kp,
            "block": self.chk_bl,
            "ela": self.chk_ela,
            "noise": self.chk_noise,
            "noise_local": self.chk_nloc,
            "freq": self.chk_freq,
            "splicing": self.chk_spl,
            "splicing_trufor": self.chk_trufor,
            "deepfake": self.chk_df,
            "deepfake_multicam": self.chk_dfmc,
            "deepfake_sbi": self.chk_dfsbi,
            "aigen_cues": self.chk_aigen,
            **self._deepfake_screening_checks,
        }
        for spec, chk in mapping.items():
            chk.setChecked(spec in selected)

    def _effort_fast_availability(self) -> tuple[bool, bool]:
        """Kiểm tra nhanh model Effort (stat + cache); không hash 600+ MB trên GUI thread."""
        from imageguard.forensics.ml import deepfake_effort as _dfe
        from imageguard.forensics.ml import face_detect as _fd

        if _dfe.model_integrity_error is not _dfe._ORIG_MODEL_INTEGRITY_ERROR:
            return (_dfe.model_integrity_error() is None, False)
        if (
            _dfe.sha256_file is not _fd._ORIG_SHA256_FILE
            or _fd.sha256_file is not _fd._ORIG_SHA256_FILE
        ):
            return (_dfe.model_integrity_error() is None, False)
        path = Path(_dfe.MODEL_PATH)
        if not path.is_file():
            return (False, False)
        try:
            st_size = int(path.stat().st_size)
        except OSError:
            return (False, False)
        if st_size != _dfe.MODEL_BYTES:
            return (False, False)
        cached = _fd.peek_cached_sha256(path)
        if cached is not None:
            return (cached == _dfe.MODEL_SHA256, False)
        return (True, True)

    def _start_effort_integrity_probe(self, gen: int) -> None:
        from imageguard.forensics.ml import deepfake_effort as _dfe

        cancel = threading.Event()
        self._probe_cancel = cancel
        probe = _IntegrityProbeWorker(gen, _dfe.model_integrity_error, cancel)
        probe.signals.finished.connect(self._on_effort_probe_done)
        self._pool.start(probe)

    def _on_effort_probe_done(self, gen: int, err: object) -> None:
        if self._closed or gen != self._probe_gen or self._worker is not None:
            return
        if err is not None and self.chk_dfeffort in self._automatic_deepfake_checks:
            self.chk_dfeffort.setChecked(False)
            self._automatic_deepfake_checks.discard(self.chk_dfeffort)
            if (
                not self._automatic_deepfake_checks
                and self.lbl_status.text() == strings.DEEPFAKE_AUTO_ENABLED
            ):
                self.lbl_status.setText("")

    def _enable_screening_if_face(self, doc: ImageDocument) -> None:
        """Làm mới các bộ dò tự chọn cho ảnh, giữ nguyên lựa chọn chủ động."""
        self._probe_gen += 1
        if self._probe_cancel is not None:
            self._probe_cancel.set()

        while self._automatic_deepfake_checks:
            self._automatic_deepfake_checks.pop().setChecked(False)
        if not self._saved_defaults.auto_face_methods:
            return

        from imageguard.forensics.ml.face_detect import (
            detect_primary_face,
            yunet_integrity_error,
        )

        if doc.capture_layout != "single":
            if not self.chk_dfmc.isChecked():
                self.chk_dfmc.setChecked(True)
                self._automatic_deepfake_checks.add(self.chk_dfmc)
            self.lbl_status.setText(strings.DEEPFAKE_AUTO_DUAL)
            return
        try:
            if yunet_integrity_error() is not None:
                self.lbl_status.setText(strings.DEEPFAKE_AUTO_YUNET)
                return
            if detect_primary_face(doc.array) is None:
                self.lbl_status.setText(strings.DEEPFAKE_AUTO_NO_FACE)
                return
        except Exception:  # noqa: BLE001 - YuNet/OpenCV inference boundary
            self.lbl_status.setText(strings.DEEPFAKE_AUTO_FAILED)
            return

        specs_to_enable = list(DEEPFAKE_SCREENING_METHODS)
        if "deepfake_effort" not in specs_to_enable:
            specs_to_enable.append("deepfake_effort")
        enabled_any = False
        needs_effort_probe = False
        for spec in specs_to_enable:
            check = self._deepfake_screening_checks[spec]
            if spec == "deepfake_effort":
                try:
                    effort_ok, cold_probe = self._effort_fast_availability()
                except Exception:
                    import logging

                    logging.getLogger(__name__).debug(
                        "Effort auto-enable skipped", exc_info=True
                    )
                    continue
                if not effort_ok:
                    continue
                if not check.isChecked():
                    needs_effort_probe = cold_probe
            if not check.isChecked():
                check.setChecked(True)
                self._automatic_deepfake_checks.add(check)
                enabled_any = True
        if enabled_any:
            self.lbl_status.setText(strings.DEEPFAKE_AUTO_ENABLED)
        if needs_effort_probe:
            self._start_effort_integrity_probe(self._probe_gen)

    def _emit_send_to_enhance(self) -> None:
        if self._path is not None and self._worker is None:
            self.send_to_enhance.emit(self._path)

    def dragEnterEvent(self, e) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e) -> None:
        if self._worker is not None:
            self._show_busy_open()
            return  # không mở file mới khi analysis đang chạy
        urls = e.mimeData().urls()
        if urls:
            path = Path(urls[0].toLocalFile())
            if path.is_file():
                e.acceptProposedAction()
                self.load_path(path)

    def _clear_results(self) -> None:
        """Xoá toàn bộ UI kết quả cũ — banner/cards/overlay/export/report."""
        self._report = None
        self.banner.hide()
        self.overlay_box.blockSignals(True)
        self.overlay_box.clear()
        self.overlay_box.addItem(strings.OVERLAY_NONE, None)
        self.overlay_box.blockSignals(False)
        self.overlay_box.hide()
        self.split_row.hide()
        self.trufor_colorbar.hide()
        self.btn_export.hide()
        self.btn_export_json.hide()
        for i in reversed(range(self.cards_layout.count())):
            item = self.cards_layout.itemAt(i)
            w = item.widget() if item else None
            self.cards_layout.removeItem(item)  # gỡ item (kể cả stretch)
            if w is not None:
                w.deleteLater()
        self.canvas.set_overlay(None)

    def _set_running(self, running: bool) -> None:
        self.btn_open.setEnabled(not running)
        self.btn_open_sample.setEnabled(not running)
        self.btn_camera.setEnabled(not running)
        self.btn_video.setEnabled(not running)
        self.btn_demo_sample.setEnabled(not running)
        self.btn_live_demo.setEnabled(not running)
        self.btn_meeting_guard.setEnabled(not running)
        self.btn_batch_folder.setEnabled(not running)
        self.btn_preset_default.setEnabled(not running)
        self.btn_preset_camera.setEnabled(not running)
        self.btn_preset_all.setEnabled(not running)
        self.btn_deepfake_model.setEnabled(not running)
        self.chk_corroborated_fusion.setEnabled(not running)
        self.btn_deepfake_model_clear.setEnabled(
            not running and self._deepfake_model_path is not None
        )
        self.btn_run.setEnabled(not running and self._path is not None)
        self.btn_export.setEnabled(not running and self._report is not None)
        self.btn_export_json.setEnabled(not running and self._report is not None)
        self.btn_send_enhance.setEnabled(not running and self._path is not None)
        self.btn_cancel.setEnabled(running)
        self._refresh_ref_status()
        if not running:
            self.progress.setFormat("%p%")
            if self._apply_defaults_when_idle:
                self._apply_saved_defaults()
        for attr, _spec in self._METHOD_CHECKBOXES:
            getattr(self, attr).setEnabled(not running)

    def load_path(self, path: Path) -> None:
        if self._worker is not None:  # đang phân tích: bỏ qua, tránh lệch ảnh/kết quả
            self._show_busy_open()
            return
        self._clear_results()
        self.lbl_err.setText("")
        self.lbl_status.setText("")
        self.lbl_file.setText(path.name)
        self.lbl_file.show()
        self.lbl_meta.setText("")
        # Preview nhanh qua safe_open (header probe + decode đã chặn bomb).
        from imageguard.core.io import safe_open

        out = safe_open(path, self._svc.cfg)
        if isinstance(out, ErrorResult):
            self._path = None
            self._doc = None
            self.canvas.clear_image()
            self.lbl_err.setText(
                f"{out.code.value}: {redact_paths_in_message(out.message)}"
            )
            self.btn_run.setEnabled(False)
            self.btn_send_enhance.setEnabled(False)
            self._refresh_ref_status()
            return
        self._path = path
        self._doc = out
        self.canvas.set_image(out.array)
        ex = out.exif.get("present", {})
        ex_txt = ", ".join(f"{k}={v}" for k, v in list(ex.items())[:3]) or "—"
        self.lbl_meta.setText(
            f"{out.width}×{out.height} · {out.image_format} · "
            f"{out.file_bytes // 1024} KB · EXIF: {ex_txt}"
        )
        self._enable_screening_if_face(out)
        self.btn_run.setEnabled(True)
        self.btn_send_enhance.setEnabled(True)
        self._refresh_ref_status()

    _METHOD_CHECKBOXES: tuple[tuple[str, str], ...] = (
        ("chk_kp", "keypoint"),
        ("chk_bl", "block"),
        ("chk_ela", "ela"),
        ("chk_noise", "noise"),
        ("chk_nloc", "noise_local"),
        ("chk_freq", "freq"),
        ("chk_spl", "splicing"),
        ("chk_trufor", "splicing_trufor"),
        ("chk_df", "deepfake"),
        ("chk_dfphys", "deepfake_physics"),
        ("chk_dfml", "deepfake_ml"),
        ("chk_dfscreen", "deepfake_screen"),
        ("chk_dfmc", "deepfake_multicam"),
        ("chk_dfens", "deepfake_ensemble"),
        ("chk_dfsbi", "deepfake_sbi"),
        ("chk_dfeffort", "deepfake_effort"),
        ("chk_aigen", "aigen_cues"),
    )

    # --- run ---
    def _methods(self) -> list[str]:
        return [
            spec
            for attr, spec in self._METHOD_CHECKBOXES
            if getattr(self, attr).isChecked()
        ]

    def _run(self) -> None:
        if not self._path or self._doc is None or self._worker is not None:
            return
        methods = self._methods()
        if not methods:
            self.lbl_err.setText(strings.ERR_SELECT_METHOD)
            return
        self._probe_gen += 1
        if self._probe_cancel is not None:
            self._probe_cancel.set()
        self._clear_results()  # ẩn banner/export/cards cũ trước khi run mới
        self.lbl_err.setText("")
        self.lbl_status.setText("")
        self.progress.setValue(0)
        self._cancel_event = threading.Event()
        req = AnalysisRequest(
            path=self._path,
            methods=methods,
            cancel=self._cancel_event,
            reference_path=self._ref_store.get_reference(),
            deepfake_model_path=self._deepfake_model_path,
            deepfake_model_sha256=self._deepfake_model_sha256,
            expected_image_sha256=self._doc.sha256,
            fusion_policy=(
                "corroborated" if self.chk_corroborated_fusion.isChecked() else "any"
            ),
        )
        self._worker = AnalysisWorker(self._svc, req)
        self._worker.signals.progress.connect(self._on_progress)
        self._worker.signals.result.connect(self._on_result)
        self._worker.signals.failed.connect(self._on_failed)
        self._set_running(True)
        self._pool.start(self._worker)

    def _cancel(self) -> None:
        self._probe_gen += 1
        if self._probe_cancel is not None:
            self._probe_cancel.set()
        if self._worker is not None:
            self._worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_status.setText(strings.STATUS_ANALYZE_CANCELLING)

    def close_tool_windows(self) -> None:
        for attr in ("_video_deepfake_dlg", "_meeting_guard_dlg", "_live_demo_dlg"):
            dlg = getattr(self, attr, None)
            setattr(self, attr, None)
            if dlg is not None:
                try:
                    dlg.close()
                except RuntimeError:
                    pass

    def closeEvent(self, event) -> None:
        self._closed = True
        self._probe_gen += 1
        self.close_tool_windows()
        if self._probe_cancel is not None:
            self._probe_cancel.set()
        cancel_fn = getattr(self._worker, "cancel", None)
        if callable(cancel_fn):
            cancel_fn()
        wait_fn = getattr(self._pool, "waitForDone", None)
        if callable(wait_fn):
            wait_fn(3000)
        super().closeEvent(event)

    def _on_progress(self, frac: float, stage: str) -> None:
        self.progress.setValue(int(frac * 100))
        label_stage = strings.METHOD_LABEL.get(stage, stage)
        self.progress.setFormat(f"%p% — {label_stage}")

    def _on_failed(self, msg: str) -> None:
        self._worker = None
        self._set_running(False)
        self._clear_results()
        self.lbl_status.setText("")
        self.lbl_err.setText(redact_paths_in_message(msg))

    def _populate_result_overlays(self, methods: list) -> None:
        self.overlay_box.blockSignals(True)
        self.overlay_box.clear()
        self.overlay_box.addItem(strings.OVERLAY_NONE, None)
        mask_priority = {
            "deepfake_physics": 0,
            "deepfake_multicam": 0,
            "deepfake_ensemble": 1,
            "deepfake_screen_coc": 2,
            "deepfake_ml": 3,
            "deepfake_effort": 2,
            "splicing_trufor": 1,
            "deepfake_sbi": 4,
        }
        best_mask_idx: int | None = None
        best_mask_rank = 99
        valid_binary_masks = []
        for m in methods:
            self.cards_layout.addWidget(MethodCard(m))
            label = strings.METHOD_LABEL.get(m.method.value, m.method.value)
            if m.mask is not None:
                idx = self.overlay_box.count()
                self.overlay_box.addItem(
                    strings.OVERLAY_MASK_FMT.format(label=label), ("mask", m)
                )
                if bool(m.mask.any()):
                    valid_binary_masks.append(m.mask)
                if m.verdict.value == "suspicious_indication" and bool(m.mask.any()):
                    rank = mask_priority.get(m.method.value, 3)
                    if rank < best_mask_rank:
                        best_mask_rank = rank
                        best_mask_idx = idx
            if m.heatmap is not None:
                self.overlay_box.addItem(
                    strings.OVERLAY_HEATMAP_FMT.format(label=label), ("heat", m)
                )
            if m.evidence.get("pairs_image") is not None:
                self.overlay_box.addItem(
                    strings.OVERLAY_PAIRS_FMT.format(label=label), ("pairs", m)
                )
        if len(valid_binary_masks) >= 2:
            doc_shape = self._doc.array.shape[:2] if self._doc is not None else None
            shaped_masks = [
                msk for msk in valid_binary_masks
                if doc_shape is None or msk.shape[:2] == doc_shape
            ]
            if len(shaped_masks) >= 2:
                union_mask = fuse_masks(shaped_masks, mode="any", close_k=5)
                if union_mask is not None and bool(union_mask.any()):
                    self.overlay_box.addItem(
                        strings.OVERLAY_FUSED_UNION, ("fused_mask", union_mask)
                    )
                inter_mask = fuse_masks(shaped_masks, mode="all", close_k=3)
                if inter_mask is not None and bool(inter_mask.any()):
                    self.overlay_box.addItem(
                        strings.OVERLAY_FUSED_INTERSECT, ("fused_mask", inter_mask)
                    )
        self.cards_layout.addStretch(1)
        if best_mask_idx is not None:
            self.overlay_box.setCurrentIndex(best_mask_idx)
        self.overlay_box.blockSignals(False)

    def _on_result(self, out) -> None:
        self._worker = None
        self._set_running(False)
        self.lbl_status.setText("")
        if isinstance(out, ErrorResult):
            if out.detail.get("reason") == "source_changed":
                self._reject_changed_source()
                return
            self._clear_results()
            self.lbl_err.setText(
                f"{out.code.value}: {redact_paths_in_message(out.message)}"
            )
            return
        doc = self._doc
        if doc is None or getattr(out, "image_sha256", None) != doc.sha256:
            # File đã đổi kể từ preview — không ghép report của ảnh khác lên canvas cũ.
            self._reject_changed_source()
            return
        self._clear_results()
        self._report = out
        friendly_signals = [
            strings.METHOD_LABEL.get(m.method.value, m.method.value)
            for m in out.methods
            if m.verdict.value == "suspicious_indication"
        ]
        self.banner.set_verdict(
            out.overall_verdict,
            friendly_signals,
            detail=f"Deepfake: {deepfake_screening_detail(out.methods)}",
        )
        self.banner.show()
        self._populate_result_overlays(out.methods)
        self.overlay_box.show()
        self.btn_export.setEnabled(True)
        self.btn_export.show()
        self.btn_export_json.setEnabled(True)
        self.btn_export_json.show()
        self._apply_overlay()
        if self._cancel_event is not None and self._cancel_event.is_set():
            self.lbl_status.setText(strings.STATUS_ANALYZE_CANCELLED)

    def _reject_changed_source(self) -> None:
        self._clear_results()
        self._doc = None
        self._path = None
        self.canvas.clear_image()
        self.lbl_meta.setText("")
        self.lbl_err.setText(strings.ERR_SOURCE_CHANGED_REOPEN)
        self.btn_run.setEnabled(False)
        self.btn_send_enhance.setEnabled(False)

    def _export_report(self) -> None:
        self._export_report_file("markdown")

    def _export_json(self) -> None:
        self._export_report_file("json")

    def _export_report_file(self, kind: str) -> None:
        if self._report is None:
            return
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        from imageguard.services.report_service import ReportService

        stem = self._path.stem if self._path else "image"
        if kind == "json":
            default_name = f"report_{stem}_{self._report.report_id[:8]}.json"
            file_filter = "JSON (*.json)"
            fn_name = "export_json"
        else:
            default_name = f"report_{stem}_{self._report.report_id[:8]}.md"
            file_filter = "Markdown (*.md)"
            fn_name = "export_markdown"
        save_path, _ = QFileDialog.getSaveFileName(
            self, "Xuất báo cáo phân tích", default_name, file_filter
        )
        if not save_path:
            return
        rep_svc = ReportService(self._svc.store)
        try:
            res = getattr(rep_svc, fn_name)(self._report.report_id, Path(save_path))
        except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng
            QMessageBox.warning(
                self,
                "Xuất thất bại",
                f"Không xuất được báo cáo:\n{sanitize_exception_text(e)}",
            )
            return
        if not res:
            QMessageBox.warning(
                self,
                "Xuất thất bại",
                "Không đọc được report.json hoặc không ghi được file đích. "
                "Xem logs/artifacts của phiên phân tích.",
            )
            return
        QMessageBox.information(
            self, "Thành công", f"Đã xuất báo cáo phân tích thành công:\n{save_path}"
        )

    def _build_overlay_pixmap(self, kind: str, m, shape: tuple[int, int]):
        """Tạo ``(QPixmap, alpha)`` cho một overlay đã kiểm tra kích thước."""
        assert self._doc is not None
        if kind == "fused_mask" and m is not None:
            arr = m
            valid = arr.shape[:2] == shape and (
                arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)
            )
            if not valid:
                return None, "mask", arr.shape
            blend = overlay_mask(self._doc.array, arr, color=(255, 0, 180), alpha=0.42)
            return (ndarray_to_qpixmap(blend), 1.0), "mask", arr.shape
        if kind == "mask" and m.mask is not None:
            arr = m.mask
            valid = arr.shape[:2] == shape and (
                arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] == 1)
            )
            if not valid:
                return None, "mask", arr.shape
            blend = overlay_mask(self._doc.array, arr, color=(0, 0, 255), alpha=0.4)
            return (ndarray_to_qpixmap(blend), 1.0), "mask", arr.shape
        if kind == "heat" and m.heatmap is not None:
            arr = m.heatmap
            valid = arr.shape[:2] == shape and (
                arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] > 0)
            )
            if not valid:
                return None, "heatmap", arr.shape
            method_val = getattr(
                getattr(m, "method", None), "value", getattr(m, "method", None)
            )
            ev = getattr(m, "evidence", None) or {}
            use_normalize = not (
                method_val == "splicing_trufor"
                or ev.get("heatmap_scale") == "probability_0_1"
            )
            return (
                (heat_to_qpixmap(arr, shape, normalize=use_normalize), 0.55),
                "heatmap",
                arr.shape,
            )
        if kind == "pairs" and m.evidence.get("pairs_image") is not None:
            arr = m.evidence["pairs_image"]
            valid = arr.shape[:2] == shape and (
                arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in (1, 3, 4))
            )
            if not valid:
                return None, "pairs", arr.shape
            return (ndarray_to_qpixmap(arr), 1.0), "pairs", arr.shape
        return False, "", ()

    def _open_batch_folder(self) -> None:
        from imageguard.ui.widgets.batch_folder_dialog import BatchFolderDialog

        policy = "corroborated" if self.chk_corroborated_fusion.isChecked() else "any"
        dlg = BatchFolderDialog(self._svc, self, fusion_policy=policy)
        dlg.exec()

    def _apply_overlay(self) -> None:
        data = self.overlay_box.currentData()
        if data is None or self._doc is None:
            self.lbl_err.setText("")
            self.split_row.hide()
            self.trufor_colorbar.hide()
            self.canvas.set_overlay(None)
            return
        kind, m = data
        shape = self._doc.array.shape[:2]
        try:
            built, label_kind, dims = self._build_overlay_pixmap(kind, m, shape)
        except ValueError:
            built = None
            label_kind = "heatmap" if kind == "heat" else kind
            if kind == "fused_mask":
                arr = m
                label_kind = "mask"
            elif kind == "heat":
                arr = m.heatmap
            elif kind == "mask":
                arr = m.mask
            else:
                arr = m.evidence.get("pairs_image")
            dims = arr.shape if arr is not None else ()
        if built is False:
            self.lbl_err.setText("")
            self.split_row.hide()
            self.trufor_colorbar.hide()
            self.canvas.set_overlay(None)
            return
        if built is None:
            self.split_row.hide()
            self.trufor_colorbar.hide()
            self.canvas.set_overlay(None)
            self.lbl_err.setText(
                strings.FMT_OVERLAY_SKIP_DIMS.format(
                    kind=label_kind, dims=dims, shape=shape
                )
            )
            return
        pix, alpha = built
        self.lbl_err.setText("")
        self.split_row.show()
        show_cb = False
        if kind == "heat":
            method_val = getattr(
                getattr(m, "method", None), "value", getattr(m, "method", None)
            )
            ev = getattr(m, "evidence", None) or {}
            show_cb = bool(
                method_val == "splicing_trufor"
                or ev.get("heatmap_scale") == "probability_0_1"
            )
        self.trufor_colorbar.setVisible(show_cb)
        self.canvas.set_overlay(pix, alpha=alpha)
        self.canvas.set_overlay_split(self.sld_split.value() / 100.0)
