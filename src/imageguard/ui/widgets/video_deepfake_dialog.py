"""VideoDeepfakeDialog — quét deepfake từng khung trên file video.

Luồng GUI: Chọn video → chọn bộ dò + số khung → Quét. Worker chạy
``VideoDeepfakeScanner`` trên QThreadPool; mỗi khung hoàn tất thì signal
về GUI thread vẽ preview (khung + hộp mặt, viền theo verdict) và thêm hàng
bảng cảnh báo. Kết thúc: banner tổng hợp + Xuất JSON.

RULE CỨNG như workers.py: worker không chạm QWidget; mọi cập nhật qua
signal; cancel = cooperative threading.Event.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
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
from imageguard.ui.widgets.image_canvas import ndarray_to_qpixmap

_VIDEO_METHOD_KEYS: tuple[tuple[str, str], ...] = (
    ("deepfake_physics", strings.METHOD_LABEL["deepfake_physics"]),
    ("deepfake", strings.METHOD_LABEL["deepfake"]),
    ("deepfake_ml", strings.METHOD_LABEL["deepfake_ml"]),
    ("deepfake_screen", strings.METHOD_LABEL["deepfake_screen_coc"]),
    ("deepfake_ensemble", strings.METHOD_LABEL["deepfake_ensemble"]),
)
_ONNX_SPEC_MODULES = {
    "deepfake_ml": "imageguard.forensics.ml.deepfake_genconvit",
    "deepfake_screen": "imageguard.forensics.ml.deepfake_screen_coc",
}
_PREVIEW_MAX_W = 420


def _model_available(spec: str) -> bool:
    """True nếu method ONNX có model hợp lệ; method khác luôn True."""
    module = _ONNX_SPEC_MODULES.get(spec)
    if module is None:
        return True
    import importlib

    integrity = importlib.import_module(module).model_integrity_error
    return integrity() is None


class _VideoScanSignals(QObject):
    progress = Signal(float, str)
    frame_done = Signal(object, object)  # FrameScanResult, np.ndarray
    finished = Signal(object)  # VideoScanReport | ErrorResult
    failed = Signal(str)


class _ControlSignals(QObject):
    progress = Signal(float, str)
    finished = Signal(object)  # payload dict
    failed = Signal(str)


class _ControlWorker(QRunnable):
    """Chạy đối chứng khép kín (gốc vs ghép mặt) trên nền — chỉ emit signal."""

    def __init__(
        self,
        video: Path,
        out_dir: Path,
        source_bgr: np.ndarray,
        methods: list[str],
        max_frames: int,
    ) -> None:
        super().__init__()
        self._video = video
        self._out_dir = out_dir
        self._source = source_bgr
        self._methods = methods
        self._max_frames = max_frames
        self.cancelled = threading.Event()
        self.signals = _ControlSignals()

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
        from imageguard.evaluation.neural_swap import (
            gfpgan_available,
            neural_swap_error,
        )
        from imageguard.evaluation.video_deepfake_demo import (
            run_video_deepfake_control,
        )

        engine = "neural" if neural_swap_error() is None else "poisson"
        enhance_flag = engine == "neural" and gfpgan_available()
        try:
            payload = run_video_deepfake_control(
                self._video,
                self._out_dir,
                source_bgr=self._source,
                methods=self._methods,
                max_frames=self._max_frames,
                engine=engine,
                boost=2,
                enhance=enhance_flag,
                lossless=(engine == "neural"),
                cancel=self.cancelled,
                progress_cb=lambda frac, stage: (
                    None
                    if self.cancelled.is_set()
                    else self.signals.progress.emit(frac, stage)
                ),
            )
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
            self.signals.failed.emit(sanitize_exception_text(exc))
            return
        if not self.cancelled.is_set():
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
            self.signals.failed.emit(sanitize_exception_text(exc))
            return
        if not self.cancelled.is_set():
            self.signals.finished.emit(result)


def _draw_frame_overlay(bgr: np.ndarray, boxes: list, suspicious: bool) -> np.ndarray:
    """Vẽ hộp mặt lên bản copy khung; màu cam khi khung nghi vấn."""
    out = bgr.copy()
    color = (71, 168, 255) if suspicious else (80, 190, 80)  # BGR
    for x, y, w, h in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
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
        self._pool = QThreadPool()
        self._pool.setMaxThreadCount(1)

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
        right.addLayout(row_open)
        self.lbl_file = QLabel(strings.VIDEO_SELECT_FILE_FIRST)
        self.lbl_file.setWordWrap(True)
        right.addWidget(self.lbl_file)

        methods_box = QGroupBox(strings.VIDEO_LBL_METHODS)
        methods_grid = QGridLayout(methods_box)
        self._method_checks: dict[str, QCheckBox] = {}
        for i, (spec, label) in enumerate(_VIDEO_METHOD_KEYS):
            chk = QCheckBox(label)
            available = _model_available(spec)
            chk.setChecked(available)
            chk.setEnabled(available)
            if not available:
                chk.setToolTip(strings.VIDEO_MODEL_MISSING.format(spec=spec))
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
        self.btn_cancel = QPushButton(strings.BTN_CANCEL)
        apply_a11y(self.btn_cancel, strings.BTN_CANCEL)
        self.btn_cancel.clicked.connect(self._cancel_scan)
        self.btn_cancel.setEnabled(False)
        row_run.addWidget(self.btn_run, 1)
        row_run.addWidget(self.btn_cancel, 1)
        right.addLayout(row_run)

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
        root.addWidget(self.table, 2)

    # ------------------------------------------------------------- actions

    def _pick_video(self) -> None:
        start = str(Path.home() / "Videos") if (Path.home() / "Videos").is_dir() else ""
        path, _sel = QFileDialog.getOpenFileNames(
            self,
            strings.VIDEO_BTN_OPEN,
            start,
            "Video (*.mp4 *.avi *.mkv *.mov *.webm *.wmv *.mjpg);;Tất cả file (*.*)",
        )
        if not path:
            return
        chosen = Path(path[0])
        self.lbl_file.setText(chosen.name)
        self._video_path = chosen
        self.btn_run.setEnabled(True)
        self.btn_control.setEnabled(True)

    def _selected_methods(self) -> list[str]:
        return [
            spec
            for spec, chk in self._method_checks.items()
            if chk.isChecked() and chk.isEnabled()
        ]

    def _run_scan(self) -> None:
        path = getattr(self, "_video_path", None)
        if path is None:
            self.lbl_status.setText(strings.VIDEO_SELECT_FILE_FIRST)
            return
        methods = self._selected_methods()
        if not methods:
            methods = ["deepfake"]
        self._report = None
        self.btn_export.setEnabled(False)
        self.table.setRowCount(0)
        self.lbl_summary.setText("")
        self.lbl_status.setText("")
        self.progress.setValue(0)
        self.btn_run.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_control.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        for chk in self._method_checks.values():
            chk.setEnabled(False)
        self.spin_frames.setEnabled(False)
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
        self._pool.start(self._worker)

    def _cancel_scan(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        if self._control_worker is not None:
            self._control_worker.cancel()
        self.lbl_status.setText("Đang hủy…")

    def closeEvent(self, event) -> None:
        if self._worker is not None:
            self._worker.cancel()
        if self._control_worker is not None:
            self._control_worker.cancel()
        super().closeEvent(event)

    # ------------------------------------------------------------- control

    def _default_control_face(self) -> np.ndarray | None:
        """Ảnh mặt nguồn mặc định (CoC case-03) nếu có trên máy."""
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

        self._control_worker = _ControlWorker(
            video,
            data_root() / "video_demo",
            source,
            self._selected_methods() or ["deepfake"],
            int(self.spin_frames.value()),
        )
        self.btn_run.setEnabled(False)
        self.btn_control.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setValue(0)
        self.lbl_summary.setText("")
        self.lbl_status.setText("Đang chạy đối chứng khép kín…")
        self._control_worker.signals.progress.connect(self._on_progress)
        self._control_worker.signals.finished.connect(self._on_control_done)
        self._control_worker.signals.failed.connect(self._on_control_failed)
        self._pool.start(self._control_worker)

    def _on_control_done(self, payload) -> None:
        self._reset_controls()
        legs = payload["legs"]
        clean, fake = legs[0], legs[1]

        def _pct(leg: dict) -> str:
            return f"{100 * leg['suspicious_ratio']:.1f}%".replace(".", ",")

        self.lbl_summary.setText(
            strings.VIDEO_CONTROL_DONE_FMT.format(
                a=clean["suspicious_frames"],
                na=clean["sampled_frames"],
                pa=_pct(clean),
                b=fake["suspicious_frames"],
                nb=fake["sampled_frames"],
                pb=_pct(fake),
            )
        )
        self.lbl_summary.setStyleSheet("font-weight: 600;")
        files = payload["evidence_files"]
        self.lbl_status.setText(
            strings.VIDEO_CONTROL_EVIDENCE_FMT.format(
                md=files["markdown"],
                plate=files["plate"] or "—",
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
            self.table.setItem(row, 3, QTableWidgetItem(leg["overall"]))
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

    def _on_control_failed(self, message: str) -> None:
        self._reset_controls()
        self.lbl_status.setText(message)

    # ------------------------------------------------------------- updates

    def _on_progress(self, frac: float, stage: str) -> None:
        self.progress.setValue(int(frac * 100))
        self.lbl_status.setText(stage)

    def _on_frame_done(self, fr, bgr) -> None:
        """Thêm hàng bảng + vẽ preview khung vừa quét (GUI thread)."""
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

        overlay = _draw_frame_overlay(
            bgr,
            fr.face_boxes,
            fr.verdict is Verdict.SUSPICIOUS_INDICATION,
        )
        pm = ndarray_to_qpixmap(overlay)
        if pm.width() > _PREVIEW_MAX_W:
            pm = pm.scaledToWidth(_PREVIEW_MAX_W)
        self.lbl_preview.setPixmap(pm)
        self.table.scrollToBottom()

    def _on_finished(self, result) -> None:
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
        self._reset_controls()
        self.lbl_status.setText(message)

    def _reset_controls(self) -> None:
        self._worker = None
        self._control_worker = None
        has_video = getattr(self, "_video_path", None) is not None
        self.btn_run.setEnabled(has_video)
        self.btn_control.setEnabled(has_video)
        self.btn_open.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.spin_frames.setEnabled(True)
        for spec, chk in self._method_checks.items():
            chk.setEnabled(_model_available(spec))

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
