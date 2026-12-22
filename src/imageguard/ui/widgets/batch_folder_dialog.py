"""Hộp thoại quét hàng loạt thư mục ảnh (Batch Folder Forensics)."""

from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from imageguard.core.errors import ErrorResult
from imageguard.core.paths import data_root
from imageguard.services.analysis_service import (
    AnalysisRequest,
    AnalysisService,
    report_to_dict,
)
from imageguard.ui import strings
from imageguard.ui.error_redaction import sanitize_exception_text
from imageguard.ui.method_presets import (
    ALL_ANALYZE_METHODS,
    CAMERA_AI_METHODS,
    DEFAULT_ANALYZE_METHODS,
)

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _default_batch_start_dir(current_folder: Path | None = None) -> str:
    """Chọn thư mục mẫu mặc định cho hộp thoại quét hàng loạt."""
    if current_folder is not None and current_folder.is_dir():
        return str(current_folder.resolve())
    root = data_root()
    for candidate in (
        root / "bo_mau_chuan",
        root / "comofod_examples",
        root / "synth_eval",
    ):
        if candidate.is_dir():
            return str(candidate.resolve())
    return ""


def _write_export_bytes(dest: Path, data: bytes) -> None:
    """Ghi nguyên tử file tổng hợp ra ngoài thư mục data runtime."""
    target = dest.resolve()
    if target.is_relative_to(data_root().resolve()):
        raise ValueError("export destination nằm trong thư mục data runtime — chọn nơi khác")
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,
            prefix=".batch-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            tmp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, dest)
        tmp = None
    finally:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass


def collect_folder_images(folder: Path, *, max_files: int = 200) -> list[Path]:
    """Liệt kê ảnh hợp lệ trong thư mục (sắp xếp theo tên, giới hạn tối đa)."""
    if not folder.is_dir():
        return []
    files = [
        p
        for p in sorted(folder.iterdir(), key=lambda x: x.name.lower())
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTS
    ]
    return files[: max(1, int(max_files))]


class _BatchSignals(QObject):
    progress = Signal(int, int, str)
    row_done = Signal(dict)
    finished = Signal(list)


class _BatchWorker(QRunnable):
    def __init__(
        self,
        svc: AnalysisService,
        paths: list[Path],
        methods: list[str],
        fusion_policy: str,
        cancel: threading.Event,
    ) -> None:
        super().__init__()
        self._svc = svc
        self._paths = paths
        self._methods = methods
        self._fusion_policy = fusion_policy
        self._cancel = cancel
        self.signals = _BatchSignals()

    def run(self) -> None:
        rows: list[dict[str, Any]] = []
        total = len(self._paths)
        for idx, p in enumerate(self._paths):
            if self._cancel.is_set():
                break
            self.signals.progress.emit(idx, total, p.name)
            try:
                out = self._svc.analyze(
                    AnalysisRequest(
                        path=p,
                        methods=list(self._methods),
                        cancel=self._cancel,
                        fusion_policy=self._fusion_policy,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                row = {
                    "file": p.name,
                    "verdict": "error",
                    "duration_ms": 0,
                    "signals": sanitize_exception_text(exc),
                }
            else:
                if isinstance(out, ErrorResult):
                    row = {
                        "file": p.name,
                        "verdict": out.code.value,
                        "duration_ms": 0,
                        "signals": out.message,
                    }
                else:
                    rep = report_to_dict(out)
                    sigs = [
                        m.method.value
                        for m in out.methods
                        if m.verdict.value == "suspicious_indication"
                    ]
                    dur = sum(int(m.duration_ms) for m in out.methods)
                    row = {
                        "file": p.name,
                        "verdict": out.overall_verdict.value,
                        "duration_ms": dur,
                        "signals": ", ".join(sigs),
                        "report": rep,
                    }
            rows.append(row)
            self.signals.row_done.emit(row)
        self.signals.progress.emit(len(rows), total, "")
        self.signals.finished.emit(rows)


class BatchFolderDialog(QDialog):
    """Quét hàng loạt ảnh trong một thư mục và xuất bảng kết quả JSON/CSV."""

    def __init__(
        self,
        analysis_svc: AnalysisService,
        parent=None,
        *,
        fusion_policy: str = "any",
    ) -> None:
        super().__init__(parent)
        self._svc = analysis_svc
        self._fusion_policy = fusion_policy
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._cancel: threading.Event | None = None
        self._closed = False
        self._folder: Path | None = None
        self._rows: list[dict[str, Any]] = []

        self.setWindowTitle("Quét hàng loạt thư mục ảnh — ImageGuard Forensics")
        self.resize(840, 520)
        lay = QVBoxLayout(self)

        top = QHBoxLayout()
        self.btn_pick = QPushButton("Chọn thư mục…")
        self.btn_pick.clicked.connect(self._pick_folder)
        self.lbl_folder = QLabel("Chưa chọn thư mục.")
        self.cmb_preset = QComboBox()
        self.cmb_preset.addItem("Mặc định (3)", list(DEFAULT_ANALYZE_METHODS))
        self.cmb_preset.addItem("Chế độ Camera / AI", list(CAMERA_AI_METHODS))
        self.cmb_preset.addItem("Tất cả phương pháp", list(ALL_ANALYZE_METHODS))
        self.btn_run = QPushButton("Bắt đầu quét")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self._start_scan)
        self.btn_cancel = QPushButton("Hủy")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_scan)
        top.addWidget(self.btn_pick)
        top.addWidget(self.lbl_folder, 1)
        top.addWidget(self.cmb_preset)
        top.addWidget(self.btn_run)
        top.addWidget(self.btn_cancel)
        lay.addLayout(top)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        lay.addWidget(self.progress)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Tệp ảnh", "Dấu hiệu", "Thời gian (ms)", "Tín hiệu nghi vấn"])
        self.table.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        self.lbl_summary = QLabel("")
        self.btn_export_json = QPushButton("Xuất JSON…")
        self.btn_export_json.setEnabled(False)
        self.btn_export_json.clicked.connect(self._export_json)
        self.btn_export_csv = QPushButton("Xuất CSV…")
        self.btn_export_csv.setEnabled(False)
        self.btn_export_csv.clicked.connect(self._export_csv)
        bottom.addWidget(self.lbl_summary, 1)
        bottom.addWidget(self.btn_export_json)
        bottom.addWidget(self.btn_export_csv)
        lay.addLayout(bottom)

    def set_folder(self, folder: Path) -> None:
        self._folder = Path(folder)
        files = collect_folder_images(self._folder)
        self.lbl_folder.setText(f"{self._folder.name} ({len(files)} ảnh)")
        self.btn_run.setEnabled(bool(files))

    def _pick_folder(self) -> None:
        picked = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục ảnh",
            _default_batch_start_dir(self._folder),
        )
        if picked:
            self.set_folder(Path(picked))

    def _start_scan(self) -> None:
        if self._folder is None:
            return
        files = collect_folder_images(self._folder)
        if not files:
            return
        self._rows.clear()
        self.table.setRowCount(0)
        self.progress.setValue(0)
        self._cancel = threading.Event()
        methods = list(self.cmb_preset.currentData() or DEFAULT_ANALYZE_METHODS)
        worker = _BatchWorker(self._svc, files, methods, self._fusion_policy, self._cancel)
        worker.signals.progress.connect(self._on_progress)
        worker.signals.row_done.connect(self._on_row)
        worker.signals.finished.connect(self._on_finished)
        self._set_busy(True)
        self._pool.start(worker)

    def _cancel_scan(self) -> None:
        if self._cancel is not None:
            self._cancel.set()

    def _set_busy(self, busy: bool) -> None:
        self.btn_pick.setEnabled(not busy)
        self.cmb_preset.setEnabled(not busy)
        self.btn_run.setEnabled(not busy and self._folder is not None)
        self.btn_cancel.setEnabled(busy)
        self.btn_export_json.setEnabled(not busy and bool(self._rows))
        self.btn_export_csv.setEnabled(not busy and bool(self._rows))

    def _on_progress(self, idx: int, total: int, name: str) -> None:
        if self._closed or total <= 0:
            return
        self.progress.setValue(round(100 * idx / total))
        if name:
            self.lbl_summary.setText(f"Đang phân tích ({idx + 1}/{total}): {name}")

    def _on_row(self, row: dict[str, Any]) -> None:
        if self._closed:
            return
        self._rows.append(row)
        r = self.table.rowCount()
        self.table.insertRow(r)
        verdict_lbl = strings.VERDICT_LABEL.get(row["verdict"], row["verdict"])
        self.table.setItem(r, 0, QTableWidgetItem(str(row["file"])))
        self.table.setItem(r, 1, QTableWidgetItem(verdict_lbl))
        self.table.setItem(r, 2, QTableWidgetItem(str(row["duration_ms"])))
        self.table.setItem(r, 3, QTableWidgetItem(str(row["signals"])))

    def _on_finished(self, _rows: list) -> None:
        if self._closed:
            return
        self.progress.setValue(100)
        susp = sum(1 for r in self._rows if r["verdict"] == "suspicious_indication")
        self.lbl_summary.setText(f"Hoàn tất {len(self._rows)} ảnh — {susp} ảnh có dấu hiệu nghi vấn.")
        self._set_busy(False)

    def _export_json(self, _checked: bool = False) -> None:
        self._export_summary("json")

    def _export_csv(self, _checked: bool = False) -> None:
        self._export_summary("csv")

    def _export_summary(self, kind: str) -> None:
        if not self._rows:
            return
        filt = "JSON (*.json)" if kind == "json" else "CSV (*.csv)"
        default_name = f"batch_summary.{kind}"
        out_path, _ = QFileDialog.getSaveFileName(self, "Xuất tổng hợp thư mục", default_name, filt)
        if not out_path:
            return
        dest = Path(out_path)
        try:
            if kind == "json":
                payload = [
                    {k: v for k, v in r.items() if k != "report"}
                    for r in self._rows
                ]
                _write_export_bytes(
                    dest,
                    (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
                )
            else:
                buf = io.StringIO()
                writer = csv.DictWriter(
                    buf,
                    fieldnames=["file", "verdict", "duration_ms", "signals"],
                    lineterminator="\n",
                )
                writer.writeheader()
                for r in self._rows:
                    writer.writerow(
                        {k: r.get(k, "") for k in ("file", "verdict", "duration_ms", "signals")}
                    )
                _write_export_bytes(dest, buf.getvalue().encode("utf-8-sig"))
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(
                self,
                "Xuất thất bại",
                f"Không xuất được tổng hợp:\n{sanitize_exception_text(exc)}",
            )
            return
        QMessageBox.information(self, "Thành công", f"Đã xuất tổng hợp: {out_path}")

    def _shutdown(self) -> None:
        self._closed = True
        if self._cancel is not None:
            self._cancel.set()
        self._pool.waitForDone(3000)

    def done(self, result: int) -> None:
        self._shutdown()
        super().done(result)

    def reject(self) -> None:
        self._shutdown()
        super().reject()

    def closeEvent(self, event) -> None:
        self._shutdown()
        super().closeEvent(event)
