"""History screen — bảng analyses từ SQLite + reopen + delete."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from imageguard.services.history_service import HistoryService
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import sanitize_exception_text
from imageguard.ui.widgets.image_canvas import ImageCanvas
from imageguard.ui.widgets.verdict_panel import _format_evidence_summary


def _period_picker() -> QComboBox:
    combo = QComboBox()
    for label, days in strings.HISTORY_PERIOD_CHOICES:
        combo.addItem(label, days)
    apply_a11y(combo, strings.HISTORY_PERIOD_NAME)
    return combo


def _period_start(days: int | None) -> datetime | None:
    if days is None:
        return None
    return datetime.now(UTC).replace(tzinfo=None) - timedelta(days=days)


def _local_time(stamp: str) -> str:
    try:
        time = datetime.fromisoformat(stamp)
    except ValueError:
        return stamp[:19]
    if time.tzinfo is None:
        time = time.replace(tzinfo=UTC)
    return time.astimezone().strftime("%d/%m/%Y %H:%M:%S")


def _table_cell(text: str) -> QTableWidgetItem:
    """Create a read-only cell; tooltip carries full text when the column is narrow."""
    item = QTableWidgetItem(text)
    item.setToolTip(text)
    return item


def _configure_history_table(table: QTableWidget) -> None:
    """Verdict/methods/time fit content; ảnh column fills spare width."""
    header = table.horizontalHeader()
    header.setStretchLastSection(False)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)


class HistoryScreen(QWidget):
    analysis_requested = Signal()
    _PAGE_SIZE = 100

    def __init__(self, history: HistoryService, parent=None) -> None:
        super().__init__(parent)
        self._svc = history
        self._offset = 0
        self._search = ""
        self._since: datetime | None = None
        lay = QVBoxLayout(self)
        filters = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText(strings.HISTORY_SEARCH_HINT)
        apply_a11y(self.search, strings.HISTORY_SEARCH_HINT)
        filters.addWidget(self.search, 1)
        self.btn_search = QPushButton(strings.HISTORY_SEARCH)
        filters.addWidget(self.btn_search)
        self.verdict_filter = QComboBox()
        self.verdict_filter.addItem(strings.HISTORY_ALL_RESULTS, None)
        for verdict, label in strings.VERDICT_LABEL.items():
            self.verdict_filter.addItem(label, verdict)
        apply_a11y(self.verdict_filter, strings.HISTORY_VERDICT_FILTER)
        filters.addWidget(self.verdict_filter)
        self.period = _period_picker()
        filters.addWidget(self.period)
        self.btn_clear_filters = QPushButton(strings.HISTORY_CLEAR_FILTERS)
        filters.addWidget(self.btn_clear_filters)
        lay.addLayout(filters)

        self.table = QTableWidget(0, 5)
        apply_a11y(self.table, strings.A11Y_HISTORY_TABLE)
        self.table.setHorizontalHeaderLabels([
            strings.HIST_COL_TIME,
            strings.HIST_COL_IMAGE,
            strings.HIST_COL_VERDICT,
            strings.HIST_COL_METHODS,
            strings.HIST_COL_ID,
        ])
        _configure_history_table(self.table)
        self.table.setColumnHidden(4, True)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemActivated.connect(self._on_item_activated)
        lay.addWidget(self.table)
        nav = QHBoxLayout()
        self.lbl_page = QLabel()
        nav.addWidget(self.lbl_page, 1)
        self.btn_previous = QPushButton(strings.HISTORY_PAGE_PREVIOUS)
        self.btn_previous.clicked.connect(self._on_prev_page)
        nav.addWidget(self.btn_previous)
        self.btn_next = QPushButton(strings.HISTORY_PAGE_NEXT)
        self.btn_next.clicked.connect(self._on_next_page)
        nav.addWidget(self.btn_next)
        lay.addLayout(nav)
        btns = QHBoxLayout()
        self.btn_reopen = QPushButton(strings.BTN_REOPEN)
        apply_a11y(self.btn_reopen, strings.A11Y_HISTORY_REOPEN)
        self.btn_reopen.setEnabled(False)
        self.btn_reopen.clicked.connect(self._reopen)
        self.btn_export = QPushButton(strings.BTN_EXPORT_REPORT_SHORT)
        apply_a11y(self.btn_export, strings.A11Y_HISTORY_EXPORT)
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self._export)
        self.btn_export_json = QPushButton(strings.BTN_EXPORT_JSON_SHORT)
        apply_a11y(self.btn_export_json, strings.A11Y_EXPORT_JSON)
        self.btn_export_json.setEnabled(False)
        self.btn_export_json.clicked.connect(self._export_json)
        self.btn_delete = QPushButton(strings.BTN_DELETE)
        apply_a11y(self.btn_delete, strings.A11Y_HISTORY_DELETE)
        self.btn_delete.setEnabled(False)
        self.btn_delete.clicked.connect(self._delete)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        btns.addWidget(self.btn_reopen)
        btns.addWidget(self.btn_export)
        btns.addWidget(self.btn_export_json)
        btns.addWidget(self.btn_delete)
        btns.addStretch(1)
        lay.addLayout(btns)
        self.lbl_status = QLabel("")
        self.lbl_status.setWordWrap(True)
        self.lbl_status.setStyleSheet("color:#4b5563;")
        apply_a11y(self.lbl_status, strings.A11Y_HISTORY_STATUS)
        lay.addWidget(self.lbl_status)
        self.lbl_empty = QLabel(strings.EMPTY_HISTORY)
        self.lbl_empty.setWordWrap(True)
        lay.addWidget(self.lbl_empty)
        self.btn_analyze_empty = QPushButton(strings.HISTORY_GO_ANALYZE)
        self.btn_analyze_empty.clicked.connect(self._request_analyze)
        lay.addWidget(self.btn_analyze_empty)
        self.search.returnPressed.connect(self._apply_filters)
        self.btn_search.clicked.connect(self._apply_filters)
        self.verdict_filter.currentIndexChanged.connect(self._apply_filters)
        self.period.currentIndexChanged.connect(self._apply_filters)
        self.btn_clear_filters.clicked.connect(self._clear_filters)
        self.refresh()

    def set_filters(self, verdict: str | None, days: int | None, since: datetime | None) -> None:
        """Đặt đúng phạm vi đã dùng ở Thống kê trước khi mở tab Lịch sử."""
        with QSignalBlocker(self.verdict_filter), QSignalBlocker(self.period):
            index = self.verdict_filter.findData(verdict)
            if index < 0 and verdict is not None:
                self.verdict_filter.addItem(verdict, verdict)
                index = self.verdict_filter.count() - 1
            self.verdict_filter.setCurrentIndex(max(0, index))
            self.period.setCurrentIndex(max(0, self.period.findData(days)))
        self.search.clear()
        self._search = ""
        self._since = since
        self._offset = 0

    def _apply_filters(self) -> None:
        self._search = self.search.text().strip()
        self._since = _period_start(self.period.currentData())
        self._offset = 0
        self.refresh()

    def _clear_filters(self) -> None:
        self.set_filters(None, None, None)
        self.refresh()

    def _on_item_activated(self, _item) -> None:
        self._reopen()

    def _on_prev_page(self, _checked: bool = False) -> None:
        self._move_page(-1)

    def _on_next_page(self, _checked: bool = False) -> None:
        self._move_page(1)

    def _request_analyze(self, _checked: bool = False) -> None:
        self.analysis_requested.emit()

    def _move_page(self, direction: int) -> None:
        self._offset = max(0, self._offset + direction * self._PAGE_SIZE)
        self.refresh()

    def _on_selection_changed(self) -> None:
        has_row = self._selected_id() is not None
        self.btn_reopen.setEnabled(has_row)
        self.btn_export.setEnabled(has_row)
        self.btn_export_json.setEnabled(has_row)
        self.btn_delete.setEnabled(has_row)
        if has_row:
            self.lbl_status.setText("")

    def _need_selection(self) -> bool:
        if self._selected_id() is not None:
            self.lbl_status.setText("")
            return True
        self.lbl_status.setText(strings.MSG_HISTORY_NO_SELECTION)
        return False

    def refresh(self) -> None:
        filters = {
            "image_name": self._search,
            "verdict": self.verdict_filter.currentData(),
            "since": self._since,
        }
        failed = False
        try:
            rows = self._svc.list(self._PAGE_SIZE + 1, offset=self._offset, **filters)
            if not rows and self._offset:
                self._offset = 0
                rows = self._svc.list(self._PAGE_SIZE + 1, **filters)
        except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng, không crash
            rows = []
            failed = True
            QMessageBox.warning(
                self, "Lỗi cơ sở dữ liệu",
                f"Không đọc được lịch sử phân tích: {sanitize_exception_text(e)}")
        self.btn_previous.setEnabled(self._offset > 0 and not failed)
        self.btn_next.setEnabled(len(rows) > self._PAGE_SIZE)
        can_page = self.btn_previous.isEnabled() or self.btn_next.isEnabled()
        self.btn_previous.setVisible(can_page)
        self.btn_next.setVisible(can_page)
        rows = rows[:self._PAGE_SIZE]
        self.lbl_page.setText(strings.HISTORY_PAGE_RANGE.format(
            first=self._offset + 1, last=self._offset + len(rows),
        ) if rows else "")
        self.table.setRowCount(len(rows))
        # Xóa selection cũ TRƯỚC khi refill: currentRow cũ trỏ sang bản ghi
        # khác sau refresh — Reopen/Export/Delete có thể nhầm dòng mới.
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        for i, r in enumerate(rows):
            self.table.setItem(i, 0, _table_cell(_local_time(r["created_at"])))
            self.table.setItem(i, 1, _table_cell(r["image_name"]))
            verdict_text = strings.VERDICT_LABEL.get(r["verdict"], r["verdict"])
            self.table.setItem(i, 2, _table_cell(verdict_text))
            self.table.setItem(i, 3, _table_cell(str(r["n_methods"])))
            self.table.setItem(i, 4, _table_cell(r["id"]))
        self._on_selection_changed()
        filtered = any(filters.values())
        empty = not rows and not failed
        empty_text = strings.HISTORY_NO_MATCH if filtered else strings.EMPTY_HISTORY
        self.lbl_empty.setText(empty_text if empty else "")
        self.lbl_empty.setVisible(empty)
        self.btn_analyze_empty.setVisible(empty and not filtered)

    def _selected_id(self) -> str | None:
        # Accessibility can select a cell/row without moving the current index;
        # clearSelection can also leave that current index pointing at old data.
        # Route every action through the actual, unambiguous selection.
        rows = {index.row() for index in self.table.selectedIndexes()}
        if len(rows) != 1:
            return None
        row = rows.pop()
        item = self.table.item(row, 4)
        return item.text() if item else None

    def _delete(self) -> None:
        if not self._need_selection():
            return
        aid = self._selected_id()
        assert aid is not None
        if QMessageBox.question(self, strings.BTN_DELETE,
                                strings.CONFIRM_DELETE) == QMessageBox.StandardButton.Yes:
            try:
                removed = self._svc.delete(aid)
            except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng, không crash
                QMessageBox.warning(
                    self, "Lỗi xoá",
                    f"Không xoá được bản ghi: {sanitize_exception_text(e)}")
                return
            if removed is False:
                QMessageBox.information(
                    self, "Không tìm thấy bản ghi",
                    "Bản ghi đã bị xoá hoặc không tồn tại trong lịch sử.")
            self.refresh()

    def _reopen(self) -> None:
        if not self._need_selection():
            return
        aid = self._selected_id()
        assert aid is not None
        try:
            d = self._svc.get(aid)
        except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng, không crash
            QMessageBox.warning(
                self, "Lỗi cơ sở dữ liệu",
                f"Không đọc được chi tiết phân tích: {sanitize_exception_text(e)}")
            return
        if d is None:
            return
        dlg = AnalysisDetailDialog(d, self._svc, self)
        dlg.exec()

    def _export(self) -> None:
        if not self._need_selection():
            return
        aid = self._selected_id()
        assert aid is not None
        _run_export_dialog(self, self._svc.store, aid, kind="markdown")

    def _export_json(self) -> None:
        if not self._need_selection():
            return
        aid = self._selected_id()
        assert aid is not None
        _run_export_dialog(self, self._svc.store, aid, kind="json")


class AnalysisDetailDialog(QDialog):
    """Xem lại phân tích đã lưu: tóm tắt methods + artifact images."""

    def __init__(self, detail: dict, svc: HistoryService, parent=None) -> None:
        super().__init__(parent)
        self._svc = svc
        self._aid = detail["id"]
        self._arts = detail["artifacts"]
        self.setWindowTitle(f"{detail['image_name']} — {_local_time(detail['created_at'])}")
        self.resize(900, 620)
        lay = QVBoxLayout(self)
        v = detail["verdict"]
        top_h = QHBoxLayout()
        summary = strings.FMT_HIST_DETAIL_SUMMARY.format(
            n=len(detail["methods"]),
            ms=detail["duration_ms"],
            cfg=detail["config_hash"],
        )
        top_h.addWidget(
            QLabel(f"<b>{strings.VERDICT_LABEL.get(v, v)}</b> · {summary}"), 1)
        btn_exp = QPushButton(strings.BTN_EXPORT_REPORT_SHORT)
        btn_exp.clicked.connect(self._export)
        top_h.addWidget(btn_exp)
        btn_exp_json = QPushButton(strings.BTN_EXPORT_JSON_SHORT)
        apply_a11y(btn_exp_json, strings.A11Y_EXPORT_JSON)
        btn_exp_json.clicked.connect(self._export_json)
        top_h.addWidget(btn_exp_json)
        lay.addLayout(top_h)
        methods_host = QWidget()
        methods_lay = QVBoxLayout(methods_host)
        methods_lay.setContentsMargins(0, 0, 0, 0)
        for m in detail["methods"]:
            score = (f" — score {m['score']:.4g} ({m['score_definition']})"
                     if m["score"] is not None else "")
            method_title = strings.METHOD_LABEL.get(m["method"], m["method"])
            dur = f" · {m['duration_ms']} ms" if m.get("duration_ms") is not None else ""
            ev_str = _format_evidence_summary(m.get("evidence"))
            ev_line = f"\n    Chỉ số: {ev_str}" if ev_str else ""
            lims = m.get("limitations") or []
            lim_line = f"\n    Lưu ý: {lims[0]}" if lims else ""
            lbl = QLabel(
                f"• {method_title}: "
                f"{strings.VERDICT_LABEL.get(m['verdict'], m['verdict'])}"
                f"{score}{dur}{ev_line}{lim_line}"
            )
            lbl.setWordWrap(True)
            methods_lay.addWidget(lbl)
        methods_scroll = QScrollArea()
        methods_scroll.setWidgetResizable(True)
        methods_scroll.setWidget(methods_host)
        methods_scroll.setMaximumHeight(220)
        lay.addWidget(methods_scroll)
        self.canvas = ImageCanvas()
        self.combo = QComboBox()
        apply_a11y(self.combo, strings.A11Y_HIST_DETAIL_ARTIFACT)
        self.combo.addItem(strings.HIST_ARTIFACT_PLACEHOLDER, None)
        for a in self._arts:
            kind_lbl = strings.ARTIFACT_KIND_LABEL.get(a["kind"], a["kind"])
            method_lbl = strings.METHOD_LABEL.get(a["method"], a["method"])
            self.combo.addItem(f"{kind_lbl} — {method_lbl}", a["rel_path"])
        self.combo.currentIndexChanged.connect(self._show_art)
        self.lbl_art_err = QLabel("")
        self.lbl_art_err.setStyleSheet("color:#b91c1c;")
        self.lbl_art_err.setWordWrap(True)
        lay.addWidget(self.combo)
        lay.addWidget(self.lbl_art_err)
        lay.addWidget(self.canvas, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_btn is not None:
            close_btn.setText(strings.BTN_CLOSE)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _show_art(self) -> None:
        self.canvas.clear_image()
        rel = self.combo.currentData()
        if not rel or not rel.lower().endswith((".png", ".jpg", ".bmp")):
            self.lbl_art_err.setText("")
            return
        try:
            data = self._svc.store.read(rel)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng, không crash
            self.lbl_art_err.setText(
                f"Không hiển thị artifact '{rel}': {sanitize_exception_text(e)}")
            return
        if img is None or img.size == 0:
            self.lbl_art_err.setText(f"Artifact '{rel}' hỏng hoặc không đọc được.")
            return
        self.lbl_art_err.setText("")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 1:
            img = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        self.canvas.set_image(img)

    def _export(self) -> None:
        _run_export_dialog(self, self._svc.store, self._aid, kind="markdown")

    def _export_json(self) -> None:
        _run_export_dialog(self, self._svc.store, self._aid, kind="json")


def _run_export_dialog(parent: QWidget, store, aid: str, *, kind: str) -> None:
    from imageguard.services.report_service import ReportService

    if kind == "json":
        default_name = f"report_{aid[:8]}.json"
        file_filter = "JSON (*.json)"
        fn_name = "export_json"
    else:
        default_name = f"report_{aid[:8]}.md"
        file_filter = "Markdown (*.md)"
        fn_name = "export_markdown"
    save_path, _ = QFileDialog.getSaveFileName(
        parent, "Xuất báo cáo phân tích", default_name, file_filter
    )
    if not save_path:
        return
    rep_svc = ReportService(store)
    try:
        res = getattr(rep_svc, fn_name)(aid, Path(save_path))
    except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng, không crash
        QMessageBox.warning(
            parent,
            "Xuất thất bại",
            f"Không xuất được báo cáo:\n{sanitize_exception_text(e)}",
        )
        return
    if not res:
        QMessageBox.warning(
            parent,
            "Xuất thất bại",
            "Không đọc được report.json hoặc không ghi được file đích.",
        )
        return
    QMessageBox.information(
        parent, "Thành công", f"Đã xuất báo cáo phân tích thành công:\n{save_path}"
    )
