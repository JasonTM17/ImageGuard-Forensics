"""Tổng hợp các lượt phân tích ảnh và mở đúng nhóm trong Lịch sử."""

from __future__ import annotations

from functools import partial

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from imageguard.services.history_service import HistoryService
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.error_redaction import sanitize_exception_text
from imageguard.ui.screens.history import _period_picker, _period_start, _table_cell


def _configure_stats_table(table: QTableWidget) -> None:
    header = table.horizontalHeader()
    header.setStretchLastSection(False)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
    header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)


class StatsScreen(QWidget):
    history_requested = Signal(str, object, object)
    analysis_requested = Signal()

    def __init__(self, history: HistoryService, parent=None) -> None:
        super().__init__(parent)
        self._svc = history
        lay = QVBoxLayout(self)
        header = QHBoxLayout()
        self.lbl_head = QLabel()
        font = self.lbl_head.font()
        font.setBold(True)
        self.lbl_head.setFont(font)
        self.lbl_head.setWordWrap(True)
        header.addWidget(self.lbl_head, 1)
        self.period = _period_picker()
        header.addWidget(self.period)
        self.btn = QPushButton(strings.BTN_REFRESH)
        apply_a11y(self.btn, strings.A11Y_STATS_REFRESH)
        self.btn.clicked.connect(self.refresh)
        header.addWidget(self.btn)
        lay.addLayout(header)

        self.table = QTableWidget(0, 4)
        apply_a11y(self.table, strings.A11Y_STATS_TABLE)
        self.table.setHorizontalHeaderLabels([
            strings.STATS_COL_VERDICT,
            strings.STATS_COL_COUNT,
            strings.STATS_COL_SHARE,
            strings.STATS_COL_HISTORY,
        ])
        _configure_stats_table(self.table)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.itemActivated.connect(self._open_result)
        lay.addWidget(self.table)
        self.lbl_empty = QLabel()
        self.lbl_empty.setWordWrap(True)
        lay.addWidget(self.lbl_empty)
        self.btn_empty = QPushButton()
        self.btn_empty.clicked.connect(self._on_empty_action)
        lay.addWidget(self.btn_empty)
        self.period.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def _on_empty_action(self) -> None:
        if self.period.currentIndex() == 0:
            self.analysis_requested.emit()
        else:
            self.period.setCurrentIndex(0)

    def _open_result(self, item: QTableWidgetItem, _checked: bool = False) -> None:
        action = self.table.item(item.row(), 3)
        if action is not None:
            filters = action.data(Qt.ItemDataRole.UserRole)
            if filters is not None:
                self.history_requested.emit(*filters)

    def refresh(self) -> None:
        days = self.period.currentData()
        since = _period_start(days)
        try:
            s = self._svc.stats(since=since)
        except Exception as e:  # noqa: BLE001 - ranh giới UI: báo lỗi cho người dùng, không crash
            self.lbl_head.clear()
            self.table.setRowCount(0)
            self.lbl_empty.clear()
            self.lbl_empty.hide()
            self.btn_empty.hide()
            QMessageBox.warning(
                self, "Lỗi cơ sở dữ liệu",
                f"Không đọc được thống kê phân tích: {sanitize_exception_text(e)}")
            return
        total = s["n_analyses"]
        self.lbl_head.setText(strings.FMT_STATS_SUMMARY.format(n=total))
        counts = s.get("by_verdict", {})
        priority = ("suspicious_indication", "inconclusive", "no_indication")
        rows = [(v, counts[v]) for v in priority if counts.get(v, 0) > 0]
        rows.extend((v, n) for v, n in counts.items() if v not in priority and n > 0)
        self.table.setRowCount(len(rows))
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        for row, (verdict, count) in enumerate(rows):
            label = strings.VERDICT_LABEL.get(verdict, verdict)
            self.table.setItem(row, 0, _table_cell(label))
            self.table.setItem(row, 1, _table_cell(str(count)))
            share = count / total if total else 0
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(round(share * 1000))
            bar.setFormat(f"{share:.1%}".replace(".", ","))
            apply_a11y(bar, strings.STATS_COL_SHARE, f"{label} · {bar.format()}")
            self.table.setCellWidget(row, 2, bar)
            action_name = strings.A11Y_STATS_OPEN_RECORDS.format(result=label)
            action = QTableWidgetItem()
            action.setData(Qt.ItemDataRole.AccessibleTextRole, action_name)
            action.setData(Qt.ItemDataRole.UserRole, (verdict, days, since))
            self.table.setItem(row, 3, action)
            view = QPushButton(strings.STATS_OPEN_RECORDS)
            apply_a11y(view, action_name)
            view.clicked.connect(partial(self._open_result, action))
            self.table.setCellWidget(row, 3, view)
        self.table.resizeRowsToContents()
        self.lbl_empty.setText(strings.EMPTY_STATS if total == 0 else "")
        self.lbl_empty.setVisible(total == 0)
        self.btn_empty.setVisible(total == 0)
        self.btn_empty.setText(
            strings.HISTORY_GO_ANALYZE if days is None else strings.HISTORY_PERIOD_CHOICES[0][0],
        )
