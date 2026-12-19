"""History table UX — column sizing, Vietnamese headers, tooltips."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QHeaderView

from imageguard.ui import strings


def _report_dict(verdict: str) -> dict[str, Any]:
    return {
        "tool_version": "0.1.0",
        "overall_verdict": verdict,
        "limitations": [],
        "methods": [{
            "method": "copy_move_keypoint",
            "verdict": verdict,
            "score": 0.0,
            "score_definition": "d",
            "evidence": {},
            "limitations": [],
            "duration_ms": 5,
        }],
    }


def _seed_one_row(history) -> None:
    from imageguard.storage.repository import ImageRepository

    images = ImageRepository(history.analyses._sf)
    img = images.get_or_create("ab" * 32, "ảnh_mẫu.png", 8, 8, "png")
    history.analyses.save_report("r1", img.id, _report_dict("suspicious_indication"), "h", 10)


@pytest.fixture()
def services(tmp_path: Path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "t.db", artifacts_root=tmp_path / "art")


def _header_labels(table) -> list[str]:
    return [
        table.horizontalHeaderItem(c).text()
        for c in range(table.columnCount())
        if table.horizontalHeaderItem(c) is not None
    ]


def test_history_headers_vietnamese(qtbot, services) -> None:
    from imageguard.ui.screens.history import HistoryScreen

    _, history = services
    screen = HistoryScreen(history)
    qtbot.addWidget(screen)
    labels = _header_labels(screen.table)
    assert labels[:4] == [
        strings.HIST_COL_TIME,
        strings.HIST_COL_IMAGE,
        strings.HIST_COL_VERDICT,
        strings.HIST_COL_METHODS,
    ]
    assert "Verdict" not in labels
    assert "Methods" not in labels


def test_history_column_resize_modes(qtbot, services) -> None:
    from imageguard.ui.screens.history import HistoryScreen

    _, history = services
    screen = HistoryScreen(history)
    qtbot.addWidget(screen)
    hdr = screen.table.horizontalHeader()
    assert hdr.sectionResizeMode(0) == QHeaderView.ResizeMode.ResizeToContents
    assert hdr.sectionResizeMode(1) == QHeaderView.ResizeMode.Stretch
    assert hdr.sectionResizeMode(2) == QHeaderView.ResizeMode.ResizeToContents
    assert hdr.sectionResizeMode(3) == QHeaderView.ResizeMode.ResizeToContents


def test_history_verdict_tooltip_and_width(qtbot, services) -> None:
    from imageguard.ui.screens.history import HistoryScreen

    _, history = services
    _seed_one_row(history)
    screen = HistoryScreen(history)
    qtbot.addWidget(screen)
    screen.refresh()

    verdict_text = strings.VERDICT_LABEL["suspicious_indication"]
    item = screen.table.item(0, 2)
    assert item is not None
    assert item.text() == verdict_text
    assert item.toolTip() == verdict_text

    fm = QFontMetrics(screen.table.font())
    min_w = fm.horizontalAdvance(verdict_text)
    for width in (1280, 800):
        screen.resize(width, 600)
        screen.show()
        qtbot.wait(100)
        assert screen.table.columnWidth(2) >= min_w


def test_history_table_row_counts(qtbot, services) -> None:
    from imageguard.ui.screens.history import HistoryScreen

    _, history = services
    empty = HistoryScreen(history)
    qtbot.addWidget(empty)
    assert empty.table.rowCount() == 0
    assert not empty.lbl_empty.isHidden()

    rows = [
        {
            "id": f"row-{i:03d}",
            "created_at": "2026-11-12 08:40:00.000000",
            "verdict": "no_indication",
            "image_name": f"img_{i}.png",
            "n_methods": 3,
        }
        for i in range(103)
    ]

    class _ListOnly:
        def list(self, limit: int = 100, *, offset: int = 0, **_filters) -> list[dict]:
            return rows[offset:offset + limit]

    many = HistoryScreen(_ListOnly())  # type: ignore[arg-type]
    qtbot.addWidget(many)
    many.refresh()
    assert many.table.rowCount() == 100
    assert not many.lbl_empty.isVisible()
    assert many.btn_next.isEnabled()
    many.btn_next.click()
    assert many.table.rowCount() == 3
    assert many.table.item(0, 1).text() == "img_100.png"
    assert not many.btn_next.isEnabled()
    many.btn_previous.click()
    assert many.table.rowCount() == 100


def test_stats_headers_and_resize(qtbot, services) -> None:
    from imageguard.ui.screens.stats import StatsScreen

    _, history = services
    _seed_one_row(history)
    screen = StatsScreen(history)
    qtbot.addWidget(screen)
    assert _header_labels(screen.table) == [
        strings.STATS_COL_VERDICT,
        strings.STATS_COL_COUNT,
        strings.STATS_COL_SHARE,
        strings.STATS_COL_HISTORY,
    ]
    hdr = screen.table.horizontalHeader()
    assert hdr.sectionResizeMode(0) == QHeaderView.ResizeMode.Stretch
    assert hdr.sectionResizeMode(1) == QHeaderView.ResizeMode.ResizeToContents
    label = strings.VERDICT_LABEL["suspicious_indication"]
    cell = screen.table.item(0, 0)
    assert cell is not None
    assert cell.toolTip() == label


def test_stats_opens_history_with_matching_result_and_period(qtbot, services) -> None:
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import update

    from imageguard.storage.models import Analysis
    from imageguard.storage.repository import ImageRepository
    from imageguard.ui.main_window import MainWindow

    _, history = services
    sf = history.analyses._sf
    images = ImageRepository(sf)
    new = images.get_or_create("ab" * 32, "moi.png", 8, 8, "png")
    old = images.get_or_create("cd" * 32, "cu.png", 8, 8, "png")
    for key, image, verdict in (
        ("flag-new", new, "suspicious_indication"),
        ("flag-old", old, "suspicious_indication"),
        ("clean", new, "no_indication"),
    ):
        history.analyses.save_report(key, image.id, _report_dict(verdict), "h", 5)
    with sf.begin() as session:
        session.execute(update(Analysis).where(Analysis.id == "flag-old").values(
            created_at=datetime.now(UTC).replace(tzinfo=None) - timedelta(days=20),
        ))

    window = MainWindow(*services)
    qtbot.addWidget(window)
    window.tabs.setCurrentWidget(window.history)
    window.history.search.setText("cu.png")
    window.history.btn_search.click()
    assert window.history.table.rowCount() == 1
    assert window.history.table.item(0, 4).text() == "flag-old"

    window.tabs.setCurrentWidget(window.stats)
    window.stats.period.setCurrentIndex(window.stats.period.findData(7))
    assert window.stats.lbl_head.text() == strings.FMT_STATS_SUMMARY.format(n=2)
    assert window.stats.table.item(0, 1).text() == "1"
    window.stats.table.cellWidget(0, 3).click()

    assert window.tabs.currentWidget() is window.history
    assert window.history.search.text() == ""
    assert window.history.period.currentData() == 7
    assert window.history.verdict_filter.currentData() == "suspicious_indication"
    assert window.history.table.rowCount() == 1
    assert window.history.table.item(0, 4).text() == "flag-new"

    window.tabs.setCurrentWidget(window.stats)
    action = window.stats.table.item(1, 3)
    assert action.data(Qt.ItemDataRole.AccessibleTextRole) == strings.A11Y_STATS_OPEN_RECORDS.format(
        result=strings.VERDICT_LABEL["no_indication"],
    )
    window.stats.table.itemActivated.emit(action)
    assert window.history.table.rowCount() == 1
    assert window.history.table.item(0, 4).text() == "clean"
