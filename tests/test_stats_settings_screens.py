"""Stats & Settings screens — offscreen Qt, không cần màn hình thật."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QTreeWidget

import imageguard.ui.screens.stats as stats_module
from imageguard.ui import strings
from imageguard.ui.method_presets import ANALYZE_METHOD_SPECS, DEFAULT_ANALYZE_METHODS
from imageguard.ui.screens.settings import SettingsScreen
from imageguard.ui.screens.stats import StatsScreen


class _StatsStub:
    """HistoryService-compatible stub: chỉ cần ``stats()``."""

    def __init__(self, payload) -> None:
        self.payload = payload

    def stats(self, *, since=None) -> dict:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def test_stats_rows_rendered(qtbot) -> None:
    stub = _StatsStub({
        "n_analyses": 3,
        "avg_duration_ms": 12.5,
        "label": "thống kê phiên — không phải benchmark",
        "by_verdict": {"suspicious_indication": 1, "no_indication": 2},
    })

    screen = StatsScreen(stub)
    qtbot.addWidget(screen)

    assert screen.table.rowCount() == 2
    assert screen.lbl_head.text() == strings.FMT_STATS_SUMMARY.format(n=3)
    # verdict cell dùng label tiếng Việt, số lượng render thành str
    assert screen.table.item(0, 0).text() == "Có dấu hiệu nghi vấn"
    assert screen.table.item(0, 1).text() == "1"
    assert screen.table.cellWidget(0, 2).format() == "33,3%"
    assert screen.table.cellWidget(0, 3).text() == strings.STATS_OPEN_RECORDS


def test_stats_error_path_shows_message_box(qtbot, monkeypatch) -> None:
    stub = _StatsStub(RuntimeError("boom"))
    warnings: list[tuple[str, str]] = []

    class _FakeMsgBox:
        @staticmethod
        def warning(parent, title, text):
            warnings.append((title, text))

    monkeypatch.setattr(stats_module, "QMessageBox", _FakeMsgBox)

    screen = StatsScreen(stub)
    qtbot.addWidget(screen)

    assert len(warnings) == 1
    title, text = warnings[0]
    assert title == "Lỗi cơ sở dữ liệu"
    assert "RuntimeError" in text
    # error path: không crash, bảng rỗng, headline giữ nguyên
    assert screen.table.rowCount() == 0
    assert screen.lbl_head.text() == ""


def test_settings_keeps_explanations_in_tooltips_only(qtbot) -> None:
    screen = SettingsScreen()
    qtbot.addWidget(screen)

    assert screen.findChild(QTreeWidget) is None
    labels = {label.text() for label in screen.findChildren(QLabel)}
    for method, description in strings.METHOD_HELP.items():
        check = screen.method_checks[ANALYZE_METHOD_SPECS[method]]
        assert check.text() == strings.METHOD_LABEL[method]
        assert check.toolTip() == description
        assert check.accessibleDescription() == description
        assert description not in labels
    for check, description in (
        (screen.chk_auto_face, strings.SETTINGS_AUTO_FACE_HELP),
        (screen.chk_corroborated, strings.HELP_CORROBORATED_FUSION),
    ):
        assert check.toolTip() == check.accessibleDescription() == description
        assert description not in labels
    assert strings.SETTINGS_DEFAULTS_INTRO not in labels
    assert all("thresholds" not in label.lower() for label in labels)


def test_settings_saves_and_restores_analysis_defaults(qtbot, tmp_path, valid_png, monkeypatch) -> None:
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.app import build_services
    from imageguard.ui.main_window import MainWindow

    services = build_services(db_path=tmp_path / "test.db", artifacts_root=tmp_path / "art")
    file = tmp_path / "preferences.ini"
    window = MainWindow(*services, preferences_path=file)
    qtbot.addWidget(window)

    assert window.analyze._methods() == list(DEFAULT_ANALYZE_METHODS)
    for method, check in window.settings.method_checks.items():
        check.setChecked(method == "ela")
    window.settings.chk_auto_face.setChecked(False)
    window.settings.chk_corroborated.setChecked(True)
    window.analyze._worker = object()
    window.settings.btn_save.click()
    assert window.settings.lbl_status.text() == strings.SETTINGS_SAVED
    assert window.analyze._methods() == list(DEFAULT_ANALYZE_METHODS)
    window.analyze._worker = None
    window.analyze._set_running(False)
    assert window.analyze._methods() == ["ela"]
    assert window.analyze.chk_corroborated_fusion.isChecked()

    window.analyze.btn_preset_all.click()
    window.analyze.btn_preset_default.click()
    assert window.analyze._methods() == ["ela"]

    reopened = MainWindow(*services, preferences_path=file)
    qtbot.addWidget(reopened)
    assert reopened.analyze._methods() == ["ela"]
    assert not reopened.settings.chk_auto_face.isChecked()
    assert reopened.analyze.chk_corroborated_fusion.isChecked()
    monkeypatch.setattr(face_detect, "yunet_integrity_error", lambda: None)

    def unexpected_face_detection(_image):
        pytest.fail("Tự thêm phương pháp vùng mặt đã tắt")

    monkeypatch.setattr(face_detect, "detect_primary_face", unexpected_face_detection)
    reopened.analyze.load_path(valid_png)
    assert reopened.analyze._methods() == ["ela"]

    reopened.settings.method_checks["ela"].setChecked(False)
    reopened.settings.btn_save.click()
    assert reopened.settings.lbl_status.text() == strings.SETTINGS_NO_METHODS
    assert reopened.analyze._methods() == ["ela"]

    reopened.settings.btn_reset.click()
    assert reopened.analyze._methods() == ["ela"]
    reopened.settings.btn_save.click()
    assert reopened.analyze._methods() == list(DEFAULT_ANALYZE_METHODS)
    assert not reopened.analyze.chk_corroborated_fusion.isChecked()


def test_settings_save_can_recover_after_write_error(qtbot, tmp_path) -> None:
    parent = tmp_path / "prefs"
    parent.write_text("blocker", encoding="utf-8")
    file = parent / "preferences.ini"
    screen = SettingsScreen(preferences_path=file)
    qtbot.addWidget(screen)
    screen.method_checks["noise"].setChecked(True)
    screen.btn_save.click()
    assert screen.lbl_status.text() == strings.SETTINGS_SAVE_FAILED
    assert "noise" not in screen.saved_defaults.methods

    parent.unlink()
    parent.mkdir()
    screen.btn_save.click()
    assert screen.lbl_status.text() == strings.SETTINGS_SAVED
    assert file.is_file()
