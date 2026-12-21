"""Main window must not show the removed fixed disclaimer bar (offscreen)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from imageguard.ui import strings

_REMOVED_MAIN_DISCLAIMER = (
    "Công cụ phát hiện dấu hiệu nghi ngờ — không kết luận ảnh bị can thiệp; "
    "ELA/EXIF/noise chỉ là bằng chứng khám phá."
)
_REMOVED_SNIPPET = _REMOVED_MAIN_DISCLAIMER[:24]


def _widget_texts(root) -> list[str]:
    from PySide6.QtWidgets import QFrame, QLabel

    texts: list[str] = []
    for w in (*root.findChildren(QLabel), *root.findChildren(QFrame)):
        if isinstance(w, QLabel):
            texts.append(w.text())
        elif isinstance(w, QFrame) and w.styleSheet():
            for child in w.findChildren(QLabel):
                texts.append(child.text())
    return texts


@pytest.fixture()
def services(tmp_path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "t.db", artifacts_root=tmp_path / "art")


def test_main_window_builds_without_disclaimer_bar(qtbot, services):
    from PySide6.QtWidgets import QFrame

    from imageguard.ui.main_window import MainWindow

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)

    lay = w.centralWidget().layout()
    assert lay is not None
    # Central layout holds only the tab widget plus the thesis credits footer (no disclaimer bar).
    assert lay.count() == 3
    assert w.tabs is lay.itemAt(0).widget()
    assert isinstance(lay.itemAt(1).widget(), QFrame)
    credits = lay.itemAt(2).widget()
    assert credits is not None
    assert w.project_topic.parentWidget() is credits
    assert w.project_team.parentWidget() is credits


def test_no_removed_disclaimer_text_anywhere_in_main_window(qtbot, services):
    from imageguard.ui.main_window import MainWindow

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)

    blob = "\n".join(_widget_texts(w))
    assert _REMOVED_SNIPPET not in blob
    assert _REMOVED_MAIN_DISCLAIMER not in blob


def test_auxiliary_text_stays_out_of_camera_status(qtbot, tmp_path, monkeypatch):
    from imageguard.ui.widgets import camera_dialog

    monkeypatch.setattr(camera_dialog, "friendly_camera_names", lambda: ["Webcam", "USB"])
    camera = camera_dialog.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(camera)
    assert strings.CAMERA_FORENSIC_RULE_NOTE not in _widget_texts(camera)
    camera._show_ports([0, 1])
    status = camera.lbl_probe_info.text()
    assert "[0, 1]" in status and strings.CAMERA_DUAL_HINT not in status
    camera.chk_burst.setChecked(False)
    camera.chk_burst.setChecked(True)
    assert camera.lbl_probe_info.text() == status
    assert camera.chk_burst.toolTip() == strings.CAMERA_BURST_HINT
    camera._show_ports([0])
    assert strings.CAMERA_SINGLE_LIMIT in camera.lbl_probe_info.text()


def test_meeting_hints_follow_source_without_duplicate_labels(qtbot, services, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QLabel

    from imageguard.ui.widgets import meeting_guard_dialog as meeting

    monkeypatch.setattr(meeting, "list_visible_windows", list)
    monkeypatch.setattr(meeting, "friendly_camera_names", list)
    dialog = meeting.MeetingGuardDialog(services[0].cfg)
    qtbot.addWidget(dialog)
    for source, hint in (
        ("camera", strings.MEETING_GUARD_CAMERA_HINT),
        ("window", strings.MEETING_GUARD_WINDOW_HINT),
        ("screen", ""),
    ):
        dialog.cmb_source.setCurrentIndex(dialog.cmb_source.findData(source))
        labels = [label.text() for label in dialog.findChildren(QLabel)]
        assert labels.count(strings.MEETING_GUARD_IDLE) == 1
        assert strings.MEETING_GUARD_LIMITS not in labels
        assert strings.MEETING_GUARD_CAMERA_HINT not in labels
        assert strings.MEETING_GUARD_WINDOW_HINT not in labels
        assert dialog.cmb_target.toolTip() == hint
    flags = dialog.windowFlags()
    assert bool(flags & Qt.WindowType.Window)
    assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
    assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
    assert not bool(flags & Qt.WindowType.WindowStaysOnTopHint)
    assert dialog.width() >= 1200


def test_meeting_guard_opens_modeless_unowned_window(qtbot, services, monkeypatch):
    from imageguard.ui.main_window import MainWindow
    from imageguard.ui.widgets import meeting_guard_dialog as meeting

    monkeypatch.setattr(meeting, "list_visible_windows", list)
    monkeypatch.setattr(meeting, "friendly_camera_names", list)
    window = MainWindow(*services)
    qtbot.addWidget(window)
    window.analyze._open_meeting_guard()
    dlg = window.analyze._meeting_guard_dlg
    assert dlg is not None
    assert dlg.parent() is None
    assert not dlg.isModal()
    # Re-opening reuses the same instance instead of spawning duplicates.
    window.analyze._open_meeting_guard()
    assert window.analyze._meeting_guard_dlg is dlg
    # MainWindow tabs remain enabled and switchable.
    assert window.tabs.isEnabled()
    window.tabs.setCurrentIndex(1)
    assert window.tabs.currentIndex() == 1
    dlg.close()


def test_analyze_verdict_banner_still_uses_integrity_wording(qtbot, services):
    from imageguard.core.enums import Verdict
    from imageguard.ui.main_window import MainWindow
    from imageguard.ui.widgets.verdict_panel import VerdictBanner

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)
    a = w.analyze

    assert isinstance(a.banner, VerdictBanner)
    a.banner.set_verdict(Verdict.NO_INDICATION, [])
    a.banner.show()

    verdict_text = a.banner._label.text()
    assert verdict_text == strings.VERDICT_LABEL["no_indication"]
    assert verdict_text in strings.VERDICT_LABEL.values()
    assert "kết luận" not in verdict_text.lower()
