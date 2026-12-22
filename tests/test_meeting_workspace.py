"""Window switching, source isolation and comparison layout with synthetic inputs."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QScrollArea

from imageguard.ui.app import build_services
from imageguard.ui.main_window import MainWindow
from imageguard.ui.widgets import live_demo_dialog as live
from imageguard.ui.widgets import meeting_guard_dialog as meeting


@pytest.fixture()
def workspace(qtbot, monkeypatch, tmp_path):
    from PySide6.QtCore import QSettings

    from imageguard.ui.widgets import camera_utils

    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(camera_utils, "_settings", lambda: settings)
    monkeypatch.setenv("IMAGEGUARD_PRELOAD_LIVE_MODEL", "0")
    monkeypatch.setattr(live, "friendly_camera_names", list)
    monkeypatch.setattr(live, "list_demo_source_faces", list)
    monkeypatch.setattr(live.LiveDemoStudioDialog, "_sync_idle_model", lambda *_: None)
    monkeypatch.setattr(meeting, "list_visible_windows", list)
    monkeypatch.setattr(meeting, "data_root", lambda: tmp_path)
    services = build_services(db_path=tmp_path / "ui.db", artifacts_root=tmp_path / "art")
    window = MainWindow(*services, preferences_path=tmp_path / "main.ini")
    qtbot.addWidget(window)
    window.show()
    yield window
    window.close()


def test_switch_and_restore_tools(workspace, qtbot, monkeypatch):
    def block_exec(*_):
        pytest.fail("Studio blocks the main tabs")

    monkeypatch.setattr(live.LiveDemoStudioDialog, "exec", block_exec)
    screen = workspace.analyze
    screen._open_meeting_guard()
    guard = screen._meeting_guard_dlg
    try:
        screen._open_live_demo()
        studio = screen._live_demo_dlg
        for tool, reopen in ((guard, screen._open_meeting_guard), (studio, screen._open_live_demo)):
            assert tool.parent() is None and tool.windowType() == Qt.WindowType.Window
            assert not tool.isModal() and QApplication.activeModalWidget() is None
            tool.showMaximized()
            tool.showMinimized()
            assert tool.isMinimized()
            reopen()
            assert tool.isMaximized() and not tool.isMinimized()
        bar = workspace.tabs.tabBar()
        qtbot.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(1).center())
        assert workspace.tabs.currentIndex() == 1
        workspace.close()
        assert guard._closed and studio._closed
        assert screen._meeting_guard_dlg is None and screen._live_demo_dlg is None
    finally:
        if not guard._closed:
            guard.close()


def test_reopen_maximized_guard_and_close_from_main(workspace):
    screen = workspace.analyze
    screen._open_meeting_guard()
    guard = screen._meeting_guard_dlg
    try:
        guard.showMaximized()
        screen._open_meeting_guard()
        assert guard.isMaximized()
        workspace.close()
        assert guard._closed
    finally:
        if not guard._closed:
            guard.close()


@pytest.mark.parametrize("enhance", [False, True])
def test_studio_handoff_from_another_tab(workspace, valid_png, enhance):
    screen = workspace.analyze
    screen._open_live_demo()
    dlg = screen._live_demo_dlg
    workspace.tabs.setCurrentWidget(workspace.settings)
    dlg.selected_path = valid_png
    dlg.send_to_enhance = enhance
    dlg.accept()
    assert screen._live_demo_dlg is None
    assert screen._path == valid_png
    assert workspace.tabs.currentWidget() is (workspace.enhance if enhance else screen)


@pytest.mark.parametrize("enhance", [False, True])
def test_studio_keeps_results_when_destination_busy(workspace, valid_png, enhance, monkeypatch):
    screen = workspace.analyze
    screen._open_live_demo()
    dlg = screen._live_demo_dlg
    dlg._dual_result_path = valid_png
    dlg.btn_expand_compare.click()
    destination = workspace.enhance if enhance else screen
    send = dlg._accept_dual_enhance if enhance else dlg._accept_orig
    with monkeypatch.context() as patch:
        patch.setattr(destination, "_worker", object())
        send()
        assert dlg.isVisible() and not dlg._closed and dlg.lbl_err.isVisible()
        assert dlg.selected_path is None
    send()
    assert screen._live_demo_dlg is None and destination._path == valid_png


def test_comparison_reflows_and_refits(workspace, qtbot):
    dlg = live.LiveDemoStudioDialog(workspace.analyze._svc)
    qtbot.addWidget(dlg)
    dlg.resize(1600, 860)
    dlg.show()
    dlg.btn_open_enhance.show()
    font = dlg.font()
    font.setPointSize(11)
    dlg.setFont(font)
    area = dlg.findChild(QScrollArea)
    frame = np.full((360, 640, 3), 120, np.uint8)
    labels = (dlg.lbl_orig_thumb, dlg.lbl_fake_thumb, dlg.lbl_curtain)
    for label in labels:
        dlg._set_pixmap_fit(label, frame, 640, 360)
    for width in (1400, 960):
        dlg.resize(width, 780)
        qtbot.waitUntil(lambda: area.horizontalScrollBar().maximum() == 0, timeout=1000)
        assert area.widget().width() <= area.viewport().width()
        assert dlg.lbl_fake_thumb.geometry().bottom() < dlg.lbl_fake_verdict.y()
        assert dlg.lbl_curtain.geometry().bottom() < dlg.btn_open_orig.y()
        for label in labels:
            pix = label.pixmap()
            assert pix.width() <= label.contentsRect().width()
            assert pix.height() <= label.contentsRect().height()
            assert abs(pix.width() - pix.height() * 16 / 9) < 2
    old_width = dlg.lbl_orig_thumb.pixmap().width()
    dlg.btn_expand_compare.click()
    qtbot.waitUntil(lambda: dlg.lbl_orig_thumb.pixmap().width() > old_width)
    assert not dlg.lbl_live.isVisible()
    dlg.btn_expand_compare.click()
    assert dlg.lbl_live.isVisible()
    dlg.close()


def test_guard_waits_for_selected_meet_tab(workspace, monkeypatch):
    title = "Meet - abc-defg-hij - Google Chrome"
    monkeypatch.setattr(meeting, "list_visible_windows", lambda: [meeting.WindowInfo(71, title, True)])
    monkeypatch.setattr(meeting, "window_exists", lambda wid: wid == 71)
    state = ["Mail - Google Chrome", False]
    monkeypatch.setattr(meeting, "window_caption", lambda wid: state[0], raising=False)
    monkeypatch.setattr(meeting, "window_minimized", lambda wid: state[1], raising=False)
    calls = []
    frame = np.full((180, 320, 3), 80, np.uint8)
    monkeypatch.setattr(meeting, "grab_window_bgr", lambda wid: calls.append(wid) or frame)
    workspace.analyze._open_meeting_guard()
    dlg = workspace.analyze._meeting_guard_dlg
    try:
        dlg._start()
        dlg._show_frame(frame)
        for caption, minimized in (("Mail - Google Chrome", False), (title, True)):
            state[:] = [caption, minimized]
            for _ in range(6):
                dlg._begin_scan()
                dlg._refresh_preview()
            assert not calls and dlg._running and not dlg._failed_scans
            assert dlg.lbl_preview.pixmap().isNull()
            assert dlg._next_scan_timer.isActive()
        state[:] = [title, False]
        dlg._refresh_preview()
        assert calls == [71] and not dlg.lbl_preview.pixmap().isNull()
        dlg.showMinimized()
        assert dlg._grab_source_frame() is frame
        assert dlg._running

        def switched_during_capture(_wid):
            state[0] = "Mail - Google Chrome"
            return frame

        monkeypatch.setattr(meeting, "grab_window_bgr", switched_during_capture)
        assert dlg._grab_source_frame() is None
        assert dlg.lbl_preview.pixmap().isNull()
    finally:
        dlg.close()


def test_plain_camera_never_initializes_3d(workspace, qtbot, monkeypatch):
    from threading import Event

    from imageguard.evaluation.insight_tracker import StudioPoseTracker
    from imageguard.forensics.ml import face_detect

    opened, release, initialized = Event(), Event(), Event()
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    monkeypatch.setattr(StudioPoseTracker, "ensure", lambda _: initialized.set())
    monkeypatch.setattr(face_detect, "detect_faces_details", lambda *_: [])

    class Camera:
        def isOpened(self):
            return True

        def read(self):
            release.wait(0.025)
            return True, np.full((180, 320, 3), 100, np.uint8)

        def release(self):
            release.set()

    def open_camera(_index):
        opened.set()
        return Camera()

    monkeypatch.setattr(live, "_open_capture", open_camera)
    dlg = live.LiveDemoStudioDialog(workspace.analyze._svc)
    qtbot.addWidget(dlg)
    dlg.show()
    assert not dlg.chk_live_swap.isChecked()
    dlg.btn_live.click()
    try:
        qtbot.waitUntil(lambda: opened.is_set() and dlg._det_latest is not None)
        qtbot.waitUntil(lambda: not dlg.lbl_live.pixmap().isNull())
        assert not initialized.is_set()
    finally:
        dlg.stop_live_preview()
        qtbot.waitUntil(release.is_set)
        dlg.close()


def test_provider_indicator_changes_before_the_first_callback(workspace, qtbot, monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    monkeypatch.setattr(live.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _: None)
    dlg = live.LiveDemoStudioDialog(workspace.analyze._svc)
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    assert "Chờ TensorRT" in dlg.lbl_rt_ep.text()
    dlg.chk_live_swap.setChecked(False)
    assert "tắt ghép" in dlg.lbl_rt_ep.text()
    dlg.close()


def test_studio_close_does_not_join_a_stalled_driver(workspace, qtbot, monkeypatch):
    import time
    from threading import Event

    entered, resume, released = Event(), Event(), Event()

    class DelayedCamera:
        def isOpened(self):
            return True

        def read(self):
            raise AssertionError("closed window must not read the camera")

        def release(self):
            released.set()

    def open_late(_index):
        entered.set()
        resume.wait(5)
        return DelayedCamera()

    monkeypatch.setattr(live, "_open_capture", open_late)
    dlg = live.LiveDemoStudioDialog(workspace.analyze._svc)
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.start_live_preview()
    try:
        qtbot.waitUntil(entered.is_set)
        start = time.monotonic()
        dlg.close()
        assert time.monotonic() - start < 0.75
        assert not released.is_set()
    finally:
        resume.set()
    qtbot.waitUntil(released.is_set)
    assert dlg._cam_latest_frame is None


def test_camera_timeout_discards_late_first_frame(workspace, qtbot, monkeypatch):
    from threading import Event

    reading, resume, released = Event(), Event(), Event()

    class SlowCamera:
        def isOpened(self):
            return True

        def read(self):
            reading.set()
            resume.wait(5)
            return True, np.full((180, 320, 3), 80, np.uint8)

        def release(self):
            released.set()

    monkeypatch.setattr(live, "_open_capture", lambda _: SlowCamera())
    dlg = live.LiveDemoStudioDialog(workspace.analyze._svc)
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.btn_expand_compare.click()
    dlg.btn_live.click()
    try:
        qtbot.waitUntil(reading.is_set)
        assert dlg.lbl_live.isVisible()
        assert dlg._first_frame_timer.isActive()
        dlg._first_frame_timer.timeout.emit()
        assert not dlg._live_running.is_set()
        assert not dlg.btn_live.isEnabled()
        assert "10 giây" in dlg.lbl_err.text()
        resume.set()
        qtbot.waitUntil(lambda: released.is_set() and dlg.btn_live.isEnabled())
        assert dlg._cam_latest_frame is None and dlg.lbl_live.pixmap().isNull()
    finally:
        resume.set()
        dlg.close()
