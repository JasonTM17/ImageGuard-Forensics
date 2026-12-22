"""Tests Giám sát họp trực tuyến — engine một khung + dialog nguồn màn hình/cửa sổ/camera."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult
from imageguard.forensics.video import FrameAnalyzer, FrameScanResult
from imageguard.ui.widgets import meeting_guard_dialog as mgd


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


class _StubMethod:
    def analyze(self, _doc, _cfg, _cancel):
        return AlgorithmResult(
            method=MethodName.DEEPFAKE_CUES,
            verdict=Verdict.SUSPICIOUS_INDICATION,
            score=0.91,
            score_definition="điểm giả lập cho test",
        )


def test_frame_analyzer_single_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "imageguard.forensics.video.scan.load_method", lambda _spec: _StubMethod()
    )
    monkeypatch.setattr(
        "imageguard.forensics.video.scan.detect_faces_details",
        lambda *_a, **_k: [((10, 12, 60, 70), 0.99, np.zeros((5, 2)))],
    )
    analyzer = FrameAnalyzer(["deepfake"], load_thresholds())
    result = analyzer.analyze(
        np.zeros((240, 320, 3), np.uint8), frame_index=3, timestamp_s=12.5
    )
    assert isinstance(result, FrameScanResult)
    assert result.frame_index == 3
    assert result.face_count == 1
    assert result.verdict is Verdict.SUSPICIOUS_INDICATION
    assert result.outcomes[0].score == pytest.approx(0.91)


def test_frame_analyzer_rejects_bad_frame() -> None:
    analyzer = FrameAnalyzer(["deepfake"], load_thresholds())
    with pytest.raises(ValueError):
        analyzer.analyze(np.zeros((10, 10), np.uint8))


def test_frame_analyzer_rejects_unknown_method() -> None:
    with pytest.raises(RuntimeError):
        FrameAnalyzer(["khong_co_method"], load_thresholds())


def test_detect_faces_details_upscale_retry_second_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from imageguard.forensics.ml import face_detect as fd

    face = (((10, 12, 60, 70), 0.9, np.zeros((5, 2))),)
    calls: list[int] = []

    def fake_once(_bgr, side: int, _max_faces: int):
        calls.append(side)
        return [] if len(calls) == 1 else list(face)

    monkeypatch.setattr(fd, "_detect_once", fake_once)
    frame = np.zeros((720, 1280, 3), np.uint8)
    # Mặc định không retry: chỉ một lượt, trả rỗng.
    assert fd.detect_faces_details(frame) == []
    assert calls == [fd.DETECT_MAX_SIDE]
    # Bật retry: lượt hai với cap gấp đôi tìm thấy mặt nhỏ.
    calls.clear()
    assert fd.detect_faces_details(frame, upscale_retry=True) == list(face)
    assert calls == [fd.DETECT_MAX_SIDE, min(2560, fd.DETECT_MAX_SIDE * 2)]


def test_frame_analyzer_retries_small_face_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "imageguard.forensics.video.scan.load_method", lambda _spec: _StubMethod()
    )
    calls: list[bool] = []

    def fake_detect(_frame, *, detect_max_side, max_faces, upscale_retry):
        assert detect_max_side > 0 and max_faces == 4
        calls.append(upscale_retry)
        # Giả lập lượt retry bên trong detect_faces_details đã bắt được mặt nhỏ.
        return [((10, 12, 60, 70), 0.9, np.zeros((5, 2)))]

    monkeypatch.setattr(
        "imageguard.forensics.video.scan.detect_faces_details", fake_detect
    )
    analyzer = FrameAnalyzer(["deepfake"], load_thresholds())
    result = analyzer.analyze(np.zeros((240, 320, 3), np.uint8))
    assert calls == [True]  # analyzer bật upscale_retry cho lượt dò mặt
    assert result.face_count == 1
    assert not any("không thấy mặt" in w for w in result.warnings)


def test_frame_analyzer_no_face_warns_with_action_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "imageguard.forensics.video.scan.load_method", lambda _spec: _StubMethod()
    )
    monkeypatch.setattr(
        "imageguard.forensics.video.scan.detect_faces_details",
        lambda _frame, *, detect_max_side, max_faces, upscale_retry: [],
    )
    analyzer = FrameAnalyzer(["deepfake"], load_thresholds())
    result = analyzer.analyze(np.zeros((240, 320, 3), np.uint8))
    assert result.face_count == 0
    assert any("không thấy mặt" in w for w in result.warnings)


class _StubAnalyzer:
    """FrameAnalyzer giả — trả kết quả nghi vấn, không nạp ONNX."""

    def __init__(self, methods, _cfg) -> None:
        self.methods = list(methods)
        self.degraded: list[str] = []
        self.calls = 0

    def analyze(self, _frame, *, frame_index=0, timestamp_s=0.0, **_kwargs):
        self.calls += 1
        return FrameScanResult(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            frame_sha256="a" * 64,
            width=320,
            height=240,
            face_count=1,
            face_boxes=[(20, 20, 80, 90)],
            outcomes=[],
            warnings=["deepfake_effort: điểm 0,91 — dấu hiệu nghi vấn"],
            verdict=Verdict.SUSPICIOUS_INDICATION,
        )


def _prepare_dialog(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(
        mgd, "grab_screen_bgr", lambda _screen: np.zeros((240, 320, 3), np.uint8)
    )
    monkeypatch.setattr(mgd, "FrameAnalyzer", _StubAnalyzer)
    monkeypatch.setattr(mgd, "data_root", lambda: tmp_path)
    return mgd.MeetingGuardDialog(load_thresholds())


def test_result_uses_full_preview_area_at_small_size(qtbot, monkeypatch, tmp_path):
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg._auto_select_meeting_source = lambda: None
    dlg.resize(1000, 660)
    dlg.show()
    dlg.chk_beep.setChecked(False)
    dlg._start()
    qtbot.waitUntil(lambda: dlg.btn_result.isEnabled())
    # Finish the pending layout pass for the first scan status before comparing pages.
    mgd.QApplication.processEvents()
    assert dlg.findChild(mgd.QScrollArea).horizontalScrollBar().maximum() == 0
    live_size = dlg.lbl_preview.size()
    dlg.btn_result.click()
    assert dlg.scan_image.isVisible() and dlg.scan_image.size() == live_size
    assert dlg.scan_image.height() >= 320
    assert dlg.btn_stop.isVisible() and dlg.btn_stop.isEnabled()
    dlg.btn_result.click()
    assert dlg.lbl_preview.isVisible()
    dlg._stop()


def test_meeting_dialog_screen_session_alerts_and_evidence(
    qapp, qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg.chk_beep.setChecked(False)
    dlg.spin_interval.setValue(3)
    dlg._start()
    qtbot.waitUntil(lambda: len(dlg._records) == 1, timeout=5000)
    # Lần nghi vấn đầu tiên chỉ là cảnh báo sớm (chưa đủ 2/3).
    assert dlg._alert_count == 0
    assert "nghi vấn" in dlg.banner.text()
    qtbot.waitUntil(lambda: len(dlg._records) == 2, timeout=8000)
    try:
        assert dlg.table.rowCount() == 2
        assert dlg._alert_count == 1
        assert "CẢNH BÁO" in dlg.banner.text()
        assert dlg._session_dir is not None
        payload = json.loads(
            (dlg._session_dir / "meeting_guard.json").read_text(encoding="utf-8")
        )
        assert payload["kind"] == "meeting_guard_session"
        assert payload["alert_scans"] == 1
        assert payload["suspicious_scans"] == 2
        assert payload["source"].startswith("screen:")
        assert payload["scans"][0]["evidence_file"].startswith("frames/")
        assert (dlg._session_dir / payload["scans"][0]["evidence_file"]).is_file()
        assert (dlg._session_dir / payload["scans"][1]["evidence_file"]).is_file()
        assert dlg.btn_open_folder.isEnabled()
    finally:
        dlg._stop()
        dlg.close()
    assert dlg.btn_start.isEnabled()
    assert dlg._closed is True
    assert (dlg._session_dir / "meeting_guard.md").is_file()


class _FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return True

    def read(self):
        return True, np.full((240, 320, 3), 90, np.uint8)

    def release(self) -> None:
        self.released = True


def test_meeting_dialog_camera_source_releases_device(
    qapp, qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cap = _FakeCapture()
    monkeypatch.setattr(mgd, "open_camera_capture", lambda _idx: cap)
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg.chk_beep.setChecked(False)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("camera"))
    assert dlg._source() == "camera"
    assert dlg.cmb_target.count() == 4
    dlg._start()
    qtbot.waitUntil(lambda: len(dlg._records) == 1, timeout=5000)
    try:
        payload = json.loads(
            (dlg._session_dir / "meeting_guard.json").read_text(encoding="utf-8")
        )
        assert payload["source"] == "camera:[0]"
        assert payload["camera_index"] == 0
    finally:
        dlg._stop()
        dlg.close()
    qtbot.waitUntil(lambda: cap.released)
    assert cap.released is True


def test_mask_own_window_blacks_dialog_region(
    qapp, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtCore import QRect

    dlg = mgd.MeetingGuardDialog(load_thresholds())
    monkeypatch.setattr(dlg, "isVisible", lambda: True)
    monkeypatch.setattr(dlg, "frameGeometry", lambda: QRect(100, 100, 200, 150))

    class _FakeScreen:
        def geometry(self) -> QRect:
            return QRect(0, 0, 800, 600)

    monkeypatch.setattr(dlg, "_current_screen", lambda: _FakeScreen())
    frame = np.full((600, 800, 3), 200, np.uint8)
    out = dlg._mask_own_window(frame)
    assert out[110, 110, 0] == 32
    assert out[0, 0, 0] == 200
    assert out[500, 700, 0] == 200
    dlg.close()


class _ClosedCapture:
    def __init__(self) -> None:
        self.released = False

    def isOpened(self) -> bool:
        return False

    def release(self) -> None:
        self.released = True


def test_meeting_dialog_camera_open_failure(
    qapp, qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cap = _ClosedCapture()
    monkeypatch.setattr(mgd, "open_camera_capture", lambda _idx: cap)
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("camera"))
    dlg._start()
    qtbot.waitUntil(lambda: not dlg._running and cap.released)
    assert dlg._running is False
    assert "Không mở được camera" in dlg.banner.text()
    assert cap.released is True
    dlg.close()


@pytest.mark.parametrize("stall", ["open", "read"])
def test_meeting_slow_camera_drops_late_frame(qtbot, monkeypatch, tmp_path, stall):
    import threading

    entered, resume = threading.Event(), threading.Event()
    owners = []

    class Camera(_FakeCapture):
        def read(self):
            owners.append(threading.get_ident())
            if stall == "read":
                entered.set()
                resume.wait(3)
            return super().read()

        def release(self):
            owners.append(threading.get_ident())
            super().release()

    cap = Camera()

    def slow_open(index):
        owners.append(threading.get_ident())
        if stall == "open":
            entered.set()
            resume.wait(3)
        return cap

    monkeypatch.setattr(mgd, "open_camera_capture", slow_open)
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("camera"))
    dlg._start()
    try:
        qtbot.waitUntil(entered.is_set)
        assert owners[0] != threading.get_ident()
        dlg._stop()
        assert not cap.released
        dlg._start()
        assert not dlg._running
    finally:
        resume.set()
    qtbot.waitUntil(lambda: cap.released)
    assert len(set(owners)) == 1
    assert not dlg._records and dlg._camera is None


def test_meeting_black_camera_expires_without_scanning(qtbot, monkeypatch, tmp_path):
    cap = _FakeCapture()
    monkeypatch.setattr(cap, "read", lambda: (True, np.zeros((48, 64, 3), np.uint8)))
    monkeypatch.setattr(mgd, "open_camera_capture", lambda _: cap)
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("camera"))
    dlg._start()
    qtbot.wait(160)
    assert dlg._running and not dlg._records
    dlg._camera.last_signal -= 11
    dlg._preview_tick()
    assert not dlg._running and "10 giây" in dlg.banner.text()
    qtbot.waitUntil(lambda: cap.released)


def test_is_meeting_window_title_matches_meet_zoom_teams() -> None:
    from imageguard.ui.widgets import window_capture as wc

    assert wc.is_meeting_window_title("Nhóm đồ án - Google Meet - Google Chrome")
    assert wc.is_meeting_window_title("Meet - Microsoft Edge")
    assert wc.is_meeting_window_title("Zoom Meeting")
    assert wc.is_meeting_window_title("Họp tuần | Microsoft Teams")
    assert not wc.is_meeting_window_title("ImageGuard Forensics")
    assert not wc.is_meeting_window_title("main.py - Visual Studio Code")
    assert not wc.is_meeting_window_title("")


def test_sort_windows_for_meeting_prioritizes_meeting_windows() -> None:
    from imageguard.ui.widgets import window_capture as wc

    windows = [
        wc.WindowInfo(99, "main.py - Visual Studio Code", False),
        wc.WindowInfo(7, "Weekly Sync - Google Meet", True),
    ]
    ordered = wc.sort_windows_for_meeting(windows)
    assert ordered[0].window_id == 7
    assert ordered[1].window_id == 99


def test_sort_windows_prefers_meet_tab_in_browser_over_loose_title() -> None:
    from imageguard.ui.widgets import window_capture as wc

    # "Google Meet" xuất hiện trong nhiều tiêu đề (ghi chú, tab khác) — cửa sổ
    # trình duyệt đang mở Meet phải được tự chọn trước.
    windows = [
        wc.WindowInfo(5, ">> Google Meet deepfake monitoring", True),
        wc.WindowInfo(8, "Google Meet - Google Chrome", True),
        wc.WindowInfo(9, "Bài tập - Microsoft Edge", False),
    ]
    ordered = wc.sort_windows_for_meeting(windows)
    assert ordered[0].window_id == 8
    assert [w.window_id for w in ordered[1:]] == [5, 9]


def test_meeting_dialog_window_source_session_and_payload(
    qapp, qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_windows = [
        mgd.WindowInfo(99, "main.py - Visual Studio Code", False),
        mgd.WindowInfo(4321, "Nhóm 1 - Google Meet - Google Chrome", True),
    ]
    monkeypatch.setattr(mgd, "list_visible_windows", lambda: fake_windows)
    monkeypatch.setattr(mgd, "window_exists", lambda wid: wid == 4321)
    monkeypatch.setattr(mgd, "window_caption", lambda wid: fake_windows[1].title)
    monkeypatch.setattr(mgd, "window_minimized", lambda wid: False)
    monkeypatch.setattr(
        mgd,
        "grab_window_bgr",
        lambda wid: np.zeros((240, 320, 3), np.uint8) if wid == 4321 else None,
    )
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg.chk_beep.setChecked(False)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("window"))
    # Cửa sổ Google Meet được ưu tiên chọn sẵn sau khi sắp xếp.
    assert dlg.cmb_target.count() == 2
    assert dlg.cmb_target.currentData() == 4321
    assert "họp trực tuyến" in dlg.cmb_target.itemText(0)
    assert dlg.btn_refresh_windows.isVisibleTo(dlg)
    dlg._start()
    qtbot.waitUntil(lambda: len(dlg._records) == 1, timeout=5000)
    try:
        payload = json.loads(
            (dlg._session_dir / "meeting_guard.json").read_text(encoding="utf-8")
        )
        assert payload["source"] == "window:Nhóm 1 - Google Meet - Google Chrome"
        assert payload["window_title"] == "Nhóm 1 - Google Meet - Google Chrome"
        assert payload["camera_index"] is None
        markdown = (dlg._session_dir / "meeting_guard.md").read_text(encoding="utf-8")
        assert "- Cửa sổ: Nhóm 1 - Google Meet - Google Chrome" in markdown
    finally:
        dlg._stop()
        dlg.close()


def test_meeting_dialog_window_refresh_repopulates(
    qapp, qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = iter(
        [
            [],
            [mgd.WindowInfo(55, "Weekly Sync - Google Meet", True)],
        ]
    )
    monkeypatch.setattr(mgd, "list_visible_windows", lambda: next(calls))
    monkeypatch.setattr(mgd, "window_exists", lambda _wid: False)
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    qtbot.addWidget(dlg)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("window"))
    assert dlg.cmb_target.count() == 0
    dlg.btn_refresh_windows.click()
    # Lần làm mới thấy cửa sổ Meet → chọn sẵn cửa sổ đó.
    assert dlg.cmb_target.count() == 1
    assert dlg.cmb_target.currentData() == 55
    dlg._start()
    assert dlg._running is False  # cửa sổ không tồn tại thật → không chạy
    assert "Không tìm thấy cửa sổ" in dlg.banner.text()
    dlg.close()


def test_meeting_dialog_window_missing_blocks_start(
    qapp, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(mgd, "list_visible_windows", list)
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    dlg.cmb_source.setCurrentIndex(dlg.cmb_source.findData("window"))
    dlg._start()
    assert dlg._running is False
    assert "Không tìm thấy cửa sổ" in dlg.banner.text()
    dlg.close()


def test_overlay_cache_is_bounded(
    qapp, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    dlg = _prepare_dialog(monkeypatch, tmp_path)
    for idx in range(45):
        dlg._cache_overlay(idx, np.zeros((100, 200, 3), np.uint8))
    assert len(dlg._overlay_cache) == mgd._OVERLAY_CACHE_MAX
    assert 4 not in dlg._overlay_cache
    assert 44 in dlg._overlay_cache
    dlg.close()


def test_qimage_roundtrip(qapp) -> None:
    from PySide6.QtGui import QImage

    img = QImage(32, 24, QImage.Format.Format_RGB888)
    img.fill(0xFF0000)
    bgr = mgd.qimage_to_bgr(img)
    assert bgr.shape == (24, 32, 3)
    assert bgr[0, 0].tolist() == [0, 0, 255]


def test_meeting_dialog_auto_selects_window_and_stops_on_capture_failures(
    qapp, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_windows = [
        mgd.WindowInfo(101, "Google Meet - Google Chrome", True),
    ]
    monkeypatch.setattr(mgd, "list_visible_windows", lambda: fake_windows)
    monkeypatch.setattr(mgd, "window_exists", lambda wid: wid == 101)
    monkeypatch.setattr(mgd, "window_caption", lambda wid: fake_windows[0].title)
    monkeypatch.setattr(mgd, "window_minimized", lambda wid: False)
    monkeypatch.setattr(mgd, "grab_window_bgr", lambda _wid: None)
    monkeypatch.setattr(mgd, "FrameAnalyzer", _StubAnalyzer)
    monkeypatch.setattr(mgd, "data_root", lambda: tmp_path)

    dlg = mgd.MeetingGuardDialog(load_thresholds())
    try:
        dlg._auto_select_meeting_source()
        assert dlg._source() == "window"
        assert dlg.cmb_target.currentData() == 101
        dlg._running = True
        dlg._btn_running(True)
        for _ in range(5):
            dlg._begin_scan()
        assert dlg._running is False
        assert "5 lần" in dlg.lbl_status.text()
    finally:
        dlg.close()
