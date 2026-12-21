"""Fresh-pair policy, worker cancellation and the Studio monitoring window."""

import threading
import time

import numpy as np
import pytest
from PySide6.QtCore import Qt

from imageguard.core.enums import Verdict
from imageguard.evaluation import multicam_live as live
from imageguard.forensics.ml import multi_camera_forensics as detector
from imageguard.services.analysis_service import AnalysisService
from imageguard.ui.widgets import live_demo_dialog as studio


class Capture:
    def __init__(self, level):
        self.level = level
        self.released = 0
        self.reads = 0

    def isOpened(self):
        return True

    def read(self):
        self.reads += 1
        if self.level is None:
            return False, None
        return True, np.full((100, 128, 3), self.level, np.uint8)

    def release(self):
        self.released += 1


@pytest.fixture
def devices(monkeypatch):
    cams = {0: Capture(80), 1: Capture(160)}
    monkeypatch.setattr(live, "open_camera_capture", cams.__getitem__)
    return cams


def test_reject_stale_or_unpaired(ts):
    frame = np.full((4, 4, 3), 80, np.uint8)
    a = live.Feed(1, 10.0, frame, "")
    b = live.Feed(2, 10.05, frame, "")
    assert not live.pair_issue((a, b), 10.1)
    assert live.pair_issue((a, b), 11.1)
    assert live.pair_issue((a, live.Feed(3, 10.3, frame, "")), 10.31)
    with pytest.raises(ValueError):
        live.LivePair((1, 1), ts)


def _wait(predicate, timeout=5):
    end = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > end:
            pytest.fail("Timed out waiting for session state")
        time.sleep(0.01)


def _result():
    return {
        "verdict": Verdict.INCONCLUSIVE,
        "identity_status": "gray_zone",
        "cos_id": 0.41,
        "left": {"physics_score": 0.2},
        "right": {"ml_score": 0.3},
        "pose_sync": {"ear_diff": 0.023, "mar_diff": 0.046},
    }


def test_stop_during_inference_discards_late_result(ts, devices, monkeypatch):
    entered, resume = threading.Event(), threading.Event()

    def slow(a, b, cfg, cancel, **kwargs):
        entered.set()
        resume.wait(5)
        return _result()

    monkeypatch.setattr(detector, "analyze_dual_camera_pair", slow)
    session = live.LivePair((0, 1), ts)
    session.start()
    try:
        assert entered.wait(5)
        _wait(lambda: devices[0].reads >= 5)
        session.stop()
        _wait(lambda: all(cam.released == 1 for cam in devices.values()))
    finally:
        session.stop()
        resume.set()
        _wait(lambda: not session.running())
    assert session.snapshot()[1] is None
    with pytest.raises(RuntimeError):
        session.start()


def test_missing_signal_recovers_without_reusing_old_result(ts, devices, monkeypatch):
    calls = []

    def analyze(a, b, cfg, cancel, **kwargs):
        calls.append((int(a[0, 0, 0]), int(b[0, 0, 0])))
        return _result()

    monkeypatch.setattr(detector, "analyze_dual_camera_pair", analyze)
    devices[0].level = 0
    session = live.LivePair((0, 1), ts)
    session.start()
    try:
        _wait(lambda: "Ảnh đen" in session.snapshot()[2])
        assert not calls
        devices[0].level = 80
        _wait(lambda: session.snapshot()[1] is not None)
        devices[1].level = None
        _wait(lambda: "Mất tín hiệu" in session.snapshot()[2])
        assert session.snapshot()[1] is None
        devices[1].level = 140
        _wait(lambda: session.snapshot()[1] is not None)
        assert calls[0] == (80, 160) and calls[-1] == (80, 140)
    finally:
        session.stop()
        _wait(lambda: not session.running())


def test_studio_continuous_scan_and_restart(qtbot, ts, devices, monkeypatch, tmp_path):
    monkeypatch.setattr(
        studio, "friendly_camera_names", lambda: ["Webcam", "USB Camera"]
    )
    monkeypatch.setattr(studio, "load_preferred_camera", lambda _: 0)
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None
    )
    monkeypatch.setattr(detector, "analyze_dual_camera_pair", lambda *a, **k: _result())
    d = studio.LiveDemoStudioDialog(AnalysisService(ts), out_dir=tmp_path)
    qtbot.addWidget(d)
    d.show()
    d.btn_pair_live.click()
    monitor = d._pair_monitor
    qtbot.waitUntil(lambda: "Cặp #2" in monitor.timing.text(), timeout=10000)
    assert all(not box.pixmap().isNull() for box in monitor.previews)
    assert "0,023" in monitor.metrics.text()
    assert "0,300" in monitor.scores[1].text()
    monitor.stop_button.click()
    qtbot.waitUntil(lambda: d._pair_monitor is None)
    assert all(cam.released == 1 for cam in devices.values())
    d.btn_pair_live.click()
    second = d._pair_monitor
    qtbot.waitUntil(lambda: second.session.snapshot()[1] is not None)
    qtbot.keyClick(second, Qt.Key.Key_Escape)
    qtbot.waitUntil(lambda: d._pair_monitor is None)
    assert all(cam.released == 2 for cam in devices.values())
    assert not list(tmp_path.rglob("*.png"))


def test_inflight_scan_cannot_cross_signal_loss(ts, devices, monkeypatch):
    entered, resume = threading.Event(), threading.Event()

    def analyze(a, b, cfg, cancel, **kwargs):
        if not entered.is_set():
            entered.set()
            resume.wait(5)
            return {**_result(), "cos_id": 0.99}
        return _result()

    monkeypatch.setattr(detector, "analyze_dual_camera_pair", analyze)
    session = live.LivePair((0, 1), ts)
    session.start()
    try:
        assert entered.wait(5)
        devices[0].level = 0
        _wait(lambda: "Ảnh đen" in session.snapshot()[2])
        devices[0].level = 100
        _wait(lambda: not session.snapshot()[0][0].issue)
        resume.set()
        _wait(lambda: session.snapshot()[1] is not None)
        scan = session.snapshot()[1]
        assert scan.number == 1 and scan.result["cos_id"] == 0.41
    finally:
        resume.set()
        session.stop()
        _wait(lambda: not session.running())
