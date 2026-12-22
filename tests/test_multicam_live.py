"""Fresh-pair policy, worker cancellation and the Studio monitoring window."""

import threading
import time
from types import SimpleNamespace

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


def test_invalid_frame_shape_is_rejected_and_reported(ts, monkeypatch):
    class BadCapture:
        def __init__(self):
            self.released = 0

        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((40, 64), dtype=np.uint8)

        def release(self):
            self.released += 1

    camera = BadCapture()
    monkeypatch.setattr(live, "open_camera_capture", lambda _idx: camera)
    session = live.LivePair((0, 1), ts)
    session.start()
    try:
        _wait(lambda: "Mất tín hiệu" in session.snapshot()[2])
        feeds, scan, _ = session.snapshot()
        assert feeds[0].frame is None and feeds[1].frame is None and scan is None
    finally:
        session.stop()
        _wait(lambda: not session.running())
    assert camera.released >= 1


@pytest.mark.parametrize("single,side", [(True, 0), (False, 0), (False, 1)])
def test_livepair_transient_dark_hides_pair_then_reuses_only_texture(
    ts, monkeypatch, single, side
):
    session = live.LivePair(
        (0, 0 if single else 1), ts, comparison=SimpleNamespace(single=single)
    )
    clock = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    original = np.full((12, 16, 3), 70, np.uint8)
    good = live.Feed(1, clock[0], original, "")
    session._publish(0, good)
    if not single:
        session._publish(1, good)
    texture = object()
    session._texture = texture
    session._rendered = (good, good)
    session._scan = live.Scan(1, clock[0], 0, 0, _result())
    epoch = session._epoch
    source_epoch = session._source_epoch
    cam = Capture(0)
    monkeypatch.setattr(live, "open_camera_capture", lambda _: cam)
    observations = []

    def advance(_delay):
        pair, scan, note = session.snapshot()
        observations.append((session._texture, pair[1].frame, scan, note))
        clock[0] += 0.033
        if cam.reads == 2:
            cam.level = 90
        elif cam.reads == 3:
            session.cancel.set()
        return session.cancel.is_set()

    monkeypatch.setattr(session.cancel, "wait", advance)
    session._read(side, side)
    assert len(observations) == 3 and cam.released == 1
    assert all("Ảnh đen" in item[3] for item in observations[:2])
    assert all(item[1] is None and item[2] is None for item in observations)
    assert all(item[0] is texture for item in observations)
    assert session._source_epoch == source_epoch and session._epoch > epoch


@pytest.mark.parametrize("loss", ["third_dark", "slow_recovery", "invalid", "disconnect"])
def test_livepair_dark_budget_invalidates_inflight_generation(ts, monkeypatch, loss):
    clock = [20.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    renderer = SimpleNamespace(single=True, prepare=lambda: None)
    session = live.LivePair((0, 0), ts, comparison=renderer)
    frame = np.full((16, 24, 3), 90, np.uint8)
    session._publish(0, live.Feed(1, clock[0], frame, ""))
    texture = object()
    session._texture = texture
    cam = Capture(0)
    monkeypatch.setattr(live, "open_camera_capture", lambda _: cam)
    observations = []

    def read():
        cam.reads += 1
        if cam.reads == 1 or loss == "third_dark" and cam.reads <= 3:
            return True, np.zeros_like(frame)
        if cam.reads == 2 and loss == "disconnect":
            return False, None
        if cam.reads == 2 and loss == "invalid":
            return True, np.zeros((12, 12), np.uint8)
        if loss == "slow_recovery":
            clock[0] += 0.2
        return True, frame

    cam.read = read

    def advance(_delay):
        clock[0] += 0.03
        if cam.reads:
            observations.append(session._texture)
        if cam.reads >= (4 if loss == "third_dark" else 2):
            session.cancel.set()
        return session.cancel.is_set()

    def generate(_frame):
        session._read(0, 0)
        session.cancel.clear()
        return object()

    renderer.generate = generate
    monkeypatch.setattr(session.cancel, "wait", advance)
    session._generate()
    assert observations[0] is texture
    assert observations[-1] is None and session._texture is None
    assert session._source_epoch > 0


def test_livepair_slow_generation_skips_old_work_and_does_not_sleep_again(ts, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    renderer = SimpleNamespace(single=True, prepare=lambda: None)
    session = live.LivePair((0, 0), ts, comparison=renderer)
    frame = np.full((16, 24, 3), 90, np.uint8)
    session._publish(0, live.Feed(1, clock[0], frame, ""))
    starts, waits = [], []

    def generate(target):
        starts.append((clock[0], int(target[0, 0, 0])))
        if len(starts) == 1:
            clock[0] += 4.0
            session._publish(0, live.Feed(2, clock[0], frame + 1, ""))
            session._publish(0, live.Feed(3, clock[0], frame + 2, ""))
        return object()

    def advance(delay):
        waits.append(delay)
        clock[0] += delay
        if len(waits) >= 8:
            session.cancel.set()
        return session.cancel.is_set()

    renderer.generate = generate
    monkeypatch.setattr(session.cancel, "wait", advance)
    session._generate()
    assert [level for _, level in starts] == [90, 92]
    assert starts[1][0] - starts[0][0] == pytest.approx(4.0)
    assert all(delay > 0 for delay in waits[-3:])


def test_livepair_blocked_dark_reader_expires_despite_other_camera(ts, monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    session = live.LivePair((0, 1), ts, comparison=SimpleNamespace(single=False))
    frame = np.full((12, 16, 3), 100, np.uint8)
    session._publish(0, live.Feed(1, clock[0], frame, ""))
    session._publish(1, live.Feed(1, clock[0], frame, ""))
    texture = object()
    session._texture = texture
    session._publish(0, live.Feed(2, clock[0], None, "Ảnh đen"), dark=True)
    clock[0] += 0.10
    session._publish(1, live.Feed(2, clock[0], frame, ""))
    assert session._texture is texture
    clock[0] += 0.06
    assert "Ảnh đen" in session.snapshot()[2]
    assert session._texture is None and session._source_epoch == 1
    session._publish(0, live.Feed(3, clock[0], frame, ""))
    assert session.snapshot()[0][1].frame is None
    assert session._source_epoch == 1


def test_preview_scale_fits_label_without_distortion_or_mutation():
    from imageguard.ui.widgets.multicam_live_dialog import _preview_bgr

    frame = np.arange(48 * 64 * 3, dtype=np.uint32).reshape(48, 64, 3).astype(np.uint8)
    original = frame.copy()
    display = _preview_bgr(frame, 50, 50)
    assert display.shape == (38, 50, 3)
    assert display.dtype == np.uint8 and display.flags.c_contiguous
    np.testing.assert_array_equal(frame, original)

    # An already fitting frame is returned as a contiguous copy without
    # resizing, and a tiny box still yields a valid allocation.
    same = _preview_bgr(frame, 64, 48)
    np.testing.assert_array_equal(same, frame)
    tiny = _preview_bgr(frame, 0, 0)
    assert tiny.shape == (1, 1, 3) and tiny.dtype == np.uint8


def test_livepair_generation_error_retires_texture_before_retry(ts, monkeypatch):
    def fail(_frame):
        raise RuntimeError("test failure")

    renderer = SimpleNamespace(single=True, prepare=lambda: None, generate=fail)
    session = live.LivePair((0, 0), ts, comparison=renderer)
    frame = np.full((12, 16, 3), 100, np.uint8)
    session._publish(0, live.Feed(1, time.monotonic(), frame, ""))
    session._texture = object()
    waits = []

    def advance(delay):
        waits.append(delay)
        if len(waits) == 2:
            assert session._texture is None
            assert "Lỗi mô hình" in session.snapshot()[2]
            session.cancel.set()
        return session.cancel.is_set()

    monkeypatch.setattr(session.cancel, "wait", advance)
    session._generate()
    assert waits[-1] >= 1


def test_multicam_dialog_explains_inconclusive_pair(qtbot):
    from imageguard.ui.widgets.multicam_live_dialog import MultiCamLiveDialog

    session = SimpleNamespace(
        comparison=None, single=False, indices=(0, 1), running=lambda: False, stop=lambda: None,
    )
    dlg = MultiCamLiveDialog(None, session, ("A", "B"))
    qtbot.addWidget(dlg)
    for status in ("duplicate_frame", "multiple_faces", "region_conflict", "sensor_conflict"):
        result = {"left": {}, "right": {}, "verdict": Verdict.INCONCLUSIVE, "identity_status": status}
        dlg._render_scan(live.Scan(1, 5, 0.01, 0.2, result), 6)
        assert detector.IDENTITY_STATUS_VI[status] in dlg.verdict.text()
    dlg.close()


def test_multicam_dialog_hidpi_pixmap_and_split_alignment(qtbot, ts, monkeypatch):
    from imageguard.ui.widgets.multicam_live_dialog import MultiCamLiveDialog

    frame = np.full((360, 640, 3), (20, 40, 210), dtype=np.uint8)
    original = np.full((360, 640, 3), (210, 40, 20), dtype=np.uint8)
    feeds = (
        live.Feed(1, time.monotonic(), original, ""),
        live.Feed(1, time.monotonic(), frame, "", original=original),
    )
    session = SimpleNamespace(
        comparison=object(),
        single=True,
        indices=(0, 0),
        start=lambda: None,
        stop=lambda: None,
        running=lambda: False,
        snapshot=lambda: (feeds, None, "Đang quét"),
    )
    dlg = MultiCamLiveDialog(None, session, ("A", "B"))
    qtbot.addWidget(dlg)
    dlg._started = True
    for preview in dlg.previews:
        preview.resize(320, 180)
        monkeypatch.setattr(preview, "devicePixelRatioF", lambda: 1.5)
    captured = []
    orig_set_pixmap = dlg.previews[1].setPixmap

    def spy_set_pixmap(pm):
        captured.append(pm)
        orig_set_pixmap(pm)

    monkeypatch.setattr(dlg.previews[1], "setPixmap", spy_set_pixmap)
    dlg.wipe.setValue(50)
    dlg._tick()
    assert len(captured) == 1
    pix = captured[0]
    assert not pix.isNull()
    assert pix.devicePixelRatio() == pytest.approx(1.5)
    assert pix.width() == 480 and pix.height() == 270
    img = pix.toImage()
    # Left half shows original (blue in BGR -> high blue, low red)
    left = img.pixelColor(20, img.height() // 2)
    right = img.pixelColor(img.width() - 20, img.height() // 2)
    assert left.blue() > 180 and left.red() < 60
    assert right.red() > 180 and right.blue() < 60


def test_multicam_dialog_has_maximize_and_deepfake_toggle(qtbot):
    from PySide6.QtWidgets import QWidget

    from imageguard.ui.widgets.multicam_live_dialog import MultiCamLiveDialog

    # Standalone (no parent switcher): maximize button present, toggle hidden.
    plain_session = SimpleNamespace(
        comparison=None,
        single=False,
        indices=(0, 1),
        running=lambda: False,
        stop=lambda: None,
    )
    standalone = MultiCamLiveDialog(None, plain_session, ("A", "B"))
    qtbot.addWidget(standalone)
    assert bool(standalone.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)
    assert standalone.btn_toggle_deepfake.isHidden()
    standalone.close()

    # With parent switcher: button toggles plain <-> live Deepfake pair mode.
    switched = []

    class _Parent(QWidget):
        def _request_pair_monitor_switch(self, want_demo: str) -> None:
            switched.append(want_demo)

    parent = _Parent()
    qtbot.addWidget(parent)

    dlg_real = MultiCamLiveDialog(parent, plain_session, ("A", "B"))
    qtbot.addWidget(dlg_real)
    assert not dlg_real.btn_toggle_deepfake.isHidden()
    assert dlg_real.btn_toggle_deepfake.text() == "Gắn Deepfake Camera phụ"
    dlg_real.btn_toggle_deepfake.click()
    assert switched == ["pair"]
    dlg_real.close()

    demo_session = SimpleNamespace(
        comparison=object(),
        single=False,
        indices=(0, 1),
        running=lambda: False,
        stop=lambda: None,
    )
    dlg_demo = MultiCamLiveDialog(parent, demo_session, ("A", "B"))
    qtbot.addWidget(dlg_demo)
    assert not dlg_demo.btn_toggle_deepfake.isHidden()
    assert dlg_demo.btn_toggle_deepfake.text() == "Xem 2 camera gốc"
    dlg_demo.btn_toggle_deepfake.click()
    assert switched == ["pair", ""]
    dlg_demo.close()
