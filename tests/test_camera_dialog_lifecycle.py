"""Controlled device waits exercise the actual Qt dialog slots."""

from __future__ import annotations

import threading

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt, QTimer

from imageguard.ui.widgets import camera_dialog as camera


@pytest.fixture
def device(qtbot, tmp_path):
    path = tmp_path / "camera.png"
    Image.fromarray(np.full((80, 96, 3), 100, np.uint8)).save(path)
    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    dialog._burst_enabled = False
    dialog.chk_burst.setChecked(False)
    dialog.lbl_probe_info.setText("")
    qtbot.addWidget(dialog)
    dialog.show()
    entered, release = threading.Event(), threading.Event()
    threads = []

    def wait():
        threads.append(threading.get_ident())
        entered.set()
        release.wait(1)

    yield dialog, path, entered, release, threads, wait
    release.set()
    qtbot.waitUntil(lambda: getattr(dialog, "_worker", None) is None, timeout=3000)


@pytest.mark.parametrize("operation", ["probe", "preview", "capture"])
def test_camera_io_keeps_gui_responsive_and_prevents_overlap(qtbot, monkeypatch, device, operation):
    dialog, path, entered, release, threads, wait = device
    gui_thread = threading.get_ident()

    def slow_probe(**_kwargs):
        wait()
        return [0, 2]

    def slow_capture(_index, _directory):
        wait()
        return path

    monkeypatch.setattr(camera, "probe_camera_indices", slow_probe)
    monkeypatch.setattr(camera, "capture_device_frame", slow_capture)
    heartbeat = []
    QTimer.singleShot(0, lambda: heartbeat.append(True))
    getattr(dialog, {"probe": "probe_ports", "preview": "preview_now", "capture": "capture_now"}[operation])()
    try:
        qtbot.waitUntil(entered.is_set)
        assert len(threads) == 1
        assert threads[0] != gui_thread
        qtbot.waitUntil(lambda: bool(heartbeat))
        assert not release.is_set()
        assert not dialog.btn_probe.isEnabled()
        assert not dialog.btn_capture.isEnabled()
        assert not dialog.btn_preview.isEnabled()
        assert dialog.btn_cancel.isEnabled()
        dialog.probe_ports()
        dialog.capture_now()
        assert len(threads) == 1
    finally:
        release.set()
    qtbot.waitUntil(lambda: dialog._worker is None)


@pytest.mark.parametrize("operation", ["probe", "preview", "capture"])
def test_close_during_device_wait_discards_late_results(qtbot, monkeypatch, device, operation):
    dialog, path, entered, release, _threads, wait = device

    def slow_probe(**_kwargs):
        wait()
        return [0, 2]

    def slow_capture(_index, _directory):
        wait()
        return path

    monkeypatch.setattr(camera, "probe_camera_indices", slow_probe)
    monkeypatch.setattr(camera, "capture_device_frame", slow_capture)
    accepted = []
    dialog.accepted.connect(lambda: accepted.append(True))
    getattr(dialog, {"probe": "probe_ports", "preview": "preview_now", "capture": "capture_now"}[operation])()
    qtbot.waitUntil(entered.is_set)
    dialog.reject()
    assert not dialog.isVisible()
    release.set()
    qtbot.waitUntil(lambda: getattr(dialog, "_worker", None) is None)
    assert accepted == []
    assert dialog.captured_path is None
    assert dialog.lbl_probe_info.text() == ""
    if operation == "capture":
        assert not path.exists()


def test_probe_failure_is_displayed_and_retry_works(qtbot, monkeypatch, device):
    dialog, *_ = device

    def fail(**_kwargs):
        raise RuntimeError("camera driver unavailable")

    monkeypatch.setattr(camera, "probe_camera_indices", fail)
    dialog.probe_ports()
    qtbot.waitUntil(lambda: "camera driver unavailable" in dialog.lbl_err.text())
    qtbot.waitUntil(lambda: dialog.btn_probe.isEnabled())
    monkeypatch.setattr(camera, "probe_camera_indices", lambda **_kwargs: [0, 2])
    dialog.probe_ports()
    qtbot.waitUntil(lambda: "[0, 2]" in dialog.lbl_probe_info.text())
    assert dialog.lbl_err.text() == ""
    assert dialog.spin_usb.value() == 2


def test_preview_diagnostic_failure_is_displayed(qtbot, monkeypatch, device):
    dialog, path, *_ = device
    monkeypatch.setattr(camera, "capture_device_frame", lambda *_args: path)

    def fail(*_args, **_kwargs):
        raise RuntimeError("preview diagnostics unavailable")

    monkeypatch.setattr(camera, "analyze_camera_frame_ipkit", fail)
    dialog.preview_now()
    qtbot.waitUntil(lambda: "preview diagnostics unavailable" in dialog.lbl_err.text())
    qtbot.waitUntil(lambda: dialog.btn_preview.isEnabled())


def test_invalid_preview_is_reported(qtbot, monkeypatch, device):
    dialog, path, *_ = device
    path.write_bytes(b"unreadable image")
    monkeypatch.setattr(camera, "capture_device_frame", lambda *_args: path)
    dialog.preview_now()
    qtbot.waitUntil(lambda: bool(dialog.lbl_err.text()))
    qtbot.waitUntil(lambda: dialog.btn_preview.isEnabled())


def test_capture_uses_source_values_from_dispatch(qtbot, monkeypatch, device):
    dialog, path, entered, release, threads, wait = device
    requests = []

    def slow_iot(url, directory):
        requests.append((url, directory))
        wait()
        return path

    monkeypatch.setattr(camera, "capture_iot_http_frame", slow_iot)
    dialog.rad_iot.setChecked(True)
    dialog.edit_url.setText("http://camera.test/first.jpg")
    accepted_threads = []
    dialog.accepted.connect(lambda: accepted_threads.append(threading.get_ident()))
    dialog.capture_now()
    try:
        qtbot.waitUntil(entered.is_set)
        dialog.edit_url.setText("http://camera.test/second.jpg")
        assert requests == [("http://camera.test/first.jpg", path.parent)]
    finally:
        release.set()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert dialog.captured_path == path
    qtbot.mouseClick(dialog.btn_accept_frame, Qt.MouseButton.LeftButton)
    assert accepted_threads == [threading.get_ident()]
    assert threads[0] != accepted_threads[0]


def test_reopened_dialog_ignores_cancelled_capture_and_allows_new_probe(qtbot, monkeypatch, device):
    dialog, path, entered, release, _threads, wait = device

    def slow_capture(*_args):
        wait()
        return path

    monkeypatch.setattr(camera, "capture_device_frame", slow_capture)
    dialog.capture_now()
    qtbot.waitUntil(entered.is_set)
    dialog.close()
    dialog.show()
    release.set()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert dialog.isVisible()
    assert dialog.captured_path is None
    assert dialog.btn_capture.isEnabled()
    monkeypatch.setattr(camera, "probe_camera_indices", lambda **_kwargs: [1])
    dialog.probe_ports()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert "[1]" in dialog.lbl_probe_info.text()


@pytest.mark.parametrize("operation", ["probe", "capture"])
def test_message_free_device_error_cannot_signal_success(qtbot, monkeypatch, device, operation):
    dialog, *_ = device

    def fail(*_args, **_kwargs):
        raise RuntimeError()

    monkeypatch.setattr(camera, "probe_camera_indices", fail)
    monkeypatch.setattr(camera, "capture_device_frame", fail)
    accepted = []
    dialog.accepted.connect(lambda: accepted.append(True))
    getattr(dialog, "probe_ports" if operation == "probe" else "capture_now")()
    qtbot.waitUntil(lambda: dialog._worker is None)
    assert accepted == []
    assert dialog.isVisible()
    assert dialog.captured_path is None
    assert "RuntimeError" in dialog.lbl_err.text()
    assert dialog.btn_capture.isEnabled()


def test_deepfake_formatting_runs_off_gui_thread(qtbot, monkeypatch, device):
    dialog, path, *_ = device
    gui_thread = threading.get_ident()
    seen = []
    monkeypatch.setattr(camera, "capture_device_frame", lambda *_args: path)

    def fake_format(frame, **_kwargs):
        seen.append(threading.get_ident())
        return "deepfake text"

    monkeypatch.setattr(camera, "format_deepfake_preview", fake_format)
    dialog.capture_now()
    qtbot.waitUntil(lambda: dialog.captured_path == path, timeout=5000)
    qtbot.waitUntil(lambda: dialog.lbl_probe_info.text() == "deepfake text", timeout=5000)
    assert seen and seen[0] != gui_thread


def test_discard_capture_artifacts_removes_unaccepted_burst(tmp_path):
    names = [f"burst_{i}.png" for i in range(4)]
    payloads = {name: f"png-{name}".encode() for name in names}
    import hashlib
    import json

    sha_map = {}
    for name, payload in payloads.items():
        (tmp_path / name).write_bytes(payload)
        sha_map[name] = hashlib.sha256(payload).hexdigest()
    primary = tmp_path / names[2]
    manifest = tmp_path / f"{primary.stem}.burst.json"
    manifest.write_text(
        json.dumps({"frames": names, "sha256": sha_map}), encoding="utf-8"
    )

    camera.discard_capture_artifacts(primary, tmp_path)

    assert not manifest.exists()
    assert all(not (tmp_path / name).exists() for name in names)


def test_discard_capture_artifacts_keeps_frame_missing_hash(tmp_path):
    import json

    primary = tmp_path / "primary.png"
    other = tmp_path / "other.png"
    primary.write_bytes(b"primary")
    other.write_bytes(b"other")
    manifest = tmp_path / "primary.burst.json"
    manifest.write_text(
        json.dumps({"frames": ["other.png", "primary.png"], "sha256": {}}),
        encoding="utf-8",
    )

    camera.discard_capture_artifacts(primary, tmp_path)

    assert not primary.exists()
    assert not manifest.exists()
    assert other.exists()


def test_camera_dialog_hidpi_preview_and_background_reader(qtbot, monkeypatch, device):
    dialog, _path, *_ = device
    assert dialog._live_timer.interval() == 33
    assert dialog.lbl_preview.minimumWidth() >= 560
    assert dialog.lbl_preview.minimumHeight() >= 315

    # Crisp HiDPI preview: does not crush to 420x180 and calls setDevicePixelRatio(2.0).
    from PySide6.QtGui import QPixmap

    dpr_calls: list[float] = []
    orig_set_dpr = QPixmap.setDevicePixelRatio

    def _spy_dpr(self, ratio: float) -> None:
        dpr_calls.append(float(ratio))
        orig_set_dpr(self, ratio)

    monkeypatch.setattr(QPixmap, "setDevicePixelRatio", _spy_dpr)
    monkeypatch.setattr(dialog, "devicePixelRatioF", lambda: 2.0)
    big = np.full((720, 1280, 3), 120, dtype=np.uint8)
    assert dialog._set_preview_bgr(big) is True
    pix = dialog.lbl_preview.pixmap()
    assert pix is not None and not pix.isNull()
    assert pix.width() > 420
    assert pix.height() > 180
    assert dpr_calls and dpr_calls[-1] == pytest.approx(2.0)

    # Small frame should not be upscaled softly (reset DPR to 1.0 to check raw pixels).
    monkeypatch.setattr(dialog, "devicePixelRatioF", lambda: 1.0)
    small = np.full((120, 160, 3), 90, dtype=np.uint8)
    assert dialog._set_preview_bgr(small) is True
    small_pix = dialog.lbl_preview.pixmap()
    assert small_pix is not None and small_pix.width() == 160 and small_pix.height() == 120

    # Background reader thread delivers frames without blocking the GUI tick.
    gui_tid = threading.get_ident()
    reader_tids: list[int] = []
    stop_evt = threading.Event()
    frame = np.full((240, 320, 3), 130, dtype=np.uint8)

    class _FakeLiveCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            reader_tids.append(threading.get_ident())
            stop_evt.wait(0.01)
            return True, frame.copy()

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeLiveCap()
    monkeypatch.setattr(camera, "_open_capture", lambda _idx: fake_cap)
    monkeypatch.setattr(camera, "detect_exposure_warning", lambda _f: None)

    dialog.start_live_preview()
    try:
        qtbot.waitUntil(lambda: dialog._live_frame_seq >= 1, timeout=2000)
        assert reader_tids and all(tid != gui_tid for tid in reader_tids)
        dialog._on_live_tick()
        assert dialog._live_shown_seq >= 1
        assert "FPS" in dialog.lbl_probe_info.text()
    finally:
        stop_evt.set()
        dialog.stop_live_preview()
    qtbot.waitUntil(lambda: dialog._live_reader_thread is None, timeout=2000)
    assert fake_cap.released is True
    assert dialog._live_reader_thread is None


@pytest.mark.parametrize("opened", [True, False])
def test_preview_open_does_not_block_gui_or_read_after_stop(qtbot, monkeypatch, tmp_path, opened):
    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    main = threading.get_ident()
    entered, resume = threading.Event(), threading.Event()
    threads, released, reads = [], [], []

    class Fake:
        def isOpened(self):
            return opened

        def read(self):
            reads.append(True)
            return False, None

        def release(self):
            released.append(threading.get_ident())

    def open_camera(index):
        threads.append((index, threading.get_ident()))
        entered.set()
        if threading.get_ident() != main:
            resume.wait(5)
        return Fake()

    monkeypatch.setattr(camera, "_open_capture", open_camera)
    dialog.start_live_preview()
    try:
        assert entered.wait(2)
        assert threads[0][0] == 0 and threads[0][1] != main
        heartbeat = []
        QTimer.singleShot(0, lambda: heartbeat.append(True))
        qtbot.waitUntil(lambda: bool(heartbeat))
        assert dialog._live_timer.isActive() and not released
        if opened:
            dialog.stop_live_preview()
            assert not released and not dialog._live_timer.isActive()
    finally:
        resume.set()
    qtbot.waitUntil(lambda: dialog._live_reader_thread is None)
    qtbot.waitUntil(lambda: not dialog._live_timer.isActive())
    assert not reads
    assert released == [threads[0][1]]
    assert ("Không mở được" in dialog.lbl_err.text()) is (not opened)


def test_preview_detector_latest_only_during_slow_inference(qtbot, monkeypatch, tmp_path):
    from imageguard.forensics.ml import face_detect

    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    main = threading.get_ident()
    entered, resume = threading.Event(), threading.Event()
    seen, displays = [], []
    pts = np.full((5, 2), 2, np.float32)

    def blocked(image, *, detect_max_side):
        seen.append((int(image[0, 0, 0]), threading.get_ident()))
        entered.set()
        if threading.get_ident() != main:
            resume.wait(5)
        return (1, 1, 10, 10), 0.95, pts

    monkeypatch.setattr(face_detect, "detect_primary_face_details", blocked)
    monkeypatch.setattr(camera, "draw_live_hud", lambda frame, **_kw: frame)
    monkeypatch.setattr(dialog, "_set_preview_bgr", lambda img: displays.append(int(img[0, 0, 0])))
    dialog._live_running = True

    def tick(seq):
        dialog._live_latest_frame = np.full((64, 64, 3), seq, dtype=np.uint8)
        dialog._live_frame_seq = seq
        dialog._on_live_tick()

    try:
        tick(1)
        assert entered.wait(2)
        assert seen[0][1] != main
        first = dialog._live_detector
        for seq in range(2, 14):
            tick(seq)
        assert len(seen) == 1 and displays == list(range(1, 14))
        resume.set()
        assert first.done.wait(2)
        tick(14)
        assert dialog._live_face is None
        assert dialog._live_detector.done.wait(2)
        dialog._on_live_tick()
        assert dialog._live_face[0] == (1, 1, 10, 10)
        assert [seq for seq, _ in seen] == [1, 14]
        assert dialog._live_tick_count == 14
    finally:
        resume.set()
        dialog.stop_live_preview()


def test_stopped_detector_cannot_publish_on_reused_frame_number(qtbot, monkeypatch, tmp_path):
    from imageguard.forensics.ml import face_detect

    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    entered, resume = threading.Event(), threading.Event()

    def detect(image, **kwargs):
        if image[0, 0, 0] == 40:
            entered.set()
            resume.wait(5)
            return (1, 1, 10, 10), 0.9, np.ones((5, 2), np.float32)
        return None

    monkeypatch.setattr(face_detect, "detect_primary_face_details", detect)
    dialog._live_running = True
    dialog._live_frame_seq = 1
    dialog._live_latest_frame = np.full((64, 64, 3), 40, np.uint8)
    dialog._on_live_tick()
    old = dialog._live_detector
    try:
        assert entered.wait(2)
        dialog.stop_live_preview()
        dialog._live_running = True
        dialog._live_frame_seq = 1
        dialog._live_tick_count = 0
        dialog._live_next_detection = 1
        dialog._live_latest_frame = np.full((64, 64, 3), 100, np.uint8)
        dialog._on_live_tick()
        current = dialog._live_detector
        assert current is not old
        resume.set()
        assert old.done.wait(2) and current.done.wait(2)
        assert old.face is not None
        dialog._on_live_tick()
        assert dialog._live_face is None
        assert dialog._live_face_frame is None
    finally:
        resume.set()
        dialog.stop_live_preview()


def test_live_reader_releases_own_capture_and_reports_invalid_frames(qtbot, monkeypatch, tmp_path):
    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    released = []
    bad = np.zeros((10, 10), dtype=np.uint8)  # grayscale, not a BGR camera frame

    class _BadCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, bad

        def release(self) -> None:
            released.append(threading.get_ident())

    monkeypatch.setattr(camera, "_open_capture", lambda _idx: _BadCap())
    dialog._live_running = True
    dialog._live_reader_loop(0)
    dialog._live_running = False
    assert released
    assert "45" in dialog._live_reader_error

    # Malformed frames must not reach cvtColor/draw_live_hud on the Qt thread.
    dialog._live_running = True
    with dialog._live_frame_lock:
        dialog._live_latest_frame = bad
        dialog._live_frame_seq = 1
        dialog._live_reader_error = ""
    dialog._on_live_tick()
    assert dialog._live_tick_count == 0
    dialog._live_running = False


def test_live_stop_does_not_release_capture_while_reader_is_blocked(qtbot, monkeypatch, tmp_path):
    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    entered, unblock = threading.Event(), threading.Event()
    released = []

    class _BlockedCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            entered.set()
            unblock.wait(3)
            return False, None

        def release(self) -> None:
            released.append(threading.get_ident())

    cap = _BlockedCap()
    monkeypatch.setattr(camera, "_open_capture", lambda _idx: cap)
    dialog.start_live_preview()
    try:
        assert entered.wait(2)
        dialog.stop_live_preview()
        # The GUI must not call release() while the reader is inside read().
        assert not released
        assert dialog._live_reader_thread is not None
    finally:
        unblock.set()
    qtbot.waitUntil(lambda: bool(released), timeout=2000)
    qtbot.waitUntil(lambda: dialog._live_reader_thread is None, timeout=2000)
    assert released[0] != threading.get_ident()


@pytest.mark.parametrize("next_action", ["restart", "probe"])
def test_live_camera_handoff_waits_for_reader_release_off_gui(
    qtbot, monkeypatch, tmp_path, next_action,
):
    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    entered, resume = threading.Event(), threading.Event()
    calls = []

    class Fake:
        def __init__(self, idx):
            self.idx = idx

        def isOpened(self):
            return self.idx == 0

        def read(self):
            entered.set()
            resume.wait(5)
            return True, np.ones((32, 32, 3), np.uint8)

        def release(self):
            calls.append(("release", self.idx))

    def open_camera(index):
        calls.append(("open", index))
        return Fake(index)

    def probe(**kwargs):
        calls.append(("probe", None))
        return []

    monkeypatch.setattr(camera, "_open_capture", open_camera)
    monkeypatch.setattr(camera, "probe_camera_indices", probe)
    dialog.start_live_preview()
    try:
        assert entered.wait(2)
        # A join on the GUI thread would stall the window for a slow driver.
        reader = dialog._live_reader_thread
        real_join = reader.join
        main = threading.get_ident()

        def join(*args, **kwargs):
            assert threading.get_ident() != main
            return real_join(*args, **kwargs)

        monkeypatch.setattr(reader, "join", join)
        if next_action == "restart":
            dialog.rad_usb.setChecked(True)
            dialog.start_live_preview()
            dialog._on_live_tick()
        else:
            dialog.probe_ports()
        heartbeat = []
        QTimer.singleShot(0, lambda: heartbeat.append(True))
        qtbot.waitUntil(lambda: bool(heartbeat))
        assert calls == [("open", 0)]
    finally:
        resume.set()
    qtbot.waitUntil(lambda: not dialog._live_timer.isActive() and dialog._worker is None)
    assert dialog._live_latest_frame is None
    assert calls[:2] == [("open", 0), ("release", 0)]
    if next_action == "restart":
        assert calls[2:] == [("open", 1), ("release", 1)]
    else:
        assert calls[2:] == [("probe", None)]


def test_live_face_overlay_tracks_between_detections(qtbot, monkeypatch, tmp_path):
    from imageguard.evaluation import tracker_compositor
    from imageguard.forensics.ml import face_detect

    dialog = camera.CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dialog)
    dialog._live_running = True
    dialog._set_preview_bgr = lambda _bgr: True
    monkeypatch.setattr(camera, "detect_exposure_warning", lambda _f: None)
    monkeypatch.setattr(camera, "draw_live_hud", lambda frame, **_kw: frame)
    first = np.full((120, 160, 3), 100, dtype=np.uint8)
    second = first.copy()
    box = (20, 20, 40, 40)
    pts = np.array([[30, 40], [50, 40], [40, 50], [34, 60], [46, 60]], np.float32)
    monkeypatch.setattr(
        face_detect, "detect_primary_face_details",
        lambda _frame, detect_max_side=640: (box, 0.9, pts),
    )
    correction = [
        (pts + np.float32((5, 3)), np.float32([[1, 0, 5], [0, 1, 3]])),
        None,
    ]
    monkeypatch.setattr(
        tracker_compositor, "correct_stale_pose_transform",
        lambda *_args: correction.pop(0),
    )
    try:
        dialog._live_latest_frame = first
        dialog._live_frame_seq = 1
        dialog._on_live_tick()
        assert dialog._live_detector.done.wait(2)
        dialog._on_live_tick()
        assert dialog._live_face is not None
        assert dialog._live_face[0] == box

        dialog._live_latest_frame = second
        dialog._live_frame_seq = 2
        dialog._on_live_tick()
        assert dialog._live_face is not None
        assert dialog._live_face[0] == (25, 23, 40, 40)
        np.testing.assert_allclose(dialog._live_face[1], pts + np.float32((5, 3)))

        dialog._live_latest_frame = second
        dialog._live_frame_seq = 3
        dialog._on_live_tick()
        assert dialog._live_face is None
    finally:
        dialog.stop_live_preview()
