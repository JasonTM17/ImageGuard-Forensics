"""Deterministic tests for the latest-frame virtual camera publisher."""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.evaluation import virtual_camera as vc


def _frame(value: int, *, width: int = 12) -> np.ndarray:
    return np.full((8, width, 3), value, dtype=np.uint8)


def test_obs_refresh_stops_at_deadline_and_resumes_without_reopening(monkeypatch):
    sent = queue.Queue()
    opens = []

    class Sender:
        device, backend = "Test", "test"

        def __init__(self, w, h, fps):
            self.width, self.height = w, h
            opens.append((w, h))

        def send(self, frame, *, pace):
            sent.put(int(frame[0, 0, 0]))

        def close(self):
            pass

    monkeypatch.setattr(vc, "VirtualCameraSender", Sender)
    sink = vc.LatestVirtualCameraPublisher(standby=lambda w, h: _frame(19))
    try:
        sink.submit(_frame(105), waiting=False)
        assert sent.get(timeout=2) == sent.get(timeout=2) == 105
        for _ in range(5):
            if sent.get(timeout=2) == 19:
                break
        else:
            pytest.fail("OBS continued using the expired frame")
        assert sent.get(timeout=2) == 19
        assert sink.poll().waiting
        sink.submit(_frame(98, width=16), waiting=False)
        assert sent.get(timeout=2) == 98
        sink.clear_pending()
        assert sent.get(timeout=2) == 19
        assert opens == [(12, 8)]
    finally:
        assert sink.close()


def test_windows_obs_sends_i420_from_reusable_conversion_buffer(monkeypatch):
    opened = []
    sent = []
    addresses = []

    def camera(width, height, fps, *, fmt, backend, **_kwargs):
        opened.append((width, height, fps, fmt, backend))

        def send(frame):
            addresses.append(frame.ctypes.data)
            sent.append(frame.copy())

        return SimpleNamespace(device="OBS Virtual Camera", backend=backend, send=send)

    monkeypatch.setattr(vc, "sys", SimpleNamespace(platform="win32"), raising=False)
    monkeypatch.setattr(
        vc, "_require_pyvirtualcam",
        lambda: SimpleNamespace(PixelFormat=SimpleNamespace(BGR="BGR", I420="I420"), Camera=camera),
    )
    with vc.VirtualCameraSender(12, 8, 30) as sender:
        first = _frame(0)
        first[:, :6] = (255, 0, 0)
        first[:, 6:] = (0, 0, 255)
        second = np.roll(first, shift=4, axis=1)
        sender.send(first)
        sender.send(second)

    assert opened == [(12, 8, 30, "I420", "obs")]
    assert addresses[0] == addresses[1]
    for actual, source in zip(sent, (first, second), strict=True):
        assert actual.shape == (12, 12)
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, cv2.cvtColor(source, cv2.COLOR_BGR2YUV_I420))


@pytest.mark.parametrize(
    ("platform", "width", "backend", "has_i420", "expected"),
    [
        ("win32", 12, None, True, [("I420", "obs"), ("BGR", None)]),
        ("win32", 12, None, False, [("BGR", None)]),
        ("win32", 11, "obs", True, [("BGR", "obs")]),
        ("win32", 12, "unitycapture", True, [("BGR", "unitycapture")]),
        ("linux", 12, None, True, [("BGR", None)]),
    ],
)
def test_bgr_fallback_keeps_previous_backend_selection(
    monkeypatch, platform, width, backend, has_i420, expected
):
    attempted = []
    sent = []

    def camera(_width, _height, _fps, *, fmt, backend, **_kwargs):
        attempted.append((fmt, backend))
        if fmt == "I420":
            raise RuntimeError("I420 unavailable")
        return SimpleNamespace(device="mock", backend=backend, send=sent.append)

    formats = SimpleNamespace(BGR="BGR")
    if has_i420:
        formats.I420 = "I420"
    monkeypatch.setattr(vc, "sys", SimpleNamespace(platform=platform), raising=False)
    monkeypatch.setattr(
        vc, "_require_pyvirtualcam", lambda: SimpleNamespace(PixelFormat=formats, Camera=camera)
    )
    bgr = _frame(67, width=width)
    with vc.VirtualCameraSender(width, 8, 30, backend=backend) as sender:
        sender.send(bgr)

    assert attempted == expected
    assert len(sent) == 1
    assert sent[0] is bgr


@pytest.fixture
def publisher(monkeypatch):
    events = queue.Queue()
    replies = queue.Queue()

    class FakeSender:
        device = "Virtual Camera"
        backend = "mock"

        def __init__(self, width, height, fps):
            self.width, self.height = width, height
            self.owner = threading.get_ident()
            events.put(("open", width, height, fps, self.owner))

        def send(self, frame, *, pace):
            assert threading.get_ident() == self.owner
            assert pace is False
            events.put(("send", int(frame[0, 0, 0])))
            error = replies.get(timeout=3)
            if error is not None:
                raise error

        def close(self):
            assert threading.get_ident() == self.owner
            events.put(("close", self.width))

    monkeypatch.setattr(vc, "VirtualCameraSender", FakeSender)
    sink = vc.LatestVirtualCameraPublisher()
    try:
        yield sink, events, replies
    finally:
        replies.put(None)
        assert sink.close(timeout=3)


def _expect_first_send(events, value):
    opened = events.get(timeout=3)
    assert opened[:4] == ("open", 12, 8, 30)
    assert opened[4] != threading.get_ident()
    assert events.get(timeout=3) == ("send", value)


def test_replaces_pending_frame_without_waiting_for_backend(publisher):
    sink, events, replies = publisher
    assert events.empty()

    first = _frame(1)
    sink.submit(first, waiting=True)
    _expect_first_send(events, 1)
    sink.submit(_frame(2), waiting=True)
    sink.submit(_frame(3), waiting=False)
    replies.put(None)

    assert events.get(timeout=3) == ("send", 3)
    shown = sink.poll()
    assert shown is not None
    assert shown.frame is first
    assert shown.waiting is True
    assert (shown.device, shown.backend) == ("Virtual Camera", "mock")
    assert sink.poll() is None


def test_poll_keeps_only_newest_unread_success(publisher):
    sink, events, replies = publisher
    sink.submit(_frame(1), waiting=True)
    _expect_first_send(events, 1)
    second = _frame(2)
    sink.submit(second, waiting=False)
    replies.put(None)
    assert events.get(timeout=3) == ("send", 2)
    sink.submit(_frame(3), waiting=False)
    replies.put(None)
    assert events.get(timeout=3) == ("send", 3)
    shown = sink.poll()
    assert shown is not None
    assert shown.frame is second
    assert shown.waiting is False


def test_clear_drops_pending_and_unread_frames_and_ignores_inflight_completion(publisher):
    sink, events, replies = publisher
    sink.submit(_frame(1), waiting=False)
    _expect_first_send(events, 1)
    sink.submit(_frame(2), waiting=False)
    replies.put(None)
    assert events.get(timeout=3) == ("send", 2)

    sink.submit(_frame(3), waiting=False)
    sink.clear_pending()
    assert sink.poll() is None
    sink.submit(_frame(4), waiting=True)
    replies.put(None)

    assert events.get(timeout=3) == ("send", 4)
    assert sink.poll() is None


def test_close_discards_pending_frame_and_can_join_after_timeout(publisher):
    sink, events, replies = publisher
    sink.submit(_frame(1), waiting=False)
    _expect_first_send(events, 1)
    sink.submit(_frame(2), waiting=False)

    assert sink.close(timeout=0) is False
    with pytest.raises(vc.VirtualCameraError, match="đã đóng"):
        sink.submit(_frame(3), waiting=False)
    replies.put(None)

    assert sink.close(timeout=3)
    assert events.get(timeout=3) == ("close", 12)
    assert events.empty()
    assert sink.poll() is None


def test_close_during_backend_open_releases_device_without_sending(monkeypatch):
    opening = threading.Event()
    allow_open = threading.Event()
    sent = threading.Event()
    closed = threading.Event()

    class SlowSender:
        def __init__(self, width, height, fps):
            opening.set()
            assert allow_open.wait(timeout=3)

        def send(self, frame, *, pace):
            sent.set()

        def close(self):
            closed.set()

    monkeypatch.setattr(vc, "VirtualCameraSender", SlowSender)
    sink = vc.LatestVirtualCameraPublisher()
    try:
        sink.submit(_frame(1), waiting=False)
        assert opening.wait(timeout=3)
        assert sink.close(timeout=0) is False
    finally:
        allow_open.set()
        assert sink.close(timeout=3)
    assert closed.is_set()
    assert not sent.is_set()


def test_resize_reopens_backend_on_the_same_worker(publisher):
    sink, events, replies = publisher
    sink.submit(_frame(1), waiting=False)
    boot = events.get(timeout=3)
    assert boot[:4] == ("open", 12, 8, 30)
    assert events.get(timeout=3) == ("send", 1)
    sink.submit(_frame(2, width=16), waiting=False)
    replies.put(None)

    assert events.get(timeout=3) == ("close", 12)
    assert events.get(timeout=3) == ("open", 16, 8, 30, boot[4])
    assert events.get(timeout=3) == ("send", 2)


def test_worker_error_is_relayed_and_closes_backend(publisher):
    sink, events, replies = publisher
    sink.submit(_frame(1), waiting=False)
    _expect_first_send(events, 1)
    replies.put(RuntimeError("backend disconnected"))
    assert events.get(timeout=3) == ("close", 12)

    with pytest.raises(vc.VirtualCameraError, match="backend disconnected"):
        sink.poll()
    assert sink.close(timeout=3)
