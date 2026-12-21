"""Signal checks for near-black sensors and exact equivalence of block selection."""

import cv2
import numpy as np
import pytest

from imageguard.ingest import camera


def test_no_face_guidance_survives_next_generation(ts, tmp_path, monkeypatch):
    import time
    from threading import Timer

    from imageguard.evaluation.live_comparison import FaceComparison
    from imageguard.evaluation.multicam_live import Feed, LivePair

    renderer = FaceComparison(tmp_path / "face.png", single=True, goal="identity")
    session = LivePair((1, 1), ts, comparison=renderer)
    messages = []
    frame = np.full((128, 128, 3), 80, np.uint8)

    def generate(_image):
        messages.append(session.snapshot()[2])
        if len(messages) == 1:
            session._publish(0, Feed(2, time.monotonic(), frame, ""))
        else:
            session.cancel.set()

    monkeypatch.setattr(renderer, "prepare", lambda: None)
    monkeypatch.setattr(renderer, "generate", generate)
    session._publish(0, Feed(1, time.monotonic(), frame, ""))
    timer = Timer(3, session.cancel.set)
    timer.start()
    try:
        session._generate()
    finally:
        timer.cancel()
    assert len(messages) == 2 and "nhìn thẳng" in messages[1]
    assert session.snapshot()[1] is None


def test_tracking_does_not_wait_for_a_different_detector(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from imageguard.forensics.ml import face_detect

    waiting, resume, entered = Event(), Event(), Event()

    class Network:
        def detect(self, work):
            if work.shape[1] == 640:
                waiting.set()
                assert resume.wait(5)
            return 0, None

    monkeypatch.setattr(face_detect, "_detector", lambda *_: Network())
    frame = np.zeros((360, 640, 3), np.uint8)
    detect = face_detect.detect_primary_face_details

    def same_network():
        entered.set()
        return detect(frame, 1280)

    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(detect, frame, 640)
        try:
            assert waiting.wait(2)
            queued = pool.submit(same_network)
            assert entered.wait(2)
            assert pool.submit(detect, frame, 480).result(2) is None
            assert not queued.done()
        finally:
            resume.set()
        assert first.result() is None and queued.result() is None


def test_hot_pixels_do_not_count_as_a_camera_signal(monkeypatch, tmp_path):
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[::100, ::100] = 220
    released = []

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            return True, frame

        def release(self):
            released.append(True)

    monkeypatch.setattr(camera, "_open_capture", lambda _: Capture())
    info = camera.probe_camera_details(1, 1)[0]
    assert info.opened and not info.has_signal
    assert released == [True]
    with pytest.raises(RuntimeError, match="ảnh đen"):
        camera.capture_dual_device_frames(0, 1, tmp_path, warmup_frames=1)
    assert not list(tmp_path.iterdir())


def test_slow_black_camera_has_bounded_warmup(monkeypatch):
    clock = [0.0]

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            clock[0] += 1.0
            return True, np.zeros((128, 160, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(camera, "_open_capture", lambda _: Capture())
    monkeypatch.setattr(camera.time, "monotonic", lambda: clock[0])
    camera._read_frame_from_device(0, 4)
    assert clock[0] <= 3.0


@pytest.mark.parametrize("shape", [(16, 16), (129, 213), (360, 640)])
def test_dct_selection_matches_scalar_reference(shape):
    from imageguard.forensics.ml.deepfake_physics import _analyze_420_resampling_cues

    rng = np.random.default_rng(109)
    y = rng.normal(125, 8, shape).astype(np.float32)
    inside = np.zeros(shape, bool)
    inside[:, : shape[1] // 2] = True
    outside = ~inside
    outside[:16] = True
    inside[1::17, 3::19] = False
    groups = [[], []]
    for j in range(0, shape[0] - 7, 8):
        for i in range(0, shape[1] - 7, 8):
            region = np.s_[j : j + 8, i : i + 8]
            group = 0 if inside[region].all() else 1 if outside[region].all() else None
            if group is not None:
                dct = cv2.dct(y[region] - 128.0)
                groups[group].append(float(np.mean(np.abs(dct).ravel()[1:] < 1.5)))
    expected = (
        np.mean(groups[1]) - np.mean(groups[0]) if min(map(len, groups)) >= 6 else 0.0
    )
    assert _analyze_420_resampling_cues(y, inside, outside)[1] == expected
