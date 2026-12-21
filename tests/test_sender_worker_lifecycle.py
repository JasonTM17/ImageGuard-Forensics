"""The sender never needs a real webcam, output device or model for these schedules."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.evaluation import face_3dmm, live_3d_frame, live_swap_process
from imageguard.evaluation.live_swap_process import LiveSwapProcess
from scripts import send_live_deepfake_camera as cli


@pytest.fixture
def rig(monkeypatch, tmp_path):
    frame = np.full((60, 80, 3), 175, np.uint8)
    face = tmp_path / "donor.png"
    with face.open("xb") as handle:
        handle.write(cv2.imencode(".png", frame)[1].tobytes())
    sent, closed, processed = [], [], []
    paste, waiting = np.full_like(frame, 66), np.zeros_like(frame)

    def swap(image):
        processed.append(image)
        return paste, {"swapped": True, "landmarks": np.ones((5, 2))}

    def render(image, *_args, **_kwargs):
        processed.append(image)
        return paste

    class Tracker:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            closed.append("tracker")

    model = SimpleNamespace(
        prepare_realtime=lambda *_: None, swap=swap,
        close=lambda **_: closed.append("model"),
    )
    comp = SimpleNamespace(
        composite=lambda *_: (paste, "pasted"), update=lambda *_a, **_kw: None, reset=lambda: None,
    )
    cap = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, frame), release=lambda: closed.append("cap"))
    sink = SimpleNamespace(
        device="fake", backend="fake", send=lambda image, **_: sent.append(image),
        close=lambda: closed.append("sink"),
    )
    monkeypatch.setattr(cli, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(cli, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(cli, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(cli, "_placeholder", lambda *_: waiting)
    monkeypatch.setattr(cli, "RealtimeFaceSwapper", lambda *_a, **_kw: model)
    monkeypatch.setattr(cli, "FaceTrackerCompositor", lambda **_: comp)
    monkeypatch.setattr(cli, "detect_primary_face_details", lambda *_: (None, None, None))
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", lambda: model)
    monkeypatch.setattr(face_3dmm, "Unified3DTracker", Tracker)
    monkeypatch.setattr(live_3d_frame, "render_metric_frame", render)

    def run(pipeline):
        return cli.main(["--pipeline", pipeline, "--face", str(face), "--seconds", "3", "--fps", "100"])

    return SimpleNamespace(
        run=run, cap=cap, sink=sink, model=model, comp=comp, frame=frame,
        waiting=waiting, paste=paste, sent=sent, closed=closed, processed=processed,
    )


@pytest.mark.parametrize("mode", ["v1", "v2"])
@pytest.mark.parametrize("shape,dtype", [((60, 80), np.uint8), ((60, 80, 3), np.float32)])
def test_invalid_probe_released_before_opening_output(rig, mode, shape, dtype):
    def read():
        if rig.sent:
            raise KeyboardInterrupt
        return True, np.ones(shape, dtype)

    rig.cap.read = read
    assert rig.run(mode) == 2
    assert rig.closed == ["cap"]
    assert not rig.sent and not rig.processed


@pytest.mark.parametrize("mode", ["v1", "v2"])
def test_bad_frame_discards_previous_paste_and_skips_inference(rig, mode):
    invalid = [rig.frame[:, :, 0], rig.frame.astype(np.float32), rig.frame[:, :, :2]]
    cut = []

    def read():
        if not cut and rig.sent and rig.sent[-1] is rig.paste:
            cut.append(len(rig.sent))
        if cut:
            if invalid:
                return True, invalid.pop()
            if len(rig.sent) > cut[0] + 3 and rig.sent[-1] is rig.paste:
                raise KeyboardInterrupt
        return True, rig.frame

    rig.cap.read = read
    assert rig.run(mode) == 0
    assert cut and not invalid and rig.sent[-1] is rig.paste
    assert all(x is rig.waiting for x in rig.sent[cut[0]:cut[0] + 4])
    assert all(x.dtype == np.uint8 and x.shape == rig.frame.shape for x in rig.processed)


def test_slow_yunet_does_not_stop_v1_sender_and_skips_backlog(rig, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    detected = []
    threads = []
    during = []

    def read():
        if rig.sent and rig.sent[-1] is rig.paste and len(detected) >= 2:
            raise KeyboardInterrupt
        return True, np.full_like(rig.frame, 10 + len(rig.sent) % 200)

    def detect(frame, _size):
        detected.append(int(frame[0, 0, 0]))
        threads.append(threading.current_thread())
        if len(detected) == 1:
            entered.set()
            release.wait(1.0)
        return None, None, None

    def send(image, **_kwargs):
        rig.sent.append(image)
        if entered.is_set() and not release.is_set():
            during.append(image)
            if len(during) == 5:
                release.set()

    rig.cap.read = read
    rig.sink.send = send
    monkeypatch.setattr(cli, "detect_primary_face_details", detect)
    assert rig.run("v1") == 0
    assert release.is_set() and all(image is rig.waiting for image in during)
    assert threads and all(t is not threading.current_thread() and not t.is_alive() for t in threads)
    assert len(detected) >= 2 and detected[1] >= detected[0] + 4
    assert rig.sent[-1] is rig.paste


def test_shutdown_joins_inflight_metric_request_before_model_disposal(rig, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    reads = 0

    def prepare(*_args):
        entered.set()
        release.wait(2.0)
        rig.closed.append("request returned")

    class Worker(threading.Thread):
        def join(self, *args, **kwargs):
            release.set()
            super().join(*args, **kwargs)
            rig.closed.append("joined")

    def read():
        nonlocal reads
        reads += 1
        if reads == 1:
            return True, rig.frame
        assert entered.wait(2.0)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "threading", SimpleNamespace(
        Thread=Worker, Event=threading.Event, Lock=threading.Lock,
    ))
    rig.cap.read = read
    rig.model.prepare_realtime = prepare
    assert rig.run("v2") == 0
    assert rig.closed.index("request returned") < rig.closed.index("joined") < rig.closed.index("model")
    assert not rig.sent and not rig.processed


def test_shutdown_interrupts_stuck_ipc_without_reaping_a_live_request(rig, monkeypatch):
    entered, interrupted = threading.Event(), threading.Event()
    probe = True
    owner = []
    ordered = []
    model = LiveSwapProcess()
    child = SimpleNamespace(
        is_alive=lambda: not interrupted.is_set(),
        terminate=interrupted.set,
        join=lambda timeout: None,
        close=lambda: ordered.append("child closed"),
    )
    model._process = child
    model._conn = SimpleNamespace(close=lambda: ordered.append("ipc closed"))
    close = model.close

    def guarded_close(*, wait):
        assert wait and not owner[0].is_alive()
        ordered.append("closed after join")
        close(wait=wait)

    def blocked_request(*_args):
        owner.append(threading.current_thread())
        entered.set()
        if not interrupted.wait(3.0):
            ordered.append("watchdog failed")
        ordered.append("request stopped")
        raise EOFError

    def read():
        nonlocal probe
        if probe:
            probe = False
            return True, rig.frame
        assert entered.wait(2.0)
        raise KeyboardInterrupt

    rig.cap.read = read
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", lambda: model)
    monkeypatch.setattr(model, "close", guarded_close)
    monkeypatch.setattr(model, "_send_request_roundtrip", blocked_request)
    watchdog = threading.Thread(target=model._watch_process, args=(child,), daemon=True)
    watchdog.start()
    try:
        assert rig.run("v2") == 0
        assert ordered == ["request stopped", "ipc closed", "child closed", "closed after join"]
    finally:
        interrupted.set()
        model.request_stop()
        watchdog.join(timeout=1)
    assert not watchdog.is_alive()


def test_v1_late_projection_after_bad_capture_never_revives_previous_image(rig):
    started, loss = threading.Event(), threading.Event()
    previous = rig.paste.copy()
    invalid_read = False

    def composite(*_args):
        if not started.is_set():
            started.set()
            assert loss.wait(2.0)
            return previous, "pasted"
        return rig.paste, "pasted"

    def read():
        nonlocal invalid_read
        if started.is_set() and not loss.is_set():
            invalid_read = True
            return True, np.zeros((60, 80), np.uint8)
        if loss.is_set() and rig.sent[-1] is rig.paste:
            raise KeyboardInterrupt
        return True, rig.frame

    def send(image, **_kwargs):
        rig.sent.append(image)
        if invalid_read and not loss.is_set():
            # Release the old result only after the bad capture was retired.
            assert image is rig.waiting
            loss.set()

    rig.cap.read = read
    rig.sink.send = send
    rig.comp.composite = composite
    assert rig.run("v1") == 0
    assert loss.is_set() and rig.sent[-1] is rig.paste
    assert not any(image is previous for image in rig.sent)


@pytest.mark.parametrize("stall", ["swap", "detector", "composite"])
def test_v1_stall_releases_devices_and_reports_timeout_before_native_return(
    rig, monkeypatch, capsys, stall,
):
    entered, release = threading.Event(), threading.Event()
    owner, disposed, result = [], [], []
    original_swap = rig.model.swap

    def blocked(*args):
        owner.append(threading.current_thread())
        entered.set()
        assert release.wait(5)
        if stall == "swap":
            return original_swap(*args)
        if stall == "detector":
            return None
        return rig.paste, "pasted"

    def read():
        if rig.sent:
            assert entered.wait(2)
            raise KeyboardInterrupt
        return True, rig.frame

    rig.cap.read = read
    rig.model.close = lambda: disposed.append(threading.current_thread())
    if stall == "swap":
        rig.model.swap = blocked
    elif stall == "detector":
        monkeypatch.setattr(cli, "detect_primary_face_details", blocked)
    else:
        rig.comp.composite = blocked
    monkeypatch.setattr(cli, "_V1_SHUTDOWN_SECONDS", 0.05, raising=False)
    runner = threading.Thread(target=lambda: result.append(rig.run("v1")), daemon=True)
    runner.start()
    try:
        assert entered.wait(2)
        runner.join(timeout=1)
        assert not runner.is_alive() and result == [1]
        assert sorted(rig.closed) == ["cap", "sink"]
        assert "V1_STOP_TIMEOUT" in capsys.readouterr().err
        if stall == "swap":
            assert not disposed
    finally:
        release.set()
        runner.join(timeout=2)
        for worker in owner:
            worker.join(timeout=2)
    assert len(disposed) == 1
    if stall == "swap":
        assert disposed == owner


@pytest.mark.parametrize("bad", ["sink", "cap", "model"])
def test_v1_cleanup_fault_does_not_skip_other_resources(rig, bad):
    def close(name):
        rig.closed.append(name)
        if name == bad:
            raise RuntimeError("synthetic cleanup failure")

    def read():
        if rig.sent:
            raise KeyboardInterrupt
        return True, rig.frame

    rig.cap.read = read
    rig.cap.release = lambda: close("cap")
    rig.sink.close = lambda: close("sink")
    rig.model.close = lambda: close("model")
    assert rig.run("v1") == 1
    assert sorted(rig.closed) == ["cap", "model", "sink"]
