"""Local CLI checks. No webcam, model weights or virtual camera are opened."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import send_live_deepfake_camera as sender


@pytest.mark.parametrize("state", ["held", "none", "pasted"])
def test_virtual_output_rejects_unswapped_pixels(state):
    camera = np.full((20, 32, 3), 187, np.uint8)
    waiting = np.zeros_like(camera)
    swapped = np.full_like(camera, 94)
    candidate = swapped if state == "pasted" else camera
    shown = sender._virtual_output(camera, candidate, state, waiting)
    assert shown is (swapped if state == "pasted" else waiting)
    assert sender._virtual_output(camera, camera.view(), "pasted", waiting) is waiting


@pytest.mark.parametrize("timestamp_ms", [None, 3207])
def test_frame_renderer_transfers_current_geometry_and_clears_on_loss(monkeypatch, timestamp_ms):
    from imageguard.evaluation import live_3d_frame as live
    from imageguard.evaluation.face_3dmm import FaceObservation3D

    raw = np.full((480, 640, 3), 17, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    det = ((170, 100, 300, 300), 0.9, np.zeros((5, 2), np.float32))
    matrix = np.diag([1.0, 1.0, 1.0, 1.0])
    matrix[2, 3] = -55
    obs = FaceObservation3D.from_matrix(
        matrix, landmarks_2d=mesh, anchors=np.tile([0, 0, -55], (5, 1)),
    )
    tracker = SimpleNamespace(last_observation=obs, detect=lambda _, **kw: (det, mesh))
    calls = []
    crop = np.zeros((256, 256, 3), np.uint8)

    def swap(frame, **kwargs):
        assert frame is raw and kwargs["mesh_landmarks"] is mesh
        assert kwargs["face_detection"] is det and kwargs["metric_pose"] is not None
        assert kwargs.get("captured_at") == (None if timestamp_ms is None else 3.207)
        return crop, {
            "face_crop": crop, "crop_mask": np.ones(crop.shape[:2]), "crop_mat": np.eye(2, 3),
            "swapped": True, "alignment_method": "3d_metric", "landmarks": det[2],
        }

    def composite(frame, points, **kwargs):
        assert frame is raw and kwargs["mesh_current"] and kwargs["mesh_landmarks"] is mesh
        assert kwargs["frame_sync"] is True
        return frame + 20, "pasted"

    comp = SimpleNamespace(
        update=lambda *_a, **kw: calls.append(kw), composite=composite,
        reset=lambda: calls.append(None),
    )
    process = SimpleNamespace(swap=swap)
    output = live.render_metric_frame(raw, tracker, process, comp, timestamp_ms=timestamp_ms)
    assert np.all(output == 37)
    assert calls[0]["mesh_landmarks"] is mesh
    tracker.detect = lambda _, **kw: None
    assert live.render_metric_frame(raw, tracker, process, comp) is None
    assert calls[-1] is None


def test_foreground_rejects_another_person_until_sustained_loss():
    from imageguard.evaluation.live_3d_frame import LiveForeground

    track = LiveForeground()
    shape = (720, 1280, 3)
    first = (310, 160, 300, 310)
    second = (704, 150, 295, 305)
    assert track.accept(first, shape)
    for _ in range(15):
        assert not track.accept(second, shape)
    assert track.box == first
    for _ in range(12):
        assert not track.accept(None, shape)
    assert track.accept(second, shape)


@pytest.mark.parametrize("pipeline", ["v1", "v2"])
def test_sender_publishes_waiting_on_camera_loss(monkeypatch, tmp_path, pipeline):
    import os

    import cv2

    from imageguard.evaluation import face_3dmm, live_3d_frame, live_swap_process

    raw = np.full((60, 80, 3), 187, np.uint8)
    generated = np.full_like(raw, 66)
    waiting = np.zeros_like(raw)
    face = tmp_path / "synthetic.png"
    with face.open("xb") as stream:
        stream.write(cv2.imencode(".png", raw)[1].tobytes())
    sent, closed, timestamps = [], [], []
    tracker_kwargs: list[dict] = []
    lost = False
    inherited = "v1" if pipeline == "v2" else "v2"
    key = "IMAGEGUARD_LIVE_3D_PIPELINE"
    monkeypatch.setenv(key, inherited)

    def read():
        nonlocal lost
        assert os.environ[key] == pipeline
        if lost:
            raise KeyboardInterrupt
        if sent and sent[-1] is generated:
            lost = True
            return False, None
        return True, raw

    def render(image, *_args, timestamp_ms, foreground):
        assert foreground.box is None
        timestamps.append(timestamp_ms)
        return generated

    class Tracker:
        def __init__(self, **kwargs):
            tracker_kwargs.append(kwargs)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append("tracker")

    cap = SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: closed.append("camera"))
    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda img, **kw: sent.append(img),
        close=lambda: closed.append("sink"),
    )
    swapper = SimpleNamespace(
        prepare_realtime=lambda *_: None,
        close=lambda **kw: closed.append("model" if kw.get("wait", False) == (pipeline == "v2") else "async"),
        swap=lambda _img: (generated, {"swapped": True, "landmarks": np.ones((5, 2))}),
    )
    comp = SimpleNamespace(
        composite=lambda *_: (generated, "pasted"), update=lambda *_a, **_kw: None, reset=lambda: None,
    )
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "detect_primary_face_details", lambda *_: (None, None, None))
    monkeypatch.setattr(sender, "RealtimeFaceSwapper", lambda *_a, **_kw: swapper)
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_kw: comp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: waiting)
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", lambda: swapper)
    monkeypatch.setattr(face_3dmm, "Unified3DTracker", Tracker)
    monkeypatch.setattr(live_3d_frame, "render_metric_frame", render)
    assert sender.main(["--pipeline", pipeline, "--face", str(face), "--seconds", "2"]) == 0
    assert os.environ[key] == inherited
    assert lost and sent[0] is waiting and sent[-2] is generated and sent[-1] is waiting
    assert all(img is waiting or img is generated for img in sent)
    assert {"camera", "sink", "model"}.issubset(closed)
    if pipeline == "v2":
        assert timestamps and timestamps[0] > 0 and "tracker" in closed
        assert tracker_kwargs[0]["use_insightface"] is True
        assert tracker_kwargs[0]["hybrid_dense"] is True
        assert tracker_kwargs[0]["model_dir"] is None
        assert tracker_kwargs[0]["session_factory"] is sender.tracker_session_factory
    else:
        assert tracker_kwargs == []


def test_cli_v2_exits_promptly_when_model_worker_fails(monkeypatch, tmp_path):
    import time

    import cv2

    from imageguard.evaluation import live_swap_process

    frame = np.full((60, 80, 3), 180, np.uint8)
    face = tmp_path / "synthetic.png"
    with face.open("xb") as stream:
        stream.write(cv2.imencode(".png", frame)[1].tobytes())
    reads = {"count": 0}

    def read():
        reads["count"] += 1
        if reads["count"] > 200:
            raise KeyboardInterrupt
        time.sleep(0.005)
        return True, frame

    class FailingModel:
        def prepare_realtime(self, *_args):
            raise RuntimeError("synthetic model failure")

        def close(self, **_kwargs):
            pass

    class Tracker:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            pass

    cap = SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: None)
    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda *_a, **_kw: None, close=lambda: None,
    )
    comp = SimpleNamespace(reset=lambda: None)
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_kw: comp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: np.zeros_like(frame))
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", FailingModel)
    from imageguard.evaluation import face_3dmm

    monkeypatch.setattr(face_3dmm, "Unified3DTracker", Tracker)
    started = time.monotonic()
    rc = sender.main([
        "--pipeline", "v2", "--face", str(face), "--seconds", "20", "--fps", "200",
    ])
    assert rc == 1
    assert time.monotonic() - started < 5.0
    assert reads["count"] < 200


def test_sender_v1_uses_donor_bank_for_image_directory(monkeypatch, tmp_path):
    import cv2

    folder = tmp_path / "donors"
    folder.mkdir()
    for name, value in (("a.png", 80), ("b.png", 110)):
        assert cv2.imwrite(str(folder / name), np.full((48, 48, 3), value, np.uint8))
    raw = np.full((60, 80, 3), 180, np.uint8)
    sent: list[np.ndarray] = []
    captured: list[dict] = []
    bank_sentinel = object()

    class FakeSwapper:
        def __init__(self, bgr, **kwargs) -> None:
            captured.append({"shape": bgr.shape, **kwargs})

        def swap(self, _frame):
            return None, {"swapped": False}

        def close(self) -> None:
            pass

    class FakeCap:
        def __init__(self) -> None:
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self.reads += 1
            if self.reads == 1:
                return True, raw
            raise KeyboardInterrupt

        def release(self) -> None:
            pass

    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda img, **kw: sent.append(img), close=lambda: None,
    )
    comp = SimpleNamespace(
        update=lambda *_a, **_kw: None, composite=lambda *_a, **_kw: (raw, "none"),
        reset=lambda: None,
    )
    bank_kwargs: list[dict] = []

    def _open_bank(_path, **kwargs):
        bank_kwargs.append(kwargs)
        return bank_sentinel

    monkeypatch.setattr(sender, "_open_donor_bank", _open_bank)
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: FakeCap())
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "RealtimeFaceSwapper", FakeSwapper)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "detect_primary_face_details", lambda *_: None)
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_kw: comp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: np.zeros_like(raw))
    rc = sender.main(["--pipeline", "v1", "--face", str(folder), "--seconds", "2"])
    assert rc == 0
    assert len(captured) == 1
    assert captured[0]["donor_bank"] is bank_sentinel
    assert captured[0]["shape"] == (48, 48, 3)
    assert bank_kwargs == [{"view_synthesizer": None}]


def test_sender_injects_donor_view_synthesizer_and_reports_bad_spec(
    monkeypatch, tmp_path,
):
    import sys

    import cv2

    folder = tmp_path / "donors"
    folder.mkdir()
    assert cv2.imwrite(str(folder / "a.png"), np.full((48, 48, 3), 80, np.uint8))
    raw = np.full((60, 80, 3), 180, np.uint8)

    def fake_synth(image, yaw):
        return image

    module = type(sys)("synthetic_cli_view_plugin")
    module.synth = fake_synth
    monkeypatch.setitem(sys.modules, "synthetic_cli_view_plugin", module)
    bank_kwargs: list[dict] = []
    sentinel = object()

    def _open_bank(_path, **kwargs):
        bank_kwargs.append(kwargs)
        return sentinel

    class FakeSwapper:
        def __init__(self, _bgr, **kwargs) -> None:
            self.kwargs = kwargs

        def swap(self, _frame):
            return None, {"swapped": False}

        def close(self) -> None:
            pass

    class FakeCap:
        def __init__(self) -> None:
            self.reads = 0

        def isOpened(self) -> bool:
            return True

        def read(self):
            self.reads += 1
            if self.reads == 1:
                return True, raw
            raise KeyboardInterrupt

        def release(self) -> None:
            pass

    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda img, **kw: None, close=lambda: None,
    )
    comp = SimpleNamespace(
        update=lambda *_a, **_kw: None, composite=lambda *_a, **_kw: (raw, "none"),
        reset=lambda: None,
    )
    monkeypatch.setattr(sender, "_open_donor_bank", _open_bank)
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: FakeCap())
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "RealtimeFaceSwapper", FakeSwapper)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "detect_primary_face_details", lambda *_: None)
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_kw: comp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: np.zeros_like(raw))
    rc = sender.main([
        "--pipeline", "v1", "--face", str(folder),
        "--donor-view-synth", "synthetic_cli_view_plugin:synth", "--seconds", "2",
    ])
    assert rc == 0
    assert bank_kwargs == [{"view_synthesizer": fake_synth}]

    from imageguard.evaluation import donor_bank

    rc_builtin = sender.main([
        "--pipeline", "v1", "--face", str(folder),
        "--donor-view-synth", "builtin", "--seconds", "2",
    ])
    assert rc_builtin == 0
    assert bank_kwargs[-1] == {
        "view_synthesizer": donor_bank.synthesize_donor_view_with_liveportrait_4d
    }

    rc_bad = sender.main([
        "--pipeline", "v1", "--face", str(folder),
        "--donor-view-synth", "not-a-module:fn",
    ])
    assert rc_bad == 2


def test_sender_propagates_and_restores_donor_view_synth_env(monkeypatch):
    import os

    seen: dict = {}

    def fake_run(args):
        seen["env"] = os.environ.get("IMAGEGUARD_DONOR_VIEW_SYNTH")
        seen["arg"] = args.donor_view_synth
        return 0

    monkeypatch.setattr(sender, "_run", fake_run)
    key = "IMAGEGUARD_DONOR_VIEW_SYNTH"
    monkeypatch.delenv(key, raising=False)
    assert sender.main(["--donor-view-synth", "pkg:fn"]) == 0
    assert seen == {"env": "pkg:fn", "arg": "pkg:fn"}
    assert key not in os.environ
    monkeypatch.setenv(key, "inherited:fn")
    assert sender.main([]) == 0
    assert seen == {"env": "inherited:fn", "arg": None}
    assert os.environ[key] == "inherited:fn"


def test_cli_can_finish_model_disposal_before_interpreter_shutdown(monkeypatch):
    from imageguard.evaluation.live_swap_process import LiveSwapProcess

    process = LiveSwapProcess()
    events = []
    monkeypatch.setattr(process, "_close_arena", lambda: events.append("arena closed"))
    process._conn = SimpleNamespace(close=lambda: events.append("connection closed"))
    process._process = SimpleNamespace(
        join=lambda timeout: events.append("joined"),
        is_alive=lambda: False, close=lambda: events.append("handle closed"),
    )
    process.close(wait=True)
    assert events == ["connection closed", "joined", "handle closed", "arena closed"]
    assert process._process is None and process._conn is None


def test_sender_v2_holds_full_result_without_five_point_reprojection_when_worker_lags(monkeypatch, tmp_path):
    import threading

    import cv2

    from imageguard.evaluation import face_3dmm, live_3d_frame, live_swap_process

    raw = np.full((60, 80, 3), 180, np.uint8)
    first_v2 = np.full_like(raw, 55)
    reprojected = np.full_like(raw, 88)
    waiting = np.zeros_like(raw)
    face = tmp_path / "synthetic_reproj.png"
    with face.open("xb") as stream:
        stream.write(cv2.imencode(".png", raw)[1].tobytes())

    clock = [10.0]
    reads = [0]
    sent: list[np.ndarray] = []
    reproj_calls = [0]
    rendered = threading.Event()
    gate = threading.Event()

    def fake_perf_counter() -> float:
        return clock[0]

    def read():
        reads[0] += 1
        if reads[0] == 1:
            # Frame 0 probe happens before swap_thread starts.
            return True, raw
        if reads[0] == 2:
            # Main-loop iter 1 queues the first item for metric_loop.
            return True, raw
        if reads[0] == 3:
            # Wait deterministically until worker publishes frame 1, then advance 90ms.
            assert rendered.wait(2.0)
            threading.Event().wait(0.02)
            clock[0] += 0.09
            return True, raw
        gate.set()
        raise KeyboardInterrupt

    def render(image, *_args, timestamp_ms, foreground):
        rendered.set()
        if gate.is_set():
            return first_v2
        return first_v2

    class Tracker:
        def __init__(self, **_kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class _FakeComp:
        def __init__(self, **_kw):
            self._patched = object()

        def composite(self, frame, pts):
            reproj_calls[0] += 1
            return reprojected, "pasted"

        def update(self, *_a, **_kw):
            pass

        def reset(self):
            pass

    cap = SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: None)
    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda img, **kw: sent.append(img), close=lambda: None,
    )
    swapper = SimpleNamespace(prepare_realtime=lambda *_: None, close=lambda **_kw: None)
    monkeypatch.setattr(sender.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(
        sender,
        "detect_primary_face_details",
        lambda *_a: ((10, 10, 40, 40), 0.9, np.ones((5, 2), np.float32)),
    )
    monkeypatch.setattr(sender, "FaceTrackerCompositor", _FakeComp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: waiting)
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", lambda: swapper)
    monkeypatch.setattr(face_3dmm, "Unified3DTracker", Tracker)
    monkeypatch.setattr(live_3d_frame, "render_metric_frame", render)

    assert sender.main(["--pipeline", "v2", "--face", str(face), "--seconds", "5", "--fps", "30"]) == 0
    assert reproj_calls[0] == 0
    assert not any(img is reprojected for img in sent)
    assert any(img is first_v2 for img in sent)


def test_metric_hold_output_is_measured_from_result_finish_time():
    output = np.ones((4, 4, 3), np.uint8)
    latest = (10.10, 10.00, output)  # worker took 100ms; finished at 10.10
    assert sender._metric_hold_output(latest, 10.34, 0.0) is output
    assert sender._metric_hold_output(latest, 10.36, 0.0) is None
    # A result from before camera loss is never shown.
    assert sender._metric_hold_output(latest, 10.15, 10.05) is None
    # Clock going backwards or an empty sample fails closed.
    assert sender._metric_hold_output(latest, 10.05, 0.0) is None
    assert sender._metric_hold_output(None, 10.15, 0.0) is None


def test_v1_texture_freshness_rejects_old_or_pre_loss_texture():
    assert sender._v1_texture_fresh(10.0, 10.20, 0.0) is True
    assert sender._v1_texture_fresh(10.0, 10.40, 0.0) is False
    assert sender._v1_texture_fresh(10.0, 10.10, 10.05) is False
    assert sender._v1_texture_fresh(0.0, 10.10, 0.0) is False


def test_sender_provider_defaults_to_auto_and_restores_environment(monkeypatch):
    import os

    seen: list[str | None] = []

    def fake_run(args):
        seen.append(os.environ.get("IMAGEGUARD_SWAP_PROVIDER"))
        assert args.provider == getattr(fake_run, "expected", None)
        return 0

    monkeypatch.setattr(sender, "_run", fake_run)
    key = "IMAGEGUARD_SWAP_PROVIDER"
    monkeypatch.delenv(key, raising=False)
    assert sender.main([]) == 0
    assert seen[-1] == "auto"
    assert key not in os.environ

    monkeypatch.setenv(key, "cpu")
    assert sender.main([]) == 0
    assert seen[-1] == "cpu"
    assert os.environ[key] == "cpu"

    fake_run.expected = "cuda"
    assert sender.main(["--provider", "cuda"]) == 0
    assert seen[-1] == "cuda"
    assert os.environ[key] == "cpu"


def test_cli_v1_exits_promptly_when_swap_worker_repeatedly_fails(monkeypatch, tmp_path):
    import time

    import cv2

    frame = np.full((60, 80, 3), 180, np.uint8)
    face = tmp_path / "synthetic_v1_fail.png"
    with face.open("xb") as stream:
        stream.write(cv2.imencode(".png", frame)[1].tobytes())
    reads = {"count": 0}

    def read():
        reads["count"] += 1
        if reads["count"] > 200:
            raise KeyboardInterrupt
        time.sleep(0.005)
        return True, frame

    class FailingSwapper:
        def swap(self, _frame):
            raise RuntimeError("synthetic swap failure")

        def close(self):
            pass

    cap = SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: None)
    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda *_a, **_kw: None, close=lambda: None,
    )
    comp = SimpleNamespace(
        update=lambda *_a, **_kw: None, composite=lambda *_a, **_kw: (frame, "none"),
        reset=lambda: None,
    )
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "RealtimeFaceSwapper", lambda *_a, **_kw: FailingSwapper())
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_kw: comp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: np.zeros_like(frame))
    started = time.monotonic()
    rc = sender.main([
        "--pipeline", "v1", "--face", str(face), "--seconds", "20", "--fps", "200",
    ])
    assert rc == 1
    assert time.monotonic() - started < 5.0
    assert reads["count"] < 200


def test_cli_v1_replaces_stale_texture_after_gate_rejections(monkeypatch, tmp_path):
    import threading
    import time as real_time
    from types import SimpleNamespace as NS

    import cv2

    raw = np.full((60, 80, 3), 180, np.uint8)
    generated = np.full_like(raw, 77)
    waiting = np.zeros_like(raw)
    face = tmp_path / "synthetic_v1_stale.png"
    with face.open("xb") as stream:
        stream.write(cv2.imencode(".png", raw)[1].tobytes())
    clock = [100.0]
    reads = [0]
    sent: list[np.ndarray] = []
    first_updated = threading.Event()
    second_called = threading.Event()
    swap_calls = [0]
    reset_calls = [0]

    def read():
        reads[0] += 1
        if reads[0] == 1:
            return True, raw
        if reads[0] == 2:
            return True, raw
        if reads[0] == 3:
            assert first_updated.wait(2.0)
            real_time.sleep(0.02)
            clock[0] += 0.05
            return True, raw
        if reads[0] == 4:
            assert second_called.wait(2.0)
            real_time.sleep(0.02)
            clock[0] += 0.50
            return True, raw
        raise KeyboardInterrupt

    class FakeSwapper:
        def swap(self, _frame):
            call = swap_calls[0]
            swap_calls[0] += 1
            if call == 0:
                return generated, {
                    "swapped": True, "landmarks": np.ones((5, 2), np.float32),
                }
            second_called.set()
            return None, {"swapped": False}

        def close(self):
            pass

    class FakeComp:
        def update(self, *_a, **_kw):
            first_updated.set()

        def composite(self, _frame, _pts):
            return generated, "pasted"

        def reset(self):
            reset_calls[0] += 1

    cap = SimpleNamespace(isOpened=lambda: True, read=read, release=lambda: None)
    sink = SimpleNamespace(
        device="virtual", backend="fake", send=lambda img, **kw: sent.append(img),
        close=lambda: None,
    )
    monkeypatch.setattr(
        sender, "time",
        NS(perf_counter=lambda: clock[0], sleep=lambda _seconds: None),
    )
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "RealtimeFaceSwapper", lambda *_a, **_kw: FakeSwapper())
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_kw: FakeComp())
    monkeypatch.setattr(
        sender, "detect_primary_face_details",
        lambda *_a: ((10, 10, 40, 40), 0.9, np.ones((5, 2), np.float32)),
    )
    monkeypatch.setattr(sender, "_placeholder", lambda *_: waiting)
    assert sender.main([
        "--pipeline", "v1", "--face", str(face), "--seconds", "5", "--fps", "30",
    ]) == 0
    assert any(img is generated for img in sent)
    assert sent[-1] is waiting
    assert reset_calls[0] >= 1


def test_frame_renderer_uses_dense_tracker_depth_for_hybrid_observation():
    from imageguard.evaluation import live_3d_frame as live
    from imageguard.evaluation.face_3dmm import FaceObservation3D

    raw = np.full((120, 160, 3), 17, np.uint8)
    mesh = np.zeros((478, 2), np.float32)
    det = ((30, 20, 90, 90), 0.9, np.zeros((5, 2), np.float32))
    dense_depth = np.linspace(-2.0, 2.0, 478, dtype=np.float32)
    obs = FaceObservation3D(
        rotation=np.eye(3),
        translation=np.array([0.0, 0.0, -0.5]),  # InsightFace-scale translation
        anchors=np.tile(np.array([0.0, 0.0, -0.5]), (5, 1)),
        vertices=np.zeros((478, 3), np.float32),
        source="hybrid_onnx_68_mediapipe_478",
        landmarks_2d=mesh,
    )
    crop = np.zeros((32, 32, 3), np.uint8)
    seen: list[dict] = []

    def swap(frame, **kwargs):
        return crop, {
            "face_crop": crop, "crop_mask": np.ones(crop.shape[:2]), "crop_mat": np.eye(2, 3),
            "swapped": True, "alignment_method": "3d_metric", "landmarks": det[2],
        }

    def composite(frame, points, **kwargs):
        seen.append(kwargs)
        return frame + 20, "pasted"

    comp = SimpleNamespace(update=lambda *_a, **kw: seen.append(kw), composite=composite, reset=lambda: None)
    process = SimpleNamespace(swap=swap)
    tracker = SimpleNamespace(last_observation=obs, depth=dense_depth, detect=lambda *_a, **_k: (det, mesh))
    output = live.render_metric_frame(raw, tracker, process, comp)
    assert output is not None and np.all(output == 37)
    assert seen[0]["mesh_depth"] is not None
    np.testing.assert_array_equal(seen[0]["mesh_depth"], dense_depth)
    assert seen[1]["mesh_depth"] is not None
    np.testing.assert_array_equal(seen[1]["mesh_depth"], dense_depth)

    # A hybrid observation without the dense tracker depth must not mix
    # InsightFace translation with MediaPipe vertices.
    seen.clear()
    no_depth_tracker = SimpleNamespace(
        last_observation=obs, detect=lambda *_a, **_k: (det, mesh),
    )
    assert live.render_metric_frame(raw, no_depth_tracker, process, comp) is not None
    assert seen[0]["mesh_depth"] is None


def test_foreground_reseeds_after_sustained_box_mismatch():
    from imageguard.evaluation.live_3d_frame import (
        LIVE_FOREGROUND_MISMATCH_FRAMES,
        LiveForeground,
    )

    track = LiveForeground()
    shape = (720, 1280, 3)
    first = (310, 160, 300, 310)
    second = (420, 120, 520, 540)  # leaned toward the camera (>1.75x)
    assert track.accept(first, shape)
    for _ in range(LIVE_FOREGROUND_MISMATCH_FRAMES - 1):
        assert not track.accept(second, shape)
    assert track.box == first
    assert track.accept(second, shape)
    assert track.box == second


class _FakeTrackerSession:
    def __init__(self, providers=("CUDAExecutionProvider",)):
        self._providers = list(providers)

    def get_providers(self):
        return list(self._providers)


def _fake_model_paths(tmp_path):
    from imageguard.evaluation import face_3dmm

    paths = {spec.key: tmp_path / spec.filename for spec in face_3dmm.MODEL_3D_SPECS}
    for key in ("scrfd", "1k3d68", "2d106det"):
        paths[key].write_bytes(b"fake-model")
    return paths


def _registered_tracker_sessions():
    from imageguard.evaluation import face_3dmm

    return [
        session
        for entries in face_3dmm._ACTIVE_3D_SESSIONS.values()
        for _model, session in entries
    ]


def test_tracker_session_factory_prefers_cuda_graph_with_ordinary_fallback(
    monkeypatch, tmp_path,
):
    from imageguard.evaluation import face_3dmm, insight_tracker

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    graph_calls, ordinary_calls = [], []
    graph, ordinary = object(), object()

    def graph_session(key, path):
        graph_calls.append((key, path))
        return graph

    def ordinary_session(path, *, prefer_gpu=True):
        ordinary_calls.append((path, prefer_gpu))
        return ordinary

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", graph_session)
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary_session)
    assert sender.tracker_session_factory("1k3d68", tmp_path) is graph
    assert graph_calls == [("1k3d68", tmp_path)]
    assert ordinary_calls == []

    def failing_graph(key, path):
        graph_calls.append((key, path))
        raise RuntimeError("capture unsupported")

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", failing_graph)
    graph_calls.clear()
    assert sender.tracker_session_factory("2d106det", tmp_path) is ordinary
    assert graph_calls == [("2d106det", tmp_path)]
    assert ordinary_calls == [(tmp_path, True)]


@pytest.mark.parametrize("provider", ["cpu", "dml", "tensorrt"])
def test_tracker_session_factory_respects_explicit_non_cuda_provider(
    monkeypatch, tmp_path, provider,
):
    import os

    from imageguard.evaluation import face_3dmm, insight_tracker

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", provider)
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")

    def unexpected_graph(_key, _path):
        raise AssertionError("graph capture must not start for explicit non-CUDA")

    calls = []
    ordinary = object()

    def ordinary_session(path, *, prefer_gpu=True):
        calls.append((path, prefer_gpu))
        return ordinary

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", unexpected_graph)
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary_session)
    assert sender.tracker_session_factory("scrfd", tmp_path) is ordinary
    assert calls == [(tmp_path, True)]
    assert os.environ["IMAGEGUARD_SWAP_PROVIDER"] == provider


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("IMAGEGUARD_LIVE_CUDA_GRAPH", "0"),
        ("IMAGEGUARD_ORT_IO_BINDING", "0"),
    ],
)
def test_tracker_session_factory_honors_graph_disable_switches(
    monkeypatch, tmp_path, name, value,
):
    from imageguard.evaluation import face_3dmm, insight_tracker

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    monkeypatch.setenv(name, value)

    def unexpected_graph(_key, _path):
        raise AssertionError("graph capture must be disabled")

    ordinary = object()
    calls = []

    def ordinary_session(path, *, prefer_gpu=True):
        calls.append((path, prefer_gpu))
        return ordinary

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", unexpected_graph)
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary_session)
    assert sender.tracker_session_factory("1k3d68", tmp_path) is ordinary
    assert calls == [(tmp_path, True)]


@pytest.mark.parametrize("mode", ["graph", "ordinary", "mediapipe"])
def test_cli_v2_uses_graph_preferred_tracker_and_cleans_up(
    monkeypatch, tmp_path, mode,
):
    import cv2

    from imageguard.evaluation import (
        face_3dmm,
        insight_tracker,
        live_3d_frame,
        live_swap_process,
    )

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    paths = _fake_model_paths(tmp_path)
    monkeypatch.setattr(
        face_3dmm,
        "resolve_3d_model_paths",
        lambda _model_dir=None: paths,
    )
    graph_calls, ordinary_calls = [], []
    graph_sessions, ordinary_sessions = {}, {}

    def graph_session(key, path):
        graph_calls.append((key, path))
        if mode == "graph":
            session = _FakeTrackerSession()
            graph_sessions[key] = session
            return session
        raise RuntimeError("graph capture unavailable")

    def ordinary_session(path, *, prefer_gpu=True):
        ordinary_calls.append((path, prefer_gpu))
        if mode == "ordinary":
            session = _FakeTrackerSession()
            ordinary_sessions[path] = session
            return session
        raise RuntimeError("ordinary CUDA unavailable")

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", graph_session)
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary_session)

    raw = np.full((60, 80, 3), 187, np.uint8)
    generated = np.full_like(raw, 66)
    face = tmp_path / "tracker_face.png"
    with face.open("xb") as stream:
        stream.write(cv2.imencode(".png", raw)[1].tobytes())
    sent, closed, seen = [], [], []
    lost = False

    def read():
        nonlocal lost
        if lost:
            raise KeyboardInterrupt
        if sent and sent[-1] is generated:
            lost = True
            return False, None
        return True, raw

    def render(_image, tracker, *_args, timestamp_ms, foreground):
        seen.append((tracker.backend, tracker.using_fallback, tracker.models))
        return generated

    cap = SimpleNamespace(
        isOpened=lambda: True,
        read=read,
        release=lambda: closed.append("camera"),
    )
    sink = SimpleNamespace(
        device="virtual",
        backend="fake",
        send=lambda img, **kw: sent.append(img),
        close=lambda: closed.append("sink"),
    )
    model = SimpleNamespace(
        prepare_realtime=lambda *_: None,
        close=lambda **kw: closed.append("model"),
    )
    comp = SimpleNamespace(
        reset=lambda: None,
        update=lambda *_a, **_kw: None,
        composite=lambda *_a, **_kw: (generated, "pasted"),
    )
    monkeypatch.setattr(sender, "open_camera_capture", lambda _: cap)
    monkeypatch.setattr(sender, "VirtualCameraSender", lambda *_: sink)
    monkeypatch.setattr(sender, "neural_swap_error", lambda _: None)
    monkeypatch.setattr(sender, "FaceTrackerCompositor", lambda **_: comp)
    monkeypatch.setattr(sender, "_placeholder", lambda *_: np.zeros_like(raw))
    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", lambda: model)
    monkeypatch.setattr(live_3d_frame, "LiveForeground", lambda: SimpleNamespace(box=None))
    monkeypatch.setattr(live_3d_frame, "render_metric_frame", render)

    assert sender.main(["--pipeline", "v2", "--face", str(face), "--seconds", "2"]) == 0
    keys = ["scrfd", "1k3d68", "2d106det"]
    assert graph_calls == [(key, paths[key]) for key in keys]
    if mode == "graph":
        assert ordinary_calls == []
        expected_backend, expected_fallback = "hybrid_onnx_mediapipe", False
        sessions = list(graph_sessions.values())
    elif mode == "ordinary":
        assert ordinary_calls == [(paths[key], True) for key in keys]
        expected_backend, expected_fallback = "hybrid_onnx_mediapipe", False
        sessions = list(ordinary_sessions.values())
    else:
        assert ordinary_calls == [(paths[key], True) for key in keys]
        expected_backend, expected_fallback = "mediapipe_fallback", True
        sessions = []
    assert sent and sent[-1] is not None and sent[-2] is generated
    assert any(img is generated for img in sent)
    assert seen and seen[0][0] == expected_backend
    assert seen[0][1] is expected_fallback
    tracked_models = seen[0][2]
    assert tracked_models.sessions == {}
    assert not any(session in _registered_tracker_sessions() for session in sessions)
    assert {"camera", "sink", "model"}.issubset(closed)


@pytest.mark.parametrize("mode", ["graph", "ordinary", "mediapipe"])
def test_profile_live_v2_uses_graph_preferred_tracker_and_closes_sessions(
    monkeypatch, tmp_path, mode,
):
    import os

    import cv2

    from imageguard.evaluation import (
        face_3dmm,
        insight_tracker,
        live_3d_frame,
        live_swap_process,
        neural_swap,
        tracker_compositor,
    )
    from tools import profile_live_v2 as profile

    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
    paths = _fake_model_paths(tmp_path)
    monkeypatch.setattr(
        face_3dmm,
        "resolve_3d_model_paths",
        lambda _model_dir=None: paths,
    )
    graph_calls, ordinary_calls = [], []
    graph_sessions, ordinary_sessions = {}, {}

    def graph_session(key, path):
        graph_calls.append((key, path))
        if mode == "graph":
            session = _FakeTrackerSession()
            graph_sessions[key] = session
            return session
        raise RuntimeError("graph capture unavailable")

    def ordinary_session(path, *, prefer_gpu=True):
        ordinary_calls.append((path, prefer_gpu))
        if mode == "ordinary":
            session = _FakeTrackerSession()
            ordinary_sessions[path] = session
            return session
        raise RuntimeError("ordinary CUDA unavailable")

    monkeypatch.setattr(insight_tracker, "tracker_graph_session", graph_session)
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary_session)
    created = []
    original_init = face_3dmm.Unified3DTracker.__init__

    def recording_init(self, **kwargs):
        created.append((self, kwargs))
        original_init(self, **kwargs)

    monkeypatch.setattr(face_3dmm.Unified3DTracker, "__init__", recording_init)
    dense_tracker = SimpleNamespace(detect=lambda *_a, **_kw: None)
    monkeypatch.setattr(
        face_3dmm.Unified3DTracker,
        "_get_mediapipe_tracker",
        lambda self: dense_tracker,
    )
    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _: None)

    class FakeProcess:
        provider_choice = "auto"
        _shm_failed = False
        _arena = None
        _transport = None

        def __init__(self):
            self.prepared = None
            self.closed = None

        def prepare_realtime(self, *args):
            self.prepared = args

        def swap(self, frame, **kwargs):
            return frame, {}

        def close(self, *, wait=False):
            self.closed = wait

    processes = []

    def make_process():
        process = FakeProcess()
        processes.append(process)
        return process

    class FakeCompositor:
        def __init__(self, **kwargs):
            self.last_decision = {}

        def update(self, *args, **kwargs):
            pass

        def composite(self, *args, **kwargs):
            return None, "none"

        def reset(self):
            pass

    class FakeForeground:
        def accept(self, box, shape):
            return True

    monkeypatch.setattr(live_swap_process, "LiveSwapProcess", make_process)
    monkeypatch.setattr(tracker_compositor, "FaceTrackerCompositor", FakeCompositor)
    monkeypatch.setattr(live_3d_frame, "LiveForeground", FakeForeground)
    rendered = []

    def render(frame, tracker, process, compositor, *, timestamp_ms=None, foreground=None):
        rendered.append((tracker.backend, tracker.using_fallback))
        return frame.copy()

    monkeypatch.setattr(live_3d_frame, "render_metric_frame", render)

    raw = np.full((60, 80, 3), 99, np.uint8)
    frame_path = tmp_path / "still.png"
    with frame_path.open("xb") as stream:
        stream.write(cv2.imencode(".png", raw)[1].tobytes())
    donor = tmp_path / "donor.png"
    donor.write_bytes(b"fake-donor")
    args = SimpleNamespace(
        frame_path=frame_path,
        clip_path=None,
        donor_path=donor,
        output_path=None,
        frames=1,
        warmup=0,
        model="hyperswap",
        provider="auto",
    )
    previous_provider = os.environ.get("IMAGEGUARD_SWAP_PROVIDER")
    report = profile.run_profile(args)

    keys = ["scrfd", "1k3d68", "2d106det"]
    assert graph_calls == [(key, paths[key]) for key in keys]
    assert len(created) == 1
    tracker, kwargs = created[0]
    assert kwargs == {
        "model_dir": None,
        "use_insightface": True,
        "hybrid_dense": True,
        "session_factory": sender.tracker_session_factory,
    }
    if mode == "graph":
        assert ordinary_calls == []
        expected_backend, expected_fallback = "hybrid_onnx_mediapipe", False
        sessions = list(graph_sessions.values())
    elif mode == "ordinary":
        assert ordinary_calls == [(paths[key], True) for key in keys]
        expected_backend, expected_fallback = "hybrid_onnx_mediapipe", False
        sessions = list(ordinary_sessions.values())
    else:
        assert ordinary_calls == [(paths[key], True) for key in keys]
        expected_backend, expected_fallback = "mediapipe_fallback", True
        sessions = []
    assert report["cleanup_errors"] == []
    assert report["tracker"]["backend"] == expected_backend
    assert report["tracker"]["using_fallback"] is expected_fallback
    assert rendered and rendered[0] == (expected_backend, expected_fallback)
    assert tracker.models.sessions == {}
    assert not any(session in _registered_tracker_sessions() for session in sessions)
    assert processes and processes[0].closed is True
    assert os.environ.get("IMAGEGUARD_SWAP_PROVIDER") == previous_provider
