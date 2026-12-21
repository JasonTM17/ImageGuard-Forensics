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


def test_frame_renderer_transfers_current_geometry_and_clears_on_loss(monkeypatch):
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
    output = live.render_metric_frame(raw, tracker, process, comp)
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


def test_sender_v2_reprojects_smoothly_when_worker_lags(monkeypatch, tmp_path):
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
    assert reproj_calls[0] >= 1
    assert any(img is reprojected for img in sent)
