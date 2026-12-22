"""Check actual pixel routing and the reveal control without using real cameras."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from imageguard.core.enums import Verdict
from imageguard.evaluation import multicam_live as mc
from imageguard.evaluation.live_comparison import FaceComparison
from imageguard.forensics.ml import multi_camera_forensics as detector
from imageguard.services.analysis_service import AnalysisService
from imageguard.ui.widgets import live_demo_dialog as studio


@pytest.mark.parametrize(
    ("preset", "cache"), [("identity", "_swap_session"), ("live_expression", "_ghost3_session_obj")]
)
def test_dual_switch_from_cached_cpu_to_cuda_before_model_load(tmp_path, monkeypatch, preset, cache):
    from imageguard.evaluation import neural_swap, swap_goals

    donor = tmp_path / "source.png"
    with donor.open("xb") as f:
        f.write(mc.cv2.imencode(".png", np.zeros((16, 16, 3), np.uint8))[1].tobytes())
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    cuda = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"])
    monkeypatch.setattr(neural_swap, "_file_ready", lambda *_: True)
    monkeypatch.setattr(neural_swap, cache, cpu)
    monkeypatch.setattr(neural_swap, "_arc_session", cuda)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")

    def build(goal, *, allow_fallback):
        assert goal == preset and not allow_fallback
        assert getattr(neural_swap, cache) is None and neural_swap._arc_session is cuda
        setattr(neural_swap, cache, cuda)
        engine = neural_swap.normalize_swap_model(swap_goals.SWAP_PRESETS[preset][0])
        return SimpleNamespace(model=engine, source_identity=lambda img: ([], [])), 1

    monkeypatch.setattr(swap_goals, "build_swapper", build)
    renderer = FaceComparison(donor, single=False, goal=preset, provider="cuda")
    renderer.prepare()
    assert getattr(neural_swap, cache) is cuda


@pytest.mark.parametrize("case", ["ok", "cpu", "missing", "ellipse", "gap", "expired"])
def test_dual_model_keeps_exact_capture_pair(ts, tmp_path, monkeypatch, case):
    from imageguard.evaluation import neural_swap

    renderer = FaceComparison(
        tmp_path / "source.png", single=False, goal="identity", provider="cuda"
    )
    renderer.prepare = lambda: None
    renderer.engine = "inswapper"
    renderer.source = {"embedding": np.zeros(512, np.float32)}
    session = mc.LivePair((1, 0), ts, comparison=renderer)
    left, right, result = [np.full((20, 20, 3), n, np.uint8) for n in (30, 60, 90)]
    now = [10.0]
    monkeypatch.setattr(mc.time, "monotonic", lambda: now[0])
    session._publish(0, mc.Feed(1, 9.99, left, ""))
    session._publish(1, mc.Feed(2, 10.0, right, ""))
    waits = iter([False, True])
    monkeypatch.setattr(session.cancel, "wait", lambda delay: next(waits))
    calls = []

    def swap(frame, source, **kwargs):
        calls.append((frame, source, kwargs))
        if case == "gap":
            session._publish(0, mc.Feed(issue="lost"))
        session._publish(0, mc.Feed(3, 10.04, left.copy(), ""))
        session._publish(1, mc.Feed(4, 10.05, right.copy(), ""))
        now[0] = 11.1 if case == "expired" else 10.06
        return result, {"mask_area_frac": 0.2, "semantic_mask": case != "ellipse"}

    renderer.swapper = SimpleNamespace(swap=swap)
    chains = {"hyperswap": ["CUDAExecutionProvider"]}
    if case != "missing":
        chains["inswapper"] = (["CUDAExecutionProvider"] if case != "cpu" else []) + [
            "CPUExecutionProvider"
        ]
    monkeypatch.setattr(neural_swap, "active_session_providers", lambda: chains)
    session._generate()
    assert len(calls) == 1
    frame, source, options = calls[0]
    assert frame is right and source is renderer.source
    assert options["preserve_glasses"] and not options["nonrigid_align"]
    assert session._texture is None and renderer.tracker is None
    if case == "ok":
        (a, b), _, _ = session.snapshot()
        assert a.frame is left and b.frame is result and b.original is right
        assert (a.seq, b.seq, b.when) == (1, 2, 10.0)
        assert "CUDA" in b.model_label and "inswapper" in b.model_label.lower()
    else:
        assert session._rendered is None
        if case in {"cpu", "missing"}:
            assert "CUDA" in session._render_note


class Device:
    def __init__(self, value):
        self.value = value
        self.released = 0

    def isOpened(self):
        return True

    def read(self):
        return True, np.full((120, 200, 3), self.value, dtype=np.uint8)

    def release(self):
        self.released += 1


@pytest.fixture
def rig(monkeypatch):
    devices = [Device(70), Device(120)]
    opened, scans = [], []

    def capture(idx):
        opened.append(idx)
        return devices[idx]

    def analyze(left, right, cfg, cancel, **kwargs):
        scans.append((left.mean(), right.mean()))
        return {
            "left": {},
            "right": {},
            "verdict": Verdict.INCONCLUSIVE,
            "identity_status": "gray_zone",
            "cos_id": 0.32,
        }

    monkeypatch.setattr(mc, "open_camera_capture", capture)
    monkeypatch.setattr(detector, "analyze_dual_camera_pair", analyze)
    monkeypatch.setattr(FaceComparison, "prepare", lambda self: None)
    monkeypatch.setattr(FaceComparison, "generate", lambda self, target: object())
    monkeypatch.setattr(
        FaceComparison, "render", lambda self, target, texture: target + 80
    )
    return devices, opened, scans


@pytest.mark.parametrize("single", [False, True])
def test_comparison_controls(qtbot, monkeypatch, ts, tmp_path, rig, single):
    devices, opened, scans = rig
    monkeypatch.setattr(
        studio, "friendly_camera_names", lambda: ["Integrated Webcam", "USB Camera"]
    )
    monkeypatch.setattr(studio, "load_preferred_camera", lambda _: 0)
    monkeypatch.setattr(
        studio.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None
    )
    d = studio.LiveDemoStudioDialog(AnalysisService(ts), out_dir=tmp_path)
    qtbot.addWidget(d)
    source = tmp_path / "source.png"
    with source.open("xb") as f:
        f.write(b"fixture")
    d.cmb_donor.addItem("Demo", str(source))
    d.cmb_donor.setCurrentIndex(d.cmb_donor.count() - 1)
    d.show()
    (d.act_compare_single if single else d.act_compare_pair).trigger()
    m = d._pair_monitor
    qtbot.waitUntil(lambda: len(scans) >= 2, timeout=6000)
    assert sorted(opened) == ([1] if single else [0, 1])
    assert m.labels[0] == "[1] USB Camera"
    assert m.labels[1] == ("[1] USB Camera" if single else "[0] Integrated Webcam")
    m.wipe.setValue(50)
    qtbot.wait(150)
    img = m.previews[1].pixmap().toImage()
    assert img.pixelColor(5, 5).red() == (120 if single else 70)
    assert img.pixelColor(img.width() - 6, 5).red() == (200 if single else 150)
    m.wipe.setValue(100)
    qtbot.waitUntil(lambda: len(scans) >= 3)
    assert set(scans) == {(120, 200 if single else 150)}
    m.expand.click()
    assert m.isFullScreen()
    m.stop_button.click()
    qtbot.waitUntil(lambda: d._pair_monitor is None)
    assert devices[1].released == 1 and devices[0].released == int(not single)


def test_missing_target_does_not_show_or_scan_raw(ts, tmp_path, rig, monkeypatch):
    _, _, scans = rig
    attempted = threading.Event()

    def no_face(self, target, texture):
        attempted.set()

    monkeypatch.setattr(FaceComparison, "render", no_face)
    renderer = FaceComparison(tmp_path / "donor.png", single=False, goal="identity")
    session = mc.LivePair((1, 0), ts, comparison=renderer)
    session.start()
    try:
        assert attempted.wait(3)
        time.sleep(0.12)
        feeds, scan, _ = session.snapshot()
        assert feeds[1].frame is None and scan is None and not scans
    finally:
        session.stop()
        for thread in session._threads:
            thread.join(timeout=2)
    assert not session.running()


def test_comparison_avoids_frame_copies_and_rejects_missing_swap_output(tmp_path, monkeypatch):
    from imageguard.forensics.ml import face_detect

    renderer = FaceComparison(tmp_path / "donor.png", single=True, goal="identity")
    target = np.random.default_rng(301).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    original = target.copy()
    landmarks = np.array(
        [[10, 16], [30, 16], [20, 24], [14, 30], [26, 30]], dtype=np.float32,
    )
    swapped = np.full_like(target, 173)

    class Swapper:
        def swap_realtime(self, frame, source, **kwargs):
            assert frame is target
            return swapped, {"mask_area_frac": 0.42, "landmarks": landmarks}

    renderer.swapper = Swapper()
    renderer.source = {"embedding": np.zeros(3, np.float32)}
    output, points = renderer.generate(target)
    assert output is swapped
    np.testing.assert_array_equal(points, landmarks)
    np.testing.assert_array_equal(target, original)

    class MissingOutput:
        def swap_realtime(self, frame, source, **kwargs):
            return None, {"mask_area_frac": 0.42, "landmarks": landmarks}

    renderer.swapper = MissingOutput()
    assert renderer.generate(target) is None

    class Tracker:
        def update(self, image, marks):
            assert image is swapped and marks is landmarks

        def composite(self, frame, marks):
            assert frame is target
            assert marks is landmarks
            return swapped.copy(), "pasted"

    renderer.tracker = Tracker()
    monkeypatch.setattr(
        face_detect, "detect_primary_face_details",
        lambda image, detect_max_side=640: ((8, 10, 24, 24), 0.98, landmarks),
    )
    rendered = renderer.render(target, (swapped, landmarks))
    assert rendered is not None and rendered is not target
    np.testing.assert_array_equal(rendered, swapped)
    np.testing.assert_array_equal(target, original)


def test_delayed_capture_drops_only_the_pair_until_signal_is_lost(ts, tmp_path):
    renderer = FaceComparison(tmp_path / "donor.png", single=True, goal="identity")
    session = mc.LivePair((1, 1), ts, comparison=renderer)
    frame = np.full((20, 24, 3), 80, dtype=np.uint8)
    old = mc.Feed(1, 1.0, frame, "")
    session._publish(0, old)
    texture = object()
    session._texture = texture
    session._rendered = (old, old)
    session._publish(0, mc.Feed(2, 1.0 + mc.MAX_AGE + 0.1, frame, ""))
    assert session._rendered is None and session._texture is texture
    session._publish(0, mc.Feed(issue="Mất tín hiệu"))
    assert session._texture is None


def test_comparison_forwards_clean_crop_to_coherent_compositor(tmp_path, monkeypatch):
    from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor
    from imageguard.forensics.ml import face_detect

    renderer = FaceComparison(tmp_path / "donor.png", single=True, goal="identity")
    target = np.full((240, 320, 3), 80, dtype=np.uint8)
    landmarks = np.array(
        [[130, 100], [190, 100], [160, 130], [138, 165], [182, 165]], dtype=np.float32
    )
    face_crop = np.full((128, 128, 3), 150, dtype=np.uint8)
    crop_mat = np.float32([[0.5, 0.0, -16.0], [0.0, 0.5, -1.0]])
    crop_mask = np.ones((128, 128), dtype=np.float32)
    swapped = np.full_like(target, 140)

    class Swapper:
        def swap_realtime(self, frame, source, **kwargs):
            return swapped, {
                "mask_area_frac": 0.25,
                "landmarks": landmarks,
                "face_crop": face_crop,
                "crop_mat": crop_mat,
                "crop_mask": crop_mask,
            }

    renderer.swapper = Swapper()
    renderer.source = {"embedding": np.zeros((1, 512), np.float32)}
    monkeypatch.setattr(
        face_detect, "detect_primary_face_details",
        lambda image, detect_max_side=640: ((100, 60, 120, 130), 0.99, landmarks),
    )
    tex = renderer.generate(target)
    assert isinstance(tex, tuple) and len(tex) == 2
    assert tex[0] is swapped
    rendered = renderer.render(target, tex)
    assert rendered is not None
    assert isinstance(renderer.tracker, FaceTrackerCompositor)
    assert renderer.tracker.coherent_3d_mode is True
    assert renderer.tracker._patched is not None
    assert renderer.tracker._patched.is_clean_crop is True
