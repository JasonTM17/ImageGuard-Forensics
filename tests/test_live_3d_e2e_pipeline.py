"""Phase 7 end-to-end integration gates (Qt/GPU-light, no webcam/OBS)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")


@pytest.fixture()
def services(tmp_path: Path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")


def test_dialog_compositor_switches_between_v1_and_v2_modes(qtbot, services, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        monkeypatch.setattr(live, "metric_pose_enabled", lambda: False)
        dlg._live_comp = None
        comp_v1 = dlg._live_compositor()
        assert comp_v1.coherent_3d_mode is False
        assert comp_v1._model_eyes is False

        monkeypatch.setattr(live, "metric_pose_enabled", lambda: True)
        dlg._live_comp = None
        comp_v2 = dlg._live_compositor()
        assert comp_v2 is not comp_v1
        assert comp_v2.coherent_3d_mode is True
        assert comp_v2._model_eyes is True
    finally:
        dlg.close()


def test_real_unload_hooks_release_registered_3d_sessions(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    from imageguard.evaluation import face_3dmm
    from imageguard.forensics.ml.liveportrait import ort_4d_engine

    assert callable(face_3dmm.unload_3d_sessions)
    assert callable(ort_4d_engine.unload_sessions)
    monkeypatch.setattr(face_3dmm, "_ACTIVE_3D_SESSIONS", {})
    for spec in face_3dmm.MODEL_3D_SPECS:
        (tmp_path / spec.filename).write_bytes(b"x")
    model = face_3dmm.Onnx3DModels.discover(
        tmp_path, session_factory=lambda _key, _path: object()
    )
    released = isolated_swap_sessions.unload_swap_sessions()
    assert {"scrfd", "3ddfa_v2", "1k3d68", "2d106det"} <= set(released)
    assert model.sessions == {}
    assert ort_4d_engine.unload_sessions() == []


def test_dialog_exposes_new_3d_presets_when_weights_available(
    qtbot, services, monkeypatch,
):
    from imageguard.evaluation import neural_swap
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(neural_swap, "hififace_available", lambda: True)
    monkeypatch.setattr(neural_swap, "ghost_available", lambda: True)
    monkeypatch.setattr(neural_swap, "reswapper_available", lambda: True)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        for data, goal in (
            ("neural_3d_shape", "3d_shape"),
            ("neural_live_expression", "live_expression"),
            ("neural_max_identity", "max_identity"),
        ):
            assert dlg.cmb_burst_engine.findData(data) >= 0
            dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData(data))
            assert dlg._selected_swap_goal() == goal
            assert dlg._requested_engine() == "neural"
    finally:
        dlg.close()


def test_unload_swap_sessions_releases_3d_runtime_and_liveportrait(monkeypatch):
    from imageguard.evaluation import neural_swap as ns

    monkeypatch.setattr(ns, "_hifi_session_obj", object())
    monkeypatch.setattr(ns, "_reswapper_session_obj", object())

    class FakeEngineModule:
        @staticmethod
        def unload_sessions(keep=None):
            return ["liveportrait_4d"]

    class Fake3DModule:
        @staticmethod
        def unload_3d_sessions(keep=None):
            return ["scrfd", "3ddfa_v2"]

    monkeypatch.setitem(
        sys.modules, "imageguard.forensics.ml.liveportrait.ort_4d_engine", FakeEngineModule
    )
    monkeypatch.setitem(sys.modules, "imageguard.evaluation.face_3dmm", Fake3DModule)
    released = ns.unload_swap_sessions()
    assert {"hififace", "reswapper", "scrfd", "3ddfa_v2", "liveportrait_4d"} <= set(released)
    assert ns._hifi_session_obj is None and ns._reswapper_session_obj is None


@pytest.fixture()
def isolated_swap_sessions(monkeypatch):
    import weakref

    from imageguard.evaluation import donor_bank, expression_sync
    from imageguard.evaluation import neural_swap as ns

    for _, attr in ns._SESSION_GLOBALS:
        monkeypatch.setattr(ns, attr, None)
    monkeypatch.setattr(ns, "_IO_RUNNERS", weakref.WeakKeyDictionary())
    monkeypatch.setattr(ns, "_IO_RUNNERS_FALLBACK", {})
    monkeypatch.setattr(expression_sync, "_LP_NEUTRALIZER_CACHE", None)
    monkeypatch.setattr(donor_bank, "_LP4D_AUX_SESSIONS", None)
    return ns


def test_unload_releases_liveportrait_caches_after_last_borrower(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    import weakref

    from imageguard.evaluation import donor_bank as db
    from imageguard.evaluation import expression_sync as es
    from imageguard.forensics.ml import ort_runtime

    class Session:
        pass

    ns = isolated_swap_sessions
    monkeypatch.setattr(es, "_lp_model_dir", lambda: tmp_path)
    monkeypatch.setattr(es.ort_4d_engine, "resolve_liveportrait_4d_onnx_path", lambda: tmp_path / "decoder")
    monkeypatch.setattr(es.ort_4d_engine, "LivePortrait4DOnnxEngine", lambda *a, **kw: Session())
    monkeypatch.setattr(es, "create_onnx_session", lambda *a, **kw: Session())
    monkeypatch.setattr(ort_runtime, "create_onnx_session", lambda *a, **kw: Session())

    live = es._load_lp_neutralizer()
    aux = db._load_lp_aux_sessions(tmp_path)
    refs = [weakref.ref(s) for k, s in live.items() if k != "backend"]
    refs.extend(weakref.ref(s) for s in aux.values())
    assert len(refs) == 9
    assert ns.unload_swap_sessions(keep={"liveportrait_4d"}) == []
    assert es._load_lp_neutralizer() is live and db._load_lp_aux_sessions(tmp_path) is aux
    assert set(ns.unload_swap_sessions()) == {"liveportrait_4d", "liveportrait_4d_aux"}
    assert ns.unload_swap_sessions() == []
    assert all(ref() is not None for ref in refs)
    del live, aux
    assert all(ref() is None for ref in refs)


def test_unload_after_partial_load_does_not_retain_aux_sessions(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    import weakref

    from imageguard.evaluation import donor_bank as db
    from imageguard.forensics.ml import ort_runtime

    class Session:
        pass

    created = []

    def load(path):
        if path.name == "stitching_lip.onnx":
            raise RuntimeError("synthetic failure")
        obj = Session()
        created.append(weakref.ref(obj))
        return obj

    monkeypatch.setattr(ort_runtime, "create_onnx_session", load)
    with pytest.raises(RuntimeError, match="synthetic failure"):
        db._load_lp_aux_sessions(tmp_path)
    assert len(created) == 3 and all(ref() is None for ref in created)
    assert isolated_swap_sessions.unload_swap_sessions() == []


def test_unload_keeps_binding_for_active_model(isolated_swap_sessions):
    class Session:
        pass

    class Runner:
        closed = False

        def close(self):
            self.closed = True

    ns = isolated_swap_sessions
    ns._hifi_session_obj = kept = Session()
    ns._ghost3_session_obj = dropped = Session()
    ns._IO_RUNNERS[kept] = first = Runner()
    ns._IO_RUNNERS[dropped] = second = Runner()
    assert ns.unload_swap_sessions(keep={"hififace"}) == ["ghost3"]
    assert second.closed and not first.closed
    assert ns._IO_RUNNERS[kept] is first
    ns.unload_swap_sessions()
    assert first.closed


def test_switch_four_live_generators_then_reenter_and_close(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    import weakref

    from imageguard.evaluation import realtime_swap as rt
    from imageguard.evaluation.live_swap_process import _LiveModels

    class Session:
        pass

    ns = isolated_swap_sessions
    monkeypatch.setattr(ns, "_make_session", lambda *a, **kw: Session())
    monkeypatch.setattr(ns, "neural_swap_error", lambda name: None)
    monkeypatch.setattr(rt, "neural_swap_error", lambda name: None)
    monkeypatch.setattr(ns, "load_cached_donor_embedding", lambda *a: np.ones(512, np.float32))
    monkeypatch.setattr(_LiveModels, "_ensure_generated_mesh", lambda self: None)
    source = tmp_path / "source.bin"
    source.touch(exist_ok=False)
    models = _LiveModels()
    refs = []
    try:
        for i, name in enumerate(("hififace", "ghost3", "ghost2", "reswapper", "hififace")):
            models.prepare_realtime(source, name, False, i)
            assert all(ref() is None for ref in refs)
            session = getattr(ns, dict(ns._SESSION_GLOBALS)[name])
            assert session is not None
            refs.append(weakref.ref(session))
            models.prepare_realtime(source, name, False, i + 1)
            assert getattr(ns, dict(ns._SESSION_GLOBALS)[name]) is session
            del session
    finally:
        models.close()
        models.close()
    assert all(ref() is None for ref in refs)


def test_load_donor_bank_reads_view_synthesizer_env(monkeypatch, tmp_path):
    import sys
    import types

    from imageguard.evaluation import donor_bank as bank_mod
    from imageguard.evaluation import live_swap_process as worker

    def synth(image, yaw):
        return image

    monkeypatch.setitem(
        sys.modules,
        "synthetic_worker_view_plugin",
        types.SimpleNamespace(synth=synth),
    )
    captured: dict = {}

    class FakeBank:
        def __init__(self, path, **kwargs) -> None:
            captured["path"] = path
            captured.update(kwargs)

    monkeypatch.setattr(bank_mod, "DonorLatentBank", FakeBank)
    monkeypatch.setenv("IMAGEGUARD_DONOR_VIEW_SYNTH", "synthetic_worker_view_plugin:synth")
    worker._load_donor_bank(tmp_path)
    assert captured["path"] == tmp_path and captured["view_synthesizer"] is synth
    monkeypatch.setenv("IMAGEGUARD_DONOR_VIEW_SYNTH", "off")
    worker._load_donor_bank(tmp_path)
    assert captured["view_synthesizer"] is None


def test_prepare_realtime_loads_donor_bank_for_image_directory(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    import cv2

    from imageguard.evaluation import live_swap_process as worker
    from imageguard.evaluation import neural_swap as ns

    class FakeBank:
        def __init__(self, queried: list[float]) -> None:
            self.queried = queried

        def query(self, yaw: float) -> np.ndarray:
            self.queried.append(float(yaw))
            return np.full((1, 512), 0.25, np.float32)

    created: list[dict] = []

    class FakeSwapper:
        def __init__(self, bgr, **kwargs) -> None:
            self._embedding = np.full((1, 512), 0.5, np.float32)
            self._cacheable_embedding = True
            created.append({"shape": bgr.shape, **kwargs})

        def close(self) -> None:
            pass

        def reset(self) -> None:
            pass

    queries: list[float] = []
    bank = FakeBank(queries)
    folder = tmp_path / "donor_set"
    folder.mkdir()
    for name in ("a.png", "b.png"):
        assert cv2.imwrite(str(folder / name), np.full((32, 32, 3), 90, np.uint8))
    monkeypatch.setattr(worker, "_load_donor_bank", lambda path: bank)
    monkeypatch.setattr(ns, "unload_swap_sessions", lambda keep=None: [])
    monkeypatch.setattr(
        ns,
        "load_cached_donor_embedding",
        lambda *a, **k: pytest.fail("directory bank must not read single-image cache"),
    )
    monkeypatch.setattr(
        ns,
        "save_cached_donor_embedding",
        lambda *a, **k: pytest.fail("directory bank must not write single-image cache"),
    )
    from imageguard.evaluation import realtime_swap as rt

    monkeypatch.setattr(rt, "RealtimeFaceSwapper", FakeSwapper)
    monkeypatch.setattr(worker._LiveModels, "_ensure_generated_mesh", lambda self: None)
    monkeypatch.setattr(worker._LiveModels, "_start_kernel_prefetch", lambda self: None)

    models = worker._LiveModels()
    try:
        models.prepare_realtime(folder, "hyperswap", False, 1)
        assert len(created) == 1
        assert created[0]["donor_bank"] is bank
        assert created[0]["source_embedding"] is None
        assert created[0]["shape"] == (32, 32, 3)
        assert bank.queried == []
        models.prepare_realtime(folder, "hyperswap", False, 2)
        assert len(created) == 1  # same directory/model/restore reuses the swapper
    finally:
        models.close()


def test_prepare_full_full_3d_avatar_adapter_swap_and_close(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    from imageguard.evaluation import live_swap_process as worker
    from imageguard.evaluation import swap_goals
    from imageguard.forensics.ml.liveportrait import ort_4d_engine as eng

    class FakeEngine:
        available = True

        def __init__(self) -> None:
            self.cached = None
            self.closed = False

        def set_source_cache(self, f_s, kp_source, *, key="default"):
            self.cached = (f_s, kp_source, key)
            return key

        def decode_from_cache(self, kp_driving, *, source_key=None, fallback=None):
            assert source_key == "default" and self.cached is not None
            return np.full((8, 8, 3), 50.0, np.float32), {
                "available": True, "reason": "ok", "inference_ms": 1.0,
            }

        def close(self) -> None:
            self.closed = True

    class FakeAdapter:
        def extract_source(self, bgr):
            assert bgr.shape == (240, 320, 3)
            return (
                np.ones(eng.FEATURE_SHAPE, np.float32),
                np.zeros(eng.KEYPOINT_SHAPE, np.float32),
            )

        def extract_driving(self, _bgr, detection=None):
            return np.zeros(eng.KEYPOINT_SHAPE, np.float32)

    engine = FakeEngine()
    swapper = eng.LivePortrait4DSwapper(engine=engine, feature_adapter=FakeAdapter())
    source = tmp_path / "source.bin"
    source.touch(exist_ok=False)
    monkeypatch.setattr(
        worker, "_read_donor", lambda _path: np.full((240, 320, 3), 80, np.uint8)
    )
    monkeypatch.setattr(
        swap_goals,
        "build_swapper",
        lambda goal, *, allow_fallback, swapper_options=None: (swapper, 1),
    )
    monkeypatch.setattr(worker._LiveModels, "_ensure_generated_mesh", lambda self: None)
    models = worker._LiveModels()
    try:
        models.prepare_full(source, "full_3d_avatar", 1)
        assert models._full is swapper
        assert engine.cached is not None and engine.cached[2] == "default"
        frame = np.full((240, 320, 3), 90, np.uint8)
        detection = (
            (100, 60, 120, 130), 0.95,
            np.float32([[140, 110], [180, 110], [160, 140], [145, 170], [175, 170]]),
        )
        out, meta = models.swap_full(frame, detection)
        assert out.shape == frame.shape and out.dtype == np.uint8
        assert meta["engine"] == "liveportrait4d" and meta["swapped"] is True
        assert not np.array_equal(out, frame)
        models.close()
        assert engine.closed is True
    finally:
        models.close()


def test_switch_full_preset_releases_actual_fallback_and_source(
    isolated_swap_sessions, monkeypatch, tmp_path,
):
    import weakref

    from imageguard.evaluation import live_swap_process as worker
    from imageguard.evaluation import swap_goals

    class Model:
        def prepare_source(self, image):
            return {"embedding": image}

    ns = isolated_swap_sessions
    monkeypatch.setattr(worker, "_read_donor", lambda _path: np.ones(512, np.float32))
    loads = []

    def build(goal, *, allow_fallback):
        assert allow_fallback
        loads.append(goal)
        if goal == "3d_shape":
            ns._hyper_session_obj = Model()
        else:
            assert ns._hyper_session_obj is None
            ns._ghost3_session_obj = Model()
        return Model(), 1

    monkeypatch.setattr(swap_goals, "build_swapper", build)
    source = tmp_path / "source.bin"
    source.touch(exist_ok=False)
    models = worker._LiveModels()
    models.prepare_full(source, "3d_shape", 1)
    refs = [weakref.ref(m) for m in (models._full, models._full_source["embedding"], ns._hyper_session_obj)]
    models.prepare_full(source, "3d_shape", 1)
    assert all(ref() is not None for ref in refs)
    models.prepare_full(source, "live_expression", 2)
    assert all(ref() is None for ref in refs)
    assert loads == ["3d_shape", "live_expression"]
    models.close()
    assert models._full is models._full_source is ns._ghost3_session_obj is None


@pytest.mark.parametrize("pipeline", ("v1", "v2"))
def test_virtual_camera_never_publishes_raw_face_in_either_pipeline(
    qtbot, services, monkeypatch, pipeline,
):
    import time

    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", pipeline)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_virtual_cam.setChecked(True)
        dlg._live_running.set()
        raw = np.full((48, 64, 3), 212, np.uint8)
        swapped = np.full_like(raw, 91)

        class Publisher:
            def __init__(self):
                self.sent = []

            def submit(self, frame, *, waiting):
                self.sent.append((frame.copy(), bool(waiting)))

            def clear_pending(self):
                pass

            def close(self, timeout=0.5):
                return True

        pub = Publisher()
        dlg._vcam = pub
        dlg._live_swap_ready = False
        dlg._send_virtual_camera(raw)
        assert pub.sent[-1][1] is True
        assert float(pub.sent[-1][0].mean()) < 40.0

        dlg._live_swap_ready = True
        dlg._send_virtual_camera(swapped)
        assert pub.sent[-1][1] is False
        assert np.array_equal(pub.sent[-1][0], swapped)

        dlg._live_swap_ready = False
        dlg._send_virtual_camera(raw, allow_frozen=True)
        assert pub.sent[-1][1] is True
        now = time.perf_counter()
        gen = dlg._live_swap_gen
        dlg._last_pasted_frame = swapped
        dlg._last_pasted_at = now
        dlg._last_pasted_gen = gen
        dlg._live_comp_texture = (gen, 2, now)
        dlg._send_virtual_camera(raw, allow_frozen=True)
        assert pub.sent[-1][1] is True
        dlg._send_virtual_camera(swapped, allow_frozen=True)
        assert pub.sent[-1][1] is False
        assert np.array_equal(pub.sent[-1][0], swapped)
        dlg._last_pasted_at = now - 0.30
        assert dlg._virtual_frame_deadline(swapped) <= now
        dlg._send_virtual_camera(swapped, allow_frozen=True)
        assert pub.sent[-1][1] is True
        dlg._last_pasted_at = now
        dlg._live_comp_texture = (gen - 1, 2, now)
        dlg._send_virtual_camera(swapped, allow_frozen=True)
        assert pub.sent[-1][1] is True
        dlg._live_comp_texture = (gen, 2, now)
        dlg._last_pasted_gen = gen - 1
        dlg._send_virtual_camera(swapped, allow_frozen=True)
        assert pub.sent[-1][1] is True
        assert all(not np.array_equal(frame, raw) for frame, _ in pub.sent)
    finally:
        dlg.close()


def test_v1_remains_default_when_v2_env_is_unset(monkeypatch):
    from imageguard.evaluation.live_metric_pose import metric_pose_enabled
    from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor

    monkeypatch.delenv("IMAGEGUARD_LIVE_3D_PIPELINE", raising=False)
    assert metric_pose_enabled() is False
    assert FaceTrackerCompositor().coherent_3d_mode is False
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    assert metric_pose_enabled() is True
    assert FaceTrackerCompositor().coherent_3d_mode is True
