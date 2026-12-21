"""Regression tests cho cụm hoàn thiện realtime Face-Swap GPU/CUDA (18/12/2026).

Kiểm chứng:
1. `_cuda_dll_dirs()` tìm đủ thư mục `nvidia/*/bin` trong venv không cài PyTorch.
2. `_session_provider_entries()` + `_make_session()` gắn `cudnn_conv_algo_search=HEURISTIC`
   cho CUDA EP mà vẫn giữ nguyên contract chuỗi của `_session_providers()`.
3. `_compact_frame_roi()` + `_LiveModels.swap_realtime_roi()` giảm tải IPC 720p và cho
   kết quả trùng khớp bit-for-bit với truyền nguyên khung.
4. `FaceTrackerCompositor.set_pose_gate()` bật/tắt `PoseDeltaGate` trực tiếp không reset texture.
5. `LiveDemoStudioDialog`: banner đỏ CPU không bị nuốt bởi cảnh báo sáng/mờ,
   nhãn EP trên thanh telemetry/pill, điều khiển `cmb_swap_provider` & `chk_pose_delta_gate`,
   và `_is_fatal_provider_error()` chặn vòng lặp retry vô hạn khi CUDA fail-closed.
"""

from __future__ import annotations

import math
import os
import sys
import sysconfig
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap as ns
from imageguard.evaluation.face_mesh import MESH_CONTROL_POINTS
from imageguard.evaluation.live_swap_process import _compact_frame_roi, _LiveModels
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    PoseDeltaGate,
)


def _view(yaw_deg: float) -> tuple[float, float, float]:
    rad = math.radians(yaw_deg)
    return (math.sin(rad), 0.0, math.cos(rad))


def _mesh_fixture() -> np.ndarray:
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(MESH_CONTROL_POINTS)] = np.array(
        [
            [78, 86], [106, 86], [93, 81], [92, 90], [150, 86], [178, 86], [163, 81],
            [163, 90], [128, 124], [128, 98], [114, 123], [142, 123], [103, 169],
            [153, 169], [128, 161], [128, 183], [128, 168], [128, 174], [110, 171],
            [146, 171], [116, 163], [140, 163], [116, 177], [140, 177], [128, 50],
            [70, 63], [186, 63], [59, 125], [197, 125], [72, 178], [184, 178],
            [128, 215],
        ],
        np.float32,
    )
    return mesh


def test_cuda_dll_dirs_discovers_nvidia_wheel_bins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sp = tmp_path / "site-packages"
    cudnn_bin = sp / "nvidia" / "cudnn" / "bin"
    cublas_bin = sp / "nvidia" / "cublas" / "bin"
    cudnn_bin.mkdir(parents=True)
    cublas_bin.mkdir(parents=True)

    monkeypatch.delenv("IMAGEGUARD_CUDA_DLL_DIRS", raising=False)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(sp)})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-prefix"))

    dirs = ns._cuda_dll_dirs()
    assert str(cublas_bin) in dirs
    assert str(cudnn_bin) in dirs


def test_runtime_picker_recognizes_trt_wheel_without_path_override(monkeypatch, tmp_path):
    root = tmp_path / "packages"
    folder = root / "tensorrt_libs" / "bin"
    folder.mkdir(parents=True)
    name = "nvinfer_10.dll" if sys.platform == "win32" else "libnvinfer.so.10"
    with (folder / name).open("xb") as file:
        file.write(b"synthetic runtime marker")
    fake = types.SimpleNamespace(get_available_providers=lambda: ["TensorrtExecutionProvider"])
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(root)})
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "empty-prefix"))
    monkeypatch.delenv("IMAGEGUARD_CUDA_DLL_DIRS", raising=False)
    monkeypatch.setenv("PATH", "")
    assert ns.tensorrt_runtime_available()
    assert str(folder) in ns._cuda_dll_dirs()


def test_make_session_attaches_cuda_heuristic_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class _FakeSession:
        def __init__(self, path, sess_options=None, providers=None):
            captured["path"] = path
            captured["providers"] = providers

        def disable_fallback(self):
            captured["strict"] = True

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    class _FakeOpts:
        def add_session_config_entry(self, *_args):
            pass

    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
        SessionOptions=_FakeOpts,
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=1),
        ExecutionMode=types.SimpleNamespace(ORT_SEQUENTIAL=0),
        InferenceSession=_FakeSession,
        preload_dlls=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")

    # _session_providers() vẫn trả chuỗi chuẩn (tương thích ngược test_swap_provider).
    assert ns._session_providers()[0] == "CUDAExecutionProvider"

    ns._make_session("dummy.onnx")
    assert captured.get("strict") is True
    provs = captured["providers"]
    assert isinstance(provs, list)
    assert provs[0] == ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
    assert provs[1] == "CPUExecutionProvider"


def test_hyper_graph_is_scoped_to_live_provider_resolution(monkeypatch):
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.delenv("IMAGEGUARD_ORT_IO_BINDING", raising=False)
    monkeypatch.delenv("IMAGEGUARD_LIVE_CUDA_GRAPH", raising=False)
    monkeypatch.setattr(
        ns, "_session_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert not ns._use_hyper_graph(ns.HYPER_1C_PATH)
    with ns.live_model_worker():
        assert ns._use_hyper_graph(ns.HYPER_1C_PATH)
        assert not ns._use_hyper_graph(ns.HYPER_PATH)
        for mode in ("tensorrt", "cpu"):
            monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", mode)
            assert not ns._use_hyper_graph(ns.HYPER_1C_PATH)
        # Auto resolves to CUDA on this host, so live CUDA graph is allowed.
        monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
        assert ns._use_hyper_graph(ns.HYPER_1C_PATH)
        monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
        monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "off")
        assert not ns._use_hyper_graph(ns.HYPER_1C_PATH)
        monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
        monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "0")
        assert not ns._use_hyper_graph(ns.HYPER_1C_PATH)
    monkeypatch.delenv("IMAGEGUARD_LIVE_CUDA_GRAPH")
    assert not ns._use_hyper_graph(ns.HYPER_1C_PATH)

    # Auto + CPU-only provider resolution must keep capture disabled.
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
    monkeypatch.setattr(ns, "_session_providers", lambda: ["CPUExecutionProvider"])
    with ns.live_model_worker():
        assert not ns._use_hyper_graph(ns.HYPER_1C_PATH)


@pytest.mark.parametrize("failure", ["init", "capture", "replay", "owner", "cpu"])
def test_live_hyper_graph_uses_fresh_cuda_session_after_failure(monkeypatch, failure):
    import threading

    from imageguard.forensics.ml import ort_runtime

    monkeypatch.setattr(ns, "_hyper_session_obj", None)
    monkeypatch.setattr(ns, "hyperswap_path", lambda: ns.HYPER_1C_PATH)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    sessions, calls = [], []

    def make(path, *, cuda_graph=False):
        assert path == ns.HYPER_1C_PATH
        sessions.append(cuda_graph)
        if cuda_graph and failure == "init":
            raise RuntimeError("capture unavailable")
        provider = "CPUExecutionProvider" if not cuda_graph and failure == "cpu" else "CUDAExecutionProvider"
        return types.SimpleNamespace(
            graph=cuda_graph,
            get_providers=lambda: [provider],
            get_provider_options=lambda: {provider: {"enable_cuda_graph": "1"}},
            run=lambda *_: pytest.fail("must use a runner"),
        )

    class Runner:
        def __init__(self, session, *, fixed_graph=False):
            self.graph = session.graph
            assert self.graph == fixed_graph

        def run(self, feed, outputs):
            calls.append(self.graph)
            if self.graph and (failure in {"capture", "cpu"} or failure == "replay" and len(calls) == 2):
                raise RuntimeError("GPU failure")
            return [feed["source"].copy()]

    monkeypatch.setattr(ns, "_make_session", make)
    monkeypatch.setattr(ort_runtime, "OrtGpuIoRunner", Runner)
    with ns.live_model_worker():
        session = ns._hyper_session()
        assert ns.live_graph_active() == (failure != "init")
        if failure == "init":
            assert not session.graph and sessions == [True, False]
            return
        if failure == "owner":
            monkeypatch.setattr(session, "_owner", threading.Thread())
        if failure == "cpu":
            with pytest.raises(RuntimeError, match="requires CUDA"):
                ns._session_run(session, {"source": np.zeros(2)})
            assert calls == [True]
            return
        for index in range(3):
            latent = np.array([index], dtype=np.float32)
            np.testing.assert_array_equal(ns._session_run(session, {"source": latent})[0], latent)
        assert sessions == [True, False] and not ns.live_graph_active()
        assert calls == {
            "owner": [False, False, False],
            "capture": [True, False, False, False],
            "replay": [True, True, False, False],
        }[failure]


def test_graph_failure_then_binding_and_ep_failure_never_retries_cpu(monkeypatch):
    sessions = []
    cpu_retries = []

    class Session:
        def __init__(self, path, sess_options, providers):
            self.auto_retry = True
            self.options = providers[0][1]
            sessions.append(self)

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_provider_options(self):
            return {"CUDAExecutionProvider": self.options}

        def disable_fallback(self):
            self.auto_retry = False

        def io_binding(self):
            raise RuntimeError("device buffers unavailable")

        def run_with_iobinding(self, binding):
            pytest.fail("binding unavailable")

        def run(self, names, feed):
            assert not self.options.get("enable_cuda_graph")
            if self.auto_retry:
                cpu_retries.append(feed)
                return []
            raise RuntimeError("EPFail")

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Session))
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setattr(ns, "_ort_options", lambda *_: None)
    monkeypatch.setattr(ns, "_session_providers", lambda *_: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    graph = ns._LiveHyperGraph(ns.HYPER_1C_PATH)
    with pytest.raises(RuntimeError, match="EPFail"):
        graph.run({"source": np.ones(2, np.float32)}, None)
    assert len(sessions) == 2 and not cpu_retries
    assert all(not session.auto_retry for session in sessions)


def test_live_graph_primed_on_the_worker_thread(monkeypatch):
    import threading

    from imageguard.evaluation import live_swap_process

    calls = []
    monkeypatch.setattr(ns, "live_graph_active", lambda: True)
    monkeypatch.setattr(ns, "active_session_providers", lambda: {"hyperswap": ["CUDAExecutionProvider"]})
    monkeypatch.setattr(live_swap_process, "_prime_hyper_kernel", lambda: calls.append(threading.current_thread()))
    monkeypatch.setenv("IMAGEGUARD_LIVE_KERNEL_PREFETCH", "1")
    models = _LiveModels()
    assert models._start_kernel_prefetch() is None
    assert models._start_kernel_prefetch() is None
    assert calls == [threading.current_thread()]


def test_compact_frame_roi_matches_full_frame_swap_pixels() -> None:
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    pts = np.array(
        [[590, 310], [670, 310], [630, 350], [602, 395], [658, 395]], dtype=np.float32
    )
    bbox = (560, 260, 140, 170)
    det = (bbox, 0.99, pts)

    packed = _compact_frame_roi(frame, det)
    assert packed is not None
    roi, bounds = packed
    _x0, _y0, full_h, full_w = bounds
    assert (full_h, full_w) == (720, 1280)
    assert roi.size < frame.size * 0.65

    seen_frames: list[np.ndarray] = []

    class _StubFast:
        def swap(self, img, *, crop_only, mesh_landmarks, face_detection):
            aligned, mat = ns._align_face(
                img, face_detection[2], ns.ARC128_DST * 2.0, 256
            )
            seen_frames.append(aligned.copy())
            return aligned, {
                "crop_only": True,
                "face_crop": aligned,
                "crop_mat": mat,
                "crop_mask": np.ones((256, 256), dtype=np.float32),
            }

    models = _LiveModels()
    models._fast = _StubFast()
    out_full, _ = models.swap_realtime(frame, True, None, det)
    out_roi, _ = models.swap_realtime_roi(roi, bounds, True, None, det)

    assert out_full is not None and out_roi is not None
    np.testing.assert_array_equal(out_roi, out_full)
    np.testing.assert_array_equal(seen_frames[1], seen_frames[0])


def test_compact_frame_roi_skips_when_face_dominates_frame() -> None:
    frame = np.zeros((256, 256, 3), dtype=np.uint8)
    pts = np.array(
        [[80, 90], [176, 90], [128, 130], [96, 175], [160, 175]], dtype=np.float32
    )
    det = ((40, 30, 176, 190), 0.95, pts)
    assert _compact_frame_roi(frame, det) is None


def test_compositor_set_pose_gate_toggles_live() -> None:
    size = 256
    frame = np.full((size, size, 3), 96, np.uint8)
    face = frame.copy()
    cv2.rectangle(face, (115, 169), (141, 174), (0, 0, 255), -1)
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (128, 130), (90, 100), 0, 0, 360, 1.0, -1)
    pts = np.array(
        [[85, 87], [171, 87], [128, 124], [103, 169], [153, 169]], np.float32
    )
    mesh = _mesh_fixture()
    comp = FaceTrackerCompositor(
        fade_seconds=0.0, pose_gate=PoseDeltaGate(enabled=False, max_delta_deg=15.0)
    )
    comp.update(
        frame,
        pts,
        face_crop=face,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=mask,
        mesh_landmarks=mesh,
        mesh_view=_view(0.0),
    )

    _, state_off = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(30.0)
    )
    assert state_off == "pasted"

    comp.set_pose_gate(PoseDeltaGate(enabled=True, max_delta_deg=15.0))
    assert comp.pose_gate.enabled is True
    _, state_on = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(30.0)
    )
    assert state_on == "held"
    assert comp.last_decision.get("reason") == "pose_delta"

    comp.set_pose_gate(PoseDeltaGate(enabled=False, max_delta_deg=15.0))
    _, state_off_again = comp.composite(
        frame, pts, mesh_landmarks=mesh, mesh_current=True, mesh_view=_view(30.0)
    )
    assert state_off_again == "pasted"


@pytest.mark.parametrize("available_on_open", [False, True])
def test_missing_trt_cannot_interrupt_cuda_preview(monkeypatch, tmp_path, available_on_open):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setattr(ns, "tensorrt_runtime_available", lambda: available_on_open)
    dlg = LiveDemoStudioDialog(AnalysisService(cfg=load_thresholds()), out_dir=tmp_path)
    try:
        picker = dlg.cmb_swap_provider
        idx = picker.findData("tensorrt")
        assert picker.model().item(idx).isEnabled() == available_on_open
        worker = dlg._live_model_process
        generation = dlg._live_swap_gen
        monkeypatch.setattr(ns, "tensorrt_runtime_available", lambda: False)
        # A restored index can select even a disabled Qt row programmatically.
        picker.setCurrentIndex(idx)
        assert picker.currentData() == "cuda"
        assert not picker.model().item(idx).isEnabled()
        assert os.environ["IMAGEGUARD_SWAP_PROVIDER"] == "cuda"
        assert dlg._live_model_process is worker
        assert dlg._live_swap_gen == generation
    finally:
        dlg.close()


def test_trt_progress_shows_elapsed_until_real_provider_ready(monkeypatch, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    monkeypatch.setattr(ns, "tensorrt_runtime_available", lambda: True)
    dlg = LiveDemoStudioDialog(AnalysisService(cfg=load_thresholds()), out_dir=tmp_path)
    try:
        status = {"state": "warming", "stage": "trt_compile", "elapsed_ms": 52300}
        monkeypatch.setattr(dlg._live_model_process, "warm_status", lambda: status)
        dlg._refresh_ep_pill_from_cache()
        label = dlg.lbl_rt_ep.text()
        assert "TensorRT" in label and "52 s" in label
        assert dlg._trt_progress_timer.isActive()
        status.update(state="ready", stage="ready", providers={"hyperswap": ["TensorrtExecutionProvider"]})
        dlg._refresh_ep_pill_from_cache()
        assert not dlg._trt_progress_timer.isActive()
        assert "TensorRT" in dlg.lbl_rt_ep.text() and "52 s" not in dlg.lbl_rt_ep.text()
    finally:
        dlg.close()


def test_dialog_cpu_red_banner_not_suppressed_by_telemetry_warn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import (
        LiveDemoStudioDialog,
        _is_fatal_provider_error,
    )

    assert _is_fatal_provider_error(
        "Provider yêu cầu 'CUDAExecutionProvider' không đăng ký được; thực tế ['CPUExecutionProvider'] — không tự hạ xuống CPU"
    )
    assert not _is_fatal_provider_error("Không phát hiện được mặt trên ảnh đích.")

    QApplication.instance() or QApplication([])
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_POSE_DELTA_DEG", "18")

    svc = AnalysisService(cfg=load_thresholds())
    dlg = LiveDemoStudioDialog(svc, out_dir=tmp_path)
    try:
        assert dlg.cmb_swap_provider.currentData() == "cuda"
        assert dlg.chk_pose_delta_gate.isChecked() is True
        assert dlg._live_pose_gate.max_delta_deg == pytest.approx(18.0)

        # Toggle pose gate updates compositor live
        comp = dlg._live_compositor()
        assert comp.pose_gate.enabled is True
        dlg.chk_pose_delta_gate.setChecked(False)
        assert comp.pose_gate.enabled is False

        # Switching provider updates env and resets model process
        old_proc = dlg._live_model_process
        auto_idx = dlg.cmb_swap_provider.findData("auto")
        dlg.cmb_swap_provider.setCurrentIndex(auto_idx)
        assert os.environ.get("IMAGEGUARD_SWAP_PROVIDER") == "auto"
        assert dlg._live_model_process is not old_proc

        # CPU fallback red banner must NOT be suppressed when lighting/blur warning is present
        dlg.chk_live_swap.setChecked(True)
        dlg._live_tick_count = 1  # force telemetry refresh
        dlg._live_rt_engine_info = {"effective": "hyperswap", "coercion": "fast_mode"}
        dlg._live_neural_meta = {
            "providers": {"hyperswap": ["CPUExecutionProvider"]},
            "generator_ms": 512.0,
        }
        dlg._live_telemetry_vals = (
            110.0,
            0.0,
            18.0,
            "Khung hình hơi mờ — giữ yên camera hoặc lấy nét lại.",
        )
        frame = np.full((120, 160, 3), 110, dtype=np.uint8)
        dlg._present_live_frame_impl(frame, (frame, "", True), 0.0, None)

        assert not dlg.lbl_warning.isHidden()
        assert "CPU" in dlg.lbl_warning.text()
        assert "#fee2e2" in dlg.lbl_warning.styleSheet()
        assert "CPU" in dlg.lbl_rt_ep.text()
        assert "#fee2e2" in dlg.lbl_rt_ep.styleSheet()
        assert "Swap EP: CPU" in dlg.lbl_telemetry.text()

        # Switching meta to CUDA turns pill green and reverts banner to amber telemetry warning
        dlg._live_neural_meta = {
            "providers": {"hyperswap": ["CUDAExecutionProvider", "CPUExecutionProvider"]},
            "generator_ms": 34.0,
        }
        dlg._present_live_frame_impl(frame, (frame, "", True), 0.0, None)
        assert "#dcfce7" in dlg.lbl_rt_ep.styleSheet()
        assert "CUDA" in dlg.lbl_rt_ep.text()
        assert "Swap EP: CUDA 34ms" in dlg.lbl_telemetry.text()
        assert "#fef3c7" in dlg.lbl_warning.styleSheet()
    finally:
        dlg.close()


def test_large_portrait_refines_split_face_only_when_both_eyes_agree(monkeypatch):
    img = np.zeros((1254, 1254, 3), np.uint8)
    eyes = np.array([[500, 544], [760, 540], [630, 718], [515, 813], [745, 813]], np.float32)
    partial = ((326, 193, 577, 576), 0.65, eyes)
    full = ((332, 248, 547, 776), 0.94, eyes + 8)
    monkeypatch.setattr(ns, "detect_primary_face_details", lambda _: partial)
    reduced = [full]

    def detect(src, detect_max_side):
        assert src is img and detect_max_side == 640
        return reduced

    monkeypatch.setattr(ns, "detect_faces_details", detect)
    assert ns._detect_donor_face(img) is full
    reduced.append(partial)
    assert ns._detect_donor_face(img) is partial
    reduced[:] = [(full[0], full[1], eyes + 200)]
    assert ns._detect_donor_face(img) is partial
    reduced[:] = [(full[0], 0.63, eyes)]
    assert ns._detect_donor_face(img) is partial
    assert ns._detect_donor_face(img[:512, :512]) is partial


def test_donor_embedding_disk_cache_roundtrip_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    donor = tmp_path / "donor.jpg"
    donor.write_bytes(b"fake-donor-v1")
    arc = tmp_path / "w600k_r50.onnx"
    arc.write_bytes(b"fake-arcface")
    cache_dir = tmp_path / "cache"

    monkeypatch.setattr(ns, "ARCFACE_PATH", arc)
    monkeypatch.setattr(ns, "donor_embedding_cache_dir", lambda: cache_dir)

    assert ns.load_cached_donor_embedding(donor, "hyperswap") is None
    emb = np.linspace(-1.0, 1.0, 512, dtype=np.float32).reshape(1, 512)
    saved = ns.save_cached_donor_embedding(donor, "hyperswap", emb)
    assert saved is not None and saved.is_file()

    loaded = ns.load_cached_donor_embedding(donor, "hyperswap")
    assert loaded is not None
    np.testing.assert_allclose(loaded, emb)

    # Modifying donor bytes invalidates cache key cleanly.
    donor.write_bytes(b"fake-donor-v2-modified-size")
    assert ns.load_cached_donor_embedding(donor, "hyperswap") is None


def test_sharpen_live_crop_boosts_texture_and_preserves_flat_crops() -> None:
    from imageguard.evaluation.realtime_swap import _sharpen_live_crop

    # Flat constant crop must remain bit-for-bit untouched.
    flat = np.full((64, 64, 3), 128, dtype=np.uint8)
    flat_lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB).astype(np.float32)
    mask = np.ones((64, 64), dtype=np.float32)
    out_flat = _sharpen_live_crop(flat, flat_lab, mask)
    assert out_flat is flat

    # Soft textured crop becomes measurably crisper without NaN/clipping blowup.
    rng = np.random.default_rng(7)
    base = np.full((128, 128, 3), 120, dtype=np.uint8)
    cv2.circle(base, (64, 64), 24, (170, 150, 140), -1)
    cv2.line(base, (40, 55), (88, 55), (70, 60, 55), 2)
    soft = cv2.GaussianBlur(base, (5, 5), 1.4)
    cam = np.clip(base.astype(np.int16) + rng.integers(-6, 7, size=base.shape), 0, 255).astype(
        np.uint8
    )
    cam_lab = cv2.cvtColor(cam, cv2.COLOR_BGR2LAB).astype(np.float32)
    sharpened = _sharpen_live_crop(soft, cam_lab, np.ones((128, 128), dtype=np.float32))
    lap_before = float(cv2.Laplacian(cv2.cvtColor(soft, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_after = float(cv2.Laplacian(cv2.cvtColor(sharpened, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap_after > lap_before


def test_shared_live_model_pool_borrow_release_and_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from imageguard.evaluation import live_swap_process as lsp

    lsp.shutdown_shared_live_process()
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setattr(ns, "hyperswap_available", lambda: True)
    monkeypatch.setattr(
        lsp.LiveSwapProcess,
        "warmup_hyperswap",
        lambda self, donor_path=None, on_done=None: (
            on_done(self.warm_status()) if callable(on_done) else None
        ),
    )

    try:
        # Without preload, acquire returns a non-shared fresh instance.
        solo, reused = lsp.acquire_shared_live_process()
        assert not reused
        solo.close()

        # After preload, dialog borrows the same warm process and returns it warm.
        seen: list[dict] = []
        warm = lsp.preload_live_models_async(on_done=seen.append)
        assert warm is not None and len(seen) == 1

        borrowed, reused2 = lsp.acquire_shared_live_process()
        assert reused2 and borrowed is warm
        lsp.release_shared_live_process(borrowed, keep_warm=True)
        assert borrowed.is_healthy()

        # Re-opening dialog reuses the same warm process again.
        borrowed2, reused3 = lsp.acquire_shared_live_process()
        assert reused3 and borrowed2 is warm
        lsp.release_shared_live_process(borrowed2, keep_warm=True)
    finally:
        lsp.shutdown_shared_live_process()
    assert lsp.shared_live_warm_status()["state"] == "idle"


def test_tensorrt_runtime_available_requires_nvinfer_dll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ort = types.SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(ns, "_cuda_dll_dirs", lambda: [str(tmp_path)])
    monkeypatch.setenv("PATH", str(tmp_path))

    assert ns.tensorrt_runtime_available() is False
    dll_name = "nvinfer_10.dll" if sys.platform == "win32" else "libnvinfer.so.10"
    (tmp_path / dll_name).write_bytes(b"stub")
    assert ns.tensorrt_runtime_available() is True


def test_sharpen_live_crop_shape_mismatch_guard() -> None:
    from imageguard.evaluation.realtime_swap import _sharpen_live_crop

    face = np.full((64, 64, 3), 120, dtype=np.uint8)
    wrong_lab = np.full((32, 32, 3), 120.0, dtype=np.float32)
    mask = np.ones((64, 64), dtype=np.float32)
    assert _sharpen_live_crop(face, wrong_lab, mask) is face


def test_shared_pool_replace_and_busy_release_preserve_warm_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from imageguard.evaluation import live_swap_process as lsp

    lsp.shutdown_shared_live_process()
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setattr(ns, "hyperswap_available", lambda: True)
    monkeypatch.setattr(
        lsp.LiveSwapProcess,
        "warmup_hyperswap",
        lambda self, donor_path=None, on_done=None: None,
    )
    try:
        warm = lsp.preload_live_models_async()
        assert warm is not None
        borrowed, reused = lsp.acquire_shared_live_process()
        assert reused and borrowed is warm

        # Simulate brief in-flight frame during dialog close: must stay warm, NOT killed.
        borrowed._deadline = 9e9
        lsp.release_shared_live_process(borrowed, keep_warm=True)
        assert borrowed.is_healthy()
        borrowed._deadline = None

        # Switching provider adopts the new process into the shared slot.
        borrowed2, reused2 = lsp.acquire_shared_live_process()
        assert reused2 and borrowed2 is warm
        monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "auto")
        replaced = lsp.replace_shared_live_process(borrowed2)
        assert replaced is not borrowed2
        assert not borrowed2.is_healthy()
        lsp.release_shared_live_process(replaced, keep_warm=True)

        borrowed3, reused3 = lsp.acquire_shared_live_process()
        assert reused3 and borrowed3 is replaced
        lsp.release_shared_live_process(borrowed3, keep_warm=True)
    finally:
        lsp.shutdown_shared_live_process()
