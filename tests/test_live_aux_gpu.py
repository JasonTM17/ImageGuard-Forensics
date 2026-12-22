"""Studio keeps its selected generator on TensorRT without building donor-only engines."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("choice", ["trt", "tensorrt"])
def test_donor_provider_policy_is_scoped_to_live_worker(monkeypatch, choice):
    ort = pytest.importorskip("onnxruntime")
    from imageguard.evaluation import neural_swap as ns
    from imageguard.forensics.ml import ort_runtime

    monkeypatch.setenv(ns.SWAP_PROVIDER_ENV, choice)
    monkeypatch.setattr(ns, "_preload_cuda_runtime", lambda *_: None)
    monkeypatch.setattr(ort_runtime, "_tensorrt_provider_entry", lambda *_: ("TRT", {}))
    monkeypatch.setattr(ort, "get_available_providers", lambda: [
        "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider",
    ])
    with ns.live_model_worker():
        for path in (ns.ARCFACE_PATH, ns.FAN68_PATH):
            assert ns._session_providers(path)[0] == "CUDAExecutionProvider"
        assert ns._session_providers(Path("generator.onnx"))[0] == ("TRT", {})
        monkeypatch.setattr(ort, "get_available_providers", lambda: ["TensorrtExecutionProvider"])
        assert ns._session_providers(ns.ARCFACE_PATH)[0] == ("TRT", {})
    assert ns._session_providers(ns.FAN68_PATH)[0] == ("TRT", {})


def test_trt_elapsed_keeps_running_across_prepare_and_first_frame(monkeypatch):
    from imageguard.evaluation import live_swap_process as live

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    proc = live.LiveSwapProcess()
    monkeypatch.setattr(proc, "_start", lambda: object())
    readings = []

    def receive(conn, name, args):
        readings.append(proc.warm_status())
        return True, {}

    monkeypatch.setattr(proc, "_send_request_roundtrip", receive)
    proc._call("warmup_hyperswap", True)
    proc.prepare_realtime(Path("portrait.png"), "hyperswap", False, 0)
    proc._call("swap_realtime")
    assert [r["trt_request"] for r in readings] == [
        "warmup_hyperswap", "prepare_realtime", "swap_realtime",
    ]
    assert readings[2]["startup_ms"] >= readings[1]["startup_ms"] >= readings[0]["startup_ms"]
    assert proc.warm_status()["trt_request"] == ""
    assert proc.warm_status()["startup_ms"] == 0


def test_cancelled_open_never_initializes_pose_tracker(qtbot, monkeypatch, tmp_path):
    from imageguard.core.config import load_thresholds
    from imageguard.evaluation import insight_tracker
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    dialog = LiveDemoStudioDialog(AnalysisService(cfg=load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dialog)
    dialog._live_running.set()
    dialog._cam_latest_frame = None
    initialized = []
    tracker = insight_tracker.StudioPoseTracker

    def create_tracker():
        initialized.append(True)
        return tracker()

    def cancel_before_first_frame(timeout):
        dialog._live_running.clear()

    monkeypatch.setattr(insight_tracker, "StudioPoseTracker", create_tracker)
    monkeypatch.setattr(dialog._cam_frame_cond, "wait", cancel_before_first_frame)
    dialog._det_worker(dialog._live_open_gen)
    assert not initialized
    dialog.close()


def test_idle_trt_prepares_selected_source_before_start(qtbot, monkeypatch, tmp_path):
    from imageguard.core.config import load_thresholds
    from imageguard.evaluation import neural_swap
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "tensorrt")
    monkeypatch.setattr(neural_swap, "tensorrt_runtime_available", lambda: True)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    dialog = LiveDemoStudioDialog(AnalysisService(cfg=load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dialog)
    calls = []
    monkeypatch.setattr(dialog._live_model_process, "warmup_hyperswap",
                        lambda donor_path=None: calls.append(donor_path))
    sample = tmp_path / "portrait.png"
    dialog.cmb_donor.addItem("Test", str(sample))
    dialog.cmb_donor.setCurrentIndex(dialog.cmb_donor.count() - 1)
    dialog.chk_live_fast.setChecked(True)
    dialog.chk_live_restore.setChecked(False)
    dialog.chk_live_swap.setChecked(True)
    dialog.show()
    dialog._preload_idle_model()
    assert calls == [sample]
    monkeypatch.setattr(dialog._live_model_process, "warm_status",
                        lambda: {"state": "failed", "stage": "failed", "error": "private"})
    dialog._refresh_ep_pill_from_cache()
    assert "lỗi" in dialog.lbl_rt_ep.text().lower()
    assert "private" not in dialog.lbl_rt_ep.text()
    dialog.close()

