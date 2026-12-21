"""Camera roles, hotplug and two-device acquisition in Live Studio."""

from types import SimpleNamespace

import numpy as np
import pytest

from imageguard.ingest import camera
from imageguard.services.analysis_service import AnalysisService
from imageguard.ui.widgets import live_demo_dialog as live


def test_usb_roles_and_reprobe(qtbot, tmp_path, monkeypatch, ts):
    names = ["Integrated Webcam", "OBS Virtual Camera", "USB Camera", "USB B"]
    monkeypatch.setattr(live, "friendly_camera_names", lambda: names)
    monkeypatch.setattr(live, "load_preferred_camera", lambda _: 0)
    monkeypatch.setattr(live, "save_preferred_camera", lambda _: None)
    monkeypatch.setattr(live.LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    dlg = live.LiveDemoStudioDialog(AnalysisService(ts), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    assert dlg._selected_pair() == (0, 2)
    dlg.cmb_camera.setCurrentIndex(2)
    assert dlg._selected_pair() == (2, 0)
    dlg.cmb_secondary.setCurrentIndex(1)
    assert dlg._selected_pair() == (2, 3)
    _check_scan_button(dlg, monkeypatch)
    dlg._set_busy(True)
    assert not dlg.cmb_secondary.isEnabled()
    dlg._set_busy(False)
    names.pop()
    assert dlg._selected_pair() is None
    dlg._apply_probe_details([
        SimpleNamespace(index=i, opened=True, has_signal=True, width=640, height=480, mean_luma=80)
        for i in (1, 2)
    ])
    assert dlg._current_camera_index() == 2 and dlg.btn_live.isEnabled()
    assert not dlg.btn_dual_demo.isEnabled() and not dlg.btn_cross_cam_demo.isEnabled()
    dlg._apply_probe_details([])
    assert not dlg.btn_dual_demo.isEnabled()


def _check_scan_button(dlg, monkeypatch):
    from threading import Event

    from imageguard.core.enums import Verdict
    from imageguard.forensics.ml import multi_camera_forensics as mc

    def analyze(left, right, cfg, cancel, *, left_label, right_label):
        assert left.mean() == 100 and right.mean() == 150
        scores = {"physics_verdict": "no_indication", "physics_score": 0.1, "ml_score": None}
        return {
            "left": dict(scores, label=left_label),
            "right": dict(scores, label=right_label),
            "verdict": Verdict.INCONCLUSIVE,
            "pose_sync": {"ear_diff": 0.017, "mar_diff": 0.045},
            "cos_id": 0.49,
            "suspect_camera": "undetermined",
        }

    monkeypatch.setattr(mc, "analyze_dual_camera_pair", analyze)
    monkeypatch.setattr(
        camera, "_read_frame_from_device",
        lambda idx, _: np.full((128, 160, 3), idx * 50, np.uint8),
    )
    tasks = {}
    monkeypatch.setattr(dlg, "_start_worker", lambda op, fn: tasks.update({op: fn}))
    dlg.btn_dual_demo.click()
    result = tasks["dual"](lambda *_: None, Event())
    dlg._apply_dual_worker_result(result)
    assert "Chính [2]" in dlg.lbl_orig_head.text()
    assert "Phụ [3]" in dlg.lbl_fake_head.text()
    assert "0,017" in dlg.lbl_delta.text() and "0,045" in dlg.lbl_delta.text()
    assert "song song" in dlg.lbl_compare_status.text()


def test_pair_fallback_and_black_frame(tmp_path, monkeypatch):
    import threading

    def read(idx, _warmup):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("Device busy")
        return np.full((24, 32, 3), idx * 50, np.uint8)

    monkeypatch.setattr(camera, "_read_frame_from_device", read)
    out = camera.capture_dual_device_frames(2, 1, tmp_path)
    assert "tuần tự" in live._pair_timing(out)
    with pytest.raises(RuntimeError, match=r"Camera \[0\] trả ảnh đen"):
        camera.capture_dual_device_frames(0, 1, tmp_path)
    assert list(tmp_path.iterdir()) == [out]
