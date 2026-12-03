"""Sân khấu bảo vệ: log camera im, thư mục kết quả, rèm trước/sau."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication

from imageguard.ingest.camera import probe_camera_details, silence_opencv_probe_logs
from imageguard.ui.curtain import curtain_composite


def _preflight_module():
    script = Path(__file__).resolve().parents[1] / "scripts" / "demo_preflight.py"
    spec = importlib.util.spec_from_file_location("demo_preflight_stage", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_curtain_composite_splits_one_frame() -> None:
    left = np.zeros((20, 40, 3), dtype=np.uint8)
    left[:, :] = (10, 20, 30)
    right = np.zeros_like(left)
    right[:, :] = (200, 180, 40)
    at_start = curtain_composite(left, right, 0.0)
    at_end = curtain_composite(left, right, 1.0)
    mid = curtain_composite(left, right, 0.5)
    assert np.array_equal(at_start, right)
    assert np.array_equal(at_end, left)
    assert np.array_equal(mid[:, 0], left[:, 0])
    assert np.array_equal(mid[:, -1], right[:, -1])
    assert np.all(mid[:, 19] == 255)
    assert np.all(mid[:, 20] == 255)
    with pytest.raises(ValueError):
        curtain_composite(left, right, 1.2)


def test_silence_opencv_probe_logs_sets_silent_level() -> None:
    import cv2

    silence_opencv_probe_logs()
    assert os.environ["OPENCV_LOG_LEVEL"] == "SILENT"
    assert cv2.utils.logging.getLogLevel() == cv2.utils.logging.LOG_LEVEL_SILENT


def test_preflight_silences_before_camera_probe(monkeypatch) -> None:
    module = _preflight_module()
    seen: dict[str, str | None] = {}

    def _fake_probe(max_index: int = 4, warmup_frames: int = 4):
        seen["level"] = os.environ.get("OPENCV_LOG_LEVEL")
        seen["max_index"] = str(max_index)
        return []

    monkeypatch.setattr(module, "probe_camera_details", _fake_probe)
    monkeypatch.setattr(module, "friendly_camera_names", lambda: [])
    module._check_cameras()
    assert seen["level"] == "SILENT"
    assert seen["max_index"] == "4"


def test_real_probe_does_not_print_index_warning() -> None:
    code = (
        "from imageguard.ingest.camera import probe_camera_details\n"
        "infos = probe_camera_details(max_index=4, warmup_frames=1)\n"
        "print(len(infos))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    combined = f"{proc.stdout}\n{proc.stderr}"
    assert proc.returncode == 0, combined
    assert "Camera index out of range" not in combined
    assert "out of range" not in combined.lower()
    assert proc.stdout.strip() == "4"


def test_live_results_button_opens_burst_folder(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    analysis, _history = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    evidence = tmp_path / "camera_demo"
    evidence.mkdir()
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path / "out")
    qtbot.addWidget(dlg)
    opened: list[str] = []

    def _fake_open(url) -> bool:
        opened.append(url.toLocalFile())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", _fake_open)
    dlg._render_burst_control(
        {
            "devices": [
                {
                    "device_index": 0,
                    "legs": [
                        {
                            "suspicious_frames": 0,
                            "frames": 1,
                            "suspicious_ratio": 0.0,
                            "mean_scores": {},
                        },
                        {
                            "suspicious_frames": 1,
                            "frames": 1,
                            "suspicious_ratio": 1.0,
                            "mean_scores": {},
                        },
                    ],
                }
            ],
            "failures": [],
            "evidence_dir": str(evidence),
        }
    )
    assert dlg.btn_open_results.isEnabled()
    assert dlg._results_dir == evidence
    dlg.btn_open_results.click()
    assert opened
    assert Path(opened[-1]) == evidence.resolve()
    dlg.close()


def test_video_control_opens_results_folder(qtbot, tmp_path, monkeypatch) -> None:
    from imageguard.core.config import load_thresholds
    from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

    out = tmp_path / "video_demo"
    out.mkdir()
    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    opened: list[str] = []

    def _fake_open(url) -> bool:
        opened.append(url.toLocalFile())
        return True

    monkeypatch.setattr(QDesktopServices, "openUrl", _fake_open)
    leg = {
        "video_name": "clip.mp4",
        "suspicious_frames": 0,
        "sampled_frames": 2,
        "suspicious_ratio": 0.0,
        "overall": "no_indication",
        "mean_scores": {},
        "warning_timestamps_s": [],
    }
    swapped = dict(leg)
    swapped["video_name"] = "clip_swap.mp4"
    swapped["suspicious_frames"] = 2
    swapped["suspicious_ratio"] = 1.0
    swapped["overall"] = "suspicious_indication"
    dlg._on_control_done(
        {
            "legs": [leg, swapped],
            "evidence_files": {"markdown": "report.md", "plate": "plate.png"},
            "out_dir": str(out),
        }
    )
    assert dlg.btn_open_results.isEnabled()
    assert dlg._results_dir == out
    dlg.btn_open_results.click()
    assert Path(opened[-1]) == out.resolve()
    dlg.close()


def test_curtain_slider_changes_the_shown_frame(qtbot, tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    assert app is not None
    from imageguard.ui.app import build_services
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    analysis, _history = build_services(
        db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art"
    )
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path / "out")
    qtbot.addWidget(dlg)
    orig = np.zeros((32, 64, 3), dtype=np.uint8)
    orig[:, :] = (0, 0, 220)
    fake = np.zeros_like(orig)
    fake[:, :] = (220, 0, 0)
    dlg._compare_result = {"orig_bgr": orig, "fake_bgr": fake}
    dlg.cmb_curtain.setCurrentIndex(dlg.cmb_curtain.findData("orig_fake"))
    dlg.slider_curtain.setValue(0)
    left_edge = dlg.lbl_curtain.pixmap().toImage().pixel(1, 1)
    dlg.slider_curtain.setValue(1000)
    right_edge = dlg.lbl_curtain.pixmap().toImage().pixel(1, 1)
    assert left_edge != right_edge
    dlg.cmb_curtain.setCurrentIndex(dlg.cmb_curtain.findData("orig_heat"))
    dlg.slider_curtain.setValue(1000)
    heat_edge = dlg.lbl_curtain.pixmap().toImage().pixel(1, 1)
    assert heat_edge == right_edge
    dlg.slider_curtain.setValue(0)
    heat_other = dlg.lbl_curtain.pixmap().toImage().pixel(1, 1)
    assert heat_other != heat_edge
    dlg.close()
