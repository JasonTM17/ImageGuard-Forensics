"""Tests UI: VideoDeepfakeDialog + checkbox aigen_cues trên AnalyzeScreen."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication

from imageguard.core.config import load_thresholds
from imageguard.core.enums import Verdict
from imageguard.forensics.video import FrameScanResult
from imageguard.ui.widgets.video_deepfake_dialog import (
    VideoDeepfakeDialog,
    _draw_frame_overlay,
    _model_available,
)


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def dialog(qapp):
    cfg = load_thresholds()
    dlg = VideoDeepfakeDialog(cfg)
    yield dlg
    dlg.close()


def test_dialog_builds_with_defaults(dialog) -> None:
    assert dialog.windowTitle()
    assert dialog.spin_frames.value() == 48
    assert dialog.table.columnCount() == 6
    assert dialog.btn_run.isEnabled() is False  # chưa chọn video
    assert dialog.btn_export.isEnabled() is False


def test_dialog_method_checks_availability(dialog) -> None:
    for spec in ("deepfake", "deepfake_ml", "deepfake_screen", "deepfake_ensemble"):
        chk = dialog._method_checks[spec]
        assert chk is not None
        # method ONNX có model hợp lệ mới check được; heuristic luôn available
        if _model_available(spec):
            assert chk.isEnabled()
        else:
            assert not chk.isEnabled() and not chk.isChecked()


def test_selected_methods_only_enabled(dialog) -> None:
    for chk in dialog._method_checks.values():
        chk.setChecked(False)
    dialog._method_checks["deepfake"].setChecked(True)
    dialog._method_checks["deepfake_ml"].setEnabled(False)  # model thiếu
    assert dialog._selected_methods() == ["deepfake"]


def test_draw_frame_overlay_boxes_and_tint() -> None:
    frame = np.zeros((120, 160, 3), np.uint8)
    boxes = [(10, 20, 30, 40)]
    clean = _draw_frame_overlay(frame, boxes, suspicious=False)
    sus = _draw_frame_overlay(frame, boxes, suspicious=True)
    assert not np.array_equal(clean, sus)  # viền khác màu theo verdict
    assert not np.array_equal(clean, frame)  # đã vẽ hộp
    assert np.array_equal(frame, np.zeros((120, 160, 3), np.uint8))  # không đổi gốc


def test_frame_done_adds_warning_row(dialog) -> None:
    dialog.table.setRowCount(0)
    fr = FrameScanResult(
        frame_index=12, timestamp_s=0.5, frame_sha256="a" * 64,
        width=320, height=240, face_count=1, face_boxes=[(10, 10, 50, 60)],
        outcomes=[], warnings=["deepfake_ml: điểm 0,91 — dấu hiệu nghi vấn"],
        verdict=Verdict.SUSPICIOUS_INDICATION,
    )
    bgr = np.zeros((240, 320, 3), np.uint8)
    dialog._on_frame_done(fr, bgr)
    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 0).text() == "12"
    assert "0,5" == dialog.table.item(0, 1).text()
    assert dialog.table.item(0, 5).text().startswith("deepfake_ml")


def test_finished_error_result_shows_code(dialog) -> None:
    from imageguard.core.errors import ErrorCode, ErrorResult

    dialog._on_finished(ErrorResult(ErrorCode.DECODE_FAILED, "lỗi decode demo"))
    assert "DECODE_FAILED" in dialog.lbl_status.text()


def test_finished_report_renders_summary(dialog, monkeypatch) -> None:
    from imageguard.forensics.video import VideoScanReport

    report = VideoScanReport(
        report_id="r1", video_name="demo.mp4", video_bytes=1000,
        width=320, height=240, fps=12.0, total_frames=12,
        duration_s=1.0, sampled_frames=4, methods=["deepfake"],
        frame_results=[], suspicious_frame_indices=[3, 7],
        face_coverage=1.0, overall_screening=Verdict.SUSPICIOUS_INDICATION,
        wall_ms=1500,
    )
    monkeypatch.setattr(dialog, "btn_export", dialog.btn_export)
    dialog._on_finished(report)
    text = dialog.lbl_summary.text()
    assert "2/4" in text
    assert "50" in text  # 50%
    assert dialog.btn_export.isEnabled()
    assert dialog._report is report


def test_analyze_screen_has_aigen_cues_checkbox(qapp) -> None:
    """AnalyzeScreen phải expose checkbox aigen_cues và _methods() trả đúng spec."""
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.screens.analyze import AnalyzeScreen

    svc = AnalysisService(load_thresholds())
    screen = AnalyzeScreen(svc)
    assert screen.chk_aigen.isChecked() is False
    # bật mỗi checkbox aigen_cues → _methods() trả ['aigen_cues']
    for chk in (
        screen.chk_kp, screen.chk_bl, screen.chk_ela, screen.chk_noise,
        screen.chk_nloc, screen.chk_freq, screen.chk_spl, screen.chk_df,
        screen.chk_dfml, screen.chk_dfscreen, screen.chk_dfens,
    ):
        chk.setChecked(False)
    screen.chk_aigen.setChecked(True)
    assert screen._methods() == ["aigen_cues"]
    screen.close()


def test_control_button_requires_video(dialog) -> None:
    dialog._video_path = None
    dialog.btn_control.setEnabled(False)
    dialog._run_control()
    # chưa chọn video → status nhắc, không start worker
    assert "Chưa chọn" in dialog.lbl_status.text()
    assert dialog._control_worker is None


def test_control_worker_signals_wiring(dialog) -> None:
    from imageguard.ui.widgets.video_deepfake_dialog import _ControlWorker

    face = np.zeros((64, 64, 3), np.uint8)
    worker = _ControlWorker(
        Path("nope.mp4"), Path("out_dir"), face, ["deepfake"], 4,
    )
    worker.signals.progress.connect(lambda f, s: None)
    worker.signals.finished.connect(lambda p: None)
    worker.signals.failed.connect(lambda m: None)
    worker.cancel()
    assert worker.cancelled.is_set()


def test_control_done_renders_two_legs(dialog) -> None:
    payload = {
        "legs": [
            {
                "video_name": "orig.mp4", "overall": "no_indication",
                "suspicious_frames": 0, "sampled_frames": 8,
                "suspicious_ratio": 0.0, "mean_scores": {"deepfake_ml": 0.12},
                "warning_timestamps_s": [],
            },
            {
                "video_name": "orig_deepfake.mp4", "overall": "suspicious_indication",
                "suspicious_frames": 7, "sampled_frames": 8,
                "suspicious_ratio": 0.875, "mean_scores": {"deepfake_ml": 0.98},
                "warning_timestamps_s": [0.5, 1.5, 2.5],
            },
        ],
        "evidence_files": {
            "markdown": "orig_control.md",
            "plate": "orig_control_plate.png",
            "fake_video": "orig_deepfake.mp4",
        },
    }
    dialog.table.setRowCount(0)
    dialog._video_path = Path("orig.mp4")  # reset enable dựa trên video đã chọn
    dialog._on_control_done(payload)
    assert dialog.table.rowCount() == 2
    assert "7/8" in dialog.lbl_summary.text() and "0/8" in dialog.lbl_summary.text()
    assert "orig_control.md" in dialog.lbl_status.text()
    assert dialog.btn_control.isEnabled()  # reset xong bật lại
