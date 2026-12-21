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


def test_video_dialog_nonblocking_verify_pool_and_bad_digest_disables(
    qtbot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``__init__`` khởi tạo tức thì qua stat, băm SHA-256 trên ``_verify_pool`` và tắt khi sai digest."""
    import threading
    import time

    from imageguard.forensics.ml import deepfake_effort
    from imageguard.ui.widgets import video_deepfake_dialog as vdd

    bad_onnx = tmp_path / "fake_effort.onnx"
    bad_onnx.write_bytes(b"corrupt-model-bytes-for-test-only")

    monkeypatch.setattr(deepfake_effort, "MODEL_PATH", bad_onnx)
    monkeypatch.setattr(deepfake_effort, "MODEL_BYTES", bad_onnx.stat().st_size)
    monkeypatch.setattr(deepfake_effort, "MODEL_SHA256", "0" * 64)

    hash_started = threading.Event()
    allow_hash = threading.Event()

    def _slow_bad_sha(_path: Path) -> str:
        hash_started.set()
        allow_hash.wait(timeout=3.0)
        return "f" * 64

    monkeypatch.setattr(deepfake_effort, "sha256_file", _slow_bad_sha)

    t0 = time.perf_counter()
    dlg = vdd.VideoDeepfakeDialog(load_thresholds())
    elapsed = time.perf_counter() - t0
    qtbot.addWidget(dlg)

    try:
        assert elapsed < 1.0
        assert dlg._verify_pool is not dlg._pool
        chk = dlg._method_checks["deepfake_effort"]
        assert chk.isEnabled()  # fast check khớp size nên mở ngay
        assert hash_started.wait(timeout=2.0)

        allow_hash.set()
        dlg._verify_pool.waitForDone(3000)
        qtbot.waitUntil(lambda: not chk.isEnabled(), timeout=3000)
        assert not chk.isChecked()
    finally:
        allow_hash.set()
        dlg.close()


def test_draw_frame_overlay_selective_per_face_scores_and_fallback(
    dialog,
) -> None:
    """Khoanh chỉ ROI nghi vấn khi ``per_face_scores`` đủ; thiếu thì fallback toàn bộ."""
    from imageguard.core.enums import MethodName
    from imageguard.forensics.video.scan import MethodOutcome

    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    face0 = (10, 20, 60, 70)
    face1 = (140, 20, 60, 70)

    # Selective: chỉ face1 nghi vấn -> face0 không bị tô vàng/đỏ ở góc trên
    selective = _draw_frame_overlay(
        frame, [face0, face1], suspicious=True, suspicious_boxes=[face1]
    )
    assert np.array_equal(selective[20, 10], np.array([80, 190, 80], dtype=np.uint8))
    assert np.array_equal(selective[20, 140], np.array([0, 220, 255], dtype=np.uint8))

    # _on_frame_done với deepfake_effort per_face_scores chỉ nghi vấn face1
    dialog.table.setRowCount(0)
    dialog._frame_previews.clear()
    fr_sel = FrameScanResult(
        frame_index=1,
        timestamp_s=0.1,
        frame_sha256="b" * 64,
        width=240,
        height=160,
        face_count=2,
        face_boxes=[face0, face1],
        outcomes=[
            MethodOutcome(
                spec="deepfake_effort",
                verdict=Verdict.SUSPICIOUS_INDICATION,
                score=0.92,
                evidence_summary={
                    "per_face_scores": [
                        {
                            "face_index": 0,
                            "roi_rect": list(face0),
                            "fake_prob": 0.12,
                            "verdict": Verdict.NO_INDICATION.value,
                        },
                        {
                            "face_index": 1,
                            "roi_rect": list(face1),
                            "fake_prob": 0.92,
                            "verdict": Verdict.SUSPICIOUS_INDICATION.value,
                        },
                    ]
                },
            )
        ],
        warnings=["deepfake_effort: nghi vấn"],
        verdict=Verdict.SUSPICIOUS_INDICATION,
    )
    dialog._on_frame_done(fr_sel, frame)
    overlay_sel, _ = dialog._frame_previews[-1]
    assert np.array_equal(overlay_sel[20, 10], np.array([80, 190, 80], dtype=np.uint8))
    assert np.array_equal(overlay_sel[20, 140], np.array([0, 220, 255], dtype=np.uint8))

    # Thêm một outcome nghi vấn khác không có per_face_scores -> fallback highlight cả 2 mặt
    fr_fb = FrameScanResult(
        frame_index=2,
        timestamp_s=0.2,
        frame_sha256="c" * 64,
        width=240,
        height=160,
        face_count=2,
        face_boxes=[face0, face1],
        outcomes=[
            fr_sel.outcomes[0],
            MethodOutcome(
                spec=MethodName.DEEPFAKE_ML.value,
                verdict=Verdict.SUSPICIOUS_INDICATION,
                score=0.88,
                evidence_summary={},
            ),
        ],
        warnings=["deepfake_ml: nghi vấn"],
        verdict=Verdict.SUSPICIOUS_INDICATION,
    )
    dialog._on_frame_done(fr_fb, frame)
    overlay_fb, _ = dialog._frame_previews[-1]
    assert np.array_equal(overlay_fb[20, 10], np.array([0, 220, 255], dtype=np.uint8))
    assert np.array_equal(overlay_fb[20, 140], np.array([0, 220, 255], dtype=np.uint8))


def test_video_dialog_closed_guards_and_shutdown(qapp) -> None:
    """Sau khi đóng, signal muộn bị bỏ qua an toàn và ``reject()`` đặt ``_closed``."""
    from imageguard.forensics.video import VideoScanReport

    dlg = VideoDeepfakeDialog(load_thresholds())
    dlg.reject()
    assert dlg._closed is True

    dlg._on_progress(0.5, "should ignore")
    assert dlg.progress.value() == 0
    fr = FrameScanResult(
        frame_index=0,
        timestamp_s=0.0,
        frame_sha256="d" * 64,
        width=64,
        height=64,
        face_count=0,
        face_boxes=[],
        outcomes=[],
        warnings=[],
        verdict=Verdict.NO_INDICATION,
    )
    dlg._on_frame_done(fr, np.zeros((64, 64, 3), dtype=np.uint8))
    assert dlg.table.rowCount() == 0
    dlg._on_finished(
        VideoScanReport(
            report_id="r-closed",
            video_name="x.mp4",
            video_bytes=1,
            width=64,
            height=64,
            fps=10.0,
            total_frames=1,
            duration_s=0.1,
            sampled_frames=1,
            methods=["deepfake"],
        )
    )
    assert dlg._report is None


def test_default_video_start_dir_prefers_sample_folders(
    tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.widgets.video_deepfake_dialog import _default_video_start_dir

    monkeypatch.chdir(tmp_path)
    live_dir = tmp_path / "data" / "live_benchmark_inputs"
    live_dir.mkdir(parents=True)
    (live_dir / "sample.mp4").write_bytes(b"mp4")
    assert Path(_default_video_start_dir()) == Path("data/live_benchmark_inputs")

    sdfvd_dir = tmp_path / "data" / "external" / "deepfake_videos"
    sdfvd_dir.mkdir(parents=True)
    (sdfvd_dir / "sdfvd_real_v13.mp4").write_bytes(b"mp4")
    assert Path(_default_video_start_dir()) == Path("data/external/deepfake_videos")

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    current = custom_dir / "clip.mp4"
    assert Path(_default_video_start_dir(current)) == custom_dir
