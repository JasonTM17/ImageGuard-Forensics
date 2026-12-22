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


def test_control_done_renders_two_legs(dialog, tmp_path) -> None:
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
    original = tmp_path / "orig.mp4"
    new_pair = tmp_path / "output"
    new_pair.mkdir()
    swapped = new_pair / "orig_deepfake.mp4"
    for path in (original, tmp_path / swapped.name, swapped):
        _write_test_clip(path, (40, 140, 40), frames=8)
    dialog._load_video_metadata(original)
    payload["out_dir"] = str(new_pair)
    dialog._on_control_done(payload)
    assert dialog.table.rowCount() == 2
    assert "7/8" in dialog.lbl_summary.text() and "0/8" in dialog.lbl_summary.text()
    assert "orig_control.md" in dialog.lbl_status.text()
    assert dialog.btn_control.isEnabled()  # reset xong bật lại
    assert dialog._auto_pair == (original, swapped)
    dialog.btn_vmode_side.click()
    assert dialog._pair_fake_path == swapped
    dialog.btn_vmode_single.click()
    assert dialog._auto_pair == (original, swapped)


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
    # Dialog trước trong cùng process có thể đã ghi cache xác minh model thật.
    monkeypatch.setattr(vdd, "_VERIFIED_MODEL_CACHE", {})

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
    got_live = Path(_default_video_start_dir())
    assert got_live.is_absolute() and got_live == live_dir.resolve()

    sdfvd_dir = tmp_path / "data" / "external" / "deepfake_videos"
    sdfvd_dir.mkdir(parents=True)
    (sdfvd_dir / "sdfvd_real_v13.mp4").write_bytes(b"mp4")
    got_sdfvd = Path(_default_video_start_dir())
    assert got_sdfvd.is_absolute() and got_sdfvd == sdfvd_dir.resolve()

    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    current = custom_dir / "clip.mp4"
    got_custom = Path(_default_video_start_dir(current))
    assert got_custom.is_absolute() and got_custom == custom_dir.resolve()


def test_pick_video_on_fresh_dialog_loads_selected_file(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """Bấm "Chọn video…" ngay sau khi mở dialog phải mở picker và nạp video đã chọn."""
    import cv2

    from imageguard.ui.widgets import video_deepfake_dialog as vdd

    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 64)
    )
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    assert clip.is_file() and clip.stat().st_size > 0

    monkeypatch.setattr(
        vdd.QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (str(clip), "Video (*.mp4)")),
    )
    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    assert dlg._video_path is None
    dlg._pick_video()
    assert dlg._video_path == clip
    assert "clip.mp4" in dlg.lbl_file.text()
    assert dlg.btn_run.isEnabled()
    assert dlg.btn_control.isEnabled()
    assert dlg._video_meta is not None and dlg._video_meta.get("opened")
    dlg.close()


def test_video_dialog_sample_video_dropdown_loads_video(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sdfvd_dir = tmp_path / "data" / "external" / "deepfake_videos"
    sdfvd_dir.mkdir(parents=True)
    clip = sdfvd_dir / "sdfvd_fake_vs13.mp4"
    clip.write_bytes(b"fake-mp4-bytes")

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    assert dlg.cmb_sample_video.count() >= 2
    assert "sdfvd_fake_vs13.mp4" in dlg.cmb_sample_video.itemText(1)
    assert Path(dlg.cmb_sample_video.itemData(1)) == clip.resolve()

    dlg.cmb_sample_video.setCurrentIndex(1)
    assert dlg._video_path == clip.resolve()
    assert dlg.btn_run.isEnabled()


def test_video_dialog_filter_separates_real_and_fake_videos(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    rdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    fdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake"
    rdir.mkdir(parents=True)
    fdir.mkdir(parents=True)
    (rdir / "clip_01_O.mp4").write_bytes(b"real-bytes-123456")
    (fdir / "clip_01_F.mp4").write_bytes(b"fake-bytes-987654")

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    assert dlg.cmb_sample_video.count() == 3  # placeholder + 1 real + 1 fake

    idx_real = dlg.cmb_video_filter.findData("real")
    dlg.cmb_video_filter.setCurrentIndex(idx_real)
    assert dlg.cmb_sample_video.count() == 2
    assert "clip_01_O.mp4" in dlg.cmb_sample_video.itemText(1)

    idx_fake = dlg.cmb_video_filter.findData("fake")
    dlg.cmb_video_filter.setCurrentIndex(idx_fake)
    assert dlg.cmb_sample_video.count() == 2
    assert "clip_01_F.mp4" in dlg.cmb_sample_video.itemText(1)

    idx_all = dlg.cmb_video_filter.findData("all")
    dlg.cmb_video_filter.setCurrentIndex(idx_all)
    assert dlg.cmb_sample_video.count() == 3


def test_video_dialog_maximizable_and_preview_scales(qtbot) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    flags = dlg.windowFlags()
    assert bool(flags & Qt.WindowType.WindowMaximizeButtonHint)
    assert bool(flags & Qt.WindowType.WindowMinimizeButtonHint)
    assert dlg.width() >= 1200

    pm = QPixmap(640, 360)
    pm.fill(Qt.GlobalColor.darkCyan)
    dlg._set_preview_pixmap(pm)
    assert dlg._current_preview_pm is not None
    assert dlg.lbl_preview.pixmap() is not None and not dlg.lbl_preview.pixmap().isNull()


def _write_test_clip(path: Path, color: tuple[int, int, int], frames: int = 12) -> None:
    import cv2

    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48)
    )
    assert writer.isOpened()
    for i in range(frames):
        frame = np.full((48, 64, 3), color, dtype=np.uint8)
        frame[:, : max(1, (i + 1) * 4)] = (255, 255, 255)
        writer.write(frame)
    writer.release()
    assert path.is_file() and path.stat().st_size > 0


def test_discover_paired_videos_numeric_order_and_demo_pairs(
    tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.widgets.video_deepfake_dialog import _discover_paired_videos

    monkeypatch.chdir(tmp_path)
    sdfvd = tmp_path / "data" / "external" / "deepfake_videos"
    sdfvd.mkdir(parents=True)
    for name in (
        "sdfvd_real_v10.mp4",
        "sdfvd_fake_vs10.mp4",
        "sdfvd_real_v3.mp4",
        "sdfvd_fake_vs3.mp4",
        "sdfvd_real_v99.mp4",  # unpaired -> skipped
    ):
        (sdfvd / name).write_bytes(b"mp4")

    demo = tmp_path / "data" / "video_demo"
    demo.mkdir(parents=True)
    (demo / "clip_a.mp4").write_bytes(b"mp4")
    (demo / "clip_a_deepfake.mp4").write_bytes(b"mp4")
    (demo / "webcam_bao_cao.mkv").write_bytes(b"mkv")
    (demo / "webcam_bao_cao_deepfake.mkv").write_bytes(b"mkv")
    # Fake-on-fake pair must be excluded.
    (demo / "sdfvd_fake_vs10_deepfake.mkv").write_bytes(b"mkv")
    # Cross-folder original in live_benchmark_inputs paired with video_demo fake.
    lbi = tmp_path / "data" / "live_benchmark_inputs"
    lbi.mkdir(parents=True)
    (lbi / "clip_cross.mp4").write_bytes(b"mp4")
    (demo / "clip_cross_deepfake.mkv").write_bytes(b"mkv")

    # Motion-control InSwapper scenes with duplicate source deduplicated.
    mc = (
        tmp_path
        / "data"
        / "live_benchmark"
        / "model-dispatch"
        / "capture-clock"
        / "motion-control"
    )
    for scene, src_bytes in (
        ("blink-brow", b"src-blink-01"),
        ("smile-mouth", b"src-smile-shared"),
        ("smile-unmarked-audit", b"src-smile-shared"),  # duplicate -> skipped
    ):
        sd = mc / scene
        sd.mkdir(parents=True)
        (sd / "source.mkv").write_bytes(src_bytes)
        (sd / "synthetic-inswapper.mkv").write_bytes(b"fake-" + scene.encode())

    pairs = _discover_paired_videos()
    labels = [p[0] for p in pairs]
    names = [(p[1].name, p[2].name) for p in pairs]

    # Priority: Demo/Báo cáo -> Motion-Control InSwapper -> SDFVD
    assert len(pairs) == 7
    assert "[Demo]" in labels[0] and names[0] == ("clip_a.mp4", "clip_a_deepfake.mp4")
    assert "[Demo]" in labels[1] and names[1] == ("clip_cross.mp4", "clip_cross_deepfake.mkv")
    assert "[Báo cáo]" in labels[2] and names[2] == ("webcam_bao_cao.mkv", "webcam_bao_cao_deepfake.mkv")
    assert "[InSwapper · blink-brow]" in labels[3]
    assert "[InSwapper · smile-mouth]" in labels[4]
    assert not any("smile-unmarked-audit" in lbl for lbl in labels)
    assert not any("sdfvd_fake_vs10_deepfake" in n[1] for n in names)
    assert "#3" in labels[5] and names[5] == ("sdfvd_real_v3.mp4", "sdfvd_fake_vs3.mp4")
    assert "#10" in labels[6] and names[6] == ("sdfvd_real_v10.mp4", "sdfvd_fake_vs10.mp4")


def test_video_dialog_pair_selection_scrub_and_cleanup(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)
    sdfvd = tmp_path / "data" / "external" / "deepfake_videos"
    sdfvd.mkdir(parents=True)
    real_clip = sdfvd / "sdfvd_real_v3.mp4"
    fake_clip = sdfvd / "sdfvd_fake_vs3.mp4"
    _write_test_clip(real_clip, (40, 140, 40), frames=12)
    _write_test_clip(fake_clip, (40, 40, 180), frames=12)

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    assert dlg.cmb_video_pair.count() == 2
    assert dlg.preview_stack.currentIndex() == 0
    assert dlg.btn_compare_pair.isEnabled() is False

    dlg.cmb_video_pair.setCurrentIndex(1)
    assert dlg.preview_stack.currentIndex() == 1
    assert dlg._pair_real_path == real_clip.resolve()
    assert dlg._pair_fake_path == fake_clip.resolve()
    assert dlg.btn_compare_pair.isEnabled() is True
    assert dlg.btn_pair_play.isEnabled() is True
    assert dlg.slider_pair_time.isEnabled() is True
    assert dlg.lbl_preview_real.pixmap() is not None and not dlg.lbl_preview_real.pixmap().isNull()
    assert dlg.lbl_preview_fake.pixmap() is not None and not dlg.lbl_preview_fake.pixmap().isNull()

    dlg.slider_pair_time.setValue(500)
    assert dlg._pair_current_s > 0.0

    # Switching back to single video releases captures and returns to page 0.
    dlg._load_video_metadata(real_clip.resolve())
    assert dlg.preview_stack.currentIndex() == 0
    assert dlg._pair_real_cap is None and dlg._pair_fake_cap is None
    assert dlg.btn_compare_pair.isEnabled() is False
    dlg.close()


def test_pair_compare_worker_and_done_table_export(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    import json

    from imageguard.forensics.video import VideoScanReport
    from imageguard.forensics.video.scan import MethodOutcome
    from imageguard.ui.widgets import video_deepfake_dialog as vdd

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)

    worker = vdd._PairCompareWorker(
        dlg._scanner, Path("r.mp4"), Path("f.mp4"), ["deepfake"], 8
    )
    worker.cancel()
    assert worker.cancelled.is_set()

    bgr_real = np.full((64, 80, 3), (30, 120, 30), dtype=np.uint8)
    bgr_fake = np.full((64, 80, 3), (30, 30, 160), dtype=np.uint8)
    fr_r0 = FrameScanResult(
        frame_index=0, timestamp_s=0.0, frame_sha256="a" * 64,
        width=80, height=64, face_count=1, face_boxes=[(10, 10, 30, 30)],
        outcomes=[MethodOutcome(spec="deepfake_effort", verdict=Verdict.NO_INDICATION, score=0.10)],
        warnings=[], verdict=Verdict.NO_INDICATION,
    )
    fr_f0 = FrameScanResult(
        frame_index=0, timestamp_s=0.0, frame_sha256="b" * 64,
        width=80, height=64, face_count=1, face_boxes=[(10, 10, 30, 30)],
        outcomes=[MethodOutcome(spec="deepfake_effort", verdict=Verdict.NO_INDICATION, score=0.20)],
        warnings=[], verdict=Verdict.NO_INDICATION,
    )
    fr_r1 = FrameScanResult(
        frame_index=10, timestamp_s=1.0, frame_sha256="c" * 64,
        width=80, height=64, face_count=1, face_boxes=[(10, 10, 30, 30)],
        outcomes=[MethodOutcome(spec="deepfake_effort", verdict=Verdict.NO_INDICATION, score=0.12)],
        warnings=[], verdict=Verdict.NO_INDICATION,
    )
    fr_f1 = FrameScanResult(
        frame_index=10, timestamp_s=1.0, frame_sha256="d" * 64,
        width=80, height=64, face_count=1, face_boxes=[(10, 10, 30, 30)],
        outcomes=[MethodOutcome(spec="deepfake_effort", verdict=Verdict.SUSPICIOUS_INDICATION, score=0.94)],
        warnings=["deepfake_effort: nghi vấn"], verdict=Verdict.SUSPICIOUS_INDICATION,
    )
    dlg._on_pair_frame_done("real", fr_r0, bgr_real)
    dlg._on_pair_frame_done("real", fr_r1, bgr_real)
    dlg._on_pair_frame_done("fake", fr_f0, bgr_fake)
    dlg._on_pair_frame_done("fake", fr_f1, bgr_fake)

    rep_real = VideoScanReport(
        report_id="rr", video_name="real.mp4", video_bytes=100,
        width=80, height=64, fps=10.0, total_frames=20, duration_s=2.0,
        sampled_frames=2, methods=["deepfake_effort"],
        frame_results=[fr_r0, fr_r1], suspicious_frame_indices=[],
        face_coverage=1.0, overall_screening=Verdict.NO_INDICATION, wall_ms=100,
    )
    rep_fake = VideoScanReport(
        report_id="rf", video_name="fake.mp4", video_bytes=100,
        width=80, height=64, fps=10.0, total_frames=20, duration_s=2.0,
        sampled_frames=2, methods=["deepfake_effort"],
        frame_results=[fr_f0, fr_f1], suspicious_frame_indices=[10],
        face_coverage=1.0, overall_screening=Verdict.SUSPICIOUS_INDICATION, wall_ms=120,
    )
    dlg._on_pair_compare_done(
        {
            "real": rep_real,
            "fake": rep_fake,
            "real_path": "real.mp4",
            "fake_path": "fake.mp4",
        }
    )
    assert dlg.table.rowCount() == 2
    assert dlg.table.columnCount() == 6
    assert dlg.table.currentRow() == 1  # focused first diff row
    assert "0/2" in dlg.lbl_summary.text() and "1/2" in dlg.lbl_summary.text()
    assert "Δ=+0,82" in dlg.table.item(1, 5).text()
    assert dlg.btn_export.isEnabled()

    out_json = tmp_path / "pair.json"
    monkeypatch.setattr(
        vdd.QFileDialog,
        "getSaveFileName",
        staticmethod(lambda *a, **k: (str(out_json), "JSON (*.json)")),
    )
    dlg._export_json()
    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["kind"] == "video_deepfake_pair_compare"
    assert saved["real"]["video_name"] == "real.mp4"
    assert saved["fake"]["video_name"] == "fake.mp4"
    assert saved["mean_score_deltas"]["deepfake_effort"] == pytest.approx(0.46)
    dlg.close()


def test_pair_reader_delay_does_not_block_seek_or_publish_stale_frames(
    dialog, qtbot, tmp_path, monkeypatch,
):
    import threading

    from imageguard.ui.widgets import video_deepfake_dialog as ui

    real, fake = tmp_path / "a.mp4", tmp_path / "b.mp4"
    for clip in (real, fake):
        _write_test_clip(clip, (90, 110, 190), frames=12)
    dialog._load_video_pair(real, fake)
    gui = threading.get_ident()
    read = ui._read_cap_sequential
    blocked, resume = threading.Event(), threading.Event()

    def delay(*args):
        if threading.get_ident() != gui:
            blocked.set()
            resume.wait(timeout=5)
        return read(*args)

    monkeypatch.setattr(ui, "_read_cap_sequential", delay)
    dialog.btn_pair_play.click()
    try:
        qtbot.waitUntil(blocked.is_set, timeout=3000)
        playback = dialog._pair_playback
        dialog._on_pair_timer_tick()
        assert dialog._pair_current_s == 0 and dialog._pair_timer.isActive()
        dialog.slider_pair_time.setValue(500)
        assert playback.stop.is_set() and not dialog._pair_timer.isActive()
    finally:
        resume.set()
    dialog._on_pair_timer_tick()
    assert dialog._pair_current_s == pytest.approx(dialog._pair_duration_s / 2)
    dialog.btn_pair_play.click()
    qtbot.waitUntil(lambda: not dialog._pair_timer.isActive(), timeout=5000)
    assert dialog._pair_current_s == dialog._pair_duration_s
    assert dialog._pair_real_last_idx == dialog._pair_fake_last_idx == 11


def test_preview_uses_existing_decoders_and_can_replay(dialog, tmp_path, monkeypatch):
    from imageguard.ui.widgets import video_deepfake_dialog as ui

    real, fake = tmp_path / "real.mp4", tmp_path / "fake.mp4"
    for clip in (real, fake):
        _write_test_clip(clip, (50, 140, 180), frames=12)
    original_capture = ui.cv2.VideoCapture
    opened = []

    def record_open(path, *args):
        cap = original_capture(path, *args)
        if cap.isOpened():
            opened.append(path)
        return cap

    monkeypatch.setattr(ui.cv2, "VideoCapture", record_open)
    dialog._load_video_pair(real, fake)
    assert opened == [str(real), str(fake)]
    assert dialog._pair_real_last_idx == dialog._pair_fake_last_idx == 0
    dialog._seek_pair_to_time(dialog._pair_duration_s)
    assert dialog._pair_real_last_idx == dialog._pair_fake_last_idx == 11
    dialog._toggle_pair_playback()
    dialog._seek_pair_to_time(0)
    assert dialog._pair_real_last_idx == dialog._pair_fake_last_idx == 0


def test_play_known_pair_without_starting_inference(dialog, tmp_path, monkeypatch):
    original = tmp_path / "preview.mp4"
    clip = tmp_path / "preview_deepfake.mp4"
    _write_test_clip(original, (60, 140, 180), frames=15)
    _write_test_clip(clip, (60, 120, 180), frames=15)
    dialog._load_video_metadata(clip)
    monkeypatch.setattr(dialog._pool, "start", lambda *_: pytest.fail("unexpected scan"))
    assert not dialog.btn_preview_pair.isHidden()
    dialog.btn_preview_pair.click()
    assert dialog._pair_timer.isActive() and not dialog._is_busy()
    assert (dialog._pair_real_path, dialog._pair_fake_path) == (original, clip)
    assert dialog.btn_preview_pair.isHidden() and dialog.btn_compare_pair.isEnabled()
    dialog._on_vmode_single()
    assert not dialog._pair_timer.isActive()
    assert not dialog.btn_preview_pair.isHidden()
    dialog._auto_pair = (original, tmp_path / "missing.mp4")
    dialog.btn_preview_pair.click()
    assert not dialog._pair_timer.isActive() and dialog.btn_preview_pair.isHidden()
    assert dialog._video_path == original


def test_control_keeps_independent_preview_but_locks_inputs(dialog, tmp_path, monkeypatch):
    from imageguard.ui.widgets.video_deepfake_dialog import _ControlWorker

    clip = tmp_path / "preview_deepfake.mp4"
    original = tmp_path / "preview.mp4"
    _write_test_clip(original, (60, 140, 180), frames=15)
    _write_test_clip(clip, (60, 120, 180), frames=15)
    dialog._load_video_metadata(clip)
    assert original.name in dialog.btn_control.text()
    monkeypatch.setattr(dialog, "_default_control_face", lambda: np.zeros((64, 64, 3), np.uint8))
    monkeypatch.setattr(dialog._pool, "start", lambda worker: None)
    dialog._run_control()
    worker = dialog._control_worker
    assert isinstance(worker, _ControlWorker)
    try:
        assert worker._video == original and dialog._video_path == original
        assert not dialog.btn_preview_pair.isEnabled()
        assert dialog.btn_single_play.isEnabled() and dialog.btn_cancel.isEnabled()
        assert not dialog.btn_run.isEnabled() and not dialog.btn_open.isEnabled()
        dialog.btn_single_play.click()
        assert dialog._single_timer.isActive()
        dialog.slider_single_time.setValue(500)
        assert not dialog._single_timer.isActive()
        assert dialog._single_current_s == pytest.approx(dialog._single_duration_s / 2)
        dialog._cancel_scan()
        dialog._on_progress(0.4, "late update")
        assert worker.cancelled.is_set() and "hủy" in dialog.lbl_status.text()
    finally:
        from imageguard.ui.widgets.video_deepfake_dialog import _ACTIVE_WORKERS

        _ACTIVE_WORKERS.pop(id(worker), None)
        dialog._on_cancelled()


def test_single_video_playback_click_scrub_and_step(qtbot, tmp_path: Path) -> None:
    """Video đơn nhấn vào khung/nút Phát để xem, tạm dừng, tua thanh trượt và tiến/lùi khung."""
    clip = tmp_path / "single_clip.mp4"
    _write_test_clip(clip, (60, 120, 180), frames=15)

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    assert dlg.btn_single_play.isEnabled() is False
    assert dlg.slider_single_time.isEnabled() is False

    dlg._load_video_metadata(clip)
    assert dlg.preview_stack.currentIndex() == 0
    assert dlg.btn_single_play.isEnabled() is True
    assert dlg.slider_single_time.isEnabled() is True
    assert dlg.btn_single_prev.isEnabled() is True
    assert dlg.btn_single_next.isEnabled() is True
    assert dlg._single_cap is not None
    assert dlg.lbl_preview.pixmap() is not None and not dlg.lbl_preview.pixmap().isNull()

    # Nhấn trực tiếp vào khung video để phát rồi nhấn lần nữa để tạm dừng
    dlg.lbl_preview.clicked.emit()
    assert dlg._single_timer.isActive() is True
    assert "Tạm dừng" in dlg.btn_single_play.text()
    dlg.lbl_preview.clicked.emit()
    assert dlg._single_timer.isActive() is False
    assert "Phát" in dlg.btn_single_play.text()

    # Tua thanh trượt và tiến/lùi 1 khung
    dlg.slider_single_time.setValue(500)
    t_mid = dlg._single_current_s
    assert t_mid > 0.0
    dlg.btn_single_next.click()
    assert dlg._single_current_s > t_mid
    t_after_next = dlg._single_current_s
    dlg.btn_single_prev.click()
    assert dlg._single_current_s < t_after_next

    dlg.close()
    assert dlg._single_cap is None


def test_video_dialog_auto_pair_and_three_view_modes(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """Thanh 3 chế độ (1 video | Song song | Rèm kéo) tự ghép cặp và đổi đúng pixel rèm."""
    from imageguard.ui.widgets.video_deepfake_dialog import _compose_video_wipe_frame

    monkeypatch.chdir(tmp_path)
    rdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    fdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake"
    rdir.mkdir(parents=True)
    fdir.mkdir(parents=True)
    real_clip = rdir / "clip_01_O.mp4"
    fake_clip = fdir / "clip_01_F.mp4"
    _write_test_clip(real_clip, (30, 180, 30), frames=12)
    _write_test_clip(fake_clip, (30, 30, 200), frames=12)

    # Kiểm tra helper ghép rèm tách đúng trái (Gốc) / phải (Deepfake)
    r_bgr = np.full((120, 200, 3), (30, 180, 30), dtype=np.uint8)
    f_bgr = np.full((120, 200, 3), (30, 30, 200), dtype=np.uint8)
    w25 = _compose_video_wipe_frame(r_bgr, f_bgr, 25)
    w75 = _compose_video_wipe_frame(r_bgr, f_bgr, 75)
    assert int(w25[90, 20, 1]) > 150 and int(w25[90, 100, 2]) > 150
    assert int(w75[90, 100, 1]) > 150 and int(w75[90, 180, 2]) > 150

    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    dlg._load_video_metadata(fake_clip.resolve())
    assert dlg.preview_stack.currentIndex() == 0
    assert dlg._auto_pair is not None
    assert "Có cặp" in dlg.lbl_vmode_pair_badge.text()

    # Bấm Song song -> tự nạp cặp trên page 1, stack con index 0
    dlg.btn_vmode_side.click()
    assert dlg.preview_stack.currentIndex() == 1
    assert dlg.pair_view_stack.currentIndex() == 0
    assert dlg._pair_real_cap is not None and dlg._pair_fake_cap is not None
    assert dlg.btn_compare_pair.isEnabled() is True

    # Bấm Rèm kéo -> chuyển stack con index 1 và kéo rèm 25%
    dlg.btn_vmode_wipe.click()
    assert dlg.preview_stack.currentIndex() == 1
    assert dlg.pair_view_stack.currentIndex() == 1
    assert dlg.lbl_preview_wipe.pixmap() is not None and not dlg.lbl_preview_wipe.pixmap().isNull()
    dlg.sld_video_wipe.setValue(25)
    assert dlg.lbl_video_wipe_pct.text() == "25%"

    # Nhấn khung rèm kéo để phát đồng bộ rồi tạm dừng
    dlg.lbl_preview_wipe.clicked.emit()
    assert dlg._pair_timer.isActive() is True
    dlg.lbl_preview_wipe.clicked.emit()
    assert dlg._pair_timer.isActive() is False

    # Quay lại 1 video -> giải phóng pair capture, về page 0
    dlg.btn_vmode_single.click()
    assert dlg.preview_stack.currentIndex() == 0
    assert dlg._pair_real_cap is None and dlg._pair_fake_cap is None
    dlg.close()


def test_default_video_start_dir_prefers_bo_mau_chuan_when_present(
    tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.widgets.video_deepfake_dialog import _default_video_start_dir

    monkeypatch.chdir(tmp_path)
    bmc_real = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    bmc_real.mkdir(parents=True)
    (bmc_real / "clip_01_O.mp4").write_bytes(b"mp4")
    got = Path(_default_video_start_dir())
    assert got.is_absolute() and got == bmc_real.parent.resolve()


def test_video_sample_gallery_separates_real_fake_and_pairs(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.widgets.video_sample_gallery import VideoSampleGalleryDialog

    monkeypatch.chdir(tmp_path)
    rdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    fdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake"
    rdir.mkdir(parents=True)
    fdir.mkdir(parents=True)
    _write_test_clip(rdir / "clip_01_O.mp4", (30, 170, 30), frames=6)
    _write_test_clip(fdir / "clip_01_F.mp4", (30, 30, 190), frames=6)
    _write_test_clip(rdir / "sdfvd_03_O.mp4", (40, 160, 40), frames=6)
    _write_test_clip(fdir / "sdfvd_03_F.mp4", (40, 40, 180), frames=6)

    dlg = VideoSampleGalleryDialog()
    qtbot.addWidget(dlg)

    def _visible_count() -> int:
        return sum(
            1 for r in range(dlg.samples.count()) if not dlg.samples.item(r).isHidden()
        )

    assert _visible_count() == 4
    assert "(4)" in dlg.cmb_category.itemText(dlg.cmb_category.findData("all"))
    assert "(2)" in dlg.cmb_category.itemText(dlg.cmb_category.findData("real_all"))
    assert "(2)" in dlg.cmb_category.itemText(dlg.cmb_category.findData("fake_all"))
    assert "(2)" in dlg.cmb_category.itemText(dlg.cmb_category.findData("pairs"))

    dlg.cmb_category.setCurrentIndex(dlg.cmb_category.findData("real_all"))
    assert _visible_count() == 2
    assert dlg.btn_open_single.isEnabled() is True
    assert dlg.btn_open_pair.isEnabled() is True

    dlg.cmb_category.setCurrentIndex(dlg.cmb_category.findData("fake_all"))
    assert _visible_count() == 2

    dlg.txt_search.setText("sdfvd")
    assert _visible_count() == 1
    dlg.txt_search.clear()

    dlg.cmb_category.setCurrentIndex(dlg.cmb_category.findData("pairs"))
    assert _visible_count() == 2
    assert dlg.btn_open_single.isEnabled() is False
    assert dlg.btn_open_pair.isEnabled() is True

    dlg._on_open_pair()
    assert dlg.open_as_pair is True
    assert dlg.selected_pair is not None
    assert dlg.selected_pair[0].is_file() and dlg.selected_pair[1].is_file()
    dlg.close()


def test_multiface_one_original_many_deepfake_pairs(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.widgets.video_deepfake_dialog import (
        _discover_paired_videos,
        _find_paired_video,
    )
    from imageguard.ui.widgets.video_sample_gallery import VideoSampleGalleryDialog

    monkeypatch.chdir(tmp_path)
    rdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    fdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake"
    rdir.mkdir(parents=True)
    fdir.mkdir(parents=True)
    orig = rdir / "scene_O.mp4"
    _write_test_clip(orig, (40, 150, 40), frames=6)
    f1 = fdir / "scene_F_vn01.mp4"
    f2 = fdir / "scene_F_vn02.mp4"
    f3 = fdir / "scene_F_kr01.mp4"
    _write_test_clip(f1, (40, 40, 170), frames=6)
    _write_test_clip(f2, (40, 60, 180), frames=6)
    _write_test_clip(f3, (40, 80, 190), frames=6)

    pairs = _discover_paired_videos()
    assert len(pairs) == 3
    assert all(p[1].resolve() == orig.resolve() for p in pairs)
    assert {p[2].name for p in pairs} == {"scene_F_vn01.mp4", "scene_F_vn02.mp4", "scene_F_kr01.mp4"}

    found = _find_paired_video(f3)
    assert found is not None
    assert found[0].resolve() == orig.resolve() and found[1].resolve() == f3.resolve()

    gallery = VideoSampleGalleryDialog()
    qtbot.addWidget(gallery)
    assert "(1)" in gallery.cmb_category.itemText(gallery.cmb_category.findData("real_all"))
    assert "(3)" in gallery.cmb_category.itemText(gallery.cmb_category.findData("fake_all"))
    assert "(3)" in gallery.cmb_category.itemText(gallery.cmb_category.findData("pairs"))
    gallery.close()


def test_pair_compare_fast_mode_and_default_methods(qtbot) -> None:
    dlg = VideoDeepfakeDialog(load_thresholds())
    qtbot.addWidget(dlg)
    assert dlg.spin_frames.value() == 48
    assert dlg.chk_pair_fast.isChecked() is True
    # Heavy/redundant detectors are opt-in by default so pair compare is fast.
    for spec in ("deepfake_ml", "deepfake_screen", "deepfake_ensemble", "deepfake_sbi"):
        assert dlg._method_checks[spec].isChecked() is False
    # Fast & accurate core trio stays checked when available.
    assert dlg._method_checks["deepfake_physics"].isChecked() is True
    assert dlg._method_checks["deepfake"].isChecked() is True
    # Strongest GFPGAN preset is exposed in engine dropdown.
    items = [dlg.cmb_control_engine.itemData(i) for i in range(dlg.cmb_control_engine.count())]
    assert "neural:identity:enhance" in items
    assert "neural:reconstruction:enhance" in items
    dlg.close()


def test_tmp_videos_ignored_and_gallery_compact_width(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.widgets.video_deepfake_dialog import (
        _discover_paired_videos,
        _list_sample_videos_typed,
    )
    from imageguard.ui.widgets.video_sample_gallery import VideoSampleGalleryDialog

    monkeypatch.chdir(tmp_path)
    rdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "01_video_goc"
    fdir = tmp_path / "data" / "bo_mau_chuan" / "08_video_goc_va_deepfake" / "02_video_deepfake"
    rdir.mkdir(parents=True)
    fdir.mkdir(parents=True)
    _write_test_clip(rdir / "scene_O.mp4", (40, 150, 40), frames=4)
    _write_test_clip(fdir / "scene_F_vn01.mp4", (40, 40, 170), frames=4)
    (fdir / "scene_F_kr01.tmp.mp4").write_bytes(b"corrupt-partial")

    pairs = _discover_paired_videos()
    typed = _list_sample_videos_typed()
    assert all(".tmp" not in p[2].name.lower() for p in pairs)
    assert all(".tmp" not in t[2].name.lower() for t in typed)

    gallery = VideoSampleGalleryDialog()
    qtbot.addWidget(gallery)
    assert gallery.minimumSizeHint().width() <= 780
    gallery.close()
