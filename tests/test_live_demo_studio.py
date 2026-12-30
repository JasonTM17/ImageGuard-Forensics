"""Tests cho Live Demo Studio, HUD xem trước Camera và đối chứng Face-Swap khép kín."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

pytest.importorskip("PySide6")

from imageguard.evaluation.face_swap_demo import (
    list_demo_source_faces,
    prepare_source_face,
    render_before_after_comparison_plate,
    synthesize_face_swap_prepared,
)
from imageguard.evaluation.live_tamper_demo import (
    synthesize_live_copymove,
    synthesize_live_copymove_file,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.ingest.camera import detect_exposure_warning, probe_camera_details
from imageguard.services.analysis_service import AnalysisRequest
from imageguard.ui.widgets.camera_dialog import CameraCaptureDialog
from imageguard.ui.widgets.camera_utils import draw_live_hud, format_camera_label
from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog
from imageguard.ui.widgets.sample_dialog import SampleGeneratorDialog


@pytest.fixture(autouse=True)
def isolated_camera_preferences(monkeypatch, tmp_path):
    """Do not inherit or modify the desktop user's camera and pipeline choices."""
    from PySide6.QtCore import QSettings

    from imageguard.ui.widgets import camera_utils

    settings = QSettings(str(tmp_path / "studio.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(camera_utils, "_settings", lambda: settings)


@pytest.fixture()
def services(tmp_path: Path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")


def _seed_test_foreground(dlg: LiveDemoStudioDialog, frame: np.ndarray, seq: int) -> None:
    h, w = frame.shape[:2]
    points = np.float32([[.35, .35], [.65, .35], [.5, .5], [.4, .65], [.6, .65]])
    det = ((w // 4, h // 4, max(w // 2, 1), max(h // 2, 1)), 1.0, points * np.float32((w, h)))
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, seq
    with dlg._det_lock:
        dlg._det_latest = seq, frame, det


def test_detect_exposure_warning_states() -> None:
    dark = np.full((120, 160, 3), 5, dtype=np.uint8)
    assert "tối" in (detect_exposure_warning(dark) or "")

    bright = np.full((120, 160, 3), 248, dtype=np.uint8)
    assert "bão hòa" in (detect_exposure_warning(bright) or "")

    blurry = np.full((120, 160, 3), 110, dtype=np.uint8)
    assert "mờ" in (detect_exposure_warning(blurry) or "")

    rng = np.random.default_rng(7)
    sharp = rng.integers(50, 180, (120, 160, 3), dtype=np.uint8)
    assert detect_exposure_warning(sharp) is None


def test_probe_camera_details_sequential(monkeypatch) -> None:
    rng = np.random.default_rng(12)
    bright_frame = rng.integers(50, 180, (120, 160, 3), dtype=np.uint8)
    black_frame = np.zeros((120, 160, 3), dtype=np.uint8)

    class _FakeCap:
        def __init__(self, idx: int) -> None:
            self.idx = idx
            self.released = False

        def isOpened(self) -> bool:
            return self.idx in (0, 1)

        def read(self):
            if self.idx == 0:
                return True, bright_frame
            if self.idx == 1:
                return True, black_frame
            return False, None

        def release(self) -> None:
            self.released = True

    caps: list[_FakeCap] = []

    def _fake_open(idx: int):
        c = _FakeCap(idx)
        caps.append(c)
        return c

    monkeypatch.setattr("imageguard.ingest.camera._open_capture", _fake_open)
    infos = probe_camera_details(max_index=3, warmup_frames=2)
    assert len(infos) == 3
    assert infos[0].opened and infos[0].has_signal and infos[0].width == 160
    assert infos[1].opened and not infos[1].has_signal and infos[1].warning is not None
    assert not infos[2].opened
    assert all(c.released for c in caps)


def test_draw_live_hud_and_label_formatting() -> None:
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    orig = frame.copy()
    lms = np.array(
        [[100, 100], [160, 100], [130, 130], [110, 160], [150, 160]], dtype=np.float32
    )
    hud = draw_live_hud(
        frame,
        face_bbox=(80, 70, 100, 120),
        landmarks=lms,
        status_line="RAW CAMERA · 12.5 FPS",
        warning_line="Vùng sáng cao",
    )
    assert np.array_equal(frame, orig)
    assert hud.shape == frame.shape
    assert not np.array_equal(hud, frame)
    np.testing.assert_array_equal(hud[210:], frame[210:])

    names = ["Integrated Webcam", "USB Camera"]
    assert format_camera_label(0, names) == "[0] Integrated Webcam"
    assert format_camera_label(1, names) == "[1] USB Camera"
    assert format_camera_label(3, names) == "[3] Camera #3"


def test_render_comparison_plate_with_mask() -> None:
    rng = np.random.default_rng(42)
    orig = rng.integers(40, 200, (240, 320, 3), dtype=np.uint8)
    swapped = orig.copy()
    mask = np.zeros((240, 320), dtype=np.uint8)
    mask[60:180, 100:220] = 255
    plate = render_before_after_comparison_plate(
        orig,
        swapped,
        ["Tổng thể: Không dấu hiệu", "Ensemble: 0,0400"],
        ["Tổng thể: Có dấu hiệu nghi vấn", "Ensemble: 0,8600"],
        swapped_mask=mask,
    )
    assert plate.ndim == 3 and plate.shape[2] == 3 and plate.dtype == np.uint8
    assert plate.shape[1] >= 1000 and plate.shape[0] >= 480


def test_generated_portrait_label_and_existing_default_are_preserved(tmp_path):
    directory = tmp_path / "demo_output" / "sources"
    directory.mkdir(parents=True)
    for name in ("web_portrait_01.jpg", "web_portrait_vn_01.png"):
        (directory / name).touch(exist_ok=False)
    sources = list_demo_source_faces(tmp_path)
    assert sources[0][1].name == "web_portrait_01.jpg"
    assert sources[1] == ("Nam Việt Nam · Ảnh AI (VN 01)", directory / "web_portrait_vn_01.png")


def test_new_portrait_pack_has_friendly_order_and_excludes_archived_files(tmp_path):
    directory = tmp_path / "demo_output" / "sources"
    archive = directory / "legacy"
    archive.mkdir(parents=True)
    (archive / "web_portrait_01.jpg").touch(exist_ok=False)
    names = ["vn_01", "vn_02", "vn_03", "vn_04", "kr_01", "jp_01"]
    for name in reversed(names):
        (directory / f"web_portrait_{name}.png").touch(exist_ok=False)
    sources = list_demo_source_faces(tmp_path)
    assert [p.name for _, p in sources] == [f"web_portrait_{name}.png" for name in names]
    assert all("Ảnh AI" in label for label, _ in sources)
    assert len({label for label, _ in sources}) == len(names)


def test_list_demo_source_faces_and_prepared_swap() -> None:
    donors = list_demo_source_faces()
    assert isinstance(donors, list)
    if yunet_integrity_error() is not None:
        pytest.skip("YuNet model not installed")
    t_path = Path("data/captures/camera_dev0_20261124T133733Z_bd08a084.png")
    s_path = Path("data/deepfake-coc-pilot/case-03.png")
    if not t_path.is_file() or not s_path.is_file():
        pytest.skip("Bundled camera/donor portraits unavailable")
    tgt = cv2.imread(str(t_path))
    src = cv2.imread(str(s_path))
    prep = prepare_source_face(src, label="CoC case-03")
    out, meta = synthesize_face_swap_prepared(
        tgt, prep, blend_mode="poisson", smooth_skin=True
    )
    assert out.shape == tgt.shape
    assert meta["mask_area_frac"] > 0.01


def test_live_demo_studio_has_burst_control_controls(qtbot, services) -> None:
    """Nút F9 + spinner burst đa camera phải tồn tại với mặc định hợp lệ."""
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    analysis, _history = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    assert dlg.btn_burst_control.isEnabled()
    assert dlg.spin_burst_frames.value() == 5
    assert 3 <= dlg.spin_burst_frames.minimum()
    dlg.close()


def test_live_demo_studio_window_maximizable_and_right_column_scrolls(
    qtbot, services
) -> None:
    """W5: dialog có nút phóng to/thu nhỏ, resize tự do, cột phải cuộn được."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QScrollArea

    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    analysis, _history = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    flags = dlg.windowFlags()
    assert flags & Qt.WindowType.WindowMaximizeButtonHint
    assert flags & Qt.WindowType.WindowMinimizeButtonHint
    assert (dlg.minimumWidth(), dlg.minimumHeight()) == (960, 600)
    assert dlg.findChildren(QScrollArea), "cột phải phải nằm trong QScrollArea"
    dlg.resize(1400, 900)
    assert (dlg.width(), dlg.height()) == (1400, 900)
    dlg.close()


def test_live_viewfinder_gets_most_window_width(qtbot, services) -> None:
    """W6: viewfinder phải gần native 720p, không bị cột phải ép còn 626×352."""
    analysis, _history = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    dlg.resize(1400, 860)
    dlg.show()
    qtbot.wait(50)
    label_w = dlg.lbl_live.width()
    assert label_w >= 0.60 * 1400, f"viewfinder quá hẹp: {label_w}px tại cửa sổ 1400px"
    bounds = dlg._preview_fit_bounds(dlg.lbl_live, 640, 480)
    assert bounds[0] >= 0.60 * 1400
    assert bounds[0] > bounds[1], "khung 16:9 phải rộng hơn cao (bản cũ 626×632)"
    dlg.resize(1920, 1080)
    qtbot.wait(50)
    wide = dlg._preview_fit_bounds(dlg.lbl_live, 640, 480)
    assert wide[0] >= 1280 and wide[1] >= 720, f"maximize chưa đủ native 720p: {wide}"
    dlg.close()


def test_live_demo_studio_curtain_drag_on_image_syncs_slider(qtbot, services) -> None:
    """W5: kéo ngang trực tiếp trên ảnh rèm phải đồng bộ slider và vẽ lại rèm."""
    analysis, _history = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    rng = np.random.default_rng(3)
    a = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    b = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    dlg._compare_result = {"orig_bgr": a, "fake_bgr": b}
    dlg._update_curtain()
    pm = dlg.lbl_curtain.pixmap()
    assert pm is not None and not pm.isNull()
    dlg.lbl_curtain.resize(pm.width(), pm.height())
    dlg._curtain_drag_to(0.25 * pm.width())
    assert abs(dlg.slider_curtain.value() - 250) <= 5
    dlg._curtain_drag_to(0.8 * pm.width())
    assert abs(dlg.slider_curtain.value() - 800) <= 5
    dlg.close()


def test_live_demo_burst_render_two_devices(qtbot, services) -> None:
    """_render_burst_control hiển thị đúng bảng 2 thiết bị + không crash khi rỗng."""
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    analysis, _history = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    combined = {
        "devices": [
            {
                "device_index": 0,
                "legs": [
                    {
                        "suspicious_frames": 0,
                        "frames": 5,
                        "suspicious_ratio": 0.0,
                        "mean_scores": {"deepfake_ml": 0.09},
                    },
                    {
                        "suspicious_frames": 5,
                        "frames": 5,
                        "suspicious_ratio": 1.0,
                        "mean_scores": {"deepfake_ml": 1.0},
                    },
                ],
            },
            {
                "device_index": 1,
                "legs": [
                    {
                        "suspicious_frames": 1,
                        "frames": 5,
                        "suspicious_ratio": 0.2,
                        "mean_scores": {"deepfake_ml": 0.2},
                    },
                    {
                        "suspicious_frames": 4,
                        "frames": 5,
                        "suspicious_ratio": 0.8,
                        "mean_scores": {"deepfake_ml": 0.9},
                    },
                ],
            },
        ],
        "failures": [],
    }
    dlg._render_burst_control(combined)
    delta = dlg.lbl_delta.text()
    assert "dev 0" in delta and "dev 1" in delta
    assert "0/5" in delta and "5/5" in delta
    assert dlg.lbl_delta.isVisibleTo(dlg)

    # nhánh thất bại toàn bộ: chỉ failures, không devices — vẫn không crash
    dlg._render_burst_control(
        {
            "devices": [],
            "failures": [{"device_index": 0, "message": "camera bị chiếm dụng"}],
        }
    )
    assert "camera bị chiếm dụng" in dlg.lbl_compare_status.text()
    dlg.close()


def test_camera_dialog_live_preview_lifecycle(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    rng = np.random.default_rng(99)
    frame = rng.integers(60, 180, (240, 320, 3), dtype=np.uint8)

    class _MockCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            return True, frame

        def release(self) -> None:
            self.released = True

    cap_holder: list[_MockCap] = []

    def _mock_open(_idx: int):
        c = _MockCap()
        cap_holder.append(c)
        return c

    monkeypatch.setattr("imageguard.ui.widgets.camera_dialog._open_capture", _mock_open)
    dlg = CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.start_live_preview()
    assert dlg._live_timer.isActive()
    qtbot.waitUntil(lambda: dlg._live_frame_seq > 0)
    dlg._on_live_tick()
    assert (
        dlg.lbl_preview.pixmap() is not None and not dlg.lbl_preview.pixmap().isNull()
    )
    assert "FPS" in dlg.lbl_probe_info.text()

    dlg.rad_usb.setChecked(True)
    assert not dlg._live_timer.isActive()
    qtbot.waitUntil(lambda: dlg._live_reader_thread is None)
    assert cap_holder and cap_holder[0].released


def test_live_demo_studio_closed_loop_compare_and_plate(
    qtbot, services, tmp_path: Path
) -> None:
    if yunet_integrity_error() is not None:
        pytest.skip("YuNet model not installed")
    target_path = Path("data/captures/camera_dev0_20261124T133733Z_bd08a084.png")
    donor_path = Path("data/deepfake-coc-pilot/case-03.png")
    if not target_path.is_file() or not donor_path.is_file():
        pytest.skip("Bundled camera/donor portraits unavailable")

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)

    tgt_bgr = cv2.imread(str(target_path))
    idx_donor = dlg.cmb_donor.findData(str(donor_path))
    if idx_donor >= 0:
        dlg.cmb_donor.setCurrentIndex(idx_donor)
    # Chế độ Classical để kiểm chứng bộ dò phát hiện bất thường trên kịch bản ghép mặt.
    idx_classical = dlg.cmb_burst_engine.findData("poisson")
    if idx_classical >= 0:
        dlg.cmb_burst_engine.setCurrentIndex(idx_classical)

    dlg.run_closed_loop_comparison(frame_bgr=tgt_bgr)
    qtbot.waitUntil(
        lambda: dlg._worker is None and dlg._compare_result is not None, timeout=60_000
    )

    comp = dlg._compare_result
    assert comp is not None
    assert Path(comp["orig_path"]).is_file()
    assert Path(comp["fake_path"]).is_file()
    assert dlg.btn_open_orig.isEnabled()
    assert dlg.btn_open_fake.isEnabled()
    assert dlg.btn_save_plate.isEnabled()
    assert not dlg.lbl_delta.isHidden()
    assert "Ảnh gốc" in dlg.lbl_delta.text()
    assert "Ảnh ghép thử nghiệm · Có dấu hiệu nghi vấn" in dlg.lbl_delta.text()
    assert comp["fake_report"].overall_verdict.value == "suspicious_indication"

    # Kiểm chứng toggle lớp phủ đỏ & nút mở vào AnalyzeScreen
    dlg.chk_show_mask.setChecked(False)
    dlg.chk_show_mask.setChecked(True)
    dlg._accept_fake()
    assert dlg.selected_path == Path(comp["fake_path"])
    assert "deepfake_ensemble" in dlg.recommended_methods


def test_live_demo_studio_closed_loop_neural_full_face(
    qtbot, services, tmp_path: Path
) -> None:
    from imageguard.evaluation.neural_swap import neural_swap_error

    if yunet_integrity_error() is not None or neural_swap_error() is not None:
        pytest.skip("Neural swap models not installed")
    target_path = Path("data/captures/camera_dev0_20261124T133733Z_bd08a084.png")
    donor_path = Path("data/deepfake-coc-pilot/case-03.png")
    if not target_path.is_file() or not donor_path.is_file():
        pytest.skip("Bundled camera/donor portraits unavailable")

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)

    idx_neural = dlg.cmb_burst_engine.findData("neural")
    assert idx_neural >= 0
    dlg.cmb_burst_engine.setCurrentIndex(idx_neural)
    idx_donor = dlg.cmb_donor.findData(str(donor_path))
    if idx_donor >= 0:
        dlg.cmb_donor.setCurrentIndex(idx_donor)

    tgt_bgr = cv2.imread(str(target_path))
    dlg.run_closed_loop_comparison(frame_bgr=tgt_bgr)
    qtbot.waitUntil(
        lambda: dlg._worker is None and dlg._compare_result is not None, timeout=60_000
    )

    comp = dlg._compare_result
    assert comp is not None
    assert Path(comp["fake_path"]).is_file()
    meta = comp["swap_meta"]
    assert meta["engine"].startswith(("hyperswap", "inswapper"))
    assert meta["mask_area_frac"] > 0.03


def test_synthesize_live_copymove_and_service_detection(
    services, tmp_path: Path
) -> None:
    rng = np.random.default_rng(123)
    bgr = rng.integers(35, 220, (256, 320, 3), dtype=np.uint8)
    forged, mask, meta = synthesize_live_copymove(bgr)
    assert forged.shape == bgr.shape
    assert mask.shape == bgr.shape[:2] and mask.dtype == np.uint8
    assert meta["displacement"] >= meta["patch_side"] * 1.5
    assert int(np.count_nonzero(mask)) == 2 * meta["patch_side"] * meta["patch_side"]

    src_p = tmp_path / "cam_orig.png"
    cv2.imwrite(str(src_p), bgr)
    out_p, _ = synthesize_live_copymove_file(src_p, tmp_path / "out")
    assert out_p.is_file()

    analysis, _ = services
    rep = analysis.analyze(AnalysisRequest(path=out_p, methods=["keypoint", "block"]))
    by_m = {m.method.value: m for m in rep.methods}
    assert by_m["copy_move_keypoint"].verdict.value in {
        "suspicious_indication",
        "inconclusive",
    }
    assert (by_m["copy_move_keypoint"].score or 0.0) > 0.0


def test_sample_dialog_option6_live_copymove(qtbot, tmp_path: Path) -> None:
    rng = np.random.default_rng(55)
    img = rng.integers(30, 210, (240, 320, 3), dtype=np.uint8)
    target_p = tmp_path / "usb_capture.png"
    cv2.imwrite(str(target_p), img)

    dlg = SampleGeneratorDialog(
        out_dir=tmp_path / "demos", current_target_path=target_p
    )
    qtbot.addWidget(dlg)
    dlg.show()
    dlg.rad_live_copymove.setChecked(True)
    assert dlg.faceswap_box.isVisible()
    assert not dlg.faceswap_extra.isVisible()

    dlg.create_now()
    assert dlg.generated_path is not None and dlg.generated_path.is_file()
    assert {"keypoint", "block", "ela"} <= set(dlg.recommended_methods)


def test_live_demo_studio_copymove_and_screen_recapture(
    qtbot, services, tmp_path: Path
) -> None:
    rng = np.random.default_rng(77)
    tex_bgr = rng.integers(40, 220, (256, 320, 3), dtype=np.uint8)
    analysis, _ = services

    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)

    dlg.run_live_copymove_comparison(frame_bgr=tex_bgr)
    qtbot.waitUntil(
        lambda: (
            dlg._worker is None
            and dlg._compare_mode == "copymove"
            and dlg._compare_result is not None
        ),
        timeout=60_000,
    )
    assert dlg.btn_open_fake.isEnabled()
    assert "Copy-Move" in dlg.lbl_delta.text()

    dlg.run_screen_recapture_check(frame_bgr=tex_bgr)
    qtbot.waitUntil(
        lambda: (
            dlg._worker is None
            and dlg._compare_mode == "screen"
            and dlg._compare_result is not None
        ),
        timeout=60_000,
    )
    assert dlg.btn_open_orig.isEnabled()
    assert not dlg.btn_open_fake.isEnabled()
    assert "Quay màn hình USB" in dlg.lbl_delta.text()
    dlg._accept_orig()
    assert "deepfake_screen" in dlg.recommended_methods


def test_presentation_shortcuts_registered(qtbot, services, tmp_path: Path) -> None:
    from imageguard.ui.screens.analyze import AnalyzeScreen

    analysis, _ = services
    scr = AnalyzeScreen(analysis)
    qtbot.addWidget(scr)
    assert "F5" in scr.btn_run.toolTip()
    assert "Ctrl+Shift+D" in scr.btn_live_demo.toolTip()
    assert "Ctrl+Shift+C" in scr.btn_camera.toolTip()
    assert "Ctrl+Shift+M" in scr.btn_meeting_guard.toolTip()
    assert scr._sc_run.key().toString() == "F5"

    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)
    assert "F5" in dlg.btn_compare.toolTip()
    assert "F6" in dlg.btn_screen_recap.toolTip()
    assert "F7" in dlg.btn_live_copymove.toolTip()
    assert "F8" in dlg.btn_live.toolTip()
    assert dlg._sc_live.key().toString() == "F8"


def test_live_demo_studio_burst_includes_effort_and_owned_pool_busy_state(
    qtbot, services, monkeypatch, tmp_path: Path
) -> None:
    """F9 phải gửi ``deepfake_effort``, dùng pool riêng và khóa điều khiển khi bận."""
    import threading

    from PySide6.QtCore import QThreadPool

    from imageguard.evaluation import camera_deepfake_demo as cam_demo
    from imageguard.evaluation.face_swap_demo import PreparedSourceFace
    from imageguard.ingest import camera as ingest_cam

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)

    assert dlg._pool is not QThreadPool.globalInstance()
    assert dlg._pool.parent() is dlg
    assert isinstance(dlg._live_running, threading.Event)

    dlg._set_busy(True)
    assert not dlg.cmb_burst_engine.isEnabled()
    assert not dlg.spin_burst_frames.isEnabled()
    assert not dlg.btn_open_enhance.isEnabled()
    dlg._set_busy(False)
    assert dlg.cmb_burst_engine.isEnabled()
    assert dlg.spin_burst_frames.isEnabled()
    assert not dlg.btn_open_enhance.isEnabled()

    captured: dict[str, object] = {}

    def _fake_burst(
        devices,
        source_bgr,
        out_dir,
        *,
        methods=None,
        **_kw,
    ):
        captured["methods"] = list(methods or [])
        return {
            "devices": [],
            "failures": [{"device_index": 0, "message": "mocked"}],
            "evidence_dir": str(tmp_path),
        }

    fake_donor = PreparedSourceFace(
        bgr=np.zeros((32, 32, 3), np.uint8),
        bbox=(2, 2, 28, 28),
        landmarks=np.zeros((5, 2), np.float32),
        label="mock",
    )
    monkeypatch.setattr(dlg, "_get_prepared_donor", lambda: fake_donor)
    monkeypatch.setattr(ingest_cam, "probe_camera_indices", lambda **_kw: [0])
    monkeypatch.setattr(
        cam_demo, "run_multi_camera_deepfake_control", _fake_burst
    )
    idx_p = dlg.cmb_burst_engine.findData("poisson")
    dlg.cmb_burst_engine.setCurrentIndex(idx_p)
    dlg.run_burst_multi_camera_control()
    qtbot.waitUntil(lambda: dlg._worker is None, timeout=5000)
    assert "deepfake_effort" in captured["methods"]
    dlg.close()


def test_live_demo_studio_lifecycle_stops_capture_and_requests_model_shutdown(
    qtbot, services, tmp_path: Path, monkeypatch,
) -> None:
    from threading import Event

    from imageguard.evaluation import live_swap_process
    from imageguard.ui.widgets import live_demo_dialog as live

    priority = []

    def change(expected, target):
        priority.append((expected, target))
        return True

    monkeypatch.setattr(live_swap_process, "_change_live_priority", change)
    analysis, _ = services
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_det_worker", lambda _self, _gen: None)
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)

    released = Event()

    class _MockCap:
        def isOpened(self) -> bool:
            return True

        def read(self):
            released.wait(0.01)
            return False, None

        def release(self) -> None:
            released.set()

    shutdown = []
    monkeypatch.setattr(dlg._live_model_process, "close", lambda: shutdown.append(True))
    monkeypatch.setattr(live, "_open_capture", lambda _idx: _MockCap())
    dlg.start_live_preview()
    qtbot.waitUntil(dlg._live_timer.isActive)
    dlg.reject()
    assert dlg._closed is True
    assert not dlg._live_running.is_set()
    assert not dlg._live_timer.isActive()
    # Reader thread owns release and finishes asynchronously after close.
    qtbot.waitUntil(released.is_set, timeout=2000)
    assert shutdown == [True]
    assert priority == [(0x20, 0x8000), (0x8000, 0x20)]


@pytest.mark.parametrize("failed", ["LiveCameraReader", "LiveFaceDetector"])
def test_live_priority_is_not_held_when_a_worker_cannot_start(qtbot, services, monkeypatch, failed):
    import threading

    from imageguard.evaluation import live_swap_process
    from imageguard.ui.widgets import live_demo_dialog as live

    opened, released, priority = [], [], []
    start = threading.Thread.start

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            return False, None

        def release(self):
            released.append(threading.current_thread())

    def open_capture(_index):
        opened.append(threading.current_thread())
        return Capture()

    def start_worker(thread):
        if thread.name == failed:
            raise RuntimeError("thread unavailable")
        return start(thread)

    def change(expected, target):
        priority.append((expected, target))
        return True

    monkeypatch.setattr(live, "_open_capture", open_capture)
    monkeypatch.setattr(live_swap_process, "_change_live_priority", change)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setattr(threading.Thread, "start", start_worker)
    dlg.start_live_preview()
    qtbot.waitUntil(lambda: dlg._cam_reader_thread is None)
    assert not dlg._live_running.is_set() and not dlg._live_opening
    assert not dlg._live_timer.isActive() and dlg._det_thread is None
    assert dlg.btn_live.isEnabled() and not dlg.lbl_err.isHidden()
    assert priority == []
    assert len(opened) == int(failed == "LiveFaceDetector")
    assert released == opened


def test_live_qt_preview_preserves_image_layout_and_owns_pixels(monkeypatch) -> None:
    from PySide6.QtGui import QImage

    row = np.ndarray((1, 5, 3), np.uint8, buffer=bytearray(15), strides=(1, 3, 1))
    row[:] = (10, 40, 200)
    odd = np.full((5, 9, 3), (10, 40, 200), dtype=np.uint8)
    noncontiguous = np.full((4, 14, 3), (10, 40, 200), dtype=np.uint8)[:, ::2]
    for frame, bounds in ((row, (5, 1)), (odd, (7, 5)), (noncontiguous, (7, 4))):
        monkeypatch.setenv("IMAGEGUARD_LIVE_QT_PREVIEW", "0")
        legacy = LiveDemoStudioDialog._build_live_preview_image(frame, *bounds)
        monkeypatch.delenv("IMAGEGUARD_LIVE_QT_PREVIEW", raising=False)
        preview = LiveDemoStudioDialog._build_live_preview_image(frame, *bounds)
        assert not preview.isNull()
        assert preview.size() == legacy.size()
        assert preview.format() == QImage.Format.Format_RGB32
        frame[:] = 0
        color = preview.pixelColor(preview.width() // 2, preview.height() // 2)
        assert color.getRgb() == (200, 40, 10, 255)


def test_live_stop_preview_clears_frame_and_ignores_retired_result(
    qtbot, services, monkeypatch,
) -> None:
    from threading import Event
    from types import SimpleNamespace

    from PySide6.QtCore import Qt

    from imageguard.ui import strings

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    dlg.btn_live.setText(strings.LIVE_DEMO_STOP)
    frame = np.full((32, 40, 3), 120, dtype=np.uint8)
    dlg._last_raw_frame = frame
    dlg._cam_latest_frame = frame
    dlg._set_pixmap_fit(dlg.lbl_live, frame, 640, 480)
    dlg.lbl_telemetry.setText("17 FPS")
    dlg.lbl_warning.setText("Đang chuẩn bị mô hình")
    dlg.lbl_warning.show()
    cancelled = Event()
    dlg._live_render_job = (
        SimpleNamespace(cancelled=cancelled), dlg._live_swap_gen, frame, 0.0,
    )
    assert not dlg.lbl_live.pixmap().isNull()

    qtbot.mouseClick(dlg.btn_live, Qt.MouseButton.LeftButton)

    assert dlg.btn_live.text() == strings.LIVE_DEMO_START
    assert dlg.lbl_live.pixmap().isNull()
    assert dlg.lbl_live.text() == strings.LIVE_DEMO_PREVIEW_STOPPED
    assert dlg.lbl_telemetry.text() == strings.CAMERA_LIVE_IDLE
    assert dlg.lbl_warning.isHidden()
    assert dlg._last_raw_frame is None and dlg._cam_latest_frame is None
    assert cancelled.is_set()
    dlg._on_live_render_done("live-render", None, "Kết quả cũ")
    assert dlg.lbl_live.pixmap().isNull()
    assert dlg.lbl_telemetry.text() == strings.CAMERA_LIVE_IDLE


@pytest.mark.parametrize("blocked_stage", ["open", "read"])
def test_live_stop_preview_clears_while_capture_is_finishing(
    qtbot, services, monkeypatch, blocked_stage: str,
) -> None:
    from threading import Event, current_thread

    from PySide6.QtCore import Qt

    from imageguard.ui import strings
    from imageguard.ui.widgets import live_demo_dialog as live

    frame = np.full((32, 40, 3), 120, np.uint8)
    blocked = Event()
    unblock = Event()
    released = []
    opened = []
    probed = []

    class Capture:
        def __init__(self) -> None:
            self.sent_first = False

        def isOpened(self) -> bool:
            return True

        def read(self):
            if self.sent_first:
                blocked.set()
                unblock.wait(5.0)
            else:
                self.sent_first = True
            return True, frame

        def release(self) -> None:
            released.append((current_thread(), unblock.is_set()))

    def open_capture(_index):
        opened.append(current_thread())
        if blocked_stage == "open":
            blocked.set()
            unblock.wait(5.0)
        return Capture()

    def probe_cameras(**_options):
        probed.append(bool(released))
        return []

    monkeypatch.setattr(live, "_open_capture", open_capture)
    monkeypatch.setattr(live, "probe_camera_details", probe_cameras)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_det_worker", lambda _self, _gen: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        dlg.start_live_preview()
        qtbot.waitUntil(blocked.is_set)
        if blocked_stage == "read":
            qtbot.waitUntil(lambda: not dlg.lbl_live.pixmap().isNull())

        qtbot.mouseClick(dlg.btn_live, Qt.MouseButton.LeftButton)

        assert released == []
        assert dlg.lbl_live.pixmap().isNull() and not dlg._live_timer.isActive()
        assert dlg.lbl_live.text() == strings.LIVE_DEMO_PREVIEW_STOPPING
        assert not dlg.btn_live.isEnabled()
        dlg.start_live_preview()
        assert dlg._cam_reader_thread is opened[0]
        dlg.refresh_cameras()
        assert dlg._worker is not None and probed == []

        unblock.set()
        qtbot.waitUntil(lambda: bool(probed) and dlg._worker is None)
        assert released == [(opened[0], True)]
        assert opened == [released[0][0]] and probed == [True]
        assert dlg.lbl_live.text() == strings.LIVE_DEMO_PREVIEW_STOPPED
        assert dlg.btn_live.isEnabled()
        assert dlg._last_raw_frame is None and dlg._cam_latest_frame is None
    finally:
        unblock.set()
        dlg.close()


def test_live_stop_preview_does_not_wait_for_virtual_camera(qtbot, services, monkeypatch):
    from threading import Event

    from PySide6.QtCore import Qt

    from imageguard.ui import strings

    late_release = Event()
    waits = []

    class Publisher:
        def clear_pending(self) -> None:
            pass

        def close(self, timeout: float = 0.5) -> bool:
            waits.append(timeout)
            return late_release.is_set()

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    publisher = Publisher()
    dlg._vcam = publisher
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_virtual_cam.setChecked(True)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frame = np.zeros((32, 40, 3), dtype=np.uint8)
    dlg._set_pixmap_fit(dlg.lbl_live, frame, 640, 480)

    try:
        qtbot.mouseClick(dlg.btn_live, Qt.MouseButton.LeftButton)

        assert waits == [0.0]
        assert dlg.lbl_live.pixmap().isNull()
        assert dlg.lbl_live.text() == strings.LIVE_DEMO_PREVIEW_STOPPED
        assert dlg._vcam is None and dlg._retiring_vcam is publisher
        assert "đang giải phóng" in dlg.lbl_virtual_cam.text()
        dlg._send_virtual_camera(frame)
        assert dlg._vcam is None

        late_release.set()
        qtbot.waitUntil(lambda: dlg._retiring_vcam is None)
        assert dlg.lbl_virtual_cam.text() == "Virtual camera: đã dừng"
    finally:
        late_release.set()
        dlg.close()


def test_live_preview_uses_latest_complete_frame_for_facial_motion(
    qtbot, services, monkeypatch,
) -> None:
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    now = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    first = np.full((32, 40, 3), 100, np.uint8)
    second = np.full_like(first, 130)
    third = np.full_like(first, 140)
    mesh = np.zeros((478, 2), np.float32)
    det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
    submitted = []
    dlg._live_neural_result = first
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
    monkeypatch.setattr(
        dlg, "_submit_live_render",
        lambda _comp, frame, _det, _mesh, exact, seq, *_args, **_kwargs:
            submitted.append((frame, exact, seq, _kwargs.get("mesh_view"), _kwargs.get("mesh_depth"))),
    )

    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = first, 1, 10.0
    dlg._on_live_tick()
    assert submitted == []
    deadline = dlg._live_mesh_wait_until

    now[0] += 0.016
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = second, 2, now[0]
    dlg._on_live_tick()
    assert submitted == [] and dlg._live_mesh_wait_until == deadline
    view = (0.0, 0.0, 1.0)
    depth = np.zeros(478, np.float32)
    dlg._publish_live_detection(
        dlg._live_open_gen, 1, first, det, mesh, captured_at=10.0, mesh_view=view, mesh_depth=depth,
    )
    qtbot.waitUntil(lambda: len(submitted) == 1)
    assert submitted[0][0] is first and submitted[0][1:4] == (True, 1, view)
    assert submitted[0][4] is depth
    assert dlg._last_raw_frame is second

    dlg._on_live_tick()
    assert len(submitted) == 1
    # Another capture does not extend the wait when no new mesh arrives.
    now[0] += 0.033
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = third, 3, now[0]
    dlg._on_live_tick()
    assert submitted[1][0] is third and submitted[1][1:] == (False, 3, None, None)
    dlg.close()


def test_live_waits_for_active_detector_one_frame_behind_and_renders_exact(
    qtbot, services, monkeypatch,
) -> None:
    """Detector đang xử lý seq-1 (dù det_seq đã trễ 2 khung) phải được chờ để render exact."""
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    now = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frame1 = np.full((32, 40, 3), 100, np.uint8)
    frame2 = np.full_like(frame1, 120)
    frame3 = np.full_like(frame1, 140)
    mesh = np.zeros((478, 2), np.float32)
    det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
    submitted = []
    dlg._live_neural_result = frame1
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
    monkeypatch.setattr(
        dlg, "_submit_live_render",
        lambda _comp, frame, _det, _mesh, exact, seq, *_args, **_kwargs:
            submitted.append((frame, exact, seq)),
    )
    # Camera đã ở seq 3; det_seq mới là 1 (trễ 2 khung), nhưng worker đang xử lý seq 2.
    dlg._det_latest = (1, frame1, det)
    dlg._live_mesh_latest = (1, frame1, mesh)
    dlg._det_worker_stats = {"ms": 18.0}
    dlg._det_active_seq = 2
    dlg._det_active_started = now[0] - 0.005
    dlg._det_active_yunet = False
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = frame3, 3, now[0]
    dlg._on_live_tick()
    assert submitted == []

    now[0] += 0.020
    dlg._publish_live_detection(
        dlg._live_open_gen, 2, frame2, det, mesh, captured_at=now[0] - 0.020,
    )
    qtbot.waitUntil(lambda: len(submitted) == 1)
    assert submitted[0][0] is frame2 and submitted[0][1] is True and submitted[0][2] == 2
    dlg.close()


def test_live_reuses_exact_mesh_with_lag_and_age_and_skips_slow_wait(
    qtbot, services, monkeypatch,
) -> None:
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    now = [10.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frames = [np.full((32, 40, 3), v, np.uint8) for v in (100, 110, 120, 130, 140, 150)]
    mesh = np.zeros((478, 2), np.float32)
    depth = np.ones(478, np.float32)
    view = (0.0, 0.0, 1.0)
    det = ((5, 5, 15, 15), 1.0, np.zeros((5, 2), np.float32))
    submitted = []
    dlg._live_neural_result = frames[0]
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
    monkeypatch.setattr(
        dlg, "_submit_live_render",
        lambda _comp, frame, _det, _mesh, exact, seq, *_args, **kwargs:
            submitted.append((frame, exact, seq, kwargs.get("mesh_view"), kwargs.get("mesh_depth"))),
    )
    dlg._live_processed_seq = 1
    dlg._det_latest = (3, frames[3], det)
    dlg._live_mesh_latest = (3, frames[3], mesh)
    dlg._live_mesh_captured_at = now[0] - 0.085
    dlg._live_mesh_view = view
    dlg._live_mesh_depth = depth
    dlg._det_worker_stats = {"ms": 10.0}
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = frames[5], 5, now[0]
    dlg._on_live_tick()
    assert len(submitted) == 1
    assert submitted[0][:3] == (frames[3], True, 3)
    assert submitted[0][3] == view and submitted[0][4] is depth

    # Detector active nhưng ước lượng còn >40 ms: không được khóa render chờ vô ích.
    submitted.clear()
    dlg._live_processed_seq = 2
    dlg._det_latest = (2, frames[2], det)
    dlg._live_mesh_latest = (2, frames[2], mesh)
    dlg._det_active_seq = 5
    dlg._det_active_started = now[0]
    dlg._det_active_yunet = False
    dlg._det_last_track_frame_ms = 200.0
    monkeypatch.setattr(
        "imageguard.evaluation.tracker_compositor.correct_stale_pose_transform",
        lambda *_a: None,
    )
    dlg._on_live_tick()
    assert len(submitted) == 1
    dlg.close()


def test_live_preview_throttled_only_when_visible_and_running(
    qtbot, services, monkeypatch,
) -> None:
    import time

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.delenv("IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS", raising=False)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        dlg.show()
        dlg._live_running.set()
        monkeypatch.setattr(dlg, "isActiveWindow", lambda: False)
        dlg._live_last_preview_at = time.perf_counter()
        assert dlg._live_preview_throttled() is False  # mặc định tắt throttle: không giật
        assert dlg._live_preview_throttled() is False
        monkeypatch.setenv("IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS", "100")
        dlg._live_last_preview_at = 0.0
        dlg.hide()
        assert dlg._live_preview_throttled() is False  # chưa hiện cửa sổ
        dlg.show()
        dlg._live_running.set()
        monkeypatch.setattr(dlg, "isActiveWindow", lambda: True)
        assert dlg._live_preview_throttled() is False  # đang xem cửa sổ Live -> không throttle
        monkeypatch.setattr(dlg, "isActiveWindow", lambda: False)
        assert dlg._live_preview_throttled() is False  # khung preview đầu tiên
        assert dlg._live_preview_throttled() is True   # trong cửa sổ 100 ms
        # Preview job đang chạy KHÔNG được vô hiệu throttle (trước đây rò CPU).
        dlg._live_preview_job = (object(), dlg._live_swap_gen, 1)
        dlg._live_last_preview_at = time.perf_counter()
        assert dlg._live_preview_throttled() is True
        dlg._live_preview_job = None
        # Tải nặng: giãn interval gấp đôi khi cửa sổ không active.
        dlg._live_apply_ewma_ms = 60.0
        dlg._live_last_preview_at = time.perf_counter() - 0.12
        assert dlg._live_preview_throttled() is True
        dlg._live_last_preview_at = time.perf_counter() - 0.25
        assert dlg._live_preview_throttled() is False
        monkeypatch.setattr(dlg, "isActiveWindow", lambda: True)
        assert dlg._live_preview_throttled() is False  # active vẫn mượt dù tải nặng
        monkeypatch.setenv("IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS", "0")
        assert dlg._live_preview_throttled() is False  # tắt throttle
    finally:
        dlg.close()


def test_live_preview_bounds_capped_only_under_load(
    qtbot, services, monkeypatch,
) -> None:
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        monkeypatch.setattr(dlg, "isMinimized", lambda: False)
        monkeypatch.setattr(
            dlg, "_preview_fit_bounds", lambda *_args: (1000, 560),
        )
        dlg._live_apply_ewma_ms = 10.0
        dlg._live_preview_ewma_ms = 5.0
        assert dlg._live_preview_bounds() == (1000, 560)
        dlg._live_apply_ewma_ms = 60.0
        bounds = dlg._live_preview_bounds()
        assert bounds is not None and bounds[0] <= 640 and bounds[1] <= 360
        # A visible local-only session should not collapse to half resolution.
        monkeypatch.setattr(dlg, "isVisible", lambda: True)
        dlg.chk_live_swap.setChecked(True)
        dlg._live_apply_ewma_ms = 60.0
        assert dlg._live_preview_bounds() == (1000, 560)
        monkeypatch.setattr(dlg, "isMinimized", lambda: True)
        assert dlg._live_preview_bounds() is None
    finally:
        dlg.close()


def test_local_preview_keeps_native_pixels_at_fractional_dpi(qtbot, services, monkeypatch):
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    captured = []
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_virtual_cam.setChecked(False)
        dlg.chk_hud.setChecked(False)
        monkeypatch.setattr(dlg, "isVisible", lambda: True)
        monkeypatch.setattr(dlg, "_live_preview_bounds", lambda: (1056, 637))
        monkeypatch.setattr(dlg.lbl_live, "devicePixelRatioF", lambda: 1.25)
        monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
        monkeypatch.setattr(dlg, "_start_live_preview_job", lambda r, m: captured.append(m))
        frame = np.zeros((720, 1280, 3), np.uint8)
        frame[:, ::2] = (91, 140, 181)
        dlg._live_render_job = (object(), dlg._live_swap_gen, frame, 0.0)
        result = live._LiveRenderResult(
            raw=frame, output=(frame, "", True), decision={"compositor_state": "pasted"},
            started_at=0.0, swap_ms=1.0,
        )
        dlg._on_live_render_done("live-render", result, "")
        image = dlg._build_live_preview(frame, frame, **captured[0]).image
        assert (image.width(), image.height()) == (1280, 720)
        assert image.devicePixelRatio() == 1.25
        assert image.deviceIndependentSize().width() <= 1056
        assert image.pixelColor(640, 360).getRgb() == (181, 140, 91, 255)
        assert image.pixelColor(641, 360).getRgb() == (0, 0, 0, 255)
    finally:
        dlg.close()


@pytest.mark.parametrize("dpr", [1.0, 1.25])
def test_virtual_camera_preview_stays_full_size_across_load_thresholds(qtbot, services, monkeypatch, dpr):
    from PySide6.QtCore import QSignalBlocker

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    queued, sent = [], []
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[:, ::2] = (91, 140, 181)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_hud.setChecked(False)
        with QSignalBlocker(dlg.chk_virtual_cam):
            dlg.chk_virtual_cam.setChecked(True)
        monkeypatch.setattr(dlg, "isVisible", lambda: True)
        monkeypatch.setattr(dlg, "isMinimized", lambda: False)
        monkeypatch.setattr(dlg, "_preview_fit_bounds", lambda *_: (1056, 637))
        monkeypatch.setattr(dlg.lbl_live, "devicePixelRatioF", lambda: dpr)
        monkeypatch.setattr(dlg, "_send_virtual_camera", lambda bgr, **kw: sent.append(bgr))
        monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
        monkeypatch.setattr(dlg, "_start_live_preview_job", lambda result, meta: queued.append(meta))
        for cost, preview_cost in ((10, 4), (119, 4), (10, 20), (10, 4)):
            dlg._live_apply_ewma_ms = cost
            dlg._live_preview_ewma_ms = preview_cost
            dlg._live_render_job = (object(), dlg._live_swap_gen, frame, 0.0)
            result = live._LiveRenderResult(
                raw=frame, output=(frame, "", True), decision={"compositor_state": "pasted"},
                started_at=0.0, swap_ms=cost,
            )
            dlg._on_live_render_done("live-render", result, "")
        assert len(sent) == len(queued) == 4 and all(bgr is frame for bgr in sent)
        assert [q["bounds"] for q in queued] == [(1056, 637)] * 4
        for meta in queued:
            image = dlg._build_live_preview(frame, frame, **meta).image
            assert image.devicePixelRatio() == dpr
            assert (image.width(), image.height()) == ((1280, 720) if dpr == 1.25 else (1056, 594))
            assert 1024 <= image.deviceIndependentSize().width() <= 1056
    finally:
        dlg.close()


def test_live_hold_frozen_sends_actual_frame_without_waiting(
    qtbot, services, monkeypatch,
) -> None:
    import time

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_virtual_cam.setChecked(True)
        dlg._live_running.set()
        submitted = []

        class FakePublisher:
            def submit(self, frame, *, waiting):
                submitted.append((frame, waiting))

            def clear_pending(self):
                pass

            def close(self, timeout=0.5):
                return True

        monkeypatch.setattr(dlg, "_vcam", FakePublisher())
        dlg._live_swap_ready = False
        frame = np.full((32, 48, 3), 177, np.uint8)
        dlg._last_pasted_frame = frame
        dlg._last_pasted_at = time.perf_counter()
        dlg._last_pasted_gen = dlg._live_swap_gen
        dlg._live_comp_texture = (dlg._live_swap_gen, 1, dlg._last_pasted_at)
        dlg._send_virtual_camera(frame, allow_frozen=True)
        assert submitted[-1][0] is frame and submitted[-1][1] is False
        dlg._send_virtual_camera(frame)
        assert submitted[-1][1] is True and float(submitted[-1][0].mean()) < 40.0

        calls = []
        monkeypatch.setattr(
            dlg, "_send_virtual_camera",
            lambda out, **kw: calls.append((out, kw)),
        )
        monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
        monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: True)
        dlg._live_render_job = (object(), dlg._live_swap_gen, frame, 0.0)
        result = live._LiveRenderResult(
            raw=frame,
            output=(frame, "", False),
            decision={"compositor_state": "held", "reason": "det_stale", "hold_frozen": True},
            started_at=0.0,
            swap_ms=1.0,
        )
        dlg._on_live_render_done("live-render", result, "")
        assert calls == [(frame, {"allow_frozen": True})]
        assert dlg._live_swap_ready is False  # frozen không được coi là pasted
    finally:
        dlg.close()


def test_live_hand_blocks_model_needs_large_coverage_and_stale_has_hard_age_cap(
    qtbot, services, monkeypatch,
) -> None:
    import time
    from types import SimpleNamespace

    from imageguard.ui.widgets.live_demo_dialog import (
        LiveDemoStudioDialog,
        _live_hand_blocks_model,
        _LiveProfileGuard,
    )

    hand = SimpleNamespace(
        area=(slice(0, 100), slice(0, 100)),
        opacity=np.ones((100, 100), np.float32),
    )
    det_big = ((0, 0, 200, 200), 1.0, np.zeros((5, 2), np.float32))
    det_small = ((0, 0, 100, 100), 1.0, np.zeros((5, 2), np.float32))
    assert _live_hand_blocks_model(hand, det_big) is False  # 25% < 35%: không khóa model
    assert _live_hand_blocks_model(hand, det_small) is True  # che kín hộp mặt: khóa
    assert _live_hand_blocks_model(None, det_small) is False

    guard = _LiveProfileGuard(enabled=True)
    assert guard.expired((0.0, 0.0, 1.0), 0.4, depth_crop=True, frame_gap=2) is False
    assert guard.expired((0.0, 0.0, 1.0), 1.05, depth_crop=True, frame_gap=2) is True

    # Hand blocks model only up to cap; after max pause a new texture is scheduled.
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setenv("IMAGEGUARD_LIVE_HAND_PAUSE_MAX_S", "0.8")
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        dlg._live_running.set()
        dlg._live_neural_result = np.zeros((4, 4, 3), np.uint8)
        dlg._live_hand_blocks_model = True
        dlg._live_neural_meta = {"inference_finished_at": time.perf_counter()}
        called = []
        monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *a, **k: called.append(1))
        dlg._schedule_live_neural_swap(Path("donor.png"))
        assert called == []  # trong 0.8s vẫn giữ texture sạch
        dlg._live_neural_meta = {"inference_finished_at": time.perf_counter() - 1.0}
        monkeypatch.setattr(dlg, "_selected_swap_goal", lambda: "reconstruction")
        monkeypatch.setattr(dlg, "_live_realtime_fast", lambda: True)
        monkeypatch.setattr(dlg, "_live_restore_enabled", lambda: False)
        # Gọi _run qua worker sẽ cần file donor; chỉ kiểm tra nhánh không bị return sớm
        # bằng cách chặn trước khi gọi model: file không tồn tại vẫn vào _run và set lỗi.
        dlg._schedule_live_neural_swap(Path("donor.png"))
        qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=2000)
        assert dlg._live_neural_error  # đã vượt cap, worker chạy và báo thiếu file
    finally:
        dlg.close()


def test_live_frozen_hold_keeps_last_pasted_frame_only_when_guards_allow(
    qtbot, services, monkeypatch,
) -> None:
    import time

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        gen = dlg._live_swap_gen
        frame = np.full((16, 20, 3), 123, np.uint8)
        now = time.perf_counter()
        dlg._last_pasted_frame = frame
        dlg._last_pasted_at = now
        dlg._last_pasted_gen = gen
        dlg._live_comp_texture = (gen, 10, now)
        dlg._live_comp_has_mesh = True
        dlg._live_comp_has_depth = True
        dlg._live_comp_view = (0.0, 0.0, 1.0)
        dlg._last_lens_mesh = None
        assert dlg._frozen_live_frame(gen, 12) is frame
        # Quá 250ms, sai generation, hoặc có hold active -> fail-closed (None).
        dlg._last_pasted_at = now - 0.20
        assert dlg._frozen_live_frame(gen, 12) is frame
        dlg._last_pasted_at = now - 0.30
        assert dlg._frozen_live_frame(gen, 12) is None
        dlg._last_pasted_at = now
        assert dlg._frozen_live_frame(gen - 1, 12) is None
        dlg._profile_hold = (gen, 11)
        assert dlg._frozen_live_frame(gen, 12) is None
        dlg._profile_hold = None
        dlg._last_lens_mesh = (gen, 1)
        assert dlg._frozen_live_frame(gen, 12) is None
    finally:
        dlg.close()


def test_live_thread_and_detect_side_env_defaults(monkeypatch) -> None:
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.delenv("IMAGEGUARD_LIVE_CV_THREADS", raising=False)
    monkeypatch.delenv("IMAGEGUARD_LIVE_DETECT_SIDE", raising=False)
    assert live._live_cv_threads() == 4
    assert live._live_detect_side() == 640
    monkeypatch.setenv("IMAGEGUARD_LIVE_CV_THREADS", "99")
    monkeypatch.setenv("IMAGEGUARD_LIVE_DETECT_SIDE", "1")
    assert live._live_cv_threads() == 8
    assert live._live_detect_side() == 320


def test_live_preview_does_not_apply_a_texture_from_a_future_capture(
    qtbot, services, monkeypatch,
) -> None:
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((32, 40, 3), np.uint8)
    updates = []

    class Compositor:
        def update(self, image, *_args, **_kwargs):
            updates.append(image)

        def composite(self, image, _points):
            return image, "pasted" if updates else "none"

    comp = Compositor()
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
    dlg._live_neural_meta = {"source_seq": 11}
    dlg._live_swap_fresh = True
    generation = dlg._live_swap_gen

    output, first = dlg._compose_live_frame(comp, generation, frame, None, None, False, 10)
    assert not output[2] and updates == [] and dlg._live_swap_fresh
    assert "seq_gap" not in first
    output, aligned = dlg._compose_live_frame(comp, generation, frame, None, None, False, 11)
    assert output[2] and len(updates) == 1 and aligned["seq_gap"] == 0

    dlg._live_neural_meta = {"source_seq": 13}
    dlg._live_swap_fresh = True
    output, reused = dlg._compose_live_frame(comp, generation, frame, None, None, False, 12)
    assert output[2] and len(updates) == 1 and reused["seq_gap"] == 1
    dlg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_startup_skips_late_untracked_texture_after_mesh_arrives(qtbot, services, monkeypatch, enabled):
    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", str(int(enabled)))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)
    applied = []

    class Compositor:
        def update(self, *_args, **_kw):
            applied.append(dlg._live_neural_meta["source_seq"])

        def composite(self, image, _points, **_kw):
            return image, "pasted" if applied else "none"

    comp = Compositor()
    dlg._live_mesh_requested = True
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
    dlg._live_neural_meta = {"source_seq": 73}
    dlg._live_swap_fresh = True

    def render(seq):
        return dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, None, mesh, True, seq, (0, 0, 1), depth,
        )

    # Replay camera 85 with the late startup texture, then a detector gap.
    shown, info = render(85)
    assert shown[2] is (not enabled)
    if enabled:
        assert info["reason"] == "stale_startup" and info["seq_gap"] == 12
        assert shown[0] is frame and not applied
        assert not dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, None, None, False, 86,
        )[0][2]
    dlg._live_neural_meta = {"source_seq": 94, "mesh_depth": depth, "mesh_landmarks": mesh}
    dlg._live_swap_fresh = True
    assert render(98)[0][2] and applied[-1] == 94
    dlg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_untracked_texture_expires_on_mesh_recovery(qtbot, services, monkeypatch, enabled):
    import time

    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", str(int(enabled)))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_mesh_requested = True
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)

    class Compositor:
        def update(self, *_args, **_kw):
            pass

        def composite(self, image, _points, **_kw):
            return image.copy(), "pasted"

    comp = Compositor()
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
    dlg._live_neural_meta = {"source_seq": 187, "inference_finished_at": time.perf_counter()}
    dlg._live_swap_fresh = True

    def render(seq, current=True):
        return dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, None, mesh if current else None, current,
            seq, (0, 0, 1) if current else None, depth if current else None,
        )

    assert render(191, False)[0][2]
    assert render(194)[0][2]  # a brief interruption is safe
    shown, info = render(208)
    assert shown[2] is (not enabled)
    if enabled:
        assert shown[0] is frame and info["seq_gap"] == 21
        assert not render(209, False)[0][2]
    dlg._live_neural_meta = {"source_seq": 210, "mesh_landmarks": mesh, "mesh_depth": depth,
                             "inference_finished_at": time.perf_counter()}
    dlg._live_swap_fresh = True
    assert render(214)[0][2]
    dlg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_extreme_missing_mesh_does_not_warp_old_face(qtbot, services, monkeypatch, enabled):
    import time

    monkeypatch.setenv("IMAGEGUARD_LIVE_EXTREME_TURN", str(int(enabled)))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_mesh_requested = True
    frame = np.zeros((360, 360, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)
    points = np.float32([[63, 178], [118, 173], [34, 235], [50, 259], [107, 260]])

    class Compositor:
        def update(self, *_args, **_kw):
            pass

        def composite(self, image, _points, **_kw):
            return image + 1, "pasted"

    comp = Compositor()
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = points.copy()
    dlg._live_neural_meta = {
        "source_seq": 173, "inference_finished_at": time.perf_counter(),
        "mesh_landmarks": mesh, "mesh_depth": depth,
    }
    dlg._live_swap_fresh = True

    def render(seq, nose_x, current=False):
        points[2, 0] = nose_x
        return dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, (None, 0.99, points),
            mesh if current else None, current, seq,
            (0, 0, 1) if current else None, depth if current else None,
        )

    assert render(175, 90, True)[0][2]
    assert render(176, 90)[0][2]
    assert render(177, 62)[0][2]
    for seq, nose_x in [(178, 34), (179, 149)]:
        shown, info = render(seq, nose_x)
        assert shown[2] is (not enabled)
        if enabled:
            assert shown[0] is frame and info["reason"] == "extreme_untracked_turn"
    assert render(180, 34, True)[0][2]
    dlg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_untracked_texture_cannot_restart_over_obscured_glasses(qtbot, services, monkeypatch, enabled):
    import time

    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", str(int(enabled)))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_mesh_requested = True
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)

    class Compositor:
        def update(self, *_args, **_kw):
            pass

        def composite(self, image, _points, **kw):
            self.last_decision = {"camera_lenses": kw.get("mesh_current", False)}
            return image.copy(), "pasted"

    comp = Compositor()

    def render(seq, source=None, tracked=False):
        if source is not None:
            dlg._live_neural_result = frame
            dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
            dlg._live_neural_meta = {"source_seq": source, "inference_finished_at": time.perf_counter()}
            if tracked:
                dlg._live_neural_meta.update(mesh_landmarks=mesh, mesh_depth=depth)
            dlg._live_swap_fresh = True
        return dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, None, mesh if tracked else None, tracked,
            seq, (0, 0, 1) if tracked else None, depth if tracked else None,
        )

    assert render(446, 443, True)[0][2]
    assert render(452, 447)[0][2]
    shown, info = render(470, 466)
    assert shown[2] is (not enabled)
    if enabled:
        assert shown[0] is frame and info["reason"] == "lost_lenses"
    # Geometry returns before the model finishes. Neither the already
    # applied crop nor a late result from under the obstruction is usable.
    assert render(471, tracked=True)[0][2] is (not enabled)
    assert render(472, 469, True)[0][2] is (not enabled)
    assert render(473, 470, True)[0][2]
    assert render(500, 496)[0][2] is (not enabled)
    assert render(758, 753)[0][2] is (not enabled)
    assert render(761, 757, True)[0][2]
    dlg._det_worker_stats = {"mesh_failed": True}
    assert render(780, 777)[0][2]
    dlg._det_worker_stats = {}
    dlg._reset_live_swap()
    assert render(800, 797)[0][2]
    dlg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_detector_lag_corrected_mesh_does_not_false_hold_glasses(
    qtbot, services, monkeypatch, enabled
):
    """Detector trễ >7 khung nhưng mesh hiệu chỉnh vẫn còn: không được hold lost_lenses."""
    import time

    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", str(int(enabled)))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_mesh_requested = True
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)

    class Compositor:
        def update(self, *_args, **_kw):
            pass

        def composite(self, image, _points, **_kw):
            self.last_decision = {"camera_lenses": True}
            return image.copy(), "pasted"

    comp = Compositor()

    def render(seq, source=None, tracked=False, stale_mesh=False):
        if source is not None:
            dlg._live_neural_result = frame
            dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
            dlg._live_neural_meta = {
                "source_seq": source,
                "inference_finished_at": time.perf_counter(),
            }
            if tracked or stale_mesh:
                dlg._live_neural_meta.update(mesh_landmarks=mesh, mesh_depth=depth)
            dlg._live_swap_fresh = True
        has_mesh = tracked or stale_mesh
        return dlg._compose_live_frame(
            comp, dlg._live_swap_gen, frame, None,
            mesh if has_mesh else None, tracked, seq,
            (0, 0, 1) if tracked else None, depth if has_mesh else None,
        )

    assert render(446, 443, True)[0][2]
    # Mesh_current=False do detector trễ nhưng mesh hiệu chỉnh vẫn hiện diện.
    for seq in (452, 458, 464, 470, 476, 482):
        shown, info = render(seq, seq - 2, stale_mesh=True)
        assert shown[2] is True, info
        assert info.get("reason") != "lost_lenses"
    # Mất mesh thật (obstruction) vẫn phải hold như cũ.
    shown, info = render(490, 488)
    assert shown[2] is (not enabled)
    if enabled:
        assert info["reason"] == "lost_lenses"
    dlg.close()


@pytest.mark.parametrize("hand_covering", [False, True])
def test_hand_over_face_keeps_compositing_instead_of_raw_hold(
    qtbot, services, monkeypatch, hand_covering
):
    """Tay che kính/mặt: bypass hold raw (lost_lenses/stale_profile), vẫn composite
    với 5 điểm để preserve_hand phủ bàn tay thật lên trên."""
    import time

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_mesh_requested = True
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)

    class Compositor:
        def update(self, *_args, **_kw):
            pass

        def composite(self, image, _points, **kw):
            self.last_decision = {"camera_lenses": kw.get("mesh_current", False)}
            return image.copy(), "pasted"

    comp = Compositor()
    gen = dlg._live_swap_gen
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
    dlg._live_neural_meta = {
        "source_seq": 443,
        "inference_finished_at": time.perf_counter(),
        "mesh_landmarks": mesh,
        "mesh_depth": depth,
    }
    dlg._live_swap_fresh = True
    pts = np.zeros((5, 2), np.float32)
    assert dlg._compose_live_frame(
        comp, gen, frame, ((0, 0, 10, 10), 1.0, pts), mesh, True, 446,
        (0, 0, 1), depth,
    )[0][2]
    assert dlg._last_lens_mesh == (gen, 446)
    shown, info = dlg._compose_live_frame(
        comp, gen, frame, ((0, 0, 10, 10), 1.0, pts), None, False, 480,
        None, None, hand_covering,
    )
    if hand_covering:
        assert shown[2] is True, info
        assert info.get("reason") != "lost_lenses"
        assert info.get("reason") != "stale_profile"
    else:
        assert shown[2] is False and info["reason"] == "lost_lenses"
    dlg.close()


def test_preview_done_after_error_is_discarded(qtbot, services, monkeypatch):
    import threading

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((32, 40, 3), np.uint8)
    gen = dlg._live_swap_gen
    presented, errors = [], []
    monkeypatch.setattr(
        dlg, "_present_live_frame",
        lambda raw, output, started, preview=None: presented.append((output, preview)),
    )
    monkeypatch.setattr(dlg, "_show_error", lambda msg: errors.append(msg))
    started, release = threading.Event(), threading.Event()
    original_build = LiveDemoStudioDialog._build_live_preview

    def blocked_build(*args, **kwargs):
        started.set()
        release.wait(5)
        return original_build(*args, **kwargs)

    monkeypatch.setattr(LiveDemoStudioDialog, "_build_live_preview", staticmethod(blocked_build))
    res = live._LiveRenderResult(
        raw=frame,
        output=(np.full_like(frame, 200), "", True),
        decision={},
        started_at=0.0,
        swap_ms=1.0,
    )
    try:
        dlg._live_render_job = (object(), gen, frame, 0.0)
        dlg._on_live_render_done("live-render", res, "")
        qtbot.waitUntil(started.is_set, timeout=3000)
        # Lỗi render B đến khi preview A còn đang chạy.
        dlg._live_render_job = (object(), gen, frame, 0.0)
        dlg._on_live_render_done("live-render", None, "Loi render B")
        assert errors == ["Loi render B"]
        assert presented and presented[-1][0][1] == "Loi render B"
        assert presented[-1][0][2] is False
        n_presented = len(presented)
        release.set()
        qtbot.waitUntil(lambda: dlg._live_preview_job is None, timeout=3000)
        qtbot.wait(50)
        assert len(presented) == n_presented
        assert dlg._live_swap_ready is False
        assert dlg._live_preview_pending is None
    finally:
        release.set()
        dlg.close()


@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled"])
def test_studio_worker_releases_completed_frame_even_if_pool_keeps_wrapper(qtbot, outcome):
    import gc
    import weakref

    from imageguard.ui.widgets.live_demo_dialog import _StudioWorker

    completed = []

    def make_worker():
        frame = np.zeros((32, 40, 3), np.uint8)

        def render(_progress, _cancel):
            if outcome == "failure":
                raise ValueError("invalid frame")
            return frame.shape

        return weakref.ref(frame), _StudioWorker("live-render", render)

    ref, worker = make_worker()
    worker.signals.completed.connect(lambda *args: completed.append(args))
    if outcome == "cancelled":
        worker.cancelled.set()
    assert ref() is not None
    worker.run()
    gc.collect()
    assert ref() is None
    (op, value, error), = completed
    assert op == "live-render"
    assert value == ((32, 40, 3) if outcome == "success" else None)
    assert bool(error) == (outcome == "failure")


def test_reset_keeps_preview_worker_reference_until_completion(
    qtbot, services, monkeypatch,
):
    import gc
    import threading

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((32, 40, 3), np.uint8)
    presented = []
    monkeypatch.setattr(
        dlg, "_present_live_frame", lambda *_args, **_kw: presented.append(True)
    )
    started, release = threading.Event(), threading.Event()
    original_build = LiveDemoStudioDialog._build_live_preview

    def blocked_build(*args, **kwargs):
        started.set()
        release.wait(5)
        return original_build(*args, **kwargs)

    monkeypatch.setattr(LiveDemoStudioDialog, "_build_live_preview", staticmethod(blocked_build))
    res = live._LiveRenderResult(
        raw=frame,
        output=(np.full_like(frame, 200), "", True),
        decision={},
        started_at=0.0,
        swap_ms=1.0,
    )
    meta = {
        "bounds": None, "tag": "", "face": None, "fps": 0.0,
        "refresh_telemetry": False, "last_telemetry": (0.0, 0.0, 0.0, ""),
    }
    try:
        dlg._start_live_preview_job(res, meta)
        qtbot.waitUntil(started.is_set, timeout=3000)
        worker_ref = dlg._live_preview_job
        assert worker_ref is not None
        dlg._reset_live_swap()
        gc.collect()
        # Vẫn giữ tham chiếu job tới khi completion chạy (không xoá sớm trong reset).
        assert dlg._live_preview_job is worker_ref
        assert worker_ref[0].cancelled.is_set()
        release.set()
        qtbot.waitUntil(lambda: dlg._live_preview_job is None, timeout=3000)
        qtbot.wait(30)
        assert presented == []
    finally:
        release.set()
        dlg.close()


@pytest.mark.parametrize(
    ("held", "source", "age", "accepted"),
    [(True, 16, 0.3301, False), (True, 16, 0.250, False),
     (True, 16, 0.249, True), (True, 30, 0.3301, True), (False, 16, 0.3301, True)],
)
def test_profile_recovery_rejects_expired_pending_result(
    qtbot, services, monkeypatch, held, source, age, accepted,
):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setattr(studio, "time", SimpleNamespace(perf_counter=lambda: 100.0))
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    depth = np.ones(478, np.float32)
    comp = Mock(last_decision={})
    comp.composite.return_value = (frame.copy(), "pasted")
    gen = dlg._live_swap_gen
    dlg._live_mesh_requested = True
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.ones((5, 2), np.float32)

    def receive(seq, elapsed):
        dlg._live_neural_meta = {
            "source_seq": seq, "inference_finished_at": 100.0 - elapsed,
            "mesh_landmarks": mesh, "mesh_depth": depth,
        }
        dlg._live_swap_fresh = True

    def render(seq, tracked=True):
        return dlg._compose_live_frame(
            comp, gen, frame, None, mesh if tracked else None, tracked, seq,
            (0.0, 0.0, 1.0) if tracked else None, depth if tracked else None,
        )

    receive(3, 0.2)
    assert render(11)[0][2]
    if held:
        assert not render(14, False)[0][2]
        assert dlg._profile_hold == (gen, 14)
    comp.reset_mock()
    receive(source, age)
    shown, info = render(37)
    assert shown[2] is accepted
    assert not dlg._live_swap_fresh
    if not accepted:
        comp.update.assert_not_called()
        comp.composite.assert_not_called()
        assert shown[0] is frame and info["reason"] == "stale_profile"
        assert dlg._profile_hold == (gen, 14) and dlg._live_comp_texture[1] == 3
        receive(36, 0.01)
        assert render(38)[0][2]
        assert dlg._live_comp_texture[1] == 36
    assert dlg._profile_hold is None
    comp.update.assert_called_once()
    comp.composite.assert_called_once()
    dlg.close()


@pytest.mark.parametrize("enabled", [True, False])
def test_live_stale_profile_waits_for_applicable_texture(qtbot, services, monkeypatch, enabled):
    import time
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.setenv("IMAGEGUARD_LIVE_PROFILE_GUARD", str(int(enabled)))
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((120, 160, 3), np.uint8)
    mesh = np.ones((478, 2), np.float32)
    calls = []

    class Compositor:
        def update(self, *_args, **_kw):
            pass

        def composite(self, image, _points, **_kw):
            calls.append(1)
            return image + 1, "pasted"

    comp = Compositor()
    gen = dlg._live_swap_gen
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.ones((5, 2), np.float32)
    clock = [100.0]
    monkeypatch.setattr(studio, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def receive(seq):
        dlg._live_neural_meta = {"source_seq": seq, "inference_finished_at": clock[0]}
        dlg._live_swap_fresh = True

    def render(seq, degrees, current=True):
        angle = np.radians(degrees)
        view = (np.sin(angle), 0.0, np.cos(angle))
        return dlg._compose_live_frame(comp, gen, frame, None, mesh, current, seq, view)

    receive(10)
    assert render(10, 0)[0][2]
    clock[0] += 0.15
    assert render(14, 60)[0][2]
    clock[0] += 0.20
    assert render(20, 35)[0][2]
    assert render(21, 60, False)[0][2]
    output, info = render(22, -55)
    assert output[2] is (not enabled)
    if enabled:
        assert output[0] is frame and output[1]
        assert info["compositor_state"] == "held" and info["reason"] == "stale_profile"
        assert info["seq_gap"] == 12
    # A worker can finish after the hold using a pre-turn camera frame.
    receive(11)
    assert render(23, -55)[0][2] is (not enabled)
    receive(25)
    assert render(24, 0)[0][2] is (not enabled)
    assert dlg._live_swap_fresh
    assert render(25, 0)[0][2]
    assert len(calls) == (5 if enabled else 8)
    # Measured camera sequence. A late 3D crop cannot be trusted after
    # losing the current mesh, even if inference has only just finished.
    receive(65)
    dlg._live_neural_meta.update(
        mesh_depth=np.zeros(len(mesh), np.float32), mesh_view=(0.0, 0.0, 1.0)
    )
    assert render(68, 0, False)[0][2]
    clock[0] += 0.235
    assert render(74, 0, False)[0][2] is (not enabled)
    clock[0] += 0.445
    assert render(87, 0, False)[0][2] is (not enabled)
    # A fresh result captured after the hold can be used immediately.
    receive(95)
    assert render(99, 16)[0][2]
    monkeypatch.setattr(studio, "time", time)
    dlg.close()


@pytest.fixture
def local_live_models(monkeypatch):
    from imageguard.evaluation import face_mesh
    from imageguard.evaluation.live_swap_process import _LiveModels

    monkeypatch.setattr(face_mesh, "FaceMeshTracker", lambda *, still: None)
    models = _LiveModels()
    yield models
    models.close()


@pytest.mark.parametrize("mode", ["cold", "idle", "other", "restore", "cpu", "off", "error"])
def test_kernel_prefetch_only_overlaps_cold_cuda_tracker(
    monkeypatch, tmp_path, local_live_models, mode,
):
    import threading
    from types import SimpleNamespace

    from imageguard.evaluation import face_mesh, neural_swap, realtime_swap

    models = local_live_models
    starts = []
    entered, tracking = threading.Event(), threading.Event()
    tracker = object()
    owner = threading.current_thread()
    overlap = mode in ("cold", "error")
    provider = "CPUExecutionProvider" if mode == "cpu" else "CUDAExecutionProvider"

    def prime(session, latent, frame):
        starts.append((threading.current_thread(), session, latent.copy(), frame.copy()))
        entered.set()
        if overlap:
            tracking.wait(2)
        if mode == "error":
            raise RuntimeError("optional warmup failure")

    def track(*, still):
        if overlap:
            entered.wait(2)
        if still and threading.current_thread() is owner and entered.is_set():
            tracking.set()
        return tracker

    monkeypatch.setenv("IMAGEGUARD_LIVE_KERNEL_PREFETCH", "0" if mode == "off" else "1")
    monkeypatch.setattr(neural_swap, "active_session_providers", lambda: {"hyperswap": [provider]})
    monkeypatch.setattr(neural_swap, "_hyper_session", lambda: "session")
    monkeypatch.setattr(neural_swap, "_run_hyperswap", prime)
    monkeypatch.setattr(neural_swap, "NeuralFaceSwapper", lambda **kw: None)
    monkeypatch.setattr(face_mesh, "FaceMeshTracker", track)
    monkeypatch.setattr(realtime_swap, "RealtimeFaceSwapper", lambda *a, **kw: SimpleNamespace())
    if mode == "idle":
        models.warmup_hyperswap()
        assert len(starts) == 1
        starts.clear()
    for n in range(2):
        path = tmp_path / f"{n}.png"
        assert cv2.imwrite(str(path), np.full((16, 16, 3), 55, np.uint8))
        model = "inswapper" if mode == "other" else "hyperswap"
        models.prepare_realtime(path, model, mode == "restore", n)
        assert models._fast._generated_mesh is tracker
        if overlap:
            assert tracking.is_set() and len(starts) == 1
            worker, session, latent, frame = starts[0]
            assert worker is not owner and not worker.is_alive()
            assert session == "session" and frame.shape == (256, 256, 3) and not frame.any()
            assert latent[0] == 1 and np.count_nonzero(latent) == 1
        else:
            assert not starts


def test_model_process_compacts_only_a_complete_crop_reply(monkeypatch) -> None:
    import pickle

    from imageguard.evaluation.live_swap_process import _LiveModels
    from imageguard.evaluation.tracker_compositor import FaceTrackerCompositor

    frame = np.zeros((720, 1280, 3), np.uint8)
    full_mask = np.ones(frame.shape[:2], np.float32)
    crop = np.full((64, 64, 3), 34, np.uint8)
    crop_mask = np.ones(crop.shape[:2], np.float32)
    matrix = np.eye(2, 3, dtype=np.float32)
    metadata = {"maskf": full_mask, "face_crop": crop, "crop_mat": matrix,
                "crop_mask": crop_mask, "crop_only": True}

    class Model:
        def swap(self, _frame, **_kwargs):
            return crop, metadata

    monkeypatch.setenv("IMAGEGUARD_LIVE_COMPACT_CROP", "0")
    unmodified = _LiveModels()
    unmodified._fast = Model()
    monkeypatch.delenv("IMAGEGUARD_LIVE_COMPACT_CROP")
    compact = _LiveModels()
    compact._fast = Model()
    _, normal = unmodified.swap_realtime(frame, True, None, None)
    result, minimized = compact.swap_realtime(frame, True, None, None)
    assert result is crop and normal["maskf"] is full_mask
    assert minimized["face_crop"] is crop and minimized["crop_mask"] is crop_mask
    assert minimized["maskf"] is None
    assert metadata["maskf"] is full_mask
    normal_bytes = len(pickle.dumps((True, (result, normal)), protocol=pickle.HIGHEST_PROTOCOL))
    crop_bytes = len(pickle.dumps((True, (result, minimized)), protocol=pickle.HIGHEST_PROTOCOL))
    assert normal_bytes - crop_bytes >= full_mask.nbytes

    landmarks = np.float32([[18, 20], [45, 20], [32, 33], [24, 46], [40, 46]])
    composed = []
    for response in (normal, minimized):
        comp = FaceTrackerCompositor(fade_seconds=0.0)
        comp.update(
            result, landmarks, mask=response["maskf"], face_crop=response["face_crop"],
            crop_mat=response["crop_mat"], crop_mask=response["crop_mask"],
        )
        output, state = comp.composite(frame, landmarks)
        assert state == "pasted"
        composed.append(output)
    np.testing.assert_array_equal(*composed)

    metadata["crop_mat"] = None
    _, incomplete = compact.swap_realtime(frame, True, None, None)
    assert incomplete["maskf"] is full_mask

    metadata["crop_mat"] = matrix
    metadata.pop("crop_only")
    _, legacy = compact.swap_realtime(frame, True, None, None)
    assert legacy["maskf"] is full_mask


def test_live_realtime_swapper_uses_quality_chain(
    qtbot, services, monkeypatch, tmp_path, local_live_models,
) -> None:
    """Luồng live phải bật XSeg + Laplacian + GFPGAN theo nhịp; cache key theo restore."""
    import imageguard.evaluation.realtime_swap as rt_mod

    created: list[dict] = []

    class _FakeRT:
        def __init__(self, bgr, **kwargs) -> None:
            created.append(kwargs)

        def close(self) -> None:
            pass

    monkeypatch.setattr(rt_mod, "RealtimeFaceSwapper", _FakeRT)
    monkeypatch.setattr(
        "imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None
    )
    donor = tmp_path / "donor.png"
    cv2.imwrite(str(donor), np.full((64, 64, 3), 200, np.uint8))

    analysis, _history = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    monkeypatch.setattr(
        dlg._live_model_process, "prepare_realtime",
        lambda path, model, restore, _gen: local_live_models.prepare_realtime(path, model, restore),
    )
    try:
        assert dlg.chk_live_restore.isChecked() in (True, False)  # không crash
        dlg.chk_live_restore.setChecked(True)
        dlg._get_realtime_swapper(donor)
        rt1 = local_live_models._fast
        assert created[-1]["use_xseg"] is True
        assert created[-1]["use_laplacian"] is True
        assert created[-1]["restore"] is True
        assert created[-1]["restore_every"] == 3
        dlg._get_realtime_swapper(donor)
        assert rt1 is local_live_models._fast
        assert len(created) == 1

        dlg.chk_live_restore.setChecked(False)
        dlg._get_realtime_swapper(donor)
        rt2 = local_live_models._fast
        assert created[-1]["restore"] is False
        assert rt2 is not rt1  # đổi cờ restore -> cache key khác
        assert len(created) == 2
        assert created[-1]["max_reproj_px"] >= 5.0
    finally:
        dlg.close()


def test_realtime_generation_resets_cached_history_only_on_reentry(
    monkeypatch, tmp_path, local_live_models,
) -> None:
    from imageguard.evaluation import realtime_swap
    from imageguard.evaluation.live_swap_process import LiveSwapProcess

    class CachedModel:
        def __init__(self, bgr, **kwargs):
            self.resets = 0

        def reset(self):
            self.resets += 1

        def close(self):
            pass

    monkeypatch.setattr(realtime_swap, "RealtimeFaceSwapper", CachedModel)
    client = LiveSwapProcess()
    monkeypatch.setattr(
        client, "_call", lambda method, *args: getattr(local_live_models, method)(*args),
    )
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for path in (a, b):
        assert cv2.imwrite(str(path), np.zeros((64, 64, 3), np.uint8))

    def prepare(path, generation):
        client.prepare_realtime(path, "hyperswap", False, generation)
        return local_live_models._fast

    warm = prepare(a, 1)
    assert prepare(a, 1) is warm
    assert warm.resets == 0
    # Off/on with the same donor must discard the old mask and pose once.
    assert prepare(a, 2) is warm
    assert prepare(a, 2) is warm
    assert warm.resets == 1
    assert prepare(b, 3) is not warm
    assert prepare(a, 4) is warm
    assert warm.resets == 2


def test_live_donor_overwrite_same_path_invalidates_cache(
    monkeypatch, tmp_path, local_live_models,
) -> None:
    """Regression phase 2.5 (plan 261210): ghi đè donor cùng path phải tạo swapper
    mới — cache key có mtime+size, không được dùng embedding donor cũ."""
    import imageguard.evaluation.realtime_swap as rt_mod

    created: list[dict] = []

    class _FakeRT:
        def __init__(self, bgr, **kwargs) -> None:
            created.append(kwargs)
            self.bgr_bytes = int(bgr[0, 0, 0])

        def close(self) -> None:
            pass

    monkeypatch.setattr(rt_mod, "RealtimeFaceSwapper", _FakeRT)
    donor = tmp_path / "donor.png"
    cv2.imwrite(str(donor), np.full((64, 64, 3), 100, np.uint8))

    local_live_models.prepare_realtime(donor, "hyperswap", False)
    rt1 = local_live_models._fast
    local_live_models.prepare_realtime(donor, "hyperswap", False)
    assert local_live_models._fast is rt1
    assert len(created) == 1

    cv2.imwrite(str(donor), np.full((96, 96, 3), 200, np.uint8))
    local_live_models.prepare_realtime(donor, "hyperswap", False)
    assert local_live_models._fast is not rt1
    assert local_live_models._fast.bgr_bytes == 200
    assert len(created) == 2


def test_live_rt_swappers_eviction_closes_oldest(
    monkeypatch, tmp_path, local_live_models,
) -> None:
    """Regression phase 2.5: đổi donor nhiều lần không tích lũy vô hạn — evict + close."""
    import imageguard.evaluation.realtime_swap as rt_mod

    closed: list[int] = []

    class _FakeRT:
        def __init__(self, bgr, **kwargs) -> None:
            self.luma = int(bgr[0, 0, 0])

        def close(self) -> None:
            closed.append(self.luma)

    monkeypatch.setattr(rt_mod, "RealtimeFaceSwapper", _FakeRT)
    for i in range(6):
        donor = tmp_path / f"donor_{i}.png"
        cv2.imwrite(str(donor), np.full((64, 64, 3), 40 + i * 30, np.uint8))
        local_live_models.prepare_realtime(donor, "hyperswap", False)
    assert len(local_live_models._fast_cache) == 4
    assert closed == [40, 70]


@pytest.mark.parametrize("height,width", [(240, 320), (48, 48)])
def test_live_meet_camera_waiting_frame_no_raw_leak(
    qtbot, services, monkeypatch, tmp_path, height, width
) -> None:
    """Khi camera live đang chạy mà swap chưa xong frame đầu, Meet chỉ nhận khung chờ."""
    from imageguard.evaluation import virtual_camera as vc

    sent_frames: list[np.ndarray] = []

    class _FakeVCam:
        def __init__(self, width, height, fps, **_kw) -> None:
            self.width, self.height, self.fps = width, height, fps
            self.device = "Fake VCam"
            self.backend = "mock"

        def send(self, frame, *, pace=False) -> None:
            sent_frames.append(frame.copy())

        def close(self) -> None:
            pass

    monkeypatch.setattr(vc, "VirtualCameraSender", _FakeVCam)
    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_virtual_cam.setChecked(True)
        dlg._live_running.set()
        dlg._live_swap_ready = False
        raw_bright = np.full((height, width, 3), 210, dtype=np.uint8)
        dlg._send_virtual_camera(raw_bright)
        qtbot.waitUntil(lambda: len(sent_frames) == 1)
        dlg._poll_virtual_camera()
        assert len(sent_frames) == 1
        # Khung chờ tối (không lộ mặt thật sáng 210)
        assert sent_frames[0].shape == raw_bright.shape
        assert float(sent_frames[0].mean()) < 40.0
        assert dlg._last_vcam_frame is None

        dlg._live_swap_ready = True
        dlg._send_virtual_camera(raw_bright)

        def received_ready_frame() -> bool:
            dlg._poll_virtual_camera()
            return dlg._last_vcam_frame is not None

        qtbot.waitUntil(received_ready_frame)
        assert len(sent_frames) == 2
        assert float(sent_frames[1].mean()) > 180.0
        assert dlg._last_vcam_frame is not None
    finally:
        dlg.close()


def test_live_preview_consumes_each_camera_frame_once(qtbot, services) -> None:
    import threading

    from PySide6.QtCore import Qt

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    assert dlg._live_timer.interval() <= 1000 / 30
    assert dlg._live_timer.timerType() == Qt.TimerType.PreciseTimer
    dlg._cam_reader_thread = threading.Thread()
    dlg._cam_latest_frame = np.full((120, 160, 3), 100, np.uint8)
    dlg._cam_frame_seq = 1

    dlg._on_live_tick()
    dlg._on_live_tick()
    assert dlg._live_tick_count == 1

    dlg._cam_frame_seq += 1
    dlg._on_live_tick()
    assert dlg._live_tick_count == 2


def test_live_mesh_freshness_by_seq_not_object_identity(qtbot, services, monkeypatch) -> None:
    """Regression 3.2 (plan 261210): mesh của đúng seq hiện tại phải là exact
    NGAY CẢ KHI object frame khác instance (copy/resize trong pipeline); ngược lại
    mesh seq cũ không bao giờ được coi là exact dù object trùng."""
    import threading

    monkeypatch.setattr(
        "imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None
    )
    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_live_fast.setChecked(True)
        dlg.chk_hud.setChecked(False)
        idx = dlg.cmb_burst_engine.findData("neural_hyperswap")
        assert idx >= 0
        dlg.cmb_burst_engine.setCurrentIndex(idx)
        dlg._cam_reader_thread = threading.Thread()
        frame = np.full((120, 160, 3), 100, np.uint8)
        dlg._cam_latest_frame = frame
        dlg._cam_frame_seq = 10

        seen: list[tuple[bool, object]] = []
        monkeypatch.setattr(
            dlg,
            "_apply_live_swap",
            lambda _f, det=None, mesh=None, mesh_current=False, **_kw: (
                seen.append((mesh_current, mesh)),
                (_f, "", True),
            )[1],
        )

        mesh = np.zeros((478, 2), np.float32)
        det = ((40, 30, 60, 60), 1.0, np.zeros((5, 2), np.float32))
        # Observation seq khớp 10 nhưng frame object là COPY khác instance —
        # object-identity freshness sẽ nói sai (not current); seq-based phải nói exact.
        frame_copy = frame.copy()
        assert frame_copy is not frame
        dlg._det_latest = (10, frame_copy, det)
        dlg._live_mesh_latest = (10, frame_copy, mesh)
        dlg._on_live_tick()
        assert seen, "tick đầu tiên phải render"
        assert seen[-1][0] is True, (
            "mesh cùng seq nhưng khác object bị coi là stale — freshness vẫn dựa object identity"
        )
        assert seen[-1][1] is mesh
    finally:
        dlg.close()


def test_live_correction_failure_fails_closed_no_stale_landmarks(
    qtbot, services, monkeypatch
) -> None:
    """Regression H2 (plan 261210): correction không tin được (None) thì compositor
    nhận det=None — KHÔNG được render với mốc cũ không bù như hành vi trước."""
    from imageguard.evaluation import tracker_compositor as tracker

    monkeypatch.setattr(
        "imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None
    )
    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_hud.setChecked(False)
        dlg._live_swap_ready = True
        detected_frame = np.full((120, 160, 3), 60, np.uint8)
        latest_frame = np.full_like(detected_frame, 120)
        detection = ((40, 30, 60, 60), 0.95, np.zeros((5, 2)))
        dlg._det_latest = (1, detected_frame, detection)
        dlg._cam_frame_seq = 2
        dlg._cam_latest_frame = latest_frame

        observed: list[tuple[np.ndarray, object]] = []

        def apply_swap(frame, det=None, **_kwargs):
            observed.append((frame, det))
            return frame, "", True

        # Correction trả None = không tin được (quay quá nhanh/thiếu feature).
        monkeypatch.setattr(
            tracker, "correct_stale_pose_transform", lambda *a, **k: None
        )
        monkeypatch.setattr(dlg, "_apply_live_swap", apply_swap)
        dlg._on_live_tick()
        assert observed, "tick phải render"
        assert observed[-1][1] is None, (
            f"correction thất bại nhưng compositor vẫn nhận mốc cũ: {observed[-1][1]!r}"
        )
    finally:
        dlg.close()


@pytest.mark.parametrize("arrival", ["current", "failed_flow", "future", "retired", "no_mesh", "off"])
def test_live_mesh_arriving_during_pose_correction(qtbot, services, monkeypatch, arrival):
    """A complete same-capture publication supersedes a speculative correction."""
    from imageguard.evaluation import tracker_compositor as tracker

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    if arrival == "off":
        monkeypatch.setenv("IMAGEGUARD_LIVE_LATE_MESH", "0")
    else:
        monkeypatch.delenv("IMAGEGUARD_LIVE_LATE_MESH", raising=False)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    dlg._live_swap_ready = True
    previous = np.full((120, 160, 3), 60, np.uint8)
    current = np.full_like(previous, 110)
    old = ((40, 30, 60, 60), 0.95, np.zeros((5, 2), np.float32))
    fresh = ((42, 32, 60, 60), 0.99, np.full((5, 2), 7, np.float32))
    mesh = np.full((478, 2), 8, np.float32)
    depth = np.arange(478, dtype=np.float32)
    view = (0.1, 0.0, 0.99)
    dlg._det_latest = (1, previous, old)
    dlg._live_mesh_latest = (1, previous, np.zeros_like(mesh))
    dlg._live_processed_seq = 1
    dlg._cam_frame_seq = 2
    dlg._cam_latest_frame = current
    dlg._live_neural_result = previous
    submitted = []

    def correct(*_args):
        dlg._publish_live_detection(
            dlg._live_open_gen - int(arrival == "retired"),
            3 if arrival == "future" else 2,
            current, fresh, None if arrival == "no_mesh" else mesh,
            mesh_view=view, mesh_depth=depth,
        )
        if arrival == "failed_flow":
            return None
        return old[2], np.eye(2, 3, dtype=np.float32)

    monkeypatch.setattr(tracker, "correct_stale_pose_transform", correct)
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
    monkeypatch.setattr(dlg, "_submit_live_render", lambda *a, **kw: submitted.append((a, kw)))
    dlg._on_live_tick()
    assert len(submitted) == 1
    args, kw = submitted[0]
    assert args[1] is current and args[5] == 2
    if arrival in ("current", "failed_flow"):
        assert args[0] is not None and args[2] is fresh and args[3] is mesh and args[4]
        assert kw["mesh_view"] is view and kw["mesh_depth"] is depth
        assert dlg._live_face[1] is fresh[2]
        dlg._on_live_tick()
        assert len(submitted) == 1
    else:
        assert args[2] is not fresh and args[3] is not mesh and not args[4]
        assert kw["mesh_view"] is None and kw["mesh_depth"] is None
    dlg.close()


def test_live_preview_corrects_late_pose_without_waiting(qtbot, services, monkeypatch) -> None:
    from imageguard.evaluation import tracker_compositor as tracker

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_hud.setChecked(False)
    dlg._live_swap_ready = True
    detected_frame = np.full((120, 160, 3), 60, np.uint8)
    latest_frame = np.full_like(detected_frame, 120)
    detection = ((40, 30, 60, 60), 0.95, np.zeros((5, 2)))
    dlg._det_latest = (1, detected_frame, detection)
    dlg._cam_frame_seq = 2
    dlg._cam_latest_frame = latest_frame

    observed: list[tuple[np.ndarray, object]] = []

    def apply_swap(frame, det=None, **_kwargs):
        observed.append((frame, det))
        return frame, "", True

    def correct_pose(before, after, bbox, landmarks):
        assert before is detected_frame and after is latest_frame
        assert bbox == detection[0] and landmarks is detection[2]
        corrected = landmarks + [9, 3]
        mat = np.array([[1.0, 0.0, 9.0], [0.0, 1.0, 3.0]], dtype=np.float32)
        return corrected, mat

    monkeypatch.setattr(tracker, "correct_stale_pose_transform", correct_pose)
    monkeypatch.setattr(dlg, "_apply_live_swap", apply_swap)
    dlg._on_live_tick()
    assert dlg._live_processed_seq == 2
    assert observed[-1][0] is latest_frame
    assert observed[-1][1][0] == (49, 33, 60, 60)
    np.testing.assert_array_equal(observed[-1][1][2], np.tile([9, 3], (5, 1)))

    dlg._on_live_tick()
    assert len(observed) == 1


def test_live_tracking_loss_keeps_preview_moving_and_uses_vcam_waiting_frame(
    qtbot, services, monkeypatch, tmp_path
) -> None:
    import threading

    from imageguard.evaluation import virtual_camera as vc

    sent: list[np.ndarray] = []
    rendered: list[np.ndarray] = []

    class FakeCameraSender:
        width, height = 160, 120
        device, backend = "Virtual Camera", "fake"

        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def send(self, frame, *, pace) -> None:
            sent.append(frame)

        def close(self) -> None:
            pass

    monkeypatch.setattr(vc, "VirtualCameraSender", FakeCameraSender)
    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    donor = tmp_path / "donor.png"
    donor.write_bytes(cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tobytes())
    dlg.cmb_donor.addItem("Test", str(donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.chk_hud.setChecked(False)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_virtual_cam.setChecked(True)
    dlg._live_running.set()
    dlg._cam_reader_thread = threading.Thread()
    pasted = np.full((120, 160, 3), 155, np.uint8)
    # Count one send per tick. Driver refreshes are tested in test_latest_virtual_camera.
    dlg._vcam = vc.LatestVirtualCameraPublisher(standby=None)
    comp_results = iter([(pasted, "pasted"), (None, "held"), (pasted, "pasted")])

    class FakeCompositor:
        def composite(self, frame, _landmarks):
            output, state = next(comp_results)
            return frame if output is None else output, state

    monkeypatch.setattr(dlg, "_live_compositor", FakeCompositor)
    monkeypatch.setattr(dlg, "_schedule_live_neural_swap", lambda *args, **kwargs: None)

    def record_preview(_label, frame, *_args, **_kwargs) -> None:
        rendered.append(frame)

    monkeypatch.setattr(dlg, "_set_pixmap_fit", record_preview)
    dlg._live_swap_ready = True

    for count, (brightness, minimized) in enumerate(
        ((185, False), (210, False), (220, True)), start=1
    ):
        monkeypatch.setattr(dlg, "isMinimized", lambda value=minimized: value)
        dlg._cam_latest_frame = np.full((120, 160, 3), brightness, np.uint8)
        dlg._cam_frame_seq += 1
        dlg._on_live_tick()
        if brightness == 210:
            assert dlg._last_vcam_frame is None
            assert not dlg.btn_vcam_check.isEnabled()
        qtbot.waitUntil(lambda expected=count: len(sent) == expected)

    def received_ready_frame() -> bool:
        dlg._poll_virtual_camera()
        return dlg._last_vcam_frame is not None

    qtbot.waitUntil(received_ready_frame)

    assert [int(frame[0, 0, 0]) for frame in rendered] == [155, 210]
    assert sent[0] is pasted and sent[2] is pasted
    assert float(sent[1].mean()) < 40.0
    assert dlg._last_vcam_frame is not None
    assert dlg.btn_vcam_check.isEnabled()


def test_live_neural_worker_replaces_pending_frame_on_source_change(
    qtbot, services, monkeypatch, tmp_path
) -> None:
    from threading import Event

    started_first = Event()
    release_first = Event()
    started_latest = Event()
    release_latest = Event()
    calls: list[tuple[str, int]] = []

    class FakeSwapper:
        def __init__(self, donor: Path) -> None:
            self.donor = donor

        def swap(self, frame, *, crop_only, mesh_landmarks, face_detection):
            assert face_detection is not None
            frame_id = int(frame[0, 0, 0])
            calls.append((self.donor.name, frame_id))
            if frame_id == 1:
                started_first.set()
                release_first.wait(5.0)
            elif frame_id == 5:
                started_latest.set()
                release_latest.wait(5.0)
            return frame, {}

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    dlg._live_running.set()
    monkeypatch.setattr("imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None)
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda path, **_kw: FakeSwapper(path))
    old_donor, new_donor = tmp_path / "old.png", tmp_path / "new.png"
    old_donor.touch()
    new_donor.touch()

    def schedule(frame_id: int, donor: Path) -> None:
        _seed_test_foreground(dlg, np.full((4, 4, 3), frame_id, np.uint8), frame_id)
        dlg._schedule_live_neural_swap(donor)

    try:
        schedule(1, old_donor)
        assert started_first.wait(2.0)
        schedule(2, old_donor)
        dlg._reset_live_swap()
        schedule(3, new_donor)
        schedule(4, new_donor)
        # Camera capture can publish a newer frame without waiting for a UI tick.
        _seed_test_foreground(dlg, np.full((4, 4, 3), 5, np.uint8), 5)
        release_first.set()
        assert started_latest.wait(2.0)
        assert calls == [("old.png", 1), ("new.png", 5)]
        assert dlg._live_neural_result is None
        release_latest.set()
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert int(dlg._live_neural_result[0, 0, 0]) == 5
        dlg._schedule_live_neural_swap(new_donor)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert calls == [("old.png", 1), ("new.png", 5)]
    finally:
        release_first.set()
        release_latest.set()
        dlg.close()


def test_live_neural_worker_registers_yunet_anchor_semantics(
    qtbot, services, monkeypatch, tmp_path
) -> None:
    """Regression (plan 261210, root cause hình học live): anchor đăng ký texture
    cho compositor phải cùng semantics YuNet với landmarks tracking — KHÔNG được
    là mesh anchors. Mesh anchors lệch YuNet ~0.06 eye-span theo geometry không
    rigid (miệng 13-16px), khiến transform umeyama global méo hệ thống và khuếch
    đại lỗi 3-5x trong chuyển động quay đầu (probe_filter_lag: 0.04-0.09 vs
    0.0-0.035 ở control). Mesh vẫn được truyền riêng qua meta["mesh_landmarks"]
    cho interior refinement — chỉ anchor global phải YuNet.
    """
    from threading import Event

    import numpy as np

    done = Event()
    yunet_pts = np.array(
        [[50.0, 40.0], [90.0, 41.0], [70.0, 60.0], [55.0, 85.0], [85.0, 85.0]],
        dtype=np.float32,
    )

    class FakeSwapper:
        def swap(self, frame, *, crop_only, mesh_landmarks=None, face_detection=None):
            assert mesh_landmarks is not None  # fast mesh path phải hoạt động
            done.set()
            return frame, {
                "landmarks": yunet_pts.tolist(),
                "maskf": None,
            }

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    dlg._live_running.set()
    monkeypatch.setattr("imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None)
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda path, **_kw: FakeSwapper())
    donor = tmp_path / "d.png"
    donor.write_bytes(b"x")

    frame = np.zeros((120, 160, 3), np.uint8)
    dlg._cam_latest_frame = frame
    dlg._cam_frame_seq = 7
    mesh = np.zeros((478, 2), np.float32)
    depth = np.zeros(478, np.float32)
    det = ((30, 20, 80, 90), 1.0, yunet_pts.copy())
    dlg._live_mesh_latest = (7, frame, mesh)
    dlg._live_mesh_view = (0.0, 0.0, 1.0)
    dlg._live_mesh_depth = depth
    dlg._det_latest = (7, frame, det)
    try:
        dlg._schedule_live_neural_swap(donor)
        assert done.wait(3.0)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy, timeout=3000)
        pts = dlg._live_neural_prev_pts
        assert pts is not None
        # Contract: anchor đăng ký là YuNet landmarks của inference detection —
        # không phải mesh anchors (ở đây mesh toàn zero nên mesh_anchors khác hẳn).
        np.testing.assert_allclose(np.asarray(pts, dtype=np.float32), yunet_pts, atol=1e-4)
        # mesh vẫn phục vụ interior refinement qua meta.
        assert dlg._live_neural_meta.get("mesh_landmarks") is mesh
        assert dlg._live_neural_meta.get("mesh_view") == (0.0, 0.0, 1.0)
        assert dlg._live_neural_meta.get("mesh_depth") is depth
    finally:
        dlg.close()


@pytest.mark.parametrize("has_foreground", [True, False])
def test_live_inference_checks_the_newest_pose_after_model_prepares(
    qtbot, services, monkeypatch, tmp_path, has_foreground: bool,
) -> None:
    from threading import Event

    from imageguard.evaluation import neural_swap

    prepared = Event()
    finish_preparing = Event()
    consumed = []

    class FakeSwapper:
        def swap(self, frame, *, crop_only, mesh_landmarks, face_detection):
            consumed.append(frame)
            return frame, {"landmarks": face_detection[2].tolist()}

    def delayed_model(_source, **_kwargs):
        prepared.set()
        finish_preparing.wait(5.0)
        return FakeSwapper()

    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model=None: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setattr(dlg, "_get_realtime_swapper", delayed_model)
    dlg._live_running.set()
    donor = tmp_path / "donor.png"
    donor.touch()
    first = np.full((120, 160, 3), 90, dtype=np.uint8)
    latest = np.full_like(first, 140)
    try:
        _seed_test_foreground(dlg, first, 1)
        dlg._schedule_live_neural_swap(donor)
        qtbot.waitUntil(prepared.is_set)
        _seed_test_foreground(dlg, latest, 2)
        if not has_foreground:
            dlg._det_latest = (2, latest, None)
        finish_preparing.set()
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)

        if has_foreground:
            assert len(consumed) == 1 and consumed[0] is latest
            assert dlg._live_neural_meta["source_seq"] == 2
        else:
            assert not consumed
    finally:
        finish_preparing.set()
        dlg.close()


@pytest.mark.parametrize("seed_exact", [False, True])
def test_live_foreground_ignores_background_during_acquisition_and_recovery(
    qtbot, services, monkeypatch, tmp_path, seed_exact,
) -> None:
    from threading import Thread

    from imageguard.evaluation import neural_swap
    from imageguard.forensics.ml import face_detect

    front = ((37, 15, 61, 82), 1.0, np.float32([
        [52, 39], [82, 39], [68, 55], [57, 73], [78, 73],
    ]))
    behind = ((46, 32, 13, 15), 1.0, np.float32([
        [48, 37], [55, 37], [52, 40], [49, 44], [55, 44],
    ]))
    mesh = np.zeros((478, 2), np.float32)
    accepted_crops = []
    submitted = []

    class FakeMeshTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, frame, *, foreground=None):
            assert foreground == front[0]
            valid = frame[0, 0, 0] == 5 or (seed_exact and frame[0, 0, 0] == 2)
            return (front if valid else behind), mesh

        def close(self):
            pass

    class FakeSwapper:
        def swap(self, frame, *, crop_only, mesh_landmarks, face_detection):
            accepted_crops.append((int(frame[0, 0, 0]), mesh_landmarks is mesh, face_detection))
            return frame, {"landmarks": front[2].tolist()}

    other = ((125, 15, 66, 83), 1.0, behind[2] + np.float32((100, 0)))

    def yu_net(frame, _max_side):
        if frame[0, 0, 0] == 3:
            return [other, front]
        if frame[0, 0, 0] in (2, 5):
            return [front, behind]
        return [behind]

    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model=None: None)
    monkeypatch.setattr(face_detect, "detect_faces_details", yu_net)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_hud.setChecked(False)
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._mesh_prewarmed_video = FakeMeshTracker()
    donor = tmp_path / "donor.png"
    donor.touch()
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *_args, **_kwargs: FakeSwapper())
    monkeypatch.setattr(dlg, "_submit_live_render", lambda comp, *_args, **_kwargs: submitted.append(comp))

    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        for seq in range(1, 6):
            frame = np.full((120, 200, 3), seq, np.uint8)
            with dlg._cam_frame_lock:
                dlg._cam_latest_frame, dlg._cam_frame_seq = frame, seq
                dlg._cam_frame_cond.notify_all()
            qtbot.waitUntil(lambda expected=seq: dlg._det_latest is not None and dlg._det_latest[0] == expected)

            expected = None if seq in (1, 4) else front
            assert dlg._det_latest[2] is expected
            exact = seq == 5 or (seed_exact and seq == 2)
            assert (dlg._live_mesh_latest is not None) == exact
            assert (dlg._live_mesh_depth is not None) == exact
            if seq == 4:
                dlg._live_face = front[0], front[2]
                dlg._live_tick_count = 1
                dlg._live_timer.start(60_000)
                dlg._on_live_tick()
                assert submitted[-1] is None
                assert dlg._live_face is None
                dlg._live_timer.stop()
            dlg._schedule_live_neural_swap(donor)
            qtbot.waitUntil(lambda: not dlg._live_neural_busy)

        assert [(seq, exact) for seq, exact, _ in accepted_crops] == [(2, seed_exact), (3, False), (5, True)]
        assert all(det is front for _, _, det in accepted_crops)
    finally:
        dlg.close()
        worker.join(timeout=2.0)


@pytest.mark.parametrize("engine", ["neural_facedancer", "neural_hyperswap"])
def test_live_activation_checks_models_while_preview_responds(
    qtbot, services, monkeypatch, tmp_path, engine,
) -> None:
    import threading

    from PySide6.QtCore import Qt, QTimer

    from imageguard.evaluation import neural_swap

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    donor = tmp_path / "donor.png"
    assert cv2.imwrite(str(donor), np.zeros((32, 32, 3), np.uint8))
    dlg.cmb_donor.addItem("Test", str(donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.cmb_burst_engine.addItem("requested", engine)
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.count() - 1)
    dlg.chk_hud.setChecked(False)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frame = np.random.default_rng(7).integers(
        50, 180, size=(120, 160, 3), dtype=np.uint8,
    )
    _seed_test_foreground(dlg, frame, 1)
    gui_thread = threading.get_ident()
    started, release, completed = threading.Event(), threading.Event(), threading.Event()
    checks, ui_pulses = [], []

    def check_model(model):
        caller = threading.get_ident()
        checks.append((model, caller))
        started.set()
        if caller != gui_thread:
            release.wait(5)
        return "Test model unavailable"

    def use_classical(_path, *, label) -> None:
        completed.set()

    monkeypatch.setattr(neural_swap, "neural_swap_error", check_model)
    monkeypatch.setattr(dlg, "_get_prepared_donor", use_classical)
    try:
        qtbot.mouseClick(dlg.chk_live_swap, Qt.MouseButton.LeftButton)
        assert dlg.chk_live_swap.isChecked()
        # Toggling invalidates the old provider's anchors. The camera reader
        # and detector are simulated here, so publish a fresh detection too.
        assert dlg._det_latest is None
        _seed_test_foreground(dlg, frame.copy(), 2)
        dlg._on_live_tick()
        qtbot.waitUntil(started.is_set)
        assert len(checks) == 1
        assert checks[0][0] == ("facedancer" if engine == "neural_facedancer" else None)
        assert checks[0][1] != gui_thread

        QTimer.singleShot(0, lambda: ui_pulses.append(True))
        qtbot.waitUntil(lambda: ui_pulses == [True] and not dlg.lbl_live.pixmap().isNull())
        assert "Đang chuẩn bị mô hình" in dlg.lbl_warning.text()
        assert not dlg._live_swap_ready and not completed.is_set()

        release.set()
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert not completed.is_set()
        assert dlg._live_effective_engine != "poisson"
        assert "mô hình" in dlg._live_model_failure
        _seed_test_foreground(dlg, frame.copy(), 3)
        dlg._on_live_tick()
        qtbot.waitUntil(lambda: dlg._live_render_job is None and not dlg._live_neural_busy)
        assert len(checks) == 1
        assert not dlg._live_swap_ready and not completed.is_set()
    finally:
        release.set()
        dlg.close()


def test_live_activation_prepares_waiting_preview_off_gui(qtbot, services, monkeypatch) -> None:
    import threading

    from PySide6.QtCore import Qt, QTimer

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_hud.setChecked(True)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    dlg._cam_frame_seq = 1
    dlg._cam_latest_frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    gui_thread = threading.get_ident()
    started, release = threading.Event(), threading.Event()
    drawings, updates, ui_pulses = [], [], []
    draw = live.draw_live_hud
    show_pixmap = dlg.lbl_live.setPixmap

    def delayed_hud(*args, **kwargs):
        caller = threading.get_ident()
        drawings.append(caller)
        started.set()
        if caller != gui_thread:
            release.wait(5)
        return draw(*args, **kwargs)

    def update(pixmap):
        updates.append(threading.get_ident())
        show_pixmap(pixmap)

    monkeypatch.setattr(live, "draw_live_hud", delayed_hud)
    monkeypatch.setattr(dlg.lbl_live, "setPixmap", update)
    monkeypatch.setattr(dlg, "_schedule_live_neural_swap", lambda *_args, **_kw: None)
    try:
        qtbot.mouseClick(dlg.chk_live_swap, Qt.MouseButton.LeftButton)
        assert dlg.chk_live_swap.isChecked()
        dlg._on_live_tick()
        qtbot.waitUntil(started.is_set)
        assert drawings[0] != gui_thread
        QTimer.singleShot(0, lambda: ui_pulses.append(True))
        qtbot.waitUntil(lambda: ui_pulses == [True])
        assert updates == [] and not dlg._live_swap_ready

        release.set()
        qtbot.waitUntil(lambda: updates == [gui_thread])
        assert not dlg.lbl_live.pixmap().isNull()
        assert np.all(dlg._cam_latest_frame == 90)
    finally:
        release.set()
        dlg.close()


def test_live_camera_frame_signal_ticks_immediately_only_when_idle(
    qtbot, services, monkeypatch,
) -> None:
    import threading
    from types import SimpleNamespace

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_timer.start(60_000)
    dlg._live_running.set()
    gen = dlg._live_open_gen
    calls: list[int] = []
    monkeypatch.setattr(dlg, "_on_live_tick", lambda *_a, **_k: calls.append(1))
    dlg._cam_frame_seq = 1
    dlg._live_processed_seq = 0
    try:
        dlg._on_live_cam_frame_ready(gen)
        assert calls == [1]
        dlg._live_processed_seq = 1
        dlg._on_live_cam_frame_ready(gen)
        assert calls == [1]
        dlg._live_processed_seq = 0
        dlg._live_render_job = (
            SimpleNamespace(cancelled=threading.Event()), gen, np.zeros((8, 8, 3), np.uint8), 0.0
        )
        dlg._on_live_cam_frame_ready(gen)
        assert calls == [1]
        dlg._live_render_job = None
        dlg._on_live_cam_frame_ready(gen + 1)
        assert calls == [1]
    finally:
        dlg._live_render_job = None
        dlg.close()


def test_guard_hold_previews_same_paste_without_new_landmarks(qtbot, services, monkeypatch):
    import time

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    sent, previews = [], []
    raw = np.full((32, 40, 3), 12, np.uint8)
    pasted = np.full_like(raw, 177)
    dlg._live_face = ((2, 2, 28, 28), np.ones((5, 2)))
    dlg._last_pasted_frame = pasted
    dlg._last_pasted_gen = dlg._live_swap_gen
    dlg._last_pasted_at = time.perf_counter()
    dlg._live_comp_texture = (dlg._live_swap_gen, 2, dlg._last_pasted_at)
    dlg._live_render_job = (object(), dlg._live_swap_gen, raw, 0.0)
    monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: None)
    monkeypatch.setattr(dlg, "_live_preview_throttled", lambda: False)
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda img, **kw: sent.append(img))
    monkeypatch.setattr(dlg, "_start_live_preview_job", lambda r, m: previews.append((r, m)))
    try:
        result = live._LiveRenderResult(
            raw, (raw, "", False), {"compositor_state": "held", "reason": "stale_profile"}, 0.0, 1.0,
        )
        dlg._on_live_render_done("live-render", result, "")
        shown, meta = previews[0]
        assert sent[0] is pasted and shown.output[0] is pasted
        assert shown.raw is raw and not shown.output[2] and meta["face"] is None
        assert dlg._last_pasted_at == dlg._live_comp_texture[2]
        from types import SimpleNamespace

        presented = []
        dlg._last_pasted_at -= 1
        dlg._live_preview_job = (
            SimpleNamespace(cancelled=SimpleNamespace(is_set=lambda: False)), dlg._live_swap_gen, 88,
        )
        monkeypatch.setattr(dlg, "_present_live_frame", lambda *args: presented.append(args))
        dlg._on_live_preview_done("live-preview:88", (dlg._live_swap_gen, shown, live._LivePreview(None)), "")
        assert not presented
    finally:
        dlg.close()


def test_live_render_done_kicks_next_render_before_preview_job(
    qtbot, services, monkeypatch,
) -> None:
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((32, 40, 3), np.uint8)
    order: list[str] = []
    monkeypatch.setattr(dlg, "_maybe_kick_next_live_tick", lambda: order.append("kick"))
    monkeypatch.setattr(dlg, "_present_live_frame", lambda *_a, **_k: order.append("present"))
    monkeypatch.setattr(
        dlg, "_start_live_preview_job", lambda *_a, **_k: order.append("preview_job")
    )
    dlg._live_render_job = (object(), dlg._live_swap_gen, frame, 0.0)
    result = live._LiveRenderResult(
        raw=frame,
        output=(frame, "", True),
        decision={"compositor_state": "pasted"},
        started_at=0.0,
        swap_ms=1.0,
    )
    try:
        dlg._on_live_render_done("live-render", result, "")
        assert order == ["kick", "preview_job"]
        assert dlg._live_swap_ready is True
    finally:
        dlg.close()


def _block_live_model_process(conn) -> None:
    import threading

    with conn:
        name, args = conn.recv()
        assert name == "prepare_realtime"
        if args[0].stem == "prepared":
            conn.send((True, None))
        args[0].with_suffix(".started").touch()
        threading.Event().wait(10)


def test_live_close_while_model_loads_reaps_child(qtbot, services, monkeypatch, tmp_path) -> None:
    import time

    from PySide6.QtCore import Qt, QTimer

    from imageguard.evaluation import live_swap_process, neural_swap

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(live_swap_process, "_serve", _block_live_model_process)
    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model=None: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    donor = tmp_path / "donor.png"
    assert cv2.imwrite(str(donor), np.zeros((32, 32, 3), np.uint8))
    dlg.cmb_donor.addItem("Test", str(donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("neural_hyperswap"))
    dlg.chk_live_fast.setChecked(True)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    ui_pulses = []

    try:
        qtbot.mouseClick(dlg.chk_live_swap, Qt.MouseButton.LeftButton)
        # Toggling swap resets cached detections from the previous provider;
        # seed the foreground the detector would publish on its next frame.
        _seed_test_foreground(dlg, np.full((120, 160, 3), 90, dtype=np.uint8), 1)
        dlg._on_live_tick()
        qtbot.waitUntil(donor.with_suffix(".started").exists, timeout=10_000)
        process = dlg._live_model_process._process
        assert process is not None and process.pid != os.getpid()

        started_at = time.monotonic()
        dlg.reject()
        assert time.monotonic() - started_at < 1.0
        QTimer.singleShot(0, lambda: ui_pulses.append(True))
        qtbot.waitUntil(lambda: ui_pulses == [True])
        qtbot.waitUntil(lambda: dlg._live_model_process._process is None, timeout=4_000)
        assert process._closed
        assert not dlg._live_swap_ready
    finally:
        dlg.close()


def test_stop_camera_reaps_model_and_restart_uses_a_fresh_child(
    qtbot, services, monkeypatch, tmp_path,
) -> None:
    from PySide6.QtCore import Qt, QTimer

    from imageguard.evaluation import live_swap_process, neural_swap
    from imageguard.ui import strings

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(live_swap_process, "_serve", _block_live_model_process)
    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model=None: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    for donor in (first, second):
        assert cv2.imwrite(str(donor), np.zeros((32, 32, 3), np.uint8))
        dlg.cmb_donor.addItem(donor.stem, str(donor))
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("neural_hyperswap"))
    dlg.chk_live_fast.setChecked(True)
    dlg.chk_live_swap.setChecked(True)
    frame = np.full((120, 160, 3), 90, dtype=np.uint8)
    retired = dlg._live_model_process
    ui_pulses = []

    def start(donor, seq):
        dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.findData(str(donor)))
        dlg._live_running.set()
        dlg._live_timer.start(60_000)
        _seed_test_foreground(dlg, frame.copy(), seq)
        dlg._schedule_live_neural_swap(donor)
        qtbot.waitUntil(donor.with_suffix(".started").exists, timeout=10_000)

    try:
        start(first, 1)
        old_child = retired._process
        assert old_child is not None and old_child.is_alive()
        qtbot.mouseClick(dlg.btn_live, Qt.MouseButton.LeftButton)
        assert dlg._live_model_process is not retired
        assert dlg.lbl_live.text() == strings.LIVE_DEMO_PREVIEW_STOPPED
        QTimer.singleShot(0, lambda: ui_pulses.append(True))
        qtbot.waitUntil(lambda: ui_pulses == [True])

        # Queue the next capture without waiting for the retired model client.
        start(second, 2)
        qtbot.waitUntil(lambda: retired._process is None, timeout=4_000)
        assert old_child._closed and not dlg._live_model_failure
        assert dlg._live_model_process._process is not None
        assert dlg._live_model_process._process is not old_child
        assert not dlg._live_swap_ready
    finally:
        dlg.close()


def test_live_model_process_exit_drops_in_flight_swap(qtbot, services, monkeypatch) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    raw = np.zeros((32, 40, 3), dtype=np.uint8)
    pasted = np.full_like(raw, 255)
    cleared, sent = [], []
    dlg._vcam = SimpleNamespace(clear_pending=lambda: cleared.append(True), close=lambda **_: True)
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda frame: sent.append(frame))

    dlg._live_swap_ready = True
    dlg._live_model_failure = "Tiến trình gắn mặt bị gián đoạn."
    dlg._present_live_frame(raw, (pasted, "", True), 0.0)
    assert cleared == [True]
    assert len(sent) == 1 and sent[0] is raw
    assert not dlg._live_swap_ready


@pytest.mark.parametrize("retirement", ["close", "timeout"])
def test_live_model_process_interrupts_blocked_write(
    qtbot, monkeypatch, tmp_path, retirement,
) -> None:
    import threading

    from imageguard.evaluation import live_swap_process

    monkeypatch.setattr(live_swap_process, "_serve", _block_live_model_process)
    client = live_swap_process.LiveSwapProcess()
    sending = threading.Event()
    errors = []
    donor = tmp_path / "prepared.png"
    try:
        client.prepare_realtime(donor, "hyperswap", False, 1)
        child, connection = client._process, client._conn
        assert child is not None and connection is not None
        qtbot.waitUntil(donor.with_suffix(".started").exists)
        send = connection.send_bytes

        def mark_send(value):
            sending.set()
            send(value)

        def swap_frame() -> None:
            try:
                client.swap(np.zeros((720, 1280, 3), dtype=np.uint8), crop_only=True)
            except live_swap_process.LiveModelProcessError as exc:
                errors.append(exc)

        monkeypatch.setattr(connection, "send_bytes", mark_send)
        if retirement == "timeout":
            monkeypatch.setattr(live_swap_process, "_REQUEST_TIMEOUT_S", 0.3)
        sender = threading.Thread(target=swap_frame, daemon=True)
        sender.start()
        qtbot.waitUntil(sending.is_set)
        qtbot.wait(30)
        assert sender.is_alive()
        if retirement == "close":
            client.close()
        qtbot.waitUntil(lambda: not sender.is_alive() and client._process is None, timeout=4_000)
        assert child._closed and len(errors) == 1
        if retirement == "timeout":
            with pytest.raises(live_swap_process.LiveModelProcessError):
                client.prepare_realtime(donor, "hyperswap", False, 1)
            assert client._process is None
    finally:
        client.close()


def test_live_model_failure_between_prepare_and_virtual_submit_drops_frame(
    qtbot, services, monkeypatch,
) -> None:
    from types import SimpleNamespace

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_virtual_cam.setChecked(True)
    submitted = []
    dlg._vcam = SimpleNamespace(
        submit=lambda frame, *, waiting: submitted.append((frame, waiting)),
        clear_pending=lambda: None,
        close=lambda **_: True,
    )
    send = dlg._send_virtual_camera

    def fail_then_submit(frame):
        dlg._live_model_failure = "Tiến trình gắn mặt bị gián đoạn."
        send(frame)

    monkeypatch.setattr(dlg, "_send_virtual_camera", fail_then_submit)
    raw = np.zeros((32, 40, 3), dtype=np.uint8)
    dlg._present_live_frame(raw, (np.full_like(raw, 255), "", True), 0.0)
    assert submitted == []


def test_live_render_keeps_gui_free_and_discards_retired_generation(qtbot, services, monkeypatch):
    import threading

    from PySide6.QtCore import QTimer

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frame = np.zeros((32, 40, 3), dtype=np.uint8)
    _seed_test_foreground(dlg, frame, 1)
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda _seq: (object(), ""))
    dlg._live_neural_result = frame
    started, release = threading.Event(), threading.Event()
    attempts, presented, ui_pulses = [], [], []

    def compose(_comp, generation, image, *_args):
        attempts.append((threading.get_ident(), generation))
        started.set()
        release.wait(5)
        return (image, "", True), {}

    monkeypatch.setattr(dlg, "_compose_live_frame", compose)
    monkeypatch.setattr(dlg, "_present_live_frame", lambda *_args: presented.append(True))
    try:
        dlg._on_live_tick()
        qtbot.waitUntil(started.is_set)
        assert attempts[0][0] != threading.get_ident()
        QTimer.singleShot(0, lambda: ui_pulses.append(True))
        qtbot.waitUntil(lambda: ui_pulses == [True])

        _seed_test_foreground(dlg, frame.copy(), 2)
        dlg._on_live_tick()
        assert len(attempts) == 1
        dlg._reset_live_swap()
        release.set()
        qtbot.waitUntil(lambda: dlg._live_render_job is None)
        assert presented == []
        # Reset drops detections cached from the retired generation.
        _seed_test_foreground(dlg, frame, 2)
        dlg._live_neural_result = frame
        dlg._on_live_tick()
        qtbot.waitUntil(lambda: presented == [True])
        assert len(attempts) == 2
        assert attempts[0][1] != attempts[1][1]
    finally:
        release.set()
        dlg.close()


def test_live_detector_coalesces_updates_and_refines_only_current_frame(
    qtbot, services, monkeypatch,
) -> None:
    from PySide6.QtTest import QSignalSpy

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._cam_frame_seq = 2
    dlg._live_processed_seq = 2
    gen = dlg._live_open_gen
    spy = QSignalSpy(dlg._live_det_ready)
    refined = []
    tick = dlg._on_live_tick

    def refine(*, refine_seq=None):
        refined.append(refine_seq)

    monkeypatch.setattr(dlg, "_on_live_tick", refine)
    frame = np.zeros((32, 40, 3), dtype=np.uint8)
    mesh = np.zeros((478, 2), dtype=np.float32)

    dlg._publish_live_detection(gen, 1, frame, None, None)
    assert spy.count() == 0
    dlg._publish_live_detection(gen, 1, frame, None, mesh)
    dlg._publish_live_detection(gen, 2, frame, None, mesh)
    assert spy.count() == 1
    qtbot.waitUntil(lambda: refined == [2])

    dlg._cam_frame_seq = 3
    dlg._publish_live_detection(gen, 3, frame, None, mesh)
    qtbot.waitUntil(lambda: not dlg._live_det_wakeup_pending)
    assert refined == [2]
    dlg._publish_live_detection(gen - 1, 4, frame, None, mesh)
    assert dlg._det_latest[0] == 3

    dlg._cam_latest_frame = frame
    tick(refine_seq=2)
    assert dlg._live_processed_seq == 2


def test_live_render_error_replaces_previous_virtual_camera_output(qtbot, services, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_hud.setChecked(False)
    frame = np.zeros((32, 40, 3), dtype=np.uint8)
    cleared, ready_at_send = [], []
    dlg._vcam = SimpleNamespace(clear_pending=lambda: cleared.append(True), close=lambda **_: True)
    monkeypatch.setattr(
        dlg, "_send_virtual_camera", lambda _frame: ready_at_send.append(dlg._live_swap_ready),
    )
    dlg._live_swap_ready = True
    dlg._live_render_job = (None, dlg._live_swap_gen, frame, 0.0)
    dlg._on_live_render_done("live-render", None, "Lỗi ghép khung")
    assert cleared == [True]
    assert ready_at_send == [False]
    assert not dlg._live_swap_ready


def test_live_preview_requests_mesh_for_all_neural_presets_and_refines_exact_frame(
    qtbot, services, monkeypatch
) -> None:
    """MediaPipe mesh is requested for HyperSwap/InSwapper too, and exact-frame det refines the render."""
    import threading

    monkeypatch.setattr(
        "imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None
    )
    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis)
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_live_fast.setChecked(True)
        dlg.chk_hud.setChecked(False)
        idx = dlg.cmb_burst_engine.findData("neural_hyperswap")
        assert idx >= 0
        dlg.cmb_burst_engine.setCurrentIndex(idx)
        dlg._cam_reader_thread = threading.Thread()
        frame = np.full((120, 160, 3), 100, np.uint8)
        dlg._cam_latest_frame = frame
        dlg._cam_frame_seq = 10

        seen: list[tuple[bool, object]] = []
        monkeypatch.setattr(
            dlg,
            "_apply_live_swap",
            lambda _f, det=None, mesh=None, mesh_current=False, **_kw: (
                seen.append((mesh_current, mesh)),
                (_f, "", True),
            )[1],
        )

        # First tick arrives before detection finishes -> renders once without current mesh.
        dlg._on_live_tick()
        assert dlg._live_mesh_requested is True
        assert seen == [(False, None)]

        # Detection for seq=10 arrives -> refines exact frame with mesh_current=True!
        mesh = np.zeros((478, 2), np.float32)
        det = ((40, 30, 60, 60), 1.0, np.zeros((5, 2), np.float32))
        dlg._det_latest = (10, frame, det)
        dlg._live_mesh_latest = (10, frame, mesh)
        dlg._on_live_tick()
        assert len(seen) == 2
        assert seen[1][0] is True and seen[1][1] is mesh

        # Subsequent tick with no new frame/detection does not re-render redundantly.
        dlg._on_live_tick()
        assert len(seen) == 2
    finally:
        dlg.close()


def test_visible_fast_swap_preloads_without_opening_camera(qtbot, services, monkeypatch):
    import threading

    from imageguard.evaluation.live_swap_process import LiveSwapProcess

    entered, release = threading.Event(), threading.Event()
    calls = []

    def request(self, *args):
        calls.append((threading.current_thread(), args))
        entered.set()
        release.wait(3)

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    monkeypatch.setattr(LiveSwapProcess, "_call", request)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("neural_hyperswap"))
    dlg.chk_live_fast.setChecked(True)
    dlg.chk_live_swap.setChecked(True)
    assert not calls
    try:
        dlg.show()
        qtbot.waitUntil(entered.is_set, timeout=1000)
        dlg.hide()
        dlg.show()
        assert calls == [(calls[0][0], ("warmup_hyperswap",))]
        assert calls[0][0] is not threading.current_thread()
        assert not dlg._live_running.is_set() and dlg._cam_reader_thread is None
        assert not dlg._live_swap_ready
        process = dlg._live_model_process
        dlg.chk_live_swap.setChecked(False)
        assert process._closed.is_set() and dlg._live_model_process is not process
    finally:
        release.set()
        dlg.close()


def test_failed_warmup_does_not_poison_waiting_capture(monkeypatch, tmp_path):
    import pickle
    from types import SimpleNamespace

    from imageguard.evaluation.live_swap_process import (
        LiveModelProcessError,
        LiveSwapProcess,
    )

    client = LiveSwapProcess()
    closed = []

    def fail_on_read():
        # Camera selected its session just before waiting on the warm-up pipe.
        client._select_generation(3)
        raise EOFError

    first = SimpleNamespace(
        send_bytes=lambda _: None, recv_bytes=fail_on_read, close=lambda: closed.append(True),
    )
    second = SimpleNamespace(send_bytes=lambda _: None, recv_bytes=lambda: pickle.dumps((True, None)))
    pipes = iter([first, second])

    def start():
        client._conn = next(pipes)
        return client._conn

    monkeypatch.setattr(client, "_start", start)
    with pytest.raises(LiveModelProcessError):
        client._call("warmup_hyperswap")
    assert closed and client._conn is None
    client.prepare_realtime(tmp_path / "donor.jpg", "hyperswap", False, 3)
    assert client._conn is second
    client._call("warmup_hyperswap")
    assert client._conn is second


@pytest.mark.parametrize("action", ["wait", "switch", "engine", "stop"])
def test_prepare_donor_during_open(qtbot, services, monkeypatch, tmp_path, action):
    import threading
    from types import SimpleNamespace

    from imageguard.evaluation import neural_swap
    from imageguard.ui.widgets import live_demo_dialog as studio

    opening, release_camera = threading.Event(), threading.Event()
    preparing, release_model = threading.Event(), threading.Event()
    calls = []

    def open_camera(_index):
        opening.set()
        release_camera.wait(5)
        return SimpleNamespace(isOpened=lambda: False, release=lambda: None)

    def request(name, *args):
        calls.append((name, args[0], threading.current_thread()))
        if name == "prepare_realtime":
            preparing.set()
            release_model.wait(5)
        else:
            return None, {}

    monkeypatch.setattr(studio, "_open_capture", open_camera)
    monkeypatch.setattr(neural_swap, "hyperswap_available", lambda: True)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    monkeypatch.setattr(neural_swap, "neural_swap_error", lambda _model=None: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    client = dlg._live_model_process
    monkeypatch.setattr(client, "_warmup_started", True)
    monkeypatch.setattr(client, "_call", request)
    first, second = tmp_path / "one.png", tmp_path / "two.png"
    for path in (first, second):
        assert cv2.imwrite(str(path), np.zeros((40, 40, 3), np.uint8))
        dlg.cmb_donor.addItem(path.stem, str(path))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.findData(str(first)))
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("neural_hyperswap"))
    dlg.chk_live_fast.setChecked(True)
    dlg.chk_live_swap.setChecked(True)
    try:
        assert not calls
        dlg.start_live_preview()
        dlg.start_live_preview()
        assert opening.wait(1) and preparing.wait(1)
        assert dlg._live_opening and calls[0][2] is not threading.current_thread()
        if action == "stop":
            dlg.stop_live_preview()
            assert client._closed.is_set()
        elif action == "switch":
            dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.findData(str(second)))
        elif action == "engine":
            dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("poisson"))
        release_model.set()
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert [(name, path) for name, path, _ in calls] == [("prepare_realtime", first)]
        assert not dlg._live_swap_ready and dlg._live_neural_result is None
        assert dlg._live_preview_tag() == "FACE-SWAP LIVE"
        if action == "switch":
            _seed_test_foreground(dlg, np.zeros((120, 160, 3), np.uint8), 1)
            dlg._prepare_live_compositor(1)
            qtbot.waitUntil(lambda: not dlg._live_neural_busy)
            assert calls[1][:2] == ("prepare_realtime", second)
            assert calls[2][0] == "swap_realtime"
            assert "hyperswap" in dlg._live_preview_tag()
            dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("poisson"))
            assert dlg._live_preview_tag() == "FACE-SWAP LIVE"
    finally:
        release_model.set()
        dlg.stop_live_preview()
        release_camera.set()
        dlg.close()


@pytest.mark.parametrize("mode", ["cold", "off", "full", "poisson", "neural_facedancer", "empty"])
def test_skip_donor_during_open(qtbot, services, monkeypatch, mode):
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as studio

    camera = SimpleNamespace(isOpened=lambda: False, release=lambda: None)
    monkeypatch.setattr(studio, "_open_capture", lambda *_: camera)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    calls = []
    monkeypatch.setattr(dlg._live_model_process, "_warmup_started", mode != "cold")
    monkeypatch.setattr(dlg, "_schedule_live_neural_swap", lambda *a, **kw: calls.append(a))
    engine = mode if mode in ("neural_facedancer", "poisson") else "neural"
    dlg.cmb_burst_engine.addItem("test engine", engine)
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.count() - 1)
    dlg.cmb_donor.addItem("test donor", "" if mode == "empty" else "sample.png")
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.chk_live_fast.setChecked(mode != "full")
    dlg.chk_live_swap.setChecked(mode != "off")
    dlg.start_live_preview()
    dlg.stop_live_preview()
    dlg.close()
    assert not calls


def test_immediate_start_cancels_idle_preload(qtbot, services, monkeypatch):
    from types import SimpleNamespace

    from imageguard.evaluation.live_swap_process import LiveSwapProcess
    from imageguard.ui.widgets import live_demo_dialog as studio

    loads = []
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    monkeypatch.setattr(LiveSwapProcess, "warmup_hyperswap", lambda self: loads.append(True))
    camera = SimpleNamespace(isOpened=lambda: False, release=lambda: None)
    monkeypatch.setattr(studio, "_open_capture", lambda *_: camera)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.findData("neural_hyperswap"))
    dlg.chk_live_fast.setChecked(True)
    dlg.chk_live_swap.setChecked(True)
    dlg.show()
    assert dlg._idle_model_timer.isActive()
    dlg.start_live_preview()
    assert not dlg._idle_model_timer.isActive()
    dlg.stop_live_preview()
    assert not loads and not dlg._idle_model_timer.isActive()
    dlg.close()


@pytest.mark.parametrize("mode", [
    "auto", "cuda", "cpu", "off", "restore", "full", "empty", "expression", "disabled",
])
def test_weight_prefetch_during_camera_open(qtbot, services, monkeypatch, mode):
    import threading
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as studio

    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", mode if mode in ("cuda", "cpu") else "auto")
    monkeypatch.setenv("IMAGEGUARD_LIVE_WEIGHT_PREFETCH", "0" if mode == "disabled" else "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    camera = SimpleNamespace(isOpened=lambda: False, release=lambda: None)
    release = threading.Event()

    def open_camera(*_args):
        release.wait(3)
        return camera

    monkeypatch.setattr(studio, "_open_capture", open_camera)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    engine = "neural_facedancer" if mode == "expression" else "neural_hyperswap"
    dlg.cmb_burst_engine.addItem("engine", engine)
    dlg.cmb_burst_engine.setCurrentIndex(dlg.cmb_burst_engine.count() - 1)
    dlg.cmb_donor.addItem("source", "" if mode == "empty" else "sample.png")
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.chk_live_swap.setChecked(mode != "off")
    dlg.chk_live_fast.setChecked(mode != "full")
    dlg.chk_live_restore.setChecked(mode == "restore")
    client = dlg._live_model_process
    entered = threading.Event()
    calls = []

    def request(*args):
        calls.append((threading.current_thread(), args))
        entered.set()
        release.wait(3)

    monkeypatch.setattr(client, "_call", request)
    monkeypatch.setattr(dlg, "_schedule_live_neural_swap", lambda *a, **kw: pytest.fail("early donor"))
    try:
        dlg.start_live_preview()
        if mode in ("auto", "cuda"):
            assert entered.wait(1)
            assert calls[0][0] is not threading.current_thread()
            assert [args for _, args in calls] == [("warmup_hyperswap", True)]
        else:
            assert not client.warmup_started and not calls
        dlg.stop_live_preview()
        assert client._closed.is_set() and not dlg._live_swap_ready
    finally:
        release.set()
        dlg.close()


def test_weight_prefetch_leaves_kernel_and_donor_for_capture(monkeypatch):
    from imageguard.evaluation import live_swap_process as lp
    from imageguard.evaluation import neural_swap

    loads = []
    monkeypatch.setattr(neural_swap, "NeuralFaceSwapper", lambda model: loads.append(model))
    monkeypatch.setattr(lp, "_prime_hyper_kernel", lambda: pytest.fail("early kernel"))
    monkeypatch.setattr(lp, "_read_donor", lambda *_: pytest.fail("early donor"))
    models = lp._LiveModels()
    models.warmup_hyperswap(True)
    assert loads == ["hyperswap"]
    assert not models._hyper_primed and not models._fast_cache


@pytest.mark.parametrize("mode", ["flat", "tracked", "classical"])
def test_fast_neural_requires_3d_fit(qtbot, services, monkeypatch, mode):
    from types import SimpleNamespace

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_effective_engine = "poisson" if mode == "classical" else "neural"
    dlg._live_mesh_requested = mode != "classical"
    frame = np.zeros((64, 64, 3), np.uint8)
    fake = np.full_like(frame, 200)
    comp = SimpleNamespace(
        composite=lambda *a, **kw: (fake, "pasted"),
        last_decision={"fit_3d": mode == "tracked", "reason": "pasted"},
    )
    output, info = dlg._compose_live_frame(comp, dlg._live_swap_gen, frame, None, None, False, 5)
    if mode == "flat":
        assert not output[2] and output[0] is frame and "3D" in output[1]
        assert info["reason"] == "waiting_3d"
    else:
        assert output[2] and output[0] is fake
    dlg.close()


def test_live_render_publishes_virtual_camera_before_preview_and_dedupes(
    qtbot, services, monkeypatch,
) -> None:
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_virtual_cam.setChecked(True)
    frame = np.zeros((64, 64, 3), np.uint8)
    pasted = np.full_like(frame, 200)
    sent: list[np.ndarray] = []
    order: list[str] = []
    monkeypatch.setattr(
        dlg, "_send_virtual_camera",
        lambda out: (sent.append(out), order.append("send")),
    )
    monkeypatch.setattr(
        dlg, "_maybe_kick_next_live_tick", lambda: order.append("kick")
    )
    monkeypatch.setattr(
        dlg, "_start_live_preview_job", lambda *_a, **_k: order.append("preview")
    )
    result = live._LiveRenderResult(
        raw=frame,
        output=(pasted, "", True),
        decision={"compositor_state": "pasted"},
        started_at=0.0,
        swap_ms=1.0,
    )
    try:
        dlg._live_render_job = (object(), dlg._live_swap_gen, frame, 0.0)
        dlg._on_live_render_done("live-render", result, "")
        assert sent == [pasted]
        assert order == ["send", "kick", "preview"]
        assert dlg._live_swap_ready is True

        # Preview của đúng khung này không được gửi trùng lên OBS, cũng không
        # ghi đè state mới hơn (ready=True) bằng tuple cũ.
        dlg._present_live_frame(frame, (pasted, "", False), 0.0)
        assert sent == [pasted]
        assert dlg._live_swap_ready is True
    finally:
        dlg.close()


@pytest.mark.parametrize("failed", [False, True])
def test_shutdown_releases_shared_model_after_stop_and_keeps_warm(
    qtbot, services, monkeypatch, failed,
) -> None:
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    class _FakeModel:
        provider_choice = "cuda"

        def __init__(self) -> None:
            self.closed = False

        def is_healthy(self) -> bool:
            return True

        def warm_status(self) -> dict:
            return {"state": "idle"}

        def close(self) -> None:
            self.closed = True

    fake = _FakeModel()
    released: list[tuple[object, bool]] = []
    monkeypatch.setattr(
        live, "acquire_shared_live_process", lambda *a, **k: (fake, True)
    )
    monkeypatch.setattr(
        live,
        "release_shared_live_process",
        lambda proc, *, keep_warm=True: released.append((proc, keep_warm)),
    )
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    assert dlg._live_model_shared is True
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    if failed:
        dlg._live_model_failure = "Tiến trình gặp lỗi."
    dlg.reject()
    assert released == [(fake, not failed)]
    assert fake.closed is False
    assert dlg._live_model_shared is False


def test_shutdown_closes_unused_prewarmed_mesh_tracker(
    qtbot, services, monkeypatch,
) -> None:
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)

    class _Tracker:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    tracker = _Tracker()
    dlg._mesh_prewarmed_video = tracker
    dlg.reject()
    assert tracker.closed is True
    assert dlg._mesh_prewarmed_video is None


def test_capture_clock_pairs_camera_and_mesh_for_delayed_v1_inference(
    qtbot, services, tmp_path, monkeypatch,
):
    from threading import Thread

    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((240, 320, 3), np.uint8)
    det = ((60, 40, 125, 150), 0.98, np.full((5, 2), 115, np.float32))
    mesh = np.zeros((478, 2), np.float32)
    observed = []
    calls = []

    class Tracker:
        depth = np.ones(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, image, *, foreground, timestamp_ms=None):
            observed.append(timestamp_ms)
            return det, mesh

        def close(self):
            pass

    class Swapper:
        def swap(self, image, **kwargs):
            calls.append((image, kwargs))
            return image, {"landmarks": det[2]}

    donor = tmp_path / "source.png"
    donor.touch(exist_ok=False)
    monkeypatch.setattr(face_detect, "detect_faces_details", lambda *_: [det])
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda *_a, **_k: Swapper())
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._live_effective_engine = "neural"
    dlg._mesh_prewarmed_video = Tracker()
    dlg._cam_latest_frame, dlg._cam_frame_seq, dlg._cam_latest_at = frame, 3, 7.231
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        qtbot.waitUntil(lambda: dlg._det_latest is not None)
        assert observed == [7231]
        # A newer camera frame has arrived, but its mesh isn't ready yet.
        with dlg._cam_frame_lock:
            dlg._cam_latest_at = 7.299
        dlg._schedule_live_neural_swap(donor)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert len(calls) == 1 and calls[0][0] is frame
        assert calls[0][1]["mesh_landmarks"] is mesh
        assert calls[0][1]["captured_at"] == 7.231
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_det_worker_keeps_yunet_anchors_when_mesh_present(
    qtbot, services, monkeypatch,
) -> None:
    """Anchor 5 điểm của det luôn là YuNet; mesh MediaPipe chỉ đi kèm riêng."""
    from threading import Thread

    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    yunet_pts = np.float32(
        [[60, 50], [140, 50], [100, 80], [75, 105], [125, 105]]
    )
    yunet_box = (50, 30, 100, 90)
    yunet_det = (yunet_box, 0.95, yunet_pts)
    mesh = np.zeros((478, 2), np.float32)
    mesh[1] = (111.0, 77.0)
    anchors = mesh_anchors(mesh).astype(np.float32)
    assert not np.allclose(anchors, yunet_pts)

    class FakeTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, frame, *, foreground=None):
            return ((yunet_box, 1.0, anchors.copy()), mesh)

        def close(self):
            pass

    monkeypatch.setattr(
        face_detect, "detect_faces_details", lambda frame, _max_side: [yunet_det]
    )
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._mesh_prewarmed_video = FakeTracker()
    frame = np.full((120, 200, 3), 90, np.uint8)
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 1
        dlg._cam_frame_cond.notify_all()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        qtbot.waitUntil(lambda: dlg._det_latest is not None and dlg._det_latest[0] == 1)
        det = dlg._det_latest[2]
        assert det is yunet_det
        np.testing.assert_allclose(det[2], yunet_pts)
        assert dlg._live_mesh_latest is not None
        assert dlg._live_mesh_latest[2] is mesh
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


@pytest.mark.parametrize("has_dense_pose", [True, False])
def test_det_worker_uses_optional_onnx_pose_with_dense_mesh(
    qtbot, services, monkeypatch, has_dense_pose,
) -> None:
    from threading import Thread

    from imageguard.evaluation import face_3dmm
    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.evaluation.insight_tracker import anchors68
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_LIVE_ONNX_TRACKER", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cuda")
    monkeypatch.setenv("IMAGEGUARD_LIVE_CUDA_GRAPH", "1")
    monkeypatch.setenv("IMAGEGUARD_ORT_IO_BINDING", "1")
    yunet_pts = np.float32([[60, 50], [140, 50], [100, 80], [75, 105], [125, 105]])
    yunet_box = (50, 30, 100, 90)
    yunet_det = (yunet_box, 0.95, yunet_pts)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = ((61, 50), (79, 50), (121, 50), (139, 50))
    mesh[[1, 61, 291]] = ((101, 77), (78, 104), (122, 104))
    mesh_anchor_pts = mesh_anchors(mesh).astype(np.float32)
    frame = np.full((120, 200, 3), 90, np.uint8)
    captured: dict = {"called": 0}

    class FakeTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)
        observation_3d = face_3dmm.FaceObservation3D.from_pose(
            np.eye(3), np.array([0.0, 0.0, -55.0]),
            landmarks_2d=mesh, source="mediapipe_face_mesh",
        ) if has_dense_pose else None

        def detect(self, frame, *, foreground=None):
            return ((yunet_box, 1.0, mesh_anchor_pts.copy()), mesh)

        def close(self):
            pass

    pts68 = np.zeros((68, 2), np.float32)
    pts68[[36, 39, 42, 45]] = ((61, 50), (79, 50), (121, 50), (139, 50))
    pts68[[30, 33, 48, 54]] = ((100, 75), (100, 85), (78, 105), (122, 105))
    obs = face_3dmm.FaceObservation3D(
        rotation=np.eye(3), translation=np.array([0.0, 0.0, -55.0]),
        anchors=np.tile(np.array([0.0, 0.0, -55.0]), (5, 1)),
        source="insightface_68", landmarks_2d=pts68, detected_box=yunet_box,
    )
    expected_anchors = anchors68(pts68)
    assert not np.array_equal(mesh_anchor_pts, expected_anchors)

    class FakeSession:
        def get_providers(self):
            return ["CUDAExecutionProvider"]

    class FakeModels:
        def __init__(self) -> None:
            self.sessions = {key: FakeSession() for key in ("scrfd", "1k3d68", "2d106det")}

        def close(self):
            captured["models_closed"] = True

    class FakeModelsClass:
        @staticmethod
        def discover(*_a, **_k):
            captured["factory"] = _k.get("session_factory")
            return FakeModels()

    class FakeOnnxTracker:
        def __init__(self, **kwargs) -> None:
            captured["init"] = kwargs

        def detect_observation(self, frame, *, foreground=None):
            captured["called"] += 1
            captured["foreground"] = foreground
            return obs

        def close(self):
            captured["closed"] = True

    monkeypatch.setattr(face_3dmm, "Onnx3DModels", FakeModelsClass)
    monkeypatch.setattr(face_3dmm, "Unified3DTracker", FakeOnnxTracker)
    monkeypatch.setattr(
        face_detect, "detect_faces_details", lambda frame, _max_side: [yunet_det]
    )
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._mesh_prewarmed_video = FakeTracker()
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 1
        dlg._cam_frame_cond.notify_all()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        qtbot.waitUntil(lambda: dlg._det_latest is not None and dlg._det_latest[0] == 1)
        det = dlg._det_latest[2]
        assert det[0] == yunet_box and det[1] == pytest.approx(0.95)
        if has_dense_pose:
            np.testing.assert_allclose(det[2], expected_anchors)
            assert dlg._live_metric_pose is not None
        else:
            np.testing.assert_allclose(det[2], yunet_pts)
            assert dlg._live_metric_pose is None
        assert dlg._live_mesh_latest is not None and dlg._live_mesh_latest[2] is mesh
        stats = dlg._det_worker_stats
        assert stats["pose_source"] == ("onnx_hybrid" if has_dense_pose else "yunet")
        assert stats["onnx_pose"] is True
        assert callable(captured["factory"])
        assert stats["onnx_graphs"] == 0  # Plain model doubles cannot claim capture.
        assert stats["onnx_pose_ms"] >= 0
        assert captured["init"]["use_insightface"] is True
        assert captured["init"]["allow_mediapipe_fallback"] is False
        assert captured["called"] >= 1
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        assert captured.get("closed") is True
        dlg.close()


def test_mesh_status_reason_tracks_each_capture_and_recovers(qtbot, services, monkeypatch):
    from threading import Thread

    from imageguard.forensics.ml import face_detect

    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_EVERY", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    det = ((60, 40, 120, 150), 0.94, np.full((5, 2), 110, np.float32))
    mesh = np.zeros((478, 2), np.float32)

    class Tracker:
        depth = np.ones(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, frame, **_kwargs):
            seq = frame[0, 0, 0]
            if seq == 4:
                return None
            if seq == 5:
                return ((235, 20, 50, 60), det[1], det[2]), mesh
            if seq == 6:
                raise RuntimeError("transient")
            return det, mesh

        def close(self):
            pass

    monkeypatch.setattr(face_detect, "detect_faces_details", lambda image, *_: [] if image[0, 0, 0] == 3 else [det])
    dlg._live_running.set()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        statuses = ("off", "warming", "no_face", "no_mesh", "box_mismatch", "error", "matched")
        for seq, status in enumerate(statuses, 1):
            dlg._live_mesh_requested = seq != 1
            if seq == 3:
                with dlg._mesh_prewarm_lock:
                    dlg._mesh_prewarmed_video = Tracker()
            with dlg._cam_frame_lock:
                dlg._cam_latest_frame = np.full((240, 320, 3), seq, np.uint8)
                dlg._cam_frame_seq = seq
                dlg._cam_frame_cond.notify_all()
            qtbot.waitUntil(lambda i=seq: dlg._det_latest is not None and dlg._det_latest[0] == i)
            assert dlg._det_worker_stats["mesh_status"] == status
            assert (dlg._live_mesh_latest is not None) == (status == "matched")
        # A previous camera can finish after this one at the same sequence.
        current = dlg._det_worker_stats
        gen = dlg._live_open_gen
        dlg._publish_live_detection(
            gen - 1, seq, dlg._cam_latest_frame, None, None, worker_stats={"mesh_status": "error"},
        )
        assert dlg._det_worker_stats is current and current["generation"] == gen
        assert dlg._live_mesh_latest[2] is mesh
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_mesh_tracker_transient_error_does_not_disable_session(
    qtbot, services, monkeypatch,
) -> None:
    from threading import Thread

    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    yunet_pts = np.float32(
        [[60, 50], [140, 50], [100, 80], [75, 105], [125, 105]]
    )
    box = (50, 30, 100, 90)
    det = (box, 0.95, yunet_pts)
    mesh = np.zeros((478, 2), np.float32)
    calls = [0]

    class FlakyTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, frame, *, foreground=None):
            calls[0] += 1
            if calls[0] == 1:
                raise RuntimeError("transient MediaPipe error")
            return (det, mesh)

        def close(self):
            pass

    monkeypatch.setattr(
        face_detect, "detect_faces_details", lambda frame, _max_side: [det]
    )
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._mesh_prewarmed_video = FlakyTracker()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        for seq in (1, 2):
            frame = np.full((120, 200, 3), seq, np.uint8)
            with dlg._cam_frame_lock:
                dlg._cam_latest_frame, dlg._cam_frame_seq = frame, seq
                dlg._cam_frame_cond.notify_all()
            qtbot.waitUntil(
                lambda expected=seq: dlg._det_latest is not None
                and dlg._det_latest[0] == expected
            )
            assert dlg._det_worker_stats["mesh_failed"] is False
            if seq == 1:
                assert dlg._live_mesh_latest is None
            else:
                assert dlg._live_mesh_latest is not None
                assert dlg._live_mesh_latest[2] is mesh
        assert calls[0] >= 2
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_foreground_reseeds_after_sustained_empty_frames(
    qtbot, services, monkeypatch,
) -> None:
    from threading import Thread

    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    pts = np.float32([[20, 20], [40, 20], [30, 30], [22, 36], [38, 36]])
    front = ((10, 20, 40, 40), 0.95, pts)
    other = ((120, 20, 40, 40), 0.95, pts + [100, 0])
    back = ((40, 10, 130, 100), 0.95, pts + [50, 10])

    def yu_net(frame, _max_side):
        tag = int(frame[0, 0, 0])
        if tag == 1:
            return [front]
        if tag == 2:
            return [other]
        if tag == 3:
            return [back]
        return []

    monkeypatch.setattr(face_detect, "detect_faces_details", yu_net)
    dlg._live_running.set()
    dlg._live_mesh_requested = False
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    submitted: list[tuple[int, object]] = []

    def push(seq: int, tag: int, expected: object) -> None:
        frame = np.full((120, 200, 3), tag, np.uint8)
        with dlg._cam_frame_lock:
            dlg._cam_latest_frame, dlg._cam_frame_seq = frame, seq
            dlg._cam_frame_cond.notify_all()
        qtbot.waitUntil(
            lambda: dlg._det_latest is not None and dlg._det_latest[0] == seq
        )
        got = dlg._det_latest[2]
        submitted.append((seq, got))
        if expected is None:
            assert got is None
        else:
            assert got is expected

    try:
        push(1, 1, front)
        # Mặt lạ xuất hiện nhưng không khớp foreground: không được đổi mục tiêu.
        for i in range(15):
            push(2 + i, 2, None)
        # Chuỗi khung trống (rời khung/che camera) đủ dài -> cho phép seed lại.
        seq = 17
        for _ in range(live._LIVE_FOREGROUND_LOST_FRAMES):
            push(seq, 0, None)
            seq += 1
        push(seq, 3, back)
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_live_corrects_stale_pose_after_held_frame_with_texture(
    qtbot, services, monkeypatch,
) -> None:
    from imageguard.evaluation import tracker_compositor as tracker

    monkeypatch.setattr(
        "imageguard.evaluation.neural_swap.neural_swap_error", lambda _m=None: None
    )
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_hud.setChecked(False)
        dlg._live_swap_ready = False
        detected_frame = np.full((120, 160, 3), 60, np.uint8)
        dlg._live_neural_result = detected_frame  # texture đã có nhưng frame trước held
        latest_frame = np.full_like(detected_frame, 120)
        detection = ((40, 30, 60, 60), 0.95, np.zeros((5, 2), np.float32))
        dlg._det_latest = (1, detected_frame, detection)
        dlg._cam_frame_seq = 2
        dlg._cam_latest_frame = latest_frame
        observed: list[tuple[np.ndarray, object]] = []

        def correct_pose(before, after, bbox, landmarks):
            return landmarks + [9, 3], np.float32(
                [[1.0, 0.0, 9.0], [0.0, 1.0, 3.0]]
            )

        def apply_swap(frame, det=None, **_kwargs):
            observed.append((frame, det))
            return frame, "", True

        monkeypatch.setattr(tracker, "correct_stale_pose_transform", correct_pose)
        monkeypatch.setattr(dlg, "_apply_live_swap", apply_swap)
        dlg._on_live_tick()
        assert observed, "tick phải render"
        assert observed[-1][1][0] == (49, 33, 60, 60)
        np.testing.assert_array_equal(observed[-1][1][2], np.tile([9, 3], (5, 1)))
    finally:
        dlg.close()


def test_live_det_worker_adaptive_yunet_stride_uses_flow_and_fallbacks(
    qtbot, services, monkeypatch,
) -> None:
    from threading import Thread

    from imageguard.evaluation import tracker_compositor as tracker
    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_EVERY", "3")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    yunet_pts = np.float32(
        [[60, 50], [140, 50], [100, 80], [75, 105], [125, 105]]
    )
    box = (40, 20, 100, 80)
    yunet_det = (box, 0.95, yunet_pts)
    mesh = np.zeros((478, 2), np.float32)
    mesh[1] = (150.0, 90.0)
    assert not np.allclose(mesh_anchors(mesh), yunet_pts)
    yunet_calls: list[int] = []

    def fake_yunet(frame, _max_side):
        tag = int(frame[0, 0, 0])
        yunet_calls.append(tag)
        if tag == 6:
            return []
        return [yunet_det]

    flow_calls: list[tuple[int, int]] = []

    def fake_flow(prev, cur, bbox, pts):
        flow_calls.append((int(prev[0, 0, 0]), int(cur[0, 0, 0])))
        if int(cur[0, 0, 0]) == 3:
            return None
        mat = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]], np.float32)
        out = (np.hstack([np.asarray(pts, np.float32), np.ones((5, 1), np.float32)]) @ mat.T).astype(np.float32)
        return out, mat

    class FakeTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, frame, *, foreground=None):
            return (foreground, 1.0, mesh_anchors(mesh)), mesh

        def close(self):
            pass

    monkeypatch.setattr(face_detect, "detect_faces_details", fake_yunet)
    monkeypatch.setattr(tracker, "correct_stale_pose_transform", fake_flow)
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._mesh_prewarmed_video = FakeTracker()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    seen: dict[int, tuple[object, dict]] = {}
    try:
        for seq in range(1, 7):
            frame = np.full((120, 200, 3), seq, np.uint8)
            with dlg._cam_frame_lock:
                dlg._cam_latest_frame, dlg._cam_frame_seq = frame, seq
                dlg._cam_frame_cond.notify_all()
            qtbot.waitUntil(
                lambda expected=seq: dlg._det_latest is not None
                and dlg._det_latest[0] == expected
            )
            seen[seq] = (dlg._det_latest[2], dict(dlg._det_worker_stats))
        # Chu kỳ 3: YuNet chạy frame 1,3(fallback do flow fail),6; các frame xen kẽ theo flow.
        assert yunet_calls == [1, 3, 6]
        assert flow_calls == [(1, 2), (1, 3), (3, 4), (3, 5)]
        assert seen[2][1]["tracked_anchors"] is True
        assert seen[2][1]["flow_ms"] >= 0.0 and seen[2][1]["anchors"] == "yunet"
        np.testing.assert_allclose(seen[2][0][2], yunet_pts + np.float32([5, 0]))
        np.testing.assert_allclose(seen[3][0][2], yunet_pts)
        assert seen[3][1]["tracked_anchors"] is False
        np.testing.assert_allclose(seen[4][0][2], yunet_pts + np.float32([5, 0]))
        assert seen[6][0] is None
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_complete_3d_texture_with_stale_mesh_uses_age_guard_not_gap(
    qtbot, services, monkeypatch,
) -> None:
    import time

    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.zeros((120, 160, 3), np.uint8)
    gen = dlg._live_swap_gen
    dlg._live_mesh_requested = True
    dlg._live_effective_engine = "neural"

    class Comp:
        def __init__(self) -> None:
            self.last_decision: dict = {}

        def update(self, *_a, **_k):
            pass

        def composite(self, *_a, **_k):
            self.last_decision = {"fit_3d": True, "reason": "pasted"}
            return frame.copy(), "pasted"

    comp = Comp()
    dlg._live_neural_result = frame
    dlg._live_neural_prev_pts = np.zeros((5, 2), np.float32)
    dlg._live_comp_texture = (gen, 10, time.perf_counter() - 0.05)
    dlg._live_comp_has_depth = True
    dlg._live_comp_has_mesh = True
    dlg._live_comp_view = (0.0, 0.0, 1.0)
    dlg._live_neural_meta = {"source_seq": 10}
    pts = np.float32([[40, 40], [80, 40], [60, 55], [45, 70], [75, 70]])
    det = ((20, 20, 80, 80), 0.95, pts)
    try:
        # Gap 20 khung (>7) nhưng texture đủ 3D chỉ 50 ms tuổi, hướng nhìn frontal:
        # không được kẹt stale_profile; chờ tuổi > 250 ms + quay nghiêng mới hold.
        shown, info = dlg._compose_live_frame(
            comp, gen, frame, det, None, False, 30, None, None,
        )
        assert shown[2] is True and info.get("reason") != "stale_profile"
        dlg._live_comp_texture = (gen, 10, time.perf_counter() - 0.40)
        dlg._live_comp_view = (0.8, 0.0, 0.6)
        shown2, info2 = dlg._compose_live_frame(
            comp, gen, frame, det, None, False, 31, None, None,
        )
        assert shown2[2] is False and info2["reason"] == "stale_profile"
    finally:
        dlg.close()


def test_live_preview_does_not_double_render_without_face_or_mesh(
    qtbot, services, monkeypatch,
) -> None:
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg.chk_live_swap.setChecked(True)
    dlg.chk_live_fast.setChecked(True)
    dlg._live_effective_engine = "neural"
    dlg._live_running.set()
    dlg._live_timer.start(60_000)
    frame = np.zeros((32, 40, 3), np.uint8)
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 1
    with dlg._det_lock:
        dlg._det_latest = (1, frame, None)
        dlg._live_mesh_latest = None
    submitted: list[int] = []
    monkeypatch.setattr(dlg, "_prepare_live_compositor", lambda *_: (object(), ""))
    monkeypatch.setattr(
        dlg, "_submit_live_render",
        lambda _c, _f, _d, _m, _ex, seq, *_a, **_k: submitted.append(seq),
    )
    try:
        dlg._on_live_tick()
        dlg._on_live_tick()
        dlg._on_live_tick()
        assert submitted == [1]
    finally:
        dlg.close()


@pytest.mark.parametrize("publish", [False, True])
def test_camera_switch_waits_for_release_and_starts_latest_usb(qtbot, services, monkeypatch, publish):
    import threading
    from types import SimpleNamespace

    from imageguard.ui.widgets import live_demo_dialog as live

    names = ["Integrated Webcam", "USB Camera", "USB Camera 2"]
    monkeypatch.setattr(live, "friendly_camera_names", lambda: names)
    monkeypatch.setattr(live, "load_preferred_camera", lambda *_: 0)
    monkeypatch.setattr(live, "save_preferred_camera", lambda *_: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    started = []
    monkeypatch.setattr(dlg, "start_live_preview", lambda: started.append(dlg._current_camera_index()))
    try:
        if publish:
            dlg._apply_probe_details([
                SimpleNamespace(index=i, opened=True, has_signal=True, width=1280, height=720, mean_luma=93)
                for i in range(len(names))
            ])
        dlg.chk_live_swap.setChecked(True)
        dlg.chk_virtual_cam.setChecked(publish)
        dlg._cam_reader_thread = threading.Thread()
        dlg._live_running.set()
        dlg._last_pasted_frame = np.zeros((16, 16, 3), np.uint8)
        dlg._live_swap_ready = True
        dlg.cmb_camera.setCurrentIndex(2)
        dlg.cmb_camera.setCurrentIndex(1)
        assert not started and not dlg._live_running.is_set()
        assert dlg._last_pasted_frame is None and not dlg._live_swap_ready
        dlg._on_live_cam_released()
        assert started == [1]
        assert dlg.chk_virtual_cam.isChecked() == publish and dlg.chk_live_swap.isChecked()
    finally:
        dlg.close()


@pytest.mark.parametrize("action", ["stop", "button", "f8", "idle", "virtual", "unplug", "reorder", "prefix"])
def test_camera_switch_never_auto_opens_wrong_source(qtbot, services, monkeypatch, action):
    import threading

    from imageguard.ui.widgets import live_demo_dialog as live

    names = ["Integrated Webcam", "USB Camera", "OBS Virtual Camera"]
    if action == "prefix":
        names[1] = "USB Camera (A)"
    monkeypatch.setattr(live, "friendly_camera_names", lambda: names)
    monkeypatch.setattr(live, "load_preferred_camera", lambda *_: 0)
    monkeypatch.setattr(live, "save_preferred_camera", lambda *_: None)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setattr(dlg, "start_live_preview", lambda: pytest.fail("unexpected restart"))
    try:
        if action != "idle":
            dlg._cam_reader_thread = threading.Thread()
            dlg._live_running.set()
        dlg.cmb_camera.setCurrentIndex(2 if action == "virtual" else 1)
        if action == "stop":
            dlg.stop_live_preview()
        elif action == "button":
            assert dlg.btn_live.isEnabled()
            dlg.btn_live.click()
        elif action == "f8":
            dlg._sc_live.activated.emit()
        elif action == "unplug":
            names.pop(1)
        elif action == "reorder":
            names[0], names[1] = names[1], names[0]
        elif action == "prefix":
            names[1] = "USB Camera"
        dlg._on_live_cam_released()
        if action in {"virtual", "unplug", "reorder", "prefix"}:
            assert not dlg.lbl_err.isHidden()
    finally:
        dlg.close()


def test_meet_camera_blocks_virtual_camera_as_source(
    qtbot, services, monkeypatch, tmp_path,
) -> None:
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(live, "save_preferred_camera", lambda *_a, **_k: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    donor = tmp_path / "donor.png"
    assert cv2.imwrite(str(donor), np.zeros((16, 16, 3), np.uint8))
    dlg.cmb_donor.addItem("Donor", str(donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.cmb_camera.addItem("OBS Virtual Camera", 2)
    dlg.cmb_camera.setCurrentIndex(dlg.cmb_camera.findText("OBS Virtual Camera"))
    monkeypatch.setattr(
        dlg, "start_live_preview", lambda: pytest.fail("không được mở camera ảo làm nguồn")
    )
    try:
        dlg._start_meet_camera()
        assert "OBS Virtual Camera" in dlg.lbl_err.text()
        assert "quay vòng" in dlg.lbl_err.text()
    finally:
        dlg.close()


def test_physical_camera_count_excludes_virtual(monkeypatch) -> None:
    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.setattr(
        live,
        "friendly_camera_names",
        lambda: ["Integrated Webcam", "OBS Virtual Camera", "USB Camera"],
    )
    assert live._physical_camera_count() == 2
    assert live._is_virtual_camera_name("OBS Virtual Camera") is True
    assert live._is_virtual_camera_name("Integrated Webcam") is False


def test_live_engine_ignores_scroll(qtbot, services, monkeypatch):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr("imageguard.evaluation.neural_swap.neural_swap_error", lambda *_: "missing")
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    combo = dlg.cmb_burst_engine
    assert dlg._requested_engine() == "neural"
    combo.setCurrentIndex(combo.findData("neural_hyperswap"))
    for _ in range(combo.count()):
        wheel = QWheelEvent(
            QPointF(), QPointF(), QPoint(), QPoint(0, -120), Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.ScrollUpdate, False,
        )
        QApplication.sendEvent(combo, wheel)
    assert combo.currentData() == "neural_hyperswap"
    combo.setCurrentIndex(combo.findData("poisson"))
    assert dlg._requested_engine() == "poisson"
    dlg.close()


def test_live_pipeline_selector_switches_v1_v2_and_telemetry(qtbot, services, monkeypatch) -> None:
    import os

    from imageguard.ui.widgets import live_demo_dialog as live

    monkeypatch.delenv("IMAGEGUARD_LIVE_3D_PIPELINE", raising=False)
    monkeypatch.setattr(live, "load_live_pipeline_preference", lambda default="v1": default)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    try:
        assert hasattr(dlg, "cmb_live_pipeline")
        assert "IMAGEGUARD_LIVE_3D_PIPELINE" not in os.environ
        assert dlg.cmb_live_pipeline.currentData() == "v1"

        retired = []
        monkeypatch.setattr(dlg, "_retire_live_model", lambda: retired.append(True))
        monkeypatch.setattr(dlg, "_sync_idle_model", lambda: None)

        dlg.cmb_live_pipeline.setCurrentIndex(dlg.cmb_live_pipeline.findData("v2"))
        assert os.environ["IMAGEGUARD_LIVE_3D_PIPELINE"] == "v2"
        assert retired
        assert dlg._live_comp is None

        dlg.cmb_live_pipeline.setCurrentIndex(dlg.cmb_live_pipeline.findData("v1"))
        assert os.environ["IMAGEGUARD_LIVE_3D_PIPELINE"] == "v1"
        assert len(retired) >= 2
    finally:
        os.environ.pop("IMAGEGUARD_LIVE_3D_PIPELINE", None)
        dlg.close()


def test_det_worker_follows_pipeline_switch_between_v1_and_v2(
    qtbot, services, monkeypatch,
) -> None:
    """P1: đổi pipeline khi Live đang chạy phải có hiệu lực ngay ở detector."""
    import os
    from threading import Thread

    from imageguard.evaluation.face_3dmm import FaceObservation3D
    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_ONNX_TRACKER", "0")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_EVERY", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    dlg._live_model_shared = False
    monkeypatch.setattr(dlg, "_retire_live_model", lambda: None)
    monkeypatch.setattr(dlg, "_sync_idle_model", lambda: None)
    yunet_pts = np.float32([[60, 50], [140, 50], [100, 80], [75, 105], [125, 105]])
    yunet_box = (50, 30, 100, 90)
    yunet_det = (yunet_box, 0.95, yunet_pts)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = ((61, 50), (79, 50), (121, 50), (139, 50))
    mesh[[1, 61, 291]] = ((101, 77), (78, 104), (122, 104))
    mesh_anchor_pts = mesh_anchors(mesh).astype(np.float32)
    frame = np.full((120, 200, 3), 90, np.uint8)
    obs = FaceObservation3D.from_pose(
        np.eye(3), np.array([0.0, 0.0, -55.0]),
        anchors=np.tile(np.array([0.0, 0.0, -55.0]), (5, 1)),
        landmarks_2d=mesh, source="mediapipe_face_mesh",
    )

    class FakeTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)
        observation_3d = obs

        def detect(self, frame, *, foreground=None, timestamp_ms=None):
            return ((yunet_box, 1.0, mesh_anchor_pts.copy()), mesh)

        def close(self):
            pass

    monkeypatch.setattr(
        face_detect, "detect_faces_details", lambda frame, _max_side: [yunet_det]
    )
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._det_worker_stats = {}
    dlg._mesh_prewarmed_video = FakeTracker()
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 1
        dlg._cam_frame_cond.notify_all()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        qtbot.waitUntil(
            lambda: getattr(dlg, "_det_worker_stats", {}).get("seq") == 1, timeout=3000
        )
        assert dlg._live_metric_pose is None
        assert dlg._det_worker_stats["pose_source"] == "yunet"

        dlg.cmb_live_pipeline.setCurrentIndex(dlg.cmb_live_pipeline.findData("v2"))
        assert os.environ["IMAGEGUARD_LIVE_3D_PIPELINE"] == "v2"
        with dlg._cam_frame_lock:
            dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 2
            dlg._cam_frame_cond.notify_all()
        qtbot.waitUntil(
            lambda: getattr(dlg, "_det_worker_stats", {}).get("seq") == 2, timeout=3000
        )
        assert dlg._live_metric_pose is not None
        assert dlg._det_worker_stats["pose_source"] == "mesh_3d"

        dlg.cmb_live_pipeline.setCurrentIndex(dlg.cmb_live_pipeline.findData("v1"))
        with dlg._cam_frame_lock:
            dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 3
            dlg._cam_frame_cond.notify_all()
        qtbot.waitUntil(
            lambda: getattr(dlg, "_det_worker_stats", {}).get("seq") == 3, timeout=3000
        )
        assert dlg._live_metric_pose is None
        assert dlg._det_worker_stats["pose_source"] == "yunet"
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        os.environ.pop("IMAGEGUARD_LIVE_3D_PIPELINE", None)
        dlg.close()


def test_det_worker_reseeds_foreground_after_sustained_box_mismatch(
    qtbot, services, monkeypatch,
) -> None:
    """P3: tiến gần camera làm hộp mặt lớn >1.75x không được khóa cứng mãi."""
    from threading import Thread

    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_EVERY", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    frame = np.full((240, 320, 3), 90, np.uint8)
    small_det = ((60, 50, 70, 80), 0.95, np.zeros((5, 2), np.float32))
    big_det = ((20, 20, 180, 190), 0.95, np.zeros((5, 2), np.float32))
    current = {"face": small_det}
    mesh = np.zeros((478, 2), np.float32)
    anchors = np.zeros((5, 2), np.float32)

    class FakeTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)

        def detect(self, frame, *, foreground=None, timestamp_ms=None):
            box = foreground if foreground is not None else small_det[0]
            return ((box, 1.0, anchors.copy()), mesh)

        def close(self):
            pass

    monkeypatch.setattr(
        face_detect, "detect_faces_details", lambda frame, _max_side: [current["face"]]
    )
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._det_worker_stats = {}
    dlg._mesh_prewarmed_video = FakeTracker()
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 1
        dlg._cam_frame_cond.notify_all()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        qtbot.waitUntil(lambda: dlg._det_latest is not None and dlg._det_latest[0] == 1, timeout=3000)
        assert dlg._det_latest[2][0] == small_det[0]
        current["face"] = big_det
        for seq in range(2, 14):
            with dlg._cam_frame_lock:
                dlg._cam_latest_frame, dlg._cam_frame_seq = frame, seq
                dlg._cam_frame_cond.notify_all()
            qtbot.waitUntil(
                lambda s=seq: dlg._det_latest is not None and dlg._det_latest[0] == s,
                timeout=3000,
            )
        det = dlg._det_latest[2]
        assert det is not None and det[0] == big_det[0]
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_meet_camera_rejects_ambiguous_high_index_when_names_unavailable(
    qtbot, services, monkeypatch, tmp_path,
) -> None:
    """P6: index > 0 khi không đọc được tên camera phải fail-closed, không chỉ cảnh báo."""
    from imageguard.ui.widgets import live_demo_dialog as live
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    monkeypatch.setattr(live, "save_preferred_camera", lambda *_a, **_k: None)
    monkeypatch.setattr(live, "friendly_camera_names", lambda: ["Integrated Webcam"])
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    donor = tmp_path / "donor.png"
    assert cv2.imwrite(str(donor), np.zeros((16, 16, 3), np.uint8))
    dlg.cmb_donor.addItem("Donor", str(donor))
    dlg.cmb_donor.setCurrentIndex(dlg.cmb_donor.count() - 1)
    dlg.cmb_camera.addItem("Camera #2", 2)
    dlg.cmb_camera.setCurrentIndex(dlg.cmb_camera.findData(2))
    monkeypatch.setattr(
        dlg, "start_live_preview", lambda: pytest.fail("không được mở camera có thể là OBS")
    )
    try:
        dlg._start_meet_camera()
        assert "index camera" in dlg.lbl_err.text()
        assert not dlg.chk_virtual_cam.isChecked()
    finally:
        dlg.close()


def test_det_worker_survives_hybrid_combine_error(qtbot, services, monkeypatch) -> None:
    """P7: lỗi combine hybrid chỉ rơi về pose dày, không giết thread detector."""
    from threading import Thread

    from imageguard.evaluation import face_3dmm
    from imageguard.evaluation.face_mesh import mesh_anchors
    from imageguard.forensics.ml import face_detect
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    monkeypatch.setenv("IMAGEGUARD_LIVE_ONNX_TRACKER", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_YUNET_EVERY", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    monkeypatch.setenv("IMAGEGUARD_SWAP_PROVIDER", "cpu")
    frame = np.full((120, 200, 3), 90, np.uint8)
    yunet_pts = np.float32([[60, 50], [140, 50], [100, 80], [75, 105], [125, 105]])
    yunet_box = (50, 30, 100, 90)
    yunet_det = (yunet_box, 0.95, yunet_pts)
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = ((61, 50), (79, 50), (121, 50), (139, 50))
    mesh[[1, 61, 291]] = ((101, 77), (78, 104), (122, 104))
    mesh_anchor_pts = mesh_anchors(mesh).astype(np.float32)
    dense_obs = face_3dmm.FaceObservation3D.from_pose(
        np.eye(3), np.array([0.0, 0.0, -55.0]),
        anchors=np.tile(np.array([0.0, 0.0, -55.0]), (5, 1)),
        landmarks_2d=mesh, source="mediapipe_face_mesh",
    )
    onnx_obs = face_3dmm.FaceObservation3D(
        rotation=np.eye(3), translation=np.array([0.0, 0.0, -55.0]),
        anchors=np.tile(np.array([0.0, 0.0, -55.0]), (5, 1)),
        source="insightface_68", landmarks_2d=mesh, detected_box=yunet_box,
    )
    captured = {"called": 0}

    class FakeTracker:
        depth = np.zeros(478, np.float32)
        view_direction = (0.0, 0.0, 1.0)
        observation_3d = dense_obs

        def detect(self, frame, *, foreground=None, timestamp_ms=None):
            return ((yunet_box, 1.0, mesh_anchor_pts.copy()), mesh)

        def close(self):
            pass

    class FakeSession:
        def get_providers(self):
            return ["CPUExecutionProvider"]

    class FakeModels:
        def __init__(self) -> None:
            self.sessions = {key: FakeSession() for key in ("scrfd", "1k3d68", "2d106det")}

        def close(self):
            pass

    class FakeModelsClass:
        @staticmethod
        def discover(*_a, **_k):
            return FakeModels()

    class FakeOnnxTracker:
        def __init__(self, **_kwargs) -> None:
            pass

        def detect_observation(self, frame, *, foreground=None):
            captured["called"] += 1
            return onnx_obs

        def close(self):
            pass

    monkeypatch.setattr(face_3dmm, "Onnx3DModels", FakeModelsClass)
    monkeypatch.setattr(face_3dmm, "Unified3DTracker", FakeOnnxTracker)
    def fail_combine(*_args, **_kwargs):
        raise RuntimeError("synthetic hybrid error")

    monkeypatch.setattr(face_3dmm, "combine_hybrid_observation", fail_combine)
    monkeypatch.setattr(
        face_detect, "detect_faces_details", lambda frame, _max_side: [yunet_det]
    )
    dlg._live_running.set()
    dlg._live_mesh_requested = True
    dlg._det_worker_stats = {}
    dlg._mesh_prewarmed_video = FakeTracker()
    with dlg._cam_frame_lock:
        dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 1
        dlg._cam_frame_cond.notify_all()
    worker = Thread(target=dlg._det_worker, args=(dlg._live_open_gen,), daemon=True)
    worker.start()
    try:
        qtbot.waitUntil(
            lambda: getattr(dlg, "_det_worker_stats", {}).get("seq") == 1, timeout=3000
        )
        assert worker.is_alive()
        assert dlg._det_worker_stats["pose_source"] == "mesh_3d"
        assert dlg._live_metric_pose is not None
        with dlg._cam_frame_lock:
            dlg._cam_latest_frame, dlg._cam_frame_seq = frame, 2
            dlg._cam_frame_cond.notify_all()
        qtbot.waitUntil(
            lambda: getattr(dlg, "_det_worker_stats", {}).get("seq") == 2, timeout=3000
        )
        assert worker.is_alive()
        assert captured["called"] >= 2
    finally:
        dlg._live_running.clear()
        with dlg._cam_frame_lock:
            dlg._cam_frame_cond.notify_all()
        worker.join(timeout=2.0)
        dlg.close()


def test_live_model_failure_clears_pending_even_before_ready(
    qtbot, services, monkeypatch,
) -> None:
    """P8: failure_now phải clear pending OBS dù _live_swap_ready đã False."""
    from types import SimpleNamespace

    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(dlg)
    raw = np.zeros((32, 40, 3), np.uint8)
    pasted = np.full_like(raw, 255)
    cleared, sent = [], []
    dlg._vcam = SimpleNamespace(clear_pending=lambda: cleared.append(True), close=lambda **_: True)
    monkeypatch.setattr(dlg, "_send_virtual_camera", lambda frame: sent.append(frame))
    dlg._live_swap_ready = False
    dlg._live_vcam_early_sent.append(pasted)
    dlg._live_model_failure = "Tiến trình gắn mặt bị gián đoạn."
    dlg._present_live_frame(raw, (pasted, "", True), 0.0)
    assert cleared == [True]
    assert dlg._live_vcam_early_sent == []
    assert sent == [raw]
