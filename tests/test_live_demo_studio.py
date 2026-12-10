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


@pytest.fixture()
def services(tmp_path: Path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "demo.db", artifacts_root=tmp_path / "art")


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
    dlg._on_live_tick()
    assert (
        dlg.lbl_preview.pixmap() is not None and not dlg.lbl_preview.pixmap().isNull()
    )
    assert "FPS" in dlg.lbl_probe_info.text()

    dlg.rad_usb.setChecked(True)
    assert not dlg._live_timer.isActive()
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
    assert "Δ =" in dlg.lbl_delta.text()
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


def test_live_demo_studio_lifecycle_stops_live_and_joins_thread(
    qtbot, services, tmp_path: Path
) -> None:
    """``reject()``/``closeEvent()`` đặt ``_closed``, dừng live, join thread và đóng swapper."""
    import threading

    analysis, _ = services
    dlg = LiveDemoStudioDialog(analysis, out_dir=tmp_path)
    qtbot.addWidget(dlg)

    class _MockCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def release(self) -> None:
            self.released = True

    class _MockSwapper:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    gate = threading.Event()
    finished = threading.Event()

    def _bg() -> None:
        gate.wait(timeout=2.0)
        finished.set()

    thread = threading.Thread(target=_bg, daemon=True)
    cap = _MockCap()
    swapper = _MockSwapper()
    dlg._live_cap = cap
    dlg._live_running.set()
    dlg._live_timer.start()
    dlg._live_neural_thread = thread
    dlg._live_rt_swappers["k"] = swapper
    thread.start()
    gate.set()

    dlg.reject()
    assert dlg._closed is True
    assert not dlg._live_running.is_set()
    assert not dlg._live_timer.isActive()
    assert cap.released is True
    assert finished.is_set()
    assert not thread.is_alive()
    assert swapper.closed is True
    assert dlg._live_rt_swappers == {}


def test_live_realtime_swapper_uses_quality_chain(qtbot, services, monkeypatch, tmp_path) -> None:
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
    try:
        assert dlg.chk_live_restore.isChecked() in (True, False)  # không crash
        dlg.chk_live_restore.setChecked(True)
        rt1 = dlg._get_realtime_swapper(donor)
        assert created[-1]["use_xseg"] is True
        assert created[-1]["use_laplacian"] is True
        assert created[-1]["restore"] is True
        assert created[-1]["restore_every"] == 3
        assert rt1 is dlg._get_realtime_swapper(donor)  # cache trùng key
        assert len(created) == 1

        dlg.chk_live_restore.setChecked(False)
        rt2 = dlg._get_realtime_swapper(donor)
        assert created[-1]["restore"] is False
        assert rt2 is not rt1  # đổi cờ restore -> cache key khác
        assert len(created) == 2
        assert created[-1]["max_reproj_px"] >= 5.0
    finally:
        dlg.close()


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

    def apply_swap(frame, det):
        observed.append((frame, det))
        return frame, "", True

    def track_translation(before, after, bbox, landmarks):
        assert before is detected_frame and after is latest_frame
        assert bbox == detection[0] and landmarks is detection[2]
        return landmarks + [9, 3]

    monkeypatch.setattr(tracker, "track_face_translation", track_translation)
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

        def swap(self, frame, *, crop_only):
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
    monkeypatch.setattr(dlg, "_get_realtime_swapper", lambda path, **_kw: FakeSwapper(path))
    old_donor, new_donor = tmp_path / "old.png", tmp_path / "new.png"

    def schedule(frame_id: int, donor: Path) -> None:
        dlg._schedule_live_neural_swap(np.full((4, 4, 3), frame_id, np.uint8), donor)

    try:
        schedule(1, old_donor)
        assert started_first.wait(2.0)
        schedule(2, old_donor)
        dlg._reset_live_swap()
        schedule(3, new_donor)
        schedule(4, new_donor)
        # Camera capture can publish a newer frame without waiting for a UI tick.
        dlg._cam_latest_frame = np.full((4, 4, 3), 5, np.uint8)
        release_first.set()
        assert started_latest.wait(2.0)
        assert calls == [("old.png", 1), ("new.png", 5)]
        assert dlg._live_neural_result is None
        release_latest.set()
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert int(dlg._live_neural_result[0, 0, 0]) == 5
        schedule(5, new_donor)
        qtbot.waitUntil(lambda: not dlg._live_neural_busy)
        assert calls == [("old.png", 1), ("new.png", 5)]
    finally:
        release_first.set()
        release_latest.set()
        dlg.close()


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
            lambda _f, det=None, mesh=None, mesh_current=False: (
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
