"""Tests cho các tính năng hoàn thiện app đồ án sinh viên: Demo Samples, IPKit Lab, Presets & Metrics."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt

from imageguard.core.config import load_thresholds
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.io import safe_open
from imageguard.core.models import AlgorithmResult
from imageguard.enhancement.derive import derive
from imageguard.ui.widgets.camera_dialog import (
    CameraCaptureDialog,
    analyze_camera_frame_ipkit,
)
from imageguard.ui.widgets.sample_dialog import (
    SampleGeneratorDialog,
    generate_demo_sample,
)
from imageguard.ui.widgets.verdict_panel import MethodCard


@pytest.fixture()
def services(tmp_path: Path):
    from imageguard.ui.app import build_services

    return build_services(db_path=tmp_path / "t.db", artifacts_root=tmp_path / "art")


@pytest.mark.parametrize("kind", ["copymove", "splicing", "deepfake", "clean", "jpeg"])
def test_generate_demo_samples_valid_png(tmp_path: Path, kind: str) -> None:
    path, methods = generate_demo_sample(kind, out_dir=tmp_path)
    assert path.is_file()
    assert len(methods) >= 3
    doc = safe_open(path, load_thresholds())
    assert doc.width >= 256 and doc.height >= 256


def test_sample_generator_dialog_flow(qtbot, tmp_path: Path) -> None:
    dlg = SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.rad_deepfake.setChecked(True)
    dlg.create_now()
    assert dlg.generated_path is not None and dlg.generated_path.is_file()
    assert "deepfake" in dlg.recommended_methods
    assert {"deepfake_ml", "deepfake_screen", "deepfake_ensemble"} <= set(dlg.recommended_methods)


def test_sample_generator_exposes_jpeg_sample(qtbot, tmp_path: Path) -> None:
    dlg = SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    assert hasattr(dlg, "rad_jpeg")
    dlg.rad_jpeg.setChecked(True)
    assert dlg._selected_kind() == "jpeg"
    dlg.create_now()
    assert dlg.generated_path is not None and dlg.generated_path.is_file()
    assert dlg.generated_path.suffix == ".jpg"
    assert "ela" in dlg.recommended_methods


def test_analyze_gallery_opens_selected_jpeg(qtbot, services, tmp_path, monkeypatch) -> None:
    from imageguard.ui.main_window import MainWindow
    from imageguard.ui.widgets.sample_gallery import SampleGalleryDialog

    monkeypatch.chdir(tmp_path)
    sample_dir = tmp_path / "data" / "demo_samples"

    def select_jpeg(dialog):
        assert not sample_dir.exists()
        assert dialog.samples.count() >= 5
        jpeg_item = None
        for index in range(dialog.samples.count()):
            item = dialog.samples.item(index)
            assert not item.icon().isNull()
            if item.data(Qt.ItemDataRole.UserRole) == "jpeg":
                jpeg_item = item
        assert jpeg_item is not None
        dialog.samples.itemActivated.emit(jpeg_item)
        return dialog.result()

    monkeypatch.setattr(SampleGalleryDialog, "exec", select_jpeg)
    window = MainWindow(*services)
    qtbot.addWidget(window)
    window.analyze.btn_open_sample.click()

    path = window.analyze._path
    assert path is not None and path.suffix == ".jpg"
    assert len(list(sample_dir.iterdir())) == 1
    assert window.analyze._doc is not None
    assert window.analyze.btn_run.isEnabled()
    assert "ela" in window.analyze._methods()
    window.analyze.btn_preset_default.click()
    assert window.analyze._methods() == ["keypoint", "block", "ela"]


def test_camera_enhance_operators_and_no_lab_clutter(qtbot, services) -> None:
    from imageguard.ui.main_window import MainWindow

    rng = np.random.default_rng(11)
    single = rng.integers(25, 220, (96, 128, 3), dtype=np.uint8)
    out_single, meta_single = derive(
        single, "cam_calibrate", {"gamma": 0.85, "clip_limit": 0.04, "boost_k": 1.3}
    )
    assert out_single.dtype == np.uint8 and out_single.shape == single.shape
    assert meta_single["dual_matched"] is False

    dual = np.hstack(
        [
            rng.integers(15, 95, (128, 160, 3), dtype=np.uint8),
            rng.integers(120, 235, (128, 160, 3), dtype=np.uint8),
        ]
    )
    out_dual, meta_dual = derive(
        dual, "cam_calibrate", {"gamma": 0.85, "clip_limit": 0.04, "boost_k": 1.3}
    )
    assert out_dual.dtype == np.uint8 and out_dual.shape == dual.shape
    assert meta_dual["dual_matched"] is True

    out_freq, meta_freq = derive(
        single, "freq_sharpen", {"d0": 35, "strength": 1.4, "median_k": 3}
    )
    assert out_freq.dtype == np.uint8 and out_freq.shape == single.shape
    assert meta_freq["kind"] == "freq_sharpen"

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)
    assert not hasattr(w.analyze, "btn_ipkit_lab")
    assert not hasattr(w.enhance, "btn_ipkit_lab")
    assert w.enhance.combo_op.findData("cam_calibrate") >= 0
    assert w.enhance.combo_op.findData("freq_sharpen") >= 0


def test_camera_frame_ipkit_diagnostics_single_and_dual() -> None:
    rng = np.random.default_rng(21)
    single = rng.integers(30, 220, (120, 160, 3), dtype=np.uint8)
    s_txt = analyze_camera_frame_ipkit(single, is_dual=False)
    assert "Chẩn đoán cảm biến:" in s_txt and "Ngưỡng tách nền:" in s_txt

    dual = np.hstack(
        [
            rng.integers(20, 120, (120, 160, 3), dtype=np.uint8),
            rng.integers(100, 235, (120, 160, 3), dtype=np.uint8),
        ]
    )
    d_txt = analyze_camera_frame_ipkit(dual, is_dual=True)
    assert "Ảnh ghép 2 Camera" in d_txt and "sau hiệu chuẩn:" in d_txt


def test_analyze_presets_and_send_to_enhance(qtbot, services, valid_png: Path) -> None:
    from imageguard.ui.main_window import MainWindow

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)
    a = w.analyze
    assert not a.btn_send_enhance.isEnabled()

    assert set(a._methods()) == {"keypoint", "block", "ela"}
    a.btn_preset_all.click()
    from imageguard.ui.method_presets import ALL_ANALYZE_METHODS

    assert set(a._methods()) == set(ALL_ANALYZE_METHODS)

    a.btn_preset_camera.click()
    from imageguard.ui.method_presets import CAMERA_AI_METHODS

    assert set(a._methods()) == set(CAMERA_AI_METHODS)
    a._set_running(True)
    assert not a.btn_open_sample.isEnabled()
    assert not a.btn_video.isEnabled()
    assert not a.chk_trufor.isEnabled()
    assert not a.chk_dfsbi.isEnabled()
    assert not a.chk_dfeffort.isEnabled()
    assert not a.chk_dfml.isEnabled()
    assert not a.chk_dfscreen.isEnabled()
    assert not a.chk_dfens.isEnabled()
    assert not a.chk_aigen.isEnabled()
    if hasattr(a, "chk_dfphys"):
        assert not a.chk_dfphys.isEnabled()
    if hasattr(a, "chk_dfmc"):
        assert not a.chk_dfmc.isEnabled()
    a._set_running(False)
    assert a.btn_open_sample.isEnabled()
    assert a.btn_video.isEnabled()
    assert a.chk_trufor.isEnabled()
    assert a.chk_dfsbi.isEnabled()
    assert a.chk_dfeffort.isEnabled()
    assert a.chk_dfml.isEnabled()
    assert a.chk_dfscreen.isEnabled()
    assert a.chk_dfens.isEnabled()
    assert a.chk_aigen.isEnabled()
    if hasattr(a, "chk_dfphys"):
        assert a.chk_dfphys.isEnabled()
    if hasattr(a, "chk_dfmc"):
        assert a.chk_dfmc.isEnabled()

    a.btn_preset_default.click()
    assert set(a._methods()) == {"keypoint", "block", "ela"}

    a.load_path(valid_png)
    assert set(a._methods()) == {"keypoint", "block", "ela"}
    assert a.btn_send_enhance.isEnabled()
    a.btn_send_enhance.click()

    assert w.tabs.currentWidget() is w.enhance
    assert w.enhance._path == valid_png
    assert w.enhance.combo_op.currentData() == "super_res"


def _face_open_blocker() -> str | None:
    face = Path("data/deepfake-coc-pilot/case-03.png")
    if not face.is_file():
        return "labeled CoC face image not installed"
    from imageguard.forensics.ml.face_detect import yunet_integrity_error

    if yunet_integrity_error() is not None:
        return "YuNet ONNX missing or integrity mismatch"
    return None


@pytest.mark.skipif(
    _face_open_blocker() is not None,
    reason=_face_open_blocker() or "face-open assets unavailable",
)
def test_opening_face_image_enables_deepfake_screening(qtbot, services) -> None:
    from imageguard.ui.main_window import MainWindow
    from imageguard.ui.method_presets import DEEPFAKE_SCREENING_METHODS

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)
    a = w.analyze
    a.btn_preset_default.click()
    assert set(a._methods()) == {"keypoint", "block", "ela"}
    a.load_path(Path("data/deepfake-coc-pilot/case-03.png"))
    methods = set(a._methods())
    assert {"keypoint", "block", "ela"} <= methods
    from imageguard.forensics.ml import deepfake_effort as _dfe

    expected_screening = set(DEEPFAKE_SCREENING_METHODS)
    if (
        not Path(_dfe.MODEL_PATH).is_file()
        or Path(_dfe.MODEL_PATH).stat().st_size != _dfe.MODEL_BYTES
    ):
        expected_screening.discard("deepfake_effort")
    assert expected_screening <= methods
    qtbot.waitUntil(lambda: a._pool.activeThreadCount() == 0, timeout=10000)


def test_enhance_displays_quality_metrics(qtbot, services, valid_png: Path) -> None:
    from imageguard.ui.main_window import MainWindow

    analysis, history = services
    w = MainWindow(analysis, history)
    qtbot.addWidget(w)
    e = w.enhance
    e.load_path(valid_png)
    e._cancel_event.clear()
    derived = np.clip(e._doc.array.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    e._on_result((derived, {}))

    assert not e.lbl_metrics.isHidden()
    txt = e.lbl_metrics.text()
    assert "PSNR=" in txt
    assert "SSIM=" in txt
    assert "Laplacian" in txt


def test_camera_dialog_probe_ports_updates_usb_spin(qtbot, tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        "imageguard.ui.widgets.camera_dialog.probe_camera_indices",
        lambda max_index=4: [0, 2],
    )
    dlg = CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(dlg)
    dlg.probe_ports()
    qtbot.waitUntil(lambda: dlg._worker is None)
    assert dlg.spin_usb.value() == 2
    assert "[0, 2]" in dlg.lbl_probe_info.text()


def test_method_card_shows_duration_and_evidence(qtbot) -> None:
    res = AlgorithmResult(
        method=MethodName.DEEPFAKE_CUES,
        verdict=Verdict.NO_INDICATION,
        score=0.22,
        score_definition="4 trụ cột DIP",
        evidence={"variant": "dip_4pillar_deepfake_cues", "roi_source": "skin_haar_dip", "lbp_chi2": 0.0123},
        limitations=["signal khám phá"],
        duration_ms=42,
    )
    card = MethodCard(res)
    qtbot.addWidget(card)
    from PySide6.QtWidgets import QLabel

    blob = "\n".join(lbl.text() for lbl in card.findChildren(QLabel))
    assert "42 ms" in blob
    assert "roi_source=skin_haar_dip" in blob
    assert "lbp_chi2=0.0123" in blob


def test_default_image_start_dir_prefers_sample_folders(
    tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.screens.analyze import _default_image_start_dir

    monkeypatch.chdir(tmp_path)
    assert _default_image_start_dir() == ""

    sources_dir = tmp_path / "data" / "demo_output" / "sources"
    sources_dir.mkdir(parents=True)
    (sources_dir / "portrait.png").write_bytes(b"png")
    got_sources = Path(_default_image_start_dir())
    assert got_sources.is_absolute() and got_sources == sources_dir.resolve()

    synth_dir = tmp_path / "data" / "synth_eval"
    synth_dir.mkdir(parents=True)
    (synth_dir / "sample_O.png").write_bytes(b"png")
    got_synth = Path(_default_image_start_dir())
    assert got_synth.is_absolute() and got_synth == synth_dir.resolve()

    comofod_dir = tmp_path / "data" / "comofod_examples"
    comofod_dir.mkdir(parents=True)
    (comofod_dir / "028_F.png").write_bytes(b"png")
    got_comofod = Path(_default_image_start_dir())
    assert got_comofod.is_absolute() and got_comofod == comofod_dir.resolve()

    bmc_dir = tmp_path / "data" / "bo_mau_chuan" / "01_copy_move_comofod"
    bmc_dir.mkdir(parents=True)
    (bmc_dir / "006_F.png").write_bytes(b"png")
    got_bmc = Path(_default_image_start_dir())
    assert got_bmc.is_absolute() and got_bmc == bmc_dir.resolve()

    custom_dir = tmp_path / "custom_imgs"
    custom_dir.mkdir()
    current = custom_dir / "test.jpg"
    got_custom = Path(_default_image_start_dir(current))
    assert got_custom.is_absolute() and got_custom == custom_dir.resolve()


def test_analyze_compare_modes_and_auto_paired_original(
    qtbot, services, tmp_path: Path
) -> None:
    import cv2

    from imageguard.ui.main_window import MainWindow

    orig = np.full((64, 80, 3), 120, dtype=np.uint8)
    forged = orig.copy()
    forged[10:30, 15:45] = (40, 200, 220)
    ok_o, buf_o = cv2.imencode(".png", orig)
    ok_f, buf_f = cv2.imencode(".png", forged)
    assert ok_o and ok_f
    orig_p = tmp_path / "028_O.png"
    forged_p = tmp_path / "028_F.png"
    orig_p.write_bytes(buf_o.tobytes())
    forged_p.write_bytes(buf_f.tobytes())

    window = MainWindow(*services)
    qtbot.addWidget(window)
    window.show()
    a = window.analyze
    a.load_path(forged_p)
    assert a._compare_orig_path == orig_p
    assert "028_O.png" in a.lbl_orig_badge.text()

    a.btn_view_side.click()
    assert a.orig_pane.isVisible()
    assert a.orig_canvas._base is not None

    a.btn_view_wipe.click()
    assert a.top_wipe_row.isVisible()
    assert not a.orig_pane.isVisible()
    assert a.canvas._overlay is not None

    a.btn_view_single.click()
    assert not a.orig_pane.isVisible()
    assert not a.top_wipe_row.isVisible()
    assert a.canvas._base is not None


def test_sample_gallery_lists_and_selects_local_samples(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.widgets.sample_gallery import SampleGalleryDialog

    monkeypatch.chdir(tmp_path)
    img = np.full((64, 64, 3), 140, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    png_bytes = buf.tobytes()

    synth_dir = tmp_path / "data" / "synth_eval"
    synth_dir.mkdir(parents=True)
    forged = synth_dir / "medium_0000_F.png"
    forged.write_bytes(png_bytes)
    (synth_dir / "medium_0000_M.png").write_bytes(png_bytes)

    mf_dir = tmp_path / "data" / "modelforge_audit_holdout_fixed"
    mf_dir.mkdir(parents=True)
    mf_orig = mf_dir / "erase_0000_O.png"
    mf_orig.write_bytes(png_bytes)

    src_dir = tmp_path / "data" / "demo_output" / "sources"
    src_dir.mkdir(parents=True)
    portrait = src_dir / "portrait_01.png"
    portrait.write_bytes(png_bytes)

    dlg = SampleGalleryDialog()
    qtbot.addWidget(dlg)
    assert dlg.samples.count() == 8  # 5 built-in + 3 local (mask excluded)

    local_paths = {}
    for i in range(dlg.samples.count()):
        item = dlg.samples.item(i)
        assert not item.icon().isNull()
        data = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(data, tuple):
            local_paths[data[0].resolve()] = item

    assert forged.resolve() in local_paths
    assert mf_orig.resolve() in local_paths
    assert portrait.resolve() in local_paths
    assert (synth_dir / "medium_0000_M.png").resolve() not in local_paths

    dlg.samples.itemActivated.emit(local_paths[forged.resolve()])
    assert dlg.selected_path is not None and dlg.selected_path.resolve() == forged.resolve()
    assert not (tmp_path / "data" / "demo_samples").exists()


def test_sample_gallery_discovers_all_groups_dedups_and_filters(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.widgets.sample_gallery import (
        SampleGalleryDialog,
        _discover_local_sample_entries,
    )

    monkeypatch.chdir(tmp_path)

    def _png(seed: int) -> bytes:
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    # Holdout splicing + erase + move + duplicate target
    holdout = tmp_path / "data" / "modelforge_audit_holdout_fixed"
    holdout.mkdir(parents=True)
    (holdout / "splice_foreign_0003_F.png").write_bytes(_png(1))
    (holdout / "splice_keep_0002_F.png").write_bytes(_png(2))
    (holdout / "erase_0000_F.png").write_bytes(_png(3))
    (holdout / "move_0001_F.png").write_bytes(_png(4))
    orig_bytes = _png(5)
    (holdout / "erase_0000_O.png").write_bytes(orig_bytes)

    # Train split
    train = tmp_path / "data" / "modelforge_audit_train_fixed"
    train.mkdir(parents=True)
    (train / "splice_foreign_0007_F.png").write_bytes(_png(6))
    (train / "move_0009_F.png").write_bytes(_png(7))

    # SDFVD real/fake numeric sorting (3 before 10)
    sdfvd_fake = tmp_path / "data" / "deepfake_test_pack" / "fake"
    sdfvd_real = tmp_path / "data" / "deepfake_test_pack" / "real"
    sdfvd_fake.mkdir(parents=True)
    sdfvd_real.mkdir(parents=True)
    (sdfvd_fake / "sdfvd_fake_vs10.png").write_bytes(_png(10))
    (sdfvd_fake / "sdfvd_fake_vs3.png").write_bytes(_png(11))
    (sdfvd_real / "sdfvd_real_v10.png").write_bytes(_png(12))
    (sdfvd_real / "sdfvd_real_v3.png").write_bytes(_png(13))

    # Sources + legacy
    legacy = tmp_path / "data" / "demo_output" / "sources" / "legacy"
    legacy.mkdir(parents=True)
    (legacy / "web_portrait_01.jpg").write_bytes(_png(14))
    (legacy / "web_portrait_02.png").write_bytes(_png(15))

    # Full-frame swap kept, duplicate mesh in same folder deduplicated, 256 crop excluded
    demo_out = tmp_path / "data" / "demo_output"
    swap_bytes = _png(16)
    (demo_out / "plan_ablate_hyperswap_male.png").write_bytes(swap_bytes)
    (demo_out / "plan_baseline_hyperswap_mesh.png").write_bytes(swap_bytes)
    (demo_out / "plan_crop_hyperswap_male.png").write_bytes(_png(17))

    # demo_samples: real webcam kept, synthetic duplicate skipped
    demo_samples = tmp_path / "data" / "demo_samples"
    demo_samples.mkdir(parents=True)
    (demo_samples / "demo_faceswap_abc123.png").write_bytes(_png(18))
    (demo_samples / "demo_live_orig_abc123.png").write_bytes(_png(19))
    (demo_samples / "demo_copymove_dup123.png").write_bytes(_png(20))

    # CoMoFoD static-object examples: _F -> copymove, _O -> original, _B mask excluded
    como = tmp_path / "data" / "comofod_examples"
    como.mkdir(parents=True)
    (como / "028_F.png").write_bytes(_png(21))
    (como / "028_O.png").write_bytes(_png(22))
    (como / "028_B.png").write_bytes(_png(23))

    entries = _discover_local_sample_entries()
    names = [e.path.name for e in entries]
    assert "028_F.png" in names
    assert "028_O.png" in names
    assert "028_B.png" not in names
    assert "splice_foreign_0003_F.png" in names
    assert "splice_foreign_0007_F.png" in names
    assert "splice_keep_0002_F.png" in names
    assert "move_0009_F.png" in names
    assert "web_portrait_01.jpg" in names
    assert "web_portrait_02.png" in names
    assert "plan_ablate_hyperswap_male.png" in names
    assert "demo_faceswap_abc123.png" in names
    assert "demo_live_orig_abc123.png" in names
    # Excluded / deduplicated (same-folder duplicate + intermediate crop + synth dup)
    assert "plan_baseline_hyperswap_mesh.png" not in names
    assert "plan_crop_hyperswap_male.png" not in names
    assert "demo_copymove_dup123.png" not in names
    # CoMoFoD 028_F appears before synthetic shapes
    assert names.index("028_F.png") < names.index("splice_foreign_0003_F.png")
    # Natural numeric order for SDFVD
    assert names.index("sdfvd_fake_vs3.png") < names.index("sdfvd_fake_vs10.png")
    assert names.index("sdfvd_real_v3.png") < names.index("sdfvd_real_v10.png")

    dlg = SampleGalleryDialog()
    qtbot.addWidget(dlg)
    total = dlg.samples.count()
    assert total == 5 + len(entries)
    assert f"{total} / {total}" in dlg.lbl_count.text()

    # Filter to splicing category
    splice_idx = next(
        i for i in range(dlg.cmb_category.count()) if dlg.cmb_category.itemData(i) == "splicing"
    )
    dlg.cmb_category.setCurrentIndex(splice_idx)
    visible_splice = [
        dlg.samples.item(i)
        for i in range(total)
        if not dlg.samples.item(i).isHidden()
    ]
    assert len(visible_splice) == 4  # 2 splice_foreign + 1 splice_keep + 1 erase
    assert f"4 / {total}" in dlg.lbl_count.text()

    # Search filter inside splicing
    dlg.txt_search.setText("foreign")
    visible_foreign = [
        dlg.samples.item(i)
        for i in range(total)
        if not dlg.samples.item(i).isHidden()
    ]
    assert len(visible_foreign) == 2


def test_sample_gallery_filters_fau_masks_and_includes_coc(
    tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.widgets.sample_gallery import _discover_local_sample_entries

    monkeypatch.chdir(tmp_path)

    fau_dir = tmp_path / "data" / "fau_samples"
    fau_dir.mkdir(parents=True)
    # 3-channel opaque RGB PNG -> kept
    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    ok, rgb_buf = cv2.imencode(".png", rgb)
    assert ok
    (fau_dir / "disconnected_shift_copy.png").write_bytes(rgb_buf.tobytes())
    # 4-channel RGBA PNG cutout -> excluded
    rgba = np.full((32, 32, 4), 120, dtype=np.uint8)
    rgba[:, :, 3] = 0
    ok, rgba_buf = cv2.imencode(".png", rgba)
    assert ok
    (fau_dir / "dark_and_bright_1.png").write_bytes(rgba_buf.tobytes())
    # 1-channel grayscale mask -> excluded
    gray = np.full((32, 32), 255, dtype=np.uint8)
    ok, gray_buf = cv2.imencode(".png", gray)
    assert ok
    (fau_dir / "swan_1_alpha.png").write_bytes(gray_buf.tobytes())
    # _trim cutout even if RGB -> excluded by stem token
    (fau_dir / "barrier_1_trim.png").write_bytes(rgb_buf.tobytes())
    # Original scene RGB (distinct content so same-folder dedup keeps both) -> kept as original
    orig_rgb = np.full((32, 32, 3), 180, dtype=np.uint8)
    ok, orig_buf = cv2.imencode(".png", orig_rgb)
    assert ok
    (fau_dir / "sample_orig.png").write_bytes(orig_buf.tobytes())

    coc_fake = tmp_path / "data" / "coc_samples" / "fake"
    coc_real = tmp_path / "data" / "coc_samples" / "real"
    coc_fake.mkdir(parents=True)
    coc_real.mkdir(parents=True)
    coc_fake_rgb = np.full((32, 32, 3), 90, dtype=np.uint8)
    ok, coc_fake_buf = cv2.imencode(".png", coc_fake_rgb)
    assert ok
    coc_real_rgb = np.full((32, 32, 3), 210, dtype=np.uint8)
    ok, coc_real_buf = cv2.imencode(".png", coc_real_rgb)
    assert ok
    (coc_fake / "coc_fake_01.png").write_bytes(coc_fake_buf.tobytes())
    (coc_real / "coc_real_01.png").write_bytes(coc_real_buf.tobytes())

    entries = _discover_local_sample_entries()
    by_name = {e.path.name: e for e in entries}

    assert "disconnected_shift_copy.png" in by_name
    assert by_name["disconnected_shift_copy.png"].category == "copymove"
    assert "sample_orig.png" in by_name
    assert by_name["sample_orig.png"].category == "original"
    assert "dark_and_bright_1.png" not in by_name
    assert "swan_1_alpha.png" not in by_name
    assert "barrier_1_trim.png" not in by_name
    assert "coc_fake_01.png" in by_name
    assert by_name["coc_fake_01.png"].category == "deepfake"
    assert "coc_real_01.png" in by_name
    assert by_name["coc_real_01.png"].category == "original"


def test_analyze_and_enhance_responsive_no_horizontal_clipping(
    qtbot, services
) -> None:
    from PySide6.QtWidgets import QCheckBox, QPushButton, QScrollArea

    from imageguard.ui.main_window import MainWindow

    w = MainWindow(*services)
    qtbot.addWidget(w)

    for size in ((860, 620), (960, 680), (1200, 800)):
        w.resize(*size)
        w.show()
        w.tabs.setCurrentIndex(0)
        qtbot.wait(20)
        a = w.analyze
        a._set_view_mode("side")
        qtbot.wait(20)

        rscroll = next(s for s in a.findChildren(QScrollArea) if s is not a.cards_area)
        rw = rscroll.widget()
        assert rw.width() <= rscroll.viewport().width() + 2
        for ctrl in list(rw.findChildren(QPushButton)) + list(
            rw.findChildren(QCheckBox)
        ):
            if ctrl.isVisible():
                right_edge = ctrl.mapTo(rw, ctrl.rect().bottomRight()).x()
                assert right_edge <= rscroll.viewport().width() + 2, (
                    f"{ctrl.text()} clipped at {size}: {right_edge} > {rscroll.viewport().width()}"
                )
        sizes = a.canvas_splitter.sizes()
        assert abs(sizes[0] - sizes[1]) <= 4, f"Unbalanced split at {size}: {sizes}"
        assert not a.orig_canvas.horizontalScrollBar().isVisible()
        assert not a.canvas.horizontalScrollBar().isVisible()

        w.tabs.setCurrentIndex(1)
        qtbot.wait(20)
        escroll = w.enhance.findChildren(QScrollArea)[0]
        assert escroll.widget().width() <= escroll.viewport().width() + 2


def test_default_demo_start_dirs_and_bo_mau_chuan_pairing(
    tmp_path: Path, monkeypatch
) -> None:
    from imageguard.ui.screens.analyze import _find_paired_original
    from imageguard.ui.screens.enhance import _default_enhance_start_dir
    from imageguard.ui.widgets.batch_folder_dialog import _default_batch_start_dir
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog
    from imageguard.ui.widgets.sample_dialog import _default_sample_face_start_dir
    from imageguard.ui.widgets.video_deepfake_dialog import _default_face_start_dir

    monkeypatch.chdir(tmp_path)
    bm = tmp_path / "data" / "bo_mau_chuan"
    c01 = bm / "01_copy_move_comofod"
    c07 = bm / "07_anh_goc_chan_dung"
    c08 = bm / "08_khoi_phuc_va_ela"
    for d in (c01, c07, c08):
        d.mkdir(parents=True)
    (c01 / "006_O.png").write_bytes(b"o")
    (c01 / "006_F_JC7.jpg").write_bytes(b"f")
    (c01 / "098_O.png").write_bytes(b"o")
    (c01 / "098_F_IB2.png").write_bytes(b"f")
    (c08 / "098_F_IB2.png").write_bytes(b"f")

    assert _find_paired_original(c01 / "006_F_JC7.jpg") == c01 / "006_O.png"
    assert _find_paired_original(c01 / "098_F_IB2.png") == c01 / "098_O.png"
    assert Path(_default_enhance_start_dir()) == c08.resolve()
    assert Path(_default_batch_start_dir()) == bm.resolve()
    assert Path(_default_sample_face_start_dir("live_copymove")) == c01.resolve()
    assert Path(_default_sample_face_start_dir("faceswap")) == c07.resolve()
    assert Path(_default_face_start_dir()) == c07.resolve()
    assert Path(LiveDemoStudioDialog._default_donor_start_dir()) == c07.resolve()


def test_sample_gallery_interleaves_pairs_and_labels_variants(
    tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.widgets.sample_gallery import _discover_local_sample_entries

    monkeypatch.chdir(tmp_path)

    def _png(seed: int) -> bytes:
        arr = np.full((32, 32, 3), seed % 255, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    como = tmp_path / "data" / "comofod_examples"
    como.mkdir(parents=True)
    (como / "006_O.png").write_bytes(_png(10))
    (como / "006_F.png").write_bytes(_png(20))
    (como / "006_F_JC7.jpg").write_bytes(_png(30))
    (como / "028_O.png").write_bytes(_png(40))
    (como / "028_F.png").write_bytes(_png(50))

    bm02 = tmp_path / "data" / "bo_mau_chuan" / "02_copy_move_tong_hop"
    bm02.mkdir(parents=True)
    (bm02 / "easy_0000_F.png").write_bytes(_png(60))
    (bm02 / "easy_0000_O.png").write_bytes(_png(70))
    med_f = _png(80)
    (bm02 / "medium_0000_F.png").write_bytes(med_f)

    synth = tmp_path / "data" / "synth_eval"
    synth.mkdir(parents=True)
    (synth / "medium_0000_F.png").write_bytes(med_f)

    entries = _discover_local_sample_entries()
    names = [e.path.name for e in entries]
    by_name = {e.path.name: e for e in entries}

    assert names.index("028_F.png") + 1 == names.index("028_O.png")
    assert "ELA JPEG" in by_name["006_F_JC7.jpg"].label
    assert "easy_0000_F.png" in by_name
    assert "easy_0000_O.png" in by_name
    assert names.count("medium_0000_F.png") == 1


def test_all_dialogs_no_clipping_and_fast_gallery_open(qtbot, services, tmp_path: Path) -> None:
    import time

    from PySide6.QtWidgets import QPushButton, QScrollArea

    from imageguard.ui.widgets.camera_dialog import CameraCaptureDialog
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog
    from imageguard.ui.widgets.sample_dialog import SampleGeneratorDialog
    from imageguard.ui.widgets.sample_gallery import SampleGalleryDialog
    from imageguard.ui.widgets.video_deepfake_dialog import VideoDeepfakeDialog

    t0 = time.perf_counter()
    gallery = SampleGalleryDialog(out_dir=tmp_path)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    qtbot.addWidget(gallery)
    assert elapsed_ms < 1500.0, f"SampleGalleryDialog slow open: {elapsed_ms:.0f}ms"
    for i in range(gallery.samples.count()):
        assert not gallery.samples.item(i).icon().isNull()
    gallery.close()

    def _clipped_buttons(dlg) -> list[str]:
        bad: list[str] = []
        for b in dlg.findChildren(QPushButton):
            if not b.isVisible():
                continue
            par = b.parentWidget()
            sc_anc = None
            while par is not None and par is not dlg:
                if isinstance(par, QScrollArea):
                    sc_anc = par
                    break
                par = par.parentWidget()
            if sc_anc is not None and sc_anc.widget() is not None:
                lim = sc_anc.viewport().width()
                edge = b.mapTo(sc_anc.widget(), b.rect().bottomRight()).x()
            else:
                lim = dlg.width()
                edge = b.mapTo(dlg, b.rect().bottomRight()).x()
            if edge > lim + 4:
                bad.append(f"{b.text()[:22]}({edge}>{lim})")
        return bad

    vd = VideoDeepfakeDialog(services[0].cfg)
    qtbot.addWidget(vd)
    for sz in ((960, 680), (1320, 840)):
        vd.resize(*sz)
        vd.show()
        qtbot.wait(20)
        assert _clipped_buttons(vd) == [], f"VideoDeepfakeDialog clipped@{sz}: {_clipped_buttons(vd)}"
    vd.close()

    ld = LiveDemoStudioDialog(services[0])
    qtbot.addWidget(ld)
    assert ld.minimumSizeHint().width() <= 960
    for sz in ((960, 680), (1280, 800)):
        ld.resize(*sz)
        ld.show()
        qtbot.wait(20)
        assert _clipped_buttons(ld) == [], f"LiveDemoStudioDialog clipped@{sz}: {_clipped_buttons(ld)}"
    ld.close()

    cd = CameraCaptureDialog(out_dir=tmp_path)
    qtbot.addWidget(cd)
    assert cd.minimumSizeHint().width() <= 680
    cd.resize(700, 580)
    cd.show()
    qtbot.wait(20)
    assert _clipped_buttons(cd) == []
    cd.close()

    sd = SampleGeneratorDialog(out_dir=tmp_path)
    qtbot.addWidget(sd)
    assert sd.minimumSizeHint().width() <= 680
    sd.close()


def test_sample_gallery_includes_jpeg_ela_category(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.widgets.sample_gallery import SampleGalleryDialog

    monkeypatch.chdir(tmp_path)
    ela_dir = tmp_path / "data" / "bo_mau_chuan" / "03b_nen_jpeg_ela"
    ela_dir.mkdir(parents=True)
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    (ela_dir / "ela_jpeg_01_F.jpg").write_bytes(buf.tobytes())

    dlg = SampleGalleryDialog()
    qtbot.addWidget(dlg)
    ela_idx = dlg.cmb_category.findData("jpeg_ela")
    assert ela_idx >= 0
    dlg.cmb_category.setCurrentIndex(ela_idx)
    visible = [
        dlg.samples.item(i).text()
        for i in range(dlg.samples.count())
        if not dlg.samples.item(i).isHidden()
    ]
    assert any("ela_jpeg_01_F" in t for t in visible)


def test_sample_gallery_surfaces_celebdf_camera_live_and_fau_pairing(
    tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.screens.analyze import _find_paired_original
    from imageguard.ui.widgets.sample_gallery import _discover_local_sample_entries

    monkeypatch.chdir(tmp_path)

    def _png(seed: int) -> bytes:
        arr = np.full((32, 32, 3), seed % 255, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    fau = tmp_path / "data" / "fau_samples"
    fau.mkdir(parents=True)
    (fau / "scene_orig.png").write_bytes(_png(11))
    (fau / "scene_copy.png").write_bytes(_png(22))

    df_vid = tmp_path / "data" / "bo_mau_chuan" / "04b_deepfake_celebdf_dfd"
    df_vid.mkdir(parents=True)
    (df_vid / "celebdf_id0_0000_O.png").write_bytes(_png(33))
    (df_vid / "celebdf_id0_0000_F.png").write_bytes(_png(44))
    (df_vid / "dfd_01_exit_O.png").write_bytes(_png(55))
    (df_vid / "dfd_01_exit_F.png").write_bytes(_png(66))
    (df_vid / "multiface_smile_O.png").write_bytes(_png(77))
    (df_vid / "multiface_smile_F_vn01.png").write_bytes(_png(88))

    cam_live = tmp_path / "data" / "bo_mau_chuan" / "06b_camera_live_doi_chung"
    cam_live.mkdir(parents=True)
    (cam_live / "cam_live_t01_f33_O.png").write_bytes(_png(99))
    (cam_live / "cam_live_t01_f33_F.png").write_bytes(_png(111))

    entries = _discover_local_sample_entries()
    by_name = {e.path.name: e for e in entries}
    assert by_name["celebdf_id0_0000_F.png"].category == "deepfake"
    assert by_name["celebdf_id0_0000_O.png"].category == "original"
    assert by_name["dfd_01_exit_F.png"].category == "deepfake"
    assert by_name["multiface_smile_F_vn01.png"].category == "deepfake"
    assert by_name["cam_live_t01_f33_F.png"].category == "deepfake"
    assert by_name["cam_live_t01_f33_O.png"].category == "original"

    assert _find_paired_original(fau / "scene_copy.png") == fau / "scene_orig.png"
    assert (
        _find_paired_original(df_vid / "multiface_smile_F_vn01.png")
        == df_vid / "multiface_smile_O.png"
    )
    assert (
        _find_paired_original(cam_live / "cam_live_t01_f33_F.png")
        == cam_live / "cam_live_t01_f33_O.png"
    )


def test_sample_gallery_includes_06_faceswap_and_dedups_internal(
    tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.method_presets import DEMO_DEEPFAKE_METHODS
    from imageguard.ui.widgets.sample_gallery import _discover_local_sample_entries

    monkeypatch.chdir(tmp_path)

    def _png(seed: int) -> bytes:
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    fs_dir = tmp_path / "data" / "bo_mau_chuan" / "06_faceswap_doi_chung"
    fs_dir.mkdir(parents=True)
    case1_o = _png(2)
    case4_o = _png(8)
    payloads = {
        "case1_F.png": _png(1),
        "case1_O.png": case1_o,
        "case2_F.png": _png(3),
        "case2_O.png": _png(4),
        "case3_F.png": _png(5),
        "case3_O.png": case1_o,  # trùng nội dung với case1_O
        "case4_F.png": _png(7),
        "case4_O.png": case4_o,
        "case5_F.png": _png(9),
        "case5_O.png": _png(10),
        "case6_F.png": _png(11),
        "case6_O.png": case4_o,  # trùng nội dung với case4_O
    }
    for name, data in payloads.items():
        (fs_dir / name).write_bytes(data)

    entries = _discover_local_sample_entries()
    names = [e.path.name for e in entries]
    assert names == [
        "case1_F.png",
        "case1_O.png",
        "case2_F.png",
        "case2_O.png",
        "case3_F.png",
        "case4_F.png",
        "case4_O.png",
        "case5_F.png",
        "case5_O.png",
        "case6_F.png",
    ]
    by_name = {e.path.name: e for e in entries}
    assert by_name["case1_F.png"].category == "deepfake"
    assert by_name["case1_F.png"].label == "Face-Swap đối chứng (case1_F)"
    assert by_name["case1_O.png"].category == "original"
    assert by_name["case1_O.png"].label == "Ảnh gốc Face-Swap (case1_O)"
    assert by_name["case4_F.png"].category == "deepfake"
    assert by_name["case4_O.png"].category == "original"
    assert all(
        e.group_note == "data/bo_mau_chuan/06_faceswap_doi_chung" for e in entries
    )
    assert all(e.methods == DEMO_DEEPFAKE_METHODS for e in entries)


def test_sample_gallery_dedups_evidence_and_06_same_content(
    tmp_path: Path, monkeypatch
) -> None:
    import cv2

    from imageguard.ui.widgets import sample_gallery

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sample_gallery, "model_root", lambda: tmp_path.resolve())

    def _png(seed: int) -> bytes:
        rng = np.random.default_rng(seed)
        arr = rng.integers(0, 255, size=(32, 32, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", arr)
        assert ok
        return buf.tobytes()

    shared_f = _png(31)
    shared_o = _png(32)
    evidence_only = _png(33)

    ev_dir = tmp_path / "docs" / "evidence"
    ev_dir.mkdir(parents=True)
    (ev_dir / "case1_portrait_p11_swapped.png").write_bytes(shared_f)
    (ev_dir / "case1_portrait_p11_target.png").write_bytes(shared_o)
    (ev_dir / "case9_portrait_x_swapped.png").write_bytes(evidence_only)

    # Chưa có 06: docs/evidence vẫn hoạt động như nguồn dự phòng.
    entries_ev = sample_gallery._discover_local_sample_entries()
    assert [e.path.name for e in entries_ev] == [
        "case1_portrait_p11_swapped.png",
        "case1_portrait_p11_target.png",
        "case9_portrait_x_swapped.png",
    ]

    fs_dir = tmp_path / "data" / "bo_mau_chuan" / "06_faceswap_doi_chung"
    fs_dir.mkdir(parents=True)
    (fs_dir / "case1_F.png").write_bytes(shared_f)
    (fs_dir / "case1_O.png").write_bytes(shared_o)

    entries = sample_gallery._discover_local_sample_entries()
    names = [e.path.name for e in entries]
    assert names == [
        "case1_F.png",
        "case1_O.png",
        "case9_portrait_x_swapped.png",
    ]
    by_name = {e.path.name: e for e in entries}
    assert by_name["case1_F.png"].category == "deepfake"
    assert by_name["case1_F.png"].label == "Face-Swap đối chứng (case1_F)"
    assert by_name["case1_O.png"].category == "original"
    assert by_name["case1_O.png"].label == "Ảnh gốc Face-Swap (case1_O)"
    # Ảnh riêng trong docs/evidence vẫn được giữ dù 06 đã có mặt.
    unique = by_name["case9_portrait_x_swapped.png"]
    assert unique.category == "deepfake"
    assert unique.label == "Face-Swap (case9_portrait_x_swapped)"
