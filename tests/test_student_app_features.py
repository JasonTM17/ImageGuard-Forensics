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

    custom_dir = tmp_path / "custom_imgs"
    custom_dir.mkdir()
    current = custom_dir / "test.jpg"
    got_custom = Path(_default_image_start_dir(current))
    assert got_custom.is_absolute() and got_custom == custom_dir.resolve()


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
