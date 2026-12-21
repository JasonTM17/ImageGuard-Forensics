"""Kiểm thử mô-đun gắn khuôn mặt Deepfake (Face-Swap Demo) và tùy chọn 5 trên UI."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_swap_demo import (
    default_demo_face_paths,
    prepare_source_face,
    synthesize_face_swap,
    synthesize_face_swap_file,
    synthesize_face_swap_prepared,
)
from imageguard.forensics.ml.face_detect import yunet_integrity_error
from imageguard.ui.method_presets import DEMO_DEEPFAKE_METHODS


def _sample_faces() -> tuple[Path, Path]:
    target, source = default_demo_face_paths(Path("data"))
    if target is None or source is None:
        pytest.skip("Thiếu ảnh mẫu camera_dev0 hoặc CoC case-03 để test face-swap")
    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu mô hình YuNet ONNX")
    return target, source


def test_synthesize_face_swap_modes(tmp_path: Path) -> None:
    target, source = _sample_faces()
    target_bgr = cv2.imread(str(target))
    source_bgr = cv2.imread(str(source))
    assert target_bgr is not None and source_bgr is not None

    for mode, smooth in (("poisson", False), ("poisson", True), ("feather", False)):
        swapped, meta = synthesize_face_swap(
            target_bgr, source_bgr, blend_mode=mode, smooth_skin=smooth
        )
        assert swapped.shape == target_bgr.shape
        assert swapped.dtype == np.uint8
        assert not np.array_equal(swapped, target_bgr)
        assert meta["blend_mode"] == mode
        assert meta["smooth_skin"] is smooth
        assert 0.0 < meta["mask_area_frac"] < 0.5

    out_png, file_meta = synthesize_face_swap_file(
        target, source, tmp_path, blend_mode="poisson", smooth_skin=True
    )
    assert out_png.is_file() and out_png.suffix == ".png"
    assert file_meta["smooth_skin"] is True


def test_synthesize_face_swap_rejects_no_face() -> None:
    if yunet_integrity_error() is not None:
        pytest.skip("Thiếu mô hình YuNet ONNX")
    blank = np.full((256, 256, 3), 128, dtype=np.uint8)
    with pytest.raises(ValueError, match="khuôn mặt"):
        synthesize_face_swap(blank, blank)


def test_sample_dialog_faceswap_option(qtbot, tmp_path: Path) -> None:
    from imageguard.ui.widgets.sample_dialog import SampleGeneratorDialog

    target, source = _sample_faces()
    dlg = SampleGeneratorDialog(out_dir=tmp_path, current_target_path=target)
    qtbot.addWidget(dlg)
    dlg.show()

    assert not dlg.faceswap_box.isVisible()
    dlg.rad_faceswap.setChecked(True)
    assert dlg.faceswap_box.isVisible()

    dlg.txt_fs_target.setText(str(target))
    dlg.txt_fs_source.setText(str(source))
    dlg.create_now()
    qtbot.waitUntil(
        lambda: dlg._worker is None and dlg.generated_path is not None,
        timeout=60_000,
    )

    assert dlg.generated_path is not None and dlg.generated_path.is_file()
    assert dlg.recommended_methods == list(DEMO_DEEPFAKE_METHODS)


def test_enhance_realism_changes_pixels_and_records_flag() -> None:
    """Chế độ khó: unsharp + grain phải đổi pixel nhưng giữ shape/dtype."""
    target, source = _sample_faces()
    target_bgr = cv2.imread(str(target))
    source_bgr = cv2.imread(str(source))
    assert target_bgr is not None and source_bgr is not None
    prepared = prepare_source_face(source_bgr, label="realism-test")

    base, meta_base = synthesize_face_swap_prepared(
        target_bgr,
        prepared,
        blend_mode="poisson",
        smooth_skin=True,
        enhance_realism=False,
    )
    hard, meta_hard = synthesize_face_swap_prepared(
        target_bgr,
        prepared,
        blend_mode="poisson",
        smooth_skin=True,
        enhance_realism=True,
    )
    assert hard.shape == target_bgr.shape and hard.dtype == np.uint8
    assert meta_hard["enhance_realism"] is True
    assert meta_base["enhance_realism"] is False
    assert not np.array_equal(base, hard)
    # tái lập được: cùng input + cùng seed nội dung → cùng output
    again, _ = synthesize_face_swap_prepared(
        target_bgr,
        prepared,
        blend_mode="poisson",
        smooth_skin=True,
        enhance_realism=True,
    )
    assert np.array_equal(hard, again)


def test_first_face_frame_extracts_from_clip(tmp_path: Path) -> None:
    """--self-face: lấy khung có mặt từ clip làm mặt nguồn."""
    import importlib.util

    target, _source = _sample_faces()
    img = cv2.imread(str(target))
    assert img is not None
    clip = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(clip),
        cv2.VideoWriter_fourcc(*"mp4v"),
        8.0,
        (img.shape[1], img.shape[0]),
    )
    if not writer.isOpened():
        pytest.skip("codec mp4v không khả dụng")
    for _ in range(4):
        writer.write(img)
    writer.release()

    spec = importlib.util.spec_from_file_location(
        "demo_cam_video",
        "scripts/demo_camera_video_deepfake.py",
    )
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["demo_cam_video"] = module
    spec.loader.exec_module(module)
    frame = module._first_face_frame(clip)
    assert frame is not None and frame.ndim == 3 and frame.shape[2] == 3


def test_classical_mask_never_pastes_source_background(monkeypatch) -> None:
    """Regression: mask không được lấy background ảnh nguồn ngoài vùng mặt.

    Lỗi cũ dựng ellipse trong KHÔNG GIAN ĐÍCH nên phần ellipse nằm ngoài mặt
    nguồn sau warp bị Poisson/Laplacian kéo background nguồn vào (dải dọc
    tối). Test thuần hình học, không cần YuNet/ONNX: ảnh nguồn có nền magenta
    rực, nếu mask đúng thì output không thể chứa pixel magenta.
    """
    import imageguard.evaluation.face_swap_demo as fsd
    from imageguard.evaluation.face_swap_demo import PreparedSourceFace

    source = np.full((256, 256, 3), (255, 0, 255), dtype=np.uint8)  # BGR magenta
    cv2.ellipse(source, (128, 140), (58, 86), 0, 0, 360, (130, 150, 180), -1)
    source_bbox = (64, 48, 128, 160)
    src_pts = np.array(
        [
            [96, 96],
            [160, 96],
            [128, 128],
            [104, 160],
            [152, 160],
        ],
        np.float32,
    )

    target = np.full((480, 640, 3), 90, dtype=np.uint8)
    cv2.ellipse(target, (320, 250), (120, 155), 0, 0, 360, (150, 165, 185), -1)
    target_bbox = (200, 100, 240, 300)
    dst_pts = np.array(
        [
            [260, 200],
            [380, 200],
            [320, 250],
            [280, 300],
            [360, 300],
        ],
        np.float32,
    )

    monkeypatch.setattr(fsd, "yunet_integrity_error", lambda: None)

    def _fake_detect(img, **_kwargs):
        if img.shape[0] == source.shape[0] and img.shape[1] == source.shape[1]:
            return source_bbox, 0.99, src_pts
        return target_bbox, 0.99, dst_pts

    monkeypatch.setattr(fsd, "detect_primary_face_details", _fake_detect)
    prepared = PreparedSourceFace(
        bgr=source,
        bbox=source_bbox,
        landmarks=src_pts,
        label="synthetic",
    )
    swapped, meta = fsd.synthesize_face_swap_prepared(
        target,
        prepared,
        blend_mode="feather",
    )
    assert swapped.shape == target.shape and swapped.dtype == np.uint8
    assert meta["mask_area_frac"] > 0.0
    # Nền magenta chỉ tồn tại ngoài source bbox; mask đúng không được dán nó.
    magenta = (swapped[..., 2] > 200) & (swapped[..., 1] < 60) & (swapped[..., 0] > 200)
    assert int(magenta.sum()) == 0
    # Ngoài vùng mặt đích + lề, khung hình phải giữ nguyên.
    outside = np.ones(target.shape[:2], dtype=bool)
    x, y, w, h = target_bbox
    outside[max(0, y - 40) : y + h + 40, max(0, x - 40) : x + w + 40] = False
    assert (
        float(np.abs(swapped[outside].astype(int) - target[outside].astype(int)).mean())
        < 1.0
    )


def test_default_demo_face_paths_falls_back_to_demo_sources(tmp_path: Path) -> None:
    empty_target, empty_source = default_demo_face_paths(tmp_path)
    assert empty_target is None
    assert empty_source is None

    sources_dir = tmp_path / "demo_output" / "sources"
    sources_dir.mkdir(parents=True)
    p1 = sources_dir / "web_portrait_vn_01.png"
    p2 = sources_dir / "web_portrait_vn_02.png"
    p1.write_bytes(b"png1")
    p2.write_bytes(b"png2")

    target, source = default_demo_face_paths(tmp_path)
    assert target is not None and target.is_file()
    assert source is not None and source.is_file()
    assert target.resolve() != source.resolve()
