"""Kiểm thử mô-đun gắn khuôn mặt Deepfake (Face-Swap Demo) và tùy chọn 5 trên UI."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_swap_demo import (
    default_demo_face_paths,
    synthesize_face_swap,
    synthesize_face_swap_file,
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

    assert dlg.generated_path is not None and dlg.generated_path.is_file()
    assert dlg.recommended_methods == list(DEMO_DEEPFAKE_METHODS)
