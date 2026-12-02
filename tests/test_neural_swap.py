"""Tests neural face-swap (inswapper_128 + arcface) — model thật, skip nếu thiếu."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from imageguard.evaluation import neural_swap
from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    neural_swap_error,
)


def _assets() -> tuple[np.ndarray, np.ndarray]:
    if neural_swap_error() is not None:
        pytest.skip("model neural swap chưa tải (scripts/download_neural_swap.py)")
    captures = sorted(Path("data/captures").glob("camera_burst_dev0_f0*.png"))
    source = Path("data/deepfake-coc-pilot/case-03.png")
    if not captures or not source.is_file():
        pytest.skip("thiếu ảnh mẫu camera/case-03")
    target = cv2.imread(str(captures[0]))
    donor = cv2.imread(str(source))
    assert target is not None and donor is not None
    return target, donor


def test_neural_swap_covers_face_and_changes_pixels() -> None:
    target, donor = _assets()
    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    assert prepared["embedding"].shape == (1, 512)

    swapped, meta = swapper.swap(target, prepared)
    assert swapped.shape == target.shape
    assert swapped.dtype == np.uint8
    assert not np.array_equal(swapped, target)
    # auto ưu tiên hyperswap nếu đã tải, fallback inswapper
    assert meta["engine"].startswith(("inswapper_128", "hyperswap_256"))
    # mask phủ trọn vùng mặt: >5% khung (ellipse 128 bán trục 58×72)
    assert meta["mask_area_frac"] > 0.05


def test_neural_swap_requires_models(monkeypatch, tmp_path: Path) -> None:
    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(neural_swap, "INSWAPPER_PATH", missing)
    monkeypatch.setattr(neural_swap, "INSWAPPER_FUSION_PATH", missing)
    issue = neural_swap_error("inswapper")
    assert issue is not None and "inswapper" in issue
    with pytest.raises(ValueError, match="download_neural_swap"):
        NeuralFaceSwapper(model="inswapper")


def test_invalid_engine_rejected_in_video_control(tmp_path: Path) -> None:
    from imageguard.evaluation.video_deepfake_demo import (
        run_video_deepfake_control,
    )

    blank = np.zeros((64, 64, 3), np.uint8)
    with pytest.raises(ValueError, match="engine"):
        run_video_deepfake_control(
            tmp_path / "nope.mp4", tmp_path / "out",
            source_bgr=blank, engine="bogus",
        )
