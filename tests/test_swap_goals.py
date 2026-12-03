"""Chọn generator theo mục tiêu (``swap_goals``) — 03/12.

Đo 3 mặt nguồn × 2 camera: InSwapper-128 (boost 2) cho cos_src cao hơn
HyperSwap-256 ở 6/6 ca (+0,04…+0,21) và phủ toàn mặt rộng hơn (77–78% vs
68–77%), nền vẫn sạch 1–2%.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from imageguard.evaluation import swap_goals as sg

REPO = Path(__file__).resolve().parents[1]


def test_presets_are_explicit() -> None:
    assert sg.SWAP_PRESETS["identity"] == ("inswapper", 2)
    assert sg.SWAP_PRESETS["reconstruction"] == ("hyperswap", 2)


def test_unknown_goal_rejected() -> None:
    with pytest.raises(ValueError, match="goal"):
        sg.build_swapper("bogus")


def test_build_swapper_returns_engine_and_boost() -> None:
    from imageguard.evaluation.neural_swap import neural_swap_error

    if neural_swap_error() is not None:
        pytest.skip("neural swap models not installed")
    swapper, boost = sg.build_swapper("identity")
    assert boost == 2
    # nếu cả hai model có mặt thì đúng engine identity; thiếu thì fallback, không raise
    if neural_swap_error("inswapper") is None:
        assert swapper.model == "inswapper"


def test_measure_identity_handles_no_face() -> None:
    blank = np.zeros((64, 64, 3), np.uint8)
    out = sg.measure_identity(blank, blank, blank)
    assert out == {"cos_src": None, "cos_tgt": None}


_MODELS = (REPO / "models/inswapper_128_fusion.onnx").is_file() or (
    REPO / "models/inswapper_128.onnx"
).is_file()
_ASSETS = (REPO / "data/camera_demo/dev0/camera_orig_f00.png").is_file() and (
    REPO / "data/deepfake-coc-pilot/case-04.png"
).is_file()


@pytest.mark.skipif(
    not (_MODELS and _ASSETS), reason="models / live captures not installed"
)
def test_identity_preset_beats_default_on_live_capture() -> None:
    """Model thật: preset identity cos_src > HyperSwap (đo 03/12: 0,760 vs 0,721)."""
    import cv2

    from imageguard.evaluation.neural_swap import NeuralFaceSwapper

    orig = cv2.imread(str(REPO / "data/camera_demo/dev0/camera_orig_f00.png"))
    donor = cv2.imread(str(REPO / "data/deepfake-coc-pilot/case-04.png"))
    hyper = NeuralFaceSwapper(model="hyperswap")
    s_h, _ = hyper.swap(orig, hyper.prepare_source(donor), boost=2)
    s_i, _ = sg.swap_for_identity(orig, donor)
    m_h = sg.measure_identity(s_h, donor, orig)
    m_i = sg.measure_identity(s_i, donor, orig)
    assert m_i["cos_src"] is not None and m_h["cos_src"] is not None
    assert m_i["cos_src"] > m_h["cos_src"], (
        "preset identity phải khớp nguồn hơn mặc định"
    )
    assert m_i["cos_src"] > 0.70
