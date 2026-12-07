"""Kiểm thử ``_taper_laplacian_below_face`` (Lead port từ nhánh Codex 05/12).

Hợp đồng: chỉ sửa dải ngay dưới hàng cuối của mask (>0.5), trả dần về ảnh gốc
theo smoothstep; không đụng phần mặt, không đụng khi tắt (width<=0).
"""

from __future__ import annotations

import inspect

import numpy as np

from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    _taper_laplacian_below_face,
)


def _scene(h: int = 100, w: int = 60, chin_row: int = 49, spill: int = 150):
    target = np.full((h, w, 3), 100, dtype=np.uint8)
    blended = target.copy()
    blended[chin_row + 1 : chin_row + 11] = spill
    maskf = np.zeros((h, w), dtype=np.float32)
    maskf[: chin_row + 1, 10:50] = 1.0
    return target, blended, maskf


def test_taper_disabled_returns_blended_unchanged() -> None:
    target, blended, maskf = _scene()
    out = _taper_laplacian_below_face(target, blended, maskf, width=0.0)
    assert out is blended
    assert np.array_equal(
        _taper_laplacian_below_face(target, blended, maskf, width=-3.0), blended
    )


def test_taper_noop_when_mask_empty_or_touches_bottom() -> None:
    target, blended, maskf = _scene()
    empty = np.zeros_like(maskf)
    assert np.array_equal(
        _taper_laplacian_below_face(target, blended, empty, 10.0), blended
    )
    bottom = maskf.copy()
    bottom[-1, 10:50] = 1.0
    assert np.array_equal(
        _taper_laplacian_below_face(target, blended, bottom, 10.0), blended
    )


def test_taper_restores_monotonically_toward_target_below_chin() -> None:
    target, blended, maskf = _scene()
    out = _taper_laplacian_below_face(target, blended, maskf, width=10.0)
    assert out.shape == blended.shape and out.dtype == np.uint8
    # Phần mặt (trên và tại hàng cằm) giữ nguyên kết quả blend.
    assert np.array_equal(out[:50], blended[:50])
    band = out[50:60, 20, 0].astype(np.int32)
    assert np.all(np.diff(band) <= 0), f"phải giảm dần về tông gốc: {band}"
    assert int(band[-1]) == 100, "cuối dải phải về đúng ảnh gốc"
    assert int(band[0]) > 100, "đầu dải chỉ hoà một phần (smoothstep)"
    # Ngoài dải width: không sửa.
    assert np.array_equal(out[60:], blended[60:])


def test_taper_smoothstep_first_row_is_small_correction() -> None:
    target, blended, maskf = _scene()
    out = _taper_laplacian_below_face(target, blended, maskf, width=10.0)
    # t=0.1 -> smoothstep 0.028: 150 -> ~148.6, không phải trả hết ngay.
    assert 145 <= int(out[50, 20, 0]) <= 150


def test_taper_subpixel_width_restores_single_row() -> None:
    target, blended, maskf = _scene()
    out = _taper_laplacian_below_face(target, blended, maskf, width=0.5)
    assert np.array_equal(out[50], target[50])
    assert np.array_equal(out[51:], blended[51:])


def test_swap_and_composite_expose_neck_taper_default_off() -> None:
    sig_swap = inspect.signature(NeuralFaceSwapper.swap)
    sig_comp = inspect.signature(NeuralFaceSwapper._finish_swap_composite)
    assert sig_swap.parameters["neck_taper"].default == 0.0
    assert sig_comp.parameters["neck_taper"].default == 0.0