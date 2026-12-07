"""Kiểm thử ``_match_boundary_detail`` — khớp texture chỉ ở dải feather sát biên.

Hợp đồng (ADR-033): không đụng nền ngoài mask, không đụng lõi mặt (identity),
chỉ sửa dải chuyển tiếp phía trong; strength<=0 là no-op.
"""

from __future__ import annotations

import inspect

import cv2
import numpy as np

from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    _match_boundary_detail,
)


def _scene(size: int = 120):
    rng = np.random.default_rng(11)
    target = (128 + rng.normal(0, 18, (size, size, 3))).clip(0, 255).astype(np.uint8)
    swapped = np.full((size, size, 3), 150, dtype=np.uint8)
    mask = np.zeros((size, size), dtype=np.float32)
    mask[30:90, 30:90] = 1.0
    return target, swapped, mask


def test_strength_zero_is_noop() -> None:
    t, s, m = _scene()
    assert _match_boundary_detail(s, t, m, 0.0, 4.0) is s
    assert _match_boundary_detail(s, t, m, -1.0, 4.0) is s


def test_background_outside_mask_untouched() -> None:
    t, s, m = _scene()
    out = _match_boundary_detail(s, t, m, 1.0, 4.0)
    outside = m <= 0.5
    assert np.array_equal(out[outside], s[outside])


def test_face_core_untouched() -> None:
    t, s, m = _scene()
    out = _match_boundary_detail(s, t, m, 1.0, 4.0)
    core = cv2.erode(
        (m > 0.5).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)),
    ) > 0
    assert core.any()
    assert np.array_equal(out[core], s[core])


def test_boundary_band_changes_toward_target_texture() -> None:
    t, s, m = _scene()
    out = _match_boundary_detail(s, t, m, 1.0, 4.0)
    inside = m > 0.5
    band = inside & ~(
        cv2.erode(
            inside.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
        )
        > 0
    )
    assert band.any()
    assert not np.array_equal(out[band], s[band])
    # Dải biên phải tiến gần texture ảnh đích hơn là giữ nguyên mặt phẳng 150.
    d_before = np.abs(s[band].astype(np.float32) - t[band].astype(np.float32)).mean()
    d_after = np.abs(out[band].astype(np.float32) - t[band].astype(np.float32)).mean()
    assert d_after < d_before


def test_empty_or_full_mask_is_noop() -> None:
    t, s, m = _scene()
    assert np.array_equal(
        _match_boundary_detail(s, t, np.zeros_like(m), 1.0, 4.0), s
    )
    assert np.array_equal(
        _match_boundary_detail(s, t, np.ones_like(m), 1.0, 4.0), s
    )


def test_swap_and_composite_expose_boundary_detail_default_off() -> None:
    assert inspect.signature(NeuralFaceSwapper.swap).parameters["boundary_detail"].default == 0.0
    assert (
        inspect.signature(NeuralFaceSwapper._finish_swap_composite)
        .parameters["boundary_detail"]
        .default
        == 0.0
    )


def test_already_matched_texture_is_noop() -> None:
    """ADR-037: khi swapped đã khớp năng lượng cao-tần với target, không thêm lệch."""
    t, _s, m = _scene()
    out = _match_boundary_detail(t, t.copy(), m, 1.0, 4.0)
    assert np.array_equal(out, t)