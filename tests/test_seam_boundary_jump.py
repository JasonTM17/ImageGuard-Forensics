"""Kiểm thử ``seam_boundary_jump`` — thước đo seam không lẫn texture trong mặt.

Regression chính: thêm grain vào LÕI mặt (xa biên) phải làm
``seam_gradient_score`` đổi nhưng ``seam_boundary_jump`` KHÔNG đổi.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.evaluation.neural_swap import (
    seam_boundary_jump,
    seam_gradient_score,
)


def _scene(seed: int = 7, size: int = 120):
    rng = np.random.default_rng(seed)
    img = (128 + rng.normal(0, 12, (size, size, 3))).clip(0, 255).astype(np.uint8)
    mask = np.zeros((size, size), dtype=np.float32)
    mask[30:90, 30:90] = 1.0
    return img, mask


def test_jump_ignores_texture_change_deep_inside_face() -> None:
    img, mask = _scene()
    core = cv2.erode(
        (mask > 0.5).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    ) > 0
    rng = np.random.default_rng(99)
    grain = rng.normal(0, 45, img.shape)
    variant = img.copy()
    variant[core] = np.clip(img[core].astype(np.float32) + grain[core], 0, 255).astype(
        np.uint8
    )
    # Oracle cu (ring - toan bo inside) bi doi boi grain trong loi mat.
    assert abs(seam_gradient_score(variant, mask) - seam_gradient_score(img, mask)) > 1.0
    # Thuoc do moi: hai dai hep ke bien khong bi grain trong loi cham vao.
    a, b = seam_boundary_jump(img, mask), seam_boundary_jump(variant, mask)
    assert a["jump"] == pytest.approx(b["jump"], abs=1e-6)
    assert a["ring"] == pytest.approx(b["ring"], abs=1e-6)
    assert a["inner_band"] == pytest.approx(b["inner_band"], abs=1e-6)
    assert a["inside"] != pytest.approx(b["inside"], abs=1e-3)


def test_hard_boundary_jumps_more_than_feathered() -> None:
    img, mask = _scene()
    hard = img.copy()
    hard[mask > 0.5] = 210
    soft_mask = cv2.GaussianBlur(mask, (0, 0), 4.0)
    feathered = (
        img.astype(np.float32) * (1.0 - soft_mask[:, :, None])
        + 210.0 * soft_mask[:, :, None]
    ).clip(0, 255).astype(np.uint8)
    j_hard = seam_boundary_jump(hard, mask)["jump"]
    j_feather = seam_boundary_jump(feathered, mask)["jump"]
    assert j_hard is not None and j_feather is not None
    assert abs(j_hard) > abs(j_feather)


def test_empty_and_full_mask_return_zeros() -> None:
    img, mask = _scene()
    zeros = {"ring": 0.0, "inner_band": 0.0, "jump": 0.0, "inside": 0.0}
    assert seam_boundary_jump(img, np.zeros_like(mask)) == zeros
    assert seam_boundary_jump(img, np.ones_like(mask)) == zeros


def test_mask_shape_mismatch_raises() -> None:
    img, mask = _scene()
    with pytest.raises(ValueError):
        seam_boundary_jump(img, mask[:-1, :-1])


def test_three_channel_mask_uses_first_channel() -> None:
    img, mask = _scene()
    m3 = np.repeat(mask[:, :, None], 3, axis=2)
    assert seam_boundary_jump(img, m3) == seam_boundary_jump(img, mask)