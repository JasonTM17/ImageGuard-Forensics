"""Kiểm thử ``seam_edge_gradient`` — oracle đo gián đoạn TẠI biên (ADR-035).

Tái hiện đúng 2 counterexample của advisor gpt-6.1-sol
(.tmp_gates/advisor_seam_oracle.md, C2 FALSIFIED):
  1. Biên cứng stripe: ring == inner_band => jump = 0 dù biên cứng rõ ràng.
  2. Inject texture cách biên 2 px: jump đổi dù pixel biên và ring giữ nguyên.
Oracle mới phải bắt được (1) và bất biến với (2).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.evaluation.neural_swap import (
    seam_boundary_jump,
    seam_edge_gradient,
)

RECT3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
RECT5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
RECT7 = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


def _mask(size: int = 120) -> np.ndarray:
    m = np.zeros((size, size), dtype=np.float32)
    m[30:90, 30:90] = 1.0
    return m


def _hard(m: np.ndarray) -> np.ndarray:
    img = np.full((*m.shape, 3), 128, dtype=np.uint8)
    img[m > 0.5] = 255
    return img


def test_hard_stripe_boundary_detected_by_edge_oracle() -> None:
    m = _mask()
    u8 = (m > 0.5).astype(np.uint8)
    # Stripe cứng 2 px nằm đúng dải biên. Advisor nêu jump=0 cho cấu hình stripe;
    # Lead KHÔNG tái hiện được jump=0 với 2 construction (step tại biên: jump
    # -9.0808; stripe 2px: +9.0446) — ghi trung thực trong ADR-035. Counterexample
    # tái hiện được của advisor là inject texture (test bên dưới). Ở đây khẳng định
    # điều kiểm chứng được: oracle contour bắt bước nhảy cứng, flat thì không.
    stripe = (cv2.dilate(u8, RECT5) > 0) & ~(cv2.erode(u8, RECT5) > 0)
    hard = np.full((*m.shape, 3), 128, dtype=np.uint8)
    hard[stripe] = 255
    flat = np.full_like(hard, 128)
    # Blind spot DA SCALE cua oracle contour: width=1 nam lot trong stripe 2px
    # (toan 255) nen ~0; width=2 moi cham mep stripe. Khong scalar band don le
    # nao bat duoc moi scale seam => cong B can da scale + review mu (ADR-035).
    assert seam_edge_gradient(hard, m, width=1) < 5.0
    assert seam_edge_gradient(hard, m, width=2) > 50.0
    assert seam_edge_gradient(flat, m, width=1) == 0.0
    assert seam_edge_gradient(flat, m, width=2) == 0.0


def test_plain_hard_step_edge_high() -> None:
    m = _mask()
    hard = _hard(m)
    assert seam_edge_gradient(hard, m) > 50.0
    assert seam_edge_gradient(np.full_like(hard, 128), m) == 0.0


def test_feathered_edge_lower_than_hard() -> None:
    m = _mask()
    hard = _hard(m)
    soft = cv2.GaussianBlur(m, (0, 0), 4.0)
    feathered = (
        128.0 * (1.0 - soft[:, :, None]) + 255.0 * soft[:, :, None]
    ).clip(0, 255).astype(np.uint8)
    feathered = np.repeat(feathered, 3, axis=2)
    assert seam_edge_gradient(feathered, m) < seam_edge_gradient(hard, m)


def test_advisor_counterexample_texture_two_px_inside_edge_invariant() -> None:
    m = _mask()
    hard = _hard(m)
    u8 = (m > 0.5).astype(np.uint8)
    depth2 = (cv2.erode(u8, RECT5) > 0) & ~(cv2.erode(u8, RECT7) > 0)
    assert depth2.any()
    rng = np.random.default_rng(5)
    variant = hard.copy()
    noise = rng.integers(-40, 41, hard.shape, dtype=np.int16)
    variant[depth2] = np.clip(
        hard[depth2].astype(np.int16) + noise[depth2], 0, 255
    ).astype(np.uint8)
    # Pixel biên (contour width=1) và ring ngoài giữ nguyên => edge bất biến.
    assert seam_edge_gradient(variant, m) == seam_edge_gradient(hard, m)
    # Nhưng jump (ring - inner_band) bị đổi => chứng minh jump thưởng texture.
    assert seam_boundary_jump(variant, m)["jump"] != seam_boundary_jump(hard, m)["jump"]


def test_core_texture_invariant() -> None:
    m = _mask()
    hard = _hard(m)
    core = cv2.erode((m > 0.5).astype(np.uint8), RECT7) > 0
    rng = np.random.default_rng(9)
    variant = hard.copy()
    variant[core] = np.clip(
        hard[core].astype(np.int16)
        + rng.integers(-40, 41, hard.shape, dtype=np.int16)[core],
        0,
        255,
    ).astype(np.uint8)
    assert seam_edge_gradient(variant, m) == seam_edge_gradient(hard, m)


def test_empty_full_and_shape() -> None:
    m = _mask()
    img = _hard(m)
    assert seam_edge_gradient(img, np.zeros_like(m)) == 0.0
    assert seam_edge_gradient(img, np.ones_like(m)) == 0.0
    with pytest.raises(ValueError):
        seam_edge_gradient(img, m[:-1, :-1])