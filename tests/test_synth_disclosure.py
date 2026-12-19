"""Nhãn công bố deepfake (``evaluation.synth_disclosure``) — W5 12/2026."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.evaluation.synth_disclosure import (
    apply_deepfake_disclosure,
    disclosure_metadata,
)


def _gray_frame() -> np.ndarray:
    return np.full((240, 320, 3), 120, dtype=np.uint8)


def test_badge_appears_top_right() -> None:
    src = _gray_frame()
    out = apply_deepfake_disclosure(src)
    region = out[10:40, 320 - 200 : 320 - 10]
    assert float(region[:, :, 2].mean()) > 100  # đỏ chiếm ưu thế
    assert float(region[:, :, 0].mean()) < 90
    # phần ảnh xa badge gần như không đổi (chỉ watermark mờ)
    far = np.abs(out[200:230, 10:60].astype(int) - src[200:230, 10:60].astype(int))
    assert float(far.mean()) < 40


def test_disclosure_is_idempotent() -> None:
    once = apply_deepfake_disclosure(_gray_frame())
    twice = apply_deepfake_disclosure(once)
    diff = np.abs(twice.astype(int) - once.astype(int))
    assert float(diff.mean()) < 1.0


@pytest.mark.parametrize("width", [160, 320, 512, 1280])
@pytest.mark.parametrize("color", [(0, 0, 190), (28, 120, 219), (255, 255, 255)])
def test_disclosure_requires_actual_letters_and_preserves_second_pass(width, color) -> None:
    src = np.full((240, width, 3), color, dtype=np.uint8)
    original = src.copy()
    once = apply_deepfake_disclosure(src)
    np.testing.assert_array_equal(src, original)
    # White lettering on a red field, even if the original background was red.
    badge = once[8:32, -150:-12]
    assert np.count_nonzero(badge.min(axis=2) > 205) > 20
    assert float(badge[:, :, 2].mean()) > float(badge[:, :, 0].mean()) + 60
    if color != (255, 255, 255):
        assert np.any(once[60:] != src[60:])
    twice = apply_deepfake_disclosure(once)
    np.testing.assert_array_equal(twice, once)
    assert not np.shares_memory(twice, once)


def test_unrelated_white_text_on_red_does_not_hide_disclosure() -> None:
    src = np.full((240, 512, 3), (8, 20, 185), dtype=np.uint8)
    cv2.putText(src, "LIVE CAMERA", (360, 26), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1, cv2.LINE_AA)
    marked = apply_deepfake_disclosure(src)
    assert np.any(marked[8:36, 330:500] != src[8:36, 330:500])
    assert np.any(marked[60:] != src[60:])


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("color", [(8, 12, 200), (0, 0, 0)])
def test_disclosure_with_wider_pixel_types(dtype, color) -> None:
    src = np.full((240, 512, 3), color, dtype=dtype)
    result = apply_deepfake_disclosure(src)
    assert np.any(result[8:36, 330:500].min(axis=2) > 205)
    assert np.any(result[60:] != src[60:])
    np.testing.assert_array_equal(result, apply_deepfake_disclosure(result))


def test_disclosure_on_green_with_translucent_badge() -> None:
    src = np.full((240, 512, 3), (0, 255, 0), dtype=np.uint8)
    marked = apply_deepfake_disclosure(src, badge_alpha=0.6)
    np.testing.assert_array_equal(apply_deepfake_disclosure(marked, badge_alpha=0.6), marked)


@pytest.mark.parametrize("width,split", [(320, 226), (640, 514)])
def test_disclosure_survives_contrast_under_letters(width, split) -> None:
    src = np.zeros((240, width, 3), dtype=np.uint8)
    src[:, split:] = 255
    marked = apply_deepfake_disclosure(src)
    np.testing.assert_array_equal(apply_deepfake_disclosure(marked), marked)


def test_small_frame_unchanged() -> None:
    tiny = np.full((30, 30, 3), 90, dtype=np.uint8)
    out = apply_deepfake_disclosure(tiny)
    assert np.array_equal(out, tiny)


def test_disclosure_metadata_fields() -> None:
    meta = disclosure_metadata()
    assert meta["synthetic"] is True
    assert meta["label"] == "DEEPFAKE SYNTHETIC"
    assert meta["tool"] == "ImageGuard Forensics"
