"""Nhãn công bố deepfake (``evaluation.synth_disclosure``) — W5 12/2026."""

from __future__ import annotations

import numpy as np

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


def test_small_frame_unchanged() -> None:
    tiny = np.full((30, 30, 3), 90, dtype=np.uint8)
    out = apply_deepfake_disclosure(tiny)
    assert np.array_equal(out, tiny)


def test_disclosure_metadata_fields() -> None:
    meta = disclosure_metadata()
    assert meta["synthetic"] is True
    assert meta["label"] == "DEEPFAKE SYNTHETIC"
    assert meta["tool"] == "ImageGuard Forensics"
