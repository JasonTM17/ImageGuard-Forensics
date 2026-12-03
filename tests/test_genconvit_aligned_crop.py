"""Crop ALIGNED của GenConViT (03/12) — helper thuần, không cần ONNX."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.forensics.ml import deepfake_genconvit as gc


def _pts_at(dst: np.ndarray) -> np.ndarray:
    """Landmark đã nằm đúng template → affine gần đơn vị."""
    return dst.copy()


def test_aligned_crop_returns_input_size() -> None:
    img = np.full((300, 300, 3), 128, np.uint8)
    pts = gc._ARC_TEMPLATE * 2.0  # template 112 → scale cho ảnh to hơn
    crop = gc.aligned_face_crop(img, pts, size=224)
    assert crop is not None and crop.shape == (224, 224, 3)


def test_aligned_crop_rejects_bad_landmarks() -> None:
    img = np.zeros((100, 100, 3), np.uint8)
    assert gc.aligned_face_crop(img, np.zeros((4, 2))) is None  # sai shape
    bad = np.full((5, 2), np.nan)
    assert gc.aligned_face_crop(img, bad) is None  # NaN


def test_aligned_crop_normalises_pose_vs_tight() -> None:
    """Ảnh có mặt ở góc lệch: crop aligned đưa 5 landmark về đúng template."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)
    # đặt landmark lệch trái-trên và nhỏ hơn template
    src = gc._ARC_TEMPLATE * 1.5 + np.array([40.0, 60.0])
    crop = gc.aligned_face_crop(img, src, size=224)
    assert crop is not None
    # kiểm tra gián tiếp: crop của ảnh đã align == crop của ảnh chưa align sau warp
    m, _ = cv2.estimateAffinePartial2D(src, gc._ARC_TEMPLATE * (224 / 112.0))
    assert m is not None
    manual = cv2.warpAffine(img, m, (224, 224))
    assert np.array_equal(crop, manual)


def test_fake_frac_aligned_none_when_unalignable(monkeypatch) -> None:
    img = np.zeros((64, 64, 3), np.uint8)
    assert gc.fake_frac_aligned(img, np.zeros((5, 2))) is None


def test_default_tight_pipeline_unchanged() -> None:
    """Hành vi mặc định deepfake_ml KHÔNG đổi: crop_face vẫn là tight bbox."""
    from imageguard.forensics.ml.face_detect import crop_face

    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
    c = crop_face(img, (10, 20, 30, 40), 224)
    assert c.shape == (224, 224, 3)
    # crop đúng vùng bbox: mean màu của crop ≈ mean màu của vùng (10..40, 20..60)
    assert float(c.mean()) == pytest.approx(float(img[20:60, 10:40].mean()), abs=1.5)
    # ảnh có khối màu riêng ở bbox: crop phải mang đúng màu khối đó
    img2 = np.zeros((100, 100, 3), np.uint8)
    img2[20:60, 10:40] = (10, 200, 30)
    c2 = crop_face(img2, (10, 20, 30, 40), 224)
    assert tuple(int(v) for v in c2[224 // 2, 224 // 2]) == (10, 200, 30)
