"""Contract tests cho phép cắt vùng mặt SBI dùng chung lúc train và suy luận."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.forensics.ml.sbi_crop import (
    CROP_MARGIN,
    DEFAULT_SIZE,
    crop_sbi_input,
    face_box_from_landmarks68,
    resize_square,
    sbi_crop_bounds,
)


def _lm68() -> np.ndarray:
    """68 mốc giả lập: viền hàm cung tròn, mày/mắt/mũi/miệng nằm bên trong."""
    lm = np.zeros((68, 2), dtype=np.float32)
    t = np.linspace(0.0, np.pi, 17)
    lm[0:17, 0] = 40.0 + 80.0 * t / np.pi
    lm[0:17, 1] = 140.0 - 80.0 * np.sin(t)
    lm[17:27, 0] = np.linspace(55.0, 105.0, 10)
    lm[17:27, 1] = 72.0
    lm[27:36, 0] = 80.0
    lm[27:36, 1] = np.linspace(76.0, 100.0, 9)
    lm[36:48, 1] = 84.0
    lm[48:68, 1] = 116.0
    return lm


def test_face_box_margins_follow_landmark_extents() -> None:
    lm = _lm68()
    box = face_box_from_landmarks68(lm)
    x0, y0 = lm.min(axis=0)
    x1, y1 = lm.max(axis=0)
    w, h = x1 - x0, y1 - y0
    assert box.dtype == np.float32
    assert box == pytest.approx([x0 - 0.15 * w, y0 - 0.35 * h, x1 + 0.15 * w, y1 + 0.15 * h])


def test_crop_bounds_margin_and_clamping() -> None:
    assert CROP_MARGIN == 0.125
    assert sbi_crop_bounds(np.array([100, 100, 200, 200]), 1000, 1000) == (87, 87, 213, 213)
    # Khung sát biên: lề bị kẹp về [0, cạnh), không crop ngoài ảnh.
    assert sbi_crop_bounds(np.array([2, 2, 40, 40]), 100, 100) == (0, 0, 45, 45)
    with pytest.raises(ValueError):
        sbi_crop_bounds(np.array([5, 5, 5, 20]), 100, 100)


def test_crop_sbi_input_shape_range_and_channel_order() -> None:
    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # kênh B của BGR
    out = crop_sbi_input(bgr, np.array([50, 40, 150, 160]))
    assert out is not None
    assert out.shape == (DEFAULT_SIZE, DEFAULT_SIZE, 3)
    assert out.dtype == np.float32
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    # BGR → RGB: kênh B (255) phải nằm ở kênh cuối của đầu ra.
    assert float(out[..., 0].max()) == 0.0
    assert float(out[..., 2].max()) == pytest.approx(1.0)


def test_crop_sbi_input_rejects_invalid_inputs() -> None:
    bgr = np.zeros((60, 60, 3), dtype=np.uint8)
    assert crop_sbi_input(bgr, np.array([5, 5, 5, 5])) is None
    assert crop_sbi_input(None, np.array([5, 5, 30, 30])) is None
    assert crop_sbi_input(np.zeros((60, 60), dtype=np.uint8), np.array([5, 5, 30, 30])) is None


def test_resize_square_uses_area_only_when_downscaling(monkeypatch) -> None:
    seen: list[int] = []
    real_resize = cv2.resize

    def _spy(img, size, interpolation=0):  # noqa: ANN001
        seen.append(interpolation)
        return real_resize(img, size, interpolation=interpolation)

    monkeypatch.setattr(cv2, "resize", _spy)
    big = np.zeros((400, 300, 3), dtype=np.uint8)
    small = np.zeros((120, 150, 3), dtype=np.uint8)
    assert resize_square(big, 256).shape == (256, 256, 3)
    assert resize_square(small, 256).shape == (256, 256, 3)
    assert seen == [cv2.INTER_AREA, cv2.INTER_LINEAR]


def test_crop_sbi_input_preserves_aspect_when_clipped_at_bottom_edge() -> None:
    """Mặt chạm mép dưới ảnh (1080p) được bù phản chiếu để không bị ép dẹt dọc."""
    bgr = np.zeros((200, 300, 3), dtype=np.uint8)
    # Vòng tròn bán kính 40 tại tâm (150, 160) — nửa dưới sát mép dưới ảnh.
    cv2.circle(bgr, (150, 160), 35, (255, 255, 255), -1)
    # Box vuông 100×100 vượt xuống y=210 (ngoài ảnh 200px).
    out = crop_sbi_input(bgr, np.array([100.0, 110.0, 200.0, 210.0], np.float32), size=128)
    assert out is not None and out.shape == (128, 128, 3)
    # Nếu bị ép dẹt, bán kính dọc của hình tròn sẽ giãn lớn hơn bán kính ngang.
    white = out[..., 0] > 0.5
    ys, xs = np.where(white)
    span_y = int(ys.max() - ys.min())
    span_x = int(xs.max() - xs.min())
    assert abs(span_y - span_x) <= 8, f"bị méo tỉ lệ: span_x={span_x}, span_y={span_y}"
