"""Unit tests cho phần toán học thuần của công thức SBI (``sbi_synthesis``).

Chạy trong môi trường chính (không cần albumentations/torch): khoanh vùng lỗi
ở mặt nạ bao lồi, hoà trộn động, lật 68 mốc, lề cắt và tensor đầu vào.
"""

from __future__ import annotations

import numpy as np
import pytest

from imageguard.evaluation import sbi_synthesis as S


def _lm68() -> np.ndarray:
    """68 mốc giả lập kiểu iBUG trong ảnh 200×200."""
    lm = np.zeros((68, 2), np.float32)
    t = np.linspace(0.0, np.pi, 17)
    lm[0:17, 0] = 100.0 - 60.0 * np.cos(t)
    lm[0:17, 1] = 90.0 + 80.0 * np.sin(t)
    lm[17:22, 0] = np.linspace(62.0, 88.0, 5)
    lm[17:22, 1] = 78.0
    lm[22:27, 0] = np.linspace(112.0, 138.0, 5)
    lm[22:27, 1] = 78.0
    lm[27:31, 0] = 100.0
    lm[27:31, 1] = np.linspace(82.0, 100.0, 4)
    lm[31:36, 0] = np.linspace(94.0, 106.0, 5)
    lm[31:36, 1] = np.linspace(106.0, 118.0, 5)
    for cx, sl in ((70.0, slice(36, 42)), (130.0, slice(42, 48))):
        ang = np.linspace(0.0, 2.0 * np.pi, 6, endpoint=False)
        lm[sl, 0] = cx + 10.0 * np.cos(ang)
        lm[sl, 1] = 95.0 + 4.0 * np.sin(ang)
    ang = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    lm[48:60, 0] = 100.0 + 26.0 * np.cos(ang)
    lm[48:60, 1] = 140.0 + 10.0 * np.sin(ang)
    ang = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    lm[60:68, 0] = 100.0 + 14.0 * np.cos(ang)
    lm[60:68, 1] = 140.0 + 5.0 * np.sin(ang)
    return lm


@pytest.mark.parametrize("builder", S.HULL_BUILDERS)
def test_hull_masks_cover_face_and_stay_binary(builder) -> None:
    lm = _lm68().astype(np.int32)
    mask = builder(lm, (200, 200))
    assert mask.shape == (200, 200)
    assert mask.dtype == np.float32
    assert 0.0 <= float(mask.min()) and float(mask.max()) <= 1.0
    # Mũi, mắt, miệng nằm trong mặt nạ; góc ảnh thì không.
    assert mask[112, 100] == 1.0
    assert mask[95, 70] == 1.0 or mask[95, 130] == 1.0
    assert mask[140, 100] == 1.0
    assert mask[5, 5] == 0.0 and mask[195, 195] == 0.0
    assert 0.02 < float(mask.mean()) < 0.60  # diện tích hợp lý (2–60 % ảnh)


def test_random_get_hull_is_one_of_the_four_types() -> None:
    lm = _lm68()
    img = np.zeros((200, 200, 3), np.uint8)
    import random

    random.seed(3)
    seen = set()
    for _ in range(40):
        mask = S.random_get_hull(lm, img)
        assert mask.shape == (200, 200)
        for i, builder in enumerate(S.HULL_BUILDERS):
            if np.array_equal(mask, builder(lm.astype(np.int32), (200, 200))):
                seen.add(i)
    assert seen  # ít nhất một kiểu khớp nguyên văn với builder tương ứng


def test_hflip68_mirrors_landmarks_and_double_flip_restores() -> None:
    lm = _lm68()
    img = np.zeros((200, 160, 3), np.uint8)
    img[:, :80] = 255
    flipped_img, flipped = S.hflip68(img, lm)
    assert flipped_img.shape == img.shape
    assert float(flipped_img[:, -1].mean()) == 255.0 and float(flipped_img[:, 0].mean()) == 0.0
    # Lật đổi chỗ các cặp đối xứng: điểm hàm trái nhất (0) nhận vị trí điểm
    # phải nhất cũ (16) theo trục x; mắt trái nhận vị trí mắt phải cũ.
    assert flipped[0, 0] == pytest.approx(160.0 - lm[16, 0])
    assert flipped[16, 0] == pytest.approx(160.0 - lm[0, 0])
    # Đúng bảng đổi vị trí của mã gốc: 36–39 ← 42–45 đảo, 40–41 ← 46–47 đảo.
    expected_eye = np.concatenate([lm[42:46][::-1], lm[46:48][::-1]])
    np.testing.assert_allclose(flipped[36:42, 0], 160.0 - expected_eye[:, 0], atol=1e-4)
    np.testing.assert_allclose(flipped[36:42, 1], expected_eye[:, 1], atol=1e-4)
    # Sống mũi (27–31) giữ thứ tự, chỉ phản chiếu trục x.
    np.testing.assert_allclose(flipped[27:31, 0], 160.0 - lm[27:31, 0], atol=1e-4)
    np.testing.assert_allclose(flipped[27:31, 1], lm[27:31, 1], atol=1e-4)
    _, twice = S.hflip68(flipped_img, flipped)
    np.testing.assert_allclose(twice, lm, atol=1e-4)


def test_crop_margins_random_in_train_and_fixed_in_eval() -> None:
    rng = np.random.default_rng(0)
    k = S.crop_margins(True, rng)
    assert k.shape == (4,)
    assert np.all(k >= 0.2) and np.all(k <= 0.8)
    np.testing.assert_array_equal(S.crop_margins(False), np.full(4, 0.5))
    with pytest.raises(ValueError):
        S.crop_margins(True, None)


def test_crop_face_bbox_same_margins_same_window_and_clamped() -> None:
    img = np.arange(100 * 120 * 3, dtype=np.uint8).reshape(100, 120, 3)
    bbox = np.array([40.0, 20.0, 80.0, 70.0], np.float32)
    k = np.array([0.5, 0.5, 0.5, 0.5])
    crop = S.crop_face_bbox(img, bbox, k)
    assert crop is not None
    # lề = w/4·0.5 = 5 px ngang, h/4·0.5 = 6,25 px dọc → int(20 − 6,25) = 13,
    # int(70 + 6,25) + 1 = 77.
    assert crop.shape[:2] == (64, 51)
    np.testing.assert_array_equal(crop, img[13:77, 35:86])
    assert S.crop_face_bbox(img, bbox, k).shape == crop.shape  # deterministic
    # Khung sát biên bị kẹp về ảnh, không crop ngoài.
    edge = S.crop_face_bbox(img, np.array([2.0, 2.0, 30.0, 30.0], np.float32), k)
    assert edge is not None and edge.shape[0] <= 100 and edge.shape[1] <= 120
    assert S.crop_face_bbox(img, np.array([50.0, 50.0, 51.0, 51.0], np.float32), k) is None


def test_get_blend_mask_shape_range_and_seed() -> None:
    mask = np.zeros((120, 140), np.float32)
    mask[30:90, 40:100] = 1.0
    import random

    random.seed(11)
    np.random.seed(11)
    first = S.get_blend_mask(mask)
    random.seed(11)
    np.random.seed(11)
    second = S.get_blend_mask(mask)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (120, 140, 1)
    assert float(first.max()) == pytest.approx(1.0, abs=1e-6)
    assert float(first.min()) >= 0.0
    # Mặt nạ rỗng không chia cho 0 và vẫn toàn 0.
    empty = S.get_blend_mask(np.zeros((60, 60), np.float32))
    assert float(empty.max()) == 0.0


def test_dynamic_blend_stays_inside_input_range() -> None:
    rng = np.random.default_rng(5)
    source = rng.integers(0, 256, (90, 100, 3)).astype(np.float32)
    target = rng.integers(0, 256, (90, 100, 3)).astype(np.float32)
    mask = np.zeros((90, 100), np.float32)
    mask[20:70, 25:75] = 1.0
    np.random.seed(2)
    blended, alpha = S.dynamic_blend(source, target, mask)
    assert blended.shape == source.shape and alpha.shape == (90, 100, 1)
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
    # Mỗi pixel là tổ hợp lồi của source và target tại đúng vị trí đó.
    per_pixel_lo = np.minimum(source, target)
    per_pixel_hi = np.maximum(source, target)
    assert float((blended < per_pixel_lo - 1e-3).sum()) == 0
    assert float((blended > per_pixel_hi + 1e-3).sum()) == 0


def test_rgb_to_input_layout_range_and_channel_order() -> None:
    crop = np.zeros((40, 60, 3), np.uint8)
    crop[..., 0] = 255  # kênh R của RGB
    x = S.rgb_to_input(crop, 32)
    assert x.shape == (3, 32, 32)
    assert x.dtype == np.float32
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert float(x[0].max()) == pytest.approx(1.0)
    assert float(x[1].max()) == 0.0 and float(x[2].max()) == 0.0
