"""Phần thuần NumPy/OpenCV của công thức Self-Blended Images (SBI) dùng chung.

Nguồn: mã chính thức của Shiohara & Yamasaki, *Detecting Deepfakes with
Self-Blended Images* (CVPR 2022 Oral) — ``mapooon/SelfBlendedImages``
(``utils/blend.py``, ``utils/funcs.py``) và mặt nạ bao lồi Face X-ray
(Li et al., CVPR 2020; bản ``nftport/face-x-ray`` với bốn kiểu mặt nạ của
DeepFaceLab: ``dfl_full``, ``components``, ``extended``, ``facehull``).

Module này **không** phụ thuộc albumentations hay torch để phần toán học của
dữ liệu huấn luyện (mặt nạ, hoà trộn, lật, cắt) được kiểm thử trong môi trường
chính của đồ án. Phần cần albumentations (biến đổi màu, affine, elastic, JPEG)
nằm ở ``scripts/train_sbi_detector.py``.
"""

from __future__ import annotations

import random

import cv2
import numpy as np

# Lề lượt cắt cuối theo cạnh khung (chế độ val/test của SBI gốc = 0,5 × w/4).
VAL_CROP_FACTOR = 0.5
BLEND_RATIOS = (0.25, 0.5, 0.75, 1.0, 1.0, 1.0)


# ---------------------------------------------------------------------------
# Mặt nạ bao lồi Face X-ray
# ---------------------------------------------------------------------------
def _hull_fill(mask: np.ndarray, parts: list[np.ndarray]) -> None:
    merged = np.concatenate(parts)
    cv2.fillConvexPoly(mask, cv2.convexHull(merged), 1.0)


def mask_dfl_full(lm: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape + (1,), np.float32)
    nose_ridge = (lm[27:31], lm[33:34])
    jaw = (lm[0:17], lm[48:68], lm[0:1], lm[8:9], lm[16:17])
    eyes = (lm[17:27], lm[0:1], lm[27:28], lm[16:17], lm[33:34])
    for item in (jaw, nose_ridge, eyes):
        _hull_fill(mask, list(item))
    return mask[:, :, 0]


def mask_components(lm: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape + (1,), np.float32)
    r_jaw = (lm[0:9], lm[17:18])
    l_jaw = (lm[8:17], lm[26:27])
    r_cheek = (lm[17:20], lm[8:9])
    l_cheek = (lm[24:27], lm[8:9])
    nose_ridge = (lm[19:25], lm[8:9])
    r_eye = (lm[17:22], lm[27:28], lm[31:36], lm[8:9])
    l_eye = (lm[22:27], lm[27:28], lm[31:36], lm[8:9])
    nose = (lm[27:31], lm[31:36])
    for item in (r_jaw, l_jaw, r_cheek, l_cheek, nose_ridge, r_eye, l_eye, nose):
        _hull_fill(mask, list(item))
    return mask[:, :, 0]


def mask_extended(lm: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape + (1,), np.float32)
    lm = lm.copy()
    ml_pnt = (lm[36] + lm[0]) // 2
    mr_pnt = (lm[16] + lm[45]) // 2
    ql_pnt = (lm[36] + ml_pnt) // 2
    qr_pnt = (lm[45] + mr_pnt) // 2
    bot_l = np.array((ql_pnt, lm[36], lm[37], lm[38], lm[39]))
    bot_r = np.array((lm[42], lm[43], lm[44], lm[45], qr_pnt))
    top_l = lm[17:22]
    top_r = lm[22:27]
    lm[17:22] = top_l + ((top_l - bot_l) // 2)
    lm[22:27] = top_r + ((top_r - bot_r) // 2)
    r_jaw = (lm[0:9], lm[17:18])
    l_jaw = (lm[8:17], lm[26:27])
    nose_ridge = (lm[19:25], lm[8:9])
    r_eye = (lm[17:22], lm[27:28], lm[31:36], lm[8:9])
    l_eye = (lm[22:27], lm[27:28], lm[31:36], lm[8:9])
    nose = (lm[27:31], lm[31:36])
    for item in (r_jaw, l_jaw, nose_ridge, r_eye, l_eye, nose):
        _hull_fill(mask, list(item))
    return mask[:, :, 0]


def mask_facehull(lm: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape + (1,), np.float32)
    hull = cv2.convexHull(lm.reshape((-1, 2)))
    cv2.fillConvexPoly(mask, hull, 1.0, lineType=cv2.LINE_AA)
    return mask[:, :, 0]


HULL_BUILDERS = (mask_dfl_full, mask_extended, mask_components, mask_facehull)


def random_get_hull(landmark: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Mặt nạ [0,1] một kênh — một trong bốn kiểu hull của Face X-ray (ngẫu nhiên)."""
    lm = np.asarray(landmark, np.int32)  # fillConvexPoly yêu cầu điểm CV_32S
    return random.choice(HULL_BUILDERS)(lm, img.shape[:2])


# ---------------------------------------------------------------------------
# Hoà trộn — port ``utils/blend.py``
# ---------------------------------------------------------------------------
def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """Chia cho giá trị lớn nhất (đúng mã gốc); mask rỗng trả về nguyên vẹn."""
    peak = float(mask.max())
    return mask / peak if peak > 0.0 else mask


def get_blend_mask(mask: np.ndarray) -> np.ndarray:
    """Mặt nạ sau hai lần làm mờ Gaussian kích thước ngẫu nhiên (H, W, 1) trong [0,1]."""
    h, w = mask.shape
    size_h = np.random.randint(192, 257)
    size_w = np.random.randint(192, 257)
    mask = cv2.resize(mask, (size_w, size_h))
    kernel_1 = random.randrange(5, 26, 2)
    kernel_2 = random.randrange(5, 26, 2)
    mask_blured = cv2.GaussianBlur(mask, (kernel_1, kernel_1), 0)
    mask_blured = normalize_mask(mask_blured)
    mask_blured[mask_blured < 1] = 0
    mask_blured = cv2.GaussianBlur(mask_blured, (kernel_2, kernel_2), np.random.randint(5, 46))
    mask_blured = normalize_mask(mask_blured)
    mask_blured = cv2.resize(mask_blured, (w, h))
    return np.ascontiguousarray(mask_blured.reshape((mask_blured.shape + (1,))))


def dynamic_blend(
    source: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``target·(1−α) + source·α`` với α = mặt nạ mờ × tỉ lệ hoà trộn ngẫu nhiên."""
    mask_blured = get_blend_mask(mask) * BLEND_RATIOS[np.random.randint(len(BLEND_RATIOS))]
    img_blended = mask_blured * source + (1 - mask_blured) * target
    return img_blended, mask_blured


# ---------------------------------------------------------------------------
# Hình học
# ---------------------------------------------------------------------------
def hflip68(img: np.ndarray, lm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lật ngang ảnh + 68 mốc (theo ``SBI_Dataset.hflip`` của mã gốc)."""
    w = img.shape[1]
    new = np.zeros_like(lm)
    new[:17] = lm[:17][::-1]
    new[17:27] = lm[17:27][::-1]
    new[27:31] = lm[27:31]
    new[31:36] = lm[31:36][::-1]
    new[36:40] = lm[42:46][::-1]
    new[40:42] = lm[46:48][::-1]
    new[42:46] = lm[36:40][::-1]
    new[46:48] = lm[40:42][::-1]
    new[48:55] = lm[48:55][::-1]
    new[55:60] = lm[55:60][::-1]
    new[60:65] = lm[60:65][::-1]
    new[65:68] = lm[65:68][::-1]
    new[:, 0] = w - new[:, 0]
    return img[:, ::-1].copy(), new


def crop_margins(train: bool, rng: np.random.Generator | None = None) -> np.ndarray:
    """Hệ số lề mỗi phía (0,2–0,8 ngẫu nhiên khi train; 0,5 cố định khi val/test)."""
    if train:
        if rng is None:
            raise ValueError("crop_margins(train=True) cần numpy Generator")
        return rng.random(4) * 0.6 + 0.2
    return np.full(4, VAL_CROP_FACTOR)


def crop_face_bbox(img: np.ndarray, bbox: np.ndarray, k: np.ndarray) -> np.ndarray | None:
    """``crop_face(crop_by_bbox=True, margin=False)`` của SBI với hệ số lề ``k``.

    ``bbox`` = (x0, y0, x1, y1); lề mỗi phía = 1/4 cạnh tương ứng × ``k``.
    Trả None nếu crop quá nhỏ (dưới 16 px một cạnh).
    """
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in bbox)
    bw, bh = x1 - x0, y1 - y0
    left = max(0, int(x0 - bw / 4 * float(k[0])))
    right = min(w, int(x1 + bw / 4 * float(k[1])) + 1)
    top = max(0, int(y0 - bh / 4 * float(k[2])))
    bottom = min(h, int(y1 + bh / 4 * float(k[3])) + 1)
    if right - left < 16 or bottom - top < 16:
        return None
    return img[top:bottom, left:right]


def rgb_to_input(crop_rgb: np.ndarray, size: int) -> np.ndarray:
    """RGB uint8 (mọi kích thước) → CHW float32 [0,1] ``size×size``."""
    h, w = crop_rgb.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) >= size else cv2.INTER_LINEAR
    r = cv2.resize(crop_rgb, (size, size), interpolation=interp)
    return np.ascontiguousarray(r, dtype=np.float32).transpose(2, 0, 1) / 255.0
