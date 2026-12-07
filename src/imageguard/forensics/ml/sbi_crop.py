"""Cắt vùng mặt cho detector SBI — dùng chung lúc train, benchmark và trong app.

Quy tắc cắt bám theo mã SBI chính thức (Shiohara & Yamasaki, CVPR 2022,
``mapooon/SelfBlendedImages``, hàm ``crop_face`` ở chế độ ``val``/``test``):
khung mặt được nới đúng 1/8 cạnh mỗi phía rồi resize vuông. Module này chỉ
chứa hàm thuần NumPy/OpenCV (không ONNX, không Qt) để script huấn luyện ở
môi trường GPU và method chạy trong app dùng **cùng một phép cắt** — tránh
lệch tiền xử lí giữa lúc train và lúc suy luận.
"""

from __future__ import annotations

import cv2
import numpy as np

# Khung mặt quanh 68 mốc: nề trái/phải 15 %, trên 35 % (phủ trán), dưới 15 %.
# Trả (x0, y0, x1, y1) — cùng định nghĩa với ``bbox`` trong pool ảnh
# ``data/sbi_real`` (scripts/prepare_sbi_realpool.py).
BOX_MARGIN = (0.15, 0.35, 0.15, 0.15)
# Lề crop cuối mỗi phía theo cạnh khung (chế độ val/test của SBI chính thức).
CROP_MARGIN = 0.125
DEFAULT_SIZE = 256


def face_box_from_landmarks68(pts68: np.ndarray) -> np.ndarray:
    """Khung mặt (x0, y0, x1, y1) từ 68 mốc iBUG-300W (theo toạ độ ảnh)."""
    pts = np.asarray(pts68, dtype=np.float32).reshape(-1, 2)
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    w, h = x1 - x0, y1 - y0
    ml, mt, mr, mb = BOX_MARGIN
    return np.array([x0 - ml * w, y0 - mt * h, x1 + mr * w, y1 + mb * h], np.float32)


def sbi_crop_bounds(
    box: np.ndarray, width: int, height: int, margin: float = CROP_MARGIN
) -> tuple[int, int, int, int]:
    """Giới hạn crop trong ảnh ``width×height``: khung ``box`` nới ``margin`` mỗi phía."""
    x0, y0, x1, y1 = (float(v) for v in box)
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0:
        raise ValueError("khung mặt rỗng")
    left = max(0, int(x0 - margin * w))
    top = max(0, int(y0 - margin * h))
    right = min(width, int(x1 + margin * w) + 1)
    bottom = min(height, int(y1 + margin * h) + 1)
    if right - left < 8 or bottom - top < 8:
        raise ValueError("crop vùng mặt quá nhỏ")
    return left, top, right, bottom


def resize_square(img: np.ndarray, size: int = DEFAULT_SIZE) -> np.ndarray:
    """Resize về ``size×size``: INTER_AREA khi thu nhỏ, INTER_LINEAR khi phóng."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) >= size else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def crop_sbi_input(
    bgr: np.ndarray, box: np.ndarray, size: int = DEFAULT_SIZE
) -> np.ndarray | None:
    """Crop vùng mặt → RGB float32 ``size×size`` trong [0, 1] (input của model SBI).

    Khi mặt chạm sát mép khung (vd. 1080p cúi đầu), ``sbi_crop_bounds`` kẹp vào
    biên ảnh khiến crop bị dẹt theo một chiều; hàm tự bù viền ``BORDER_REFLECT_101``
    đúng phần bị cắt để giữ tỉ lệ hình học khuôn mặt trước khi resize vuông.
    Trả ``None`` nếu ảnh hoặc khung không hợp lệ.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    h_img, w_img = bgr.shape[:2]
    try:
        left, top, right, bottom = sbi_crop_bounds(box, w_img, h_img)
    except ValueError:
        return None
    crop = bgr[top:bottom, left:right]
    if crop.size == 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    ux0 = int(x0 - CROP_MARGIN * bw)
    uy0 = int(y0 - CROP_MARGIN * bh)
    ux1 = int(x1 + CROP_MARGIN * bw) + 1
    uy1 = int(y1 + CROP_MARGIN * bh) + 1
    pad_l = max(0, left - ux0)
    pad_t = max(0, top - uy0)
    pad_r = max(0, ux1 - right)
    pad_b = max(0, uy1 - bottom)
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE
        )
    rgb = cv2.cvtColor(resize_square(crop, size), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.float32) / 255.0
