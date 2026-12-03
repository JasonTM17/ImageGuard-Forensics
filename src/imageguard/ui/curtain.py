"""Thanh rèm so sánh trước/sau trên một khung ảnh."""

from __future__ import annotations

import cv2
import numpy as np


def curtain_composite(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    position: float,
) -> np.ndarray:
    """Ghép hai ảnh BGR bằng một đường rèm dọc.

    ``position`` nằm trong ``[0, 1]`` và là phần chiều rộng bên trái lấy từ
    ``left_bgr``. Phần còn lại lấy từ ``right_bgr``. Đường rèm là dải trắng
    2 px khi nó không nằm sát mép.
    """
    if left_bgr.ndim != 3 or left_bgr.shape[2] != 3:
        raise ValueError("left_bgr phải là ảnh BGR HxWx3")
    if right_bgr.ndim != 3 or right_bgr.shape[2] != 3:
        raise ValueError("right_bgr phải là ảnh BGR HxWx3")
    pos = float(position)
    if pos < 0.0 or pos > 1.0:
        raise ValueError("position phải nằm trong [0, 1]")
    height, width = left_bgr.shape[:2]
    if right_bgr.shape[:2] != (height, width):
        right = cv2.resize(
            right_bgr, (width, height), interpolation=cv2.INTER_AREA
        )
    else:
        right = right_bgr
    cut = max(0, min(width, int(round(pos * width))))
    out = np.array(right, copy=True)
    if cut > 0:
        out[:, :cut] = left_bgr[:, :cut]
    if 0 < cut < width:
        x0 = max(0, cut - 1)
        x1 = min(width, cut + 1)
        out[:, x0:x1] = (255, 255, 255)
    return out
