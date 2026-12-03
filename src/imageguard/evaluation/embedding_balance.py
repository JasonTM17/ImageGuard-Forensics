"""Identity-weighted source embedding (theo FaceFusion ``balance_source_embedding``).

FaceFusion (facefusion/processors/modules/face_swapper/core.py) có một bước
mà pipeline của dự án chưa có: trước khi đưa embedding nguồn vào generator,
họ **trừ thành phần của embedding ĐÍCH** để "cân bằng" danh tính:

    w   = interp(face_swapper_weight, [0, 1], [0.35, -0.35])
    src = normalize(src_normed + w * (src_normed - tgt_normed))

``face_swapper_weight = 1`` (mặc định FaceFusion) ⇒ ``w = -0.35`` ⇒ embedding
nguồn bị đẩy **RA XA** embedding đích. ``0.5`` ⇒ ``w = 0`` (không đổi).

Lần trước tôi thử đẩy embedding với hệ số tự chế và không thấy cos_src tăng —
đó là vì dùng hệ số/thứ tự sai. Module này áp đúng công thức và đo lại.
"""

from __future__ import annotations

import numpy as np


def balance_source_embedding(
    source_normed: np.ndarray,
    target_normed: np.ndarray,
    *,
    weight: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Trả ``(embedding đã cân bằng, hệ số w)``. Đầu vào/ra L2-chuẩn (1, 512)."""
    src = np.asarray(source_normed, dtype=np.float32).reshape(1, -1)
    tgt = np.asarray(target_normed, dtype=np.float32).reshape(1, -1)
    w = float(np.interp(float(weight), [0.0, 1.0], [0.35, -0.35]).astype(np.float32))
    out = src + w * (src - tgt)
    out = out / (np.linalg.norm(out) + 1e-9)
    return out.astype(np.float32), w
