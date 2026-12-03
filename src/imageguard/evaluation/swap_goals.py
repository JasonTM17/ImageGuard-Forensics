"""Chọn generator face-swap theo MỤC TIÊU (03/12).

Đo trên capture live của hai camera với cùng mặt nguồn (donor case-04):

===================  ============  ============  ==============
Chỉ số               HyperSwap-256  InSwapper-128  (nên chọn)
===================  ============  ==============
cos_src dev0         0,721          0,760          InSwapper
cos_src dev1 (USB)   0,622          0,752          InSwapper
cos_tgt dev1         0,154          0,048          InSwapper
% pixel đổi cả mặt   68% / 77%      77% / 78%      InSwapper
trán                 40% / 34%      44% / 67%      InSwapper
ngoài mặt (nền)      1%             1–2%           hoà
===================  ============  ==============

HyperSwap được chọn làm mặc định trước đây theo self-swap SSIM (đo độ tái tạo
ảnh đầu vào), không đo danh tính nguồn. Khi mục tiêu là **khớp mặt nguồn** thì
InSwapper-128 (boost 2, latent ``emb @ emap / ||emb||``) mang danh tính nguồn
sạch hơn và phủ toàn mặt rộng hơn. Module này chỉ **cung cấp lựa chọn**; không
đổi mặc định hiện có của ``NeuralFaceSwapper``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Mục tiêu → (model, boost). "identity" = khớp mặt nguồn nhất (đo 03/12).
SWAP_PRESETS: dict[str, tuple[str, int]] = {
    "identity": ("inswapper", 2),  # cos_src cao nhất, phủ toàn mặt rộng nhất
    "reconstruction": ("hyperswap", 2),  # self-swap SSIM cao (tái tạo trung thành)
}


def build_swapper(goal: str = "identity") -> tuple[Any, int]:
    """Trả ``(NeuralFaceSwapper, boost)`` cho ``goal``; fallback an toàn nếu thiếu model.

    ``goal="identity"``: InSwapper-128 + pixel-boost 2 (khớp nguồn nhất).
    ``goal="reconstruction"``: HyperSwap-256 (mặc định cũ).
    Thiếu model yêu cầu → dùng engine còn khả dụng, không raise.
    """
    from imageguard.evaluation.neural_swap import (
        NeuralFaceSwapper,
        neural_swap_error,
    )

    if goal not in SWAP_PRESETS:
        raise ValueError(f"goal không hỗ trợ: {goal!r} (identity|reconstruction)")
    model, boost = SWAP_PRESETS[goal]
    if neural_swap_error(model) is not None:
        # fallback: engine còn lại
        other = "hyperswap" if model == "inswapper" else "inswapper"
        if neural_swap_error(other) is not None:
            raise ValueError(
                "không có model neural swap khả dụng — chạy scripts/download_neural_swap.py"
            )
        model, boost = SWAP_PRESETS.get(other, (other, 1))
    return NeuralFaceSwapper(model=model), boost


def swap_for_identity(
    target_bgr: np.ndarray,
    donor_bgr: np.ndarray,
    **swap_kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ghép mặt **khớp nguồn nhất** (InSwapper-128 boost 2) — dùng cho demo.

    ``swap_kwargs`` truyền thẳng cho ``NeuralFaceSwapper.swap`` (boost,
    enhance, prev_landmarks, landmark_filter…).
    """
    swapper, boost = build_swapper("identity")
    prepared = swapper.prepare_source(donor_bgr)
    swap_kwargs.setdefault("boost", boost)
    return swapper.swap(target_bgr, prepared, **swap_kwargs)


def measure_identity(
    swapped_bgr: np.ndarray, donor_bgr: np.ndarray, target_bgr: np.ndarray
) -> dict[str, float | None]:
    """cos_src / cos_tgt (ArcFace) — để báo cáo cùng kết quả ghép."""
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        _align_face,
        _embedding_from_aligned,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    def _e(img: np.ndarray) -> np.ndarray | None:
        det = detect_primary_face_details(img)
        if det is None:
            return None
        aligned, _ = _align_face(img, det[2], ARC_DST, 112)
        e = _embedding_from_aligned(aligned).reshape(-1)
        return e / max(float(np.linalg.norm(e)), 1e-9)

    e_s, e_d, e_t = _e(swapped_bgr), _e(donor_bgr), _e(target_bgr)
    return {
        "cos_src": None if e_s is None or e_d is None else round(float(e_s @ e_d), 4),
        "cos_tgt": None if e_s is None or e_t is None else round(float(e_s @ e_t), 4),
    }
