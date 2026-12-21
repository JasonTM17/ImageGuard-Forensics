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

import cv2
import numpy as np

# Mục tiêu → (model, boost). "identity" = khớp mặt nguồn nhất (đo 03/12).
SWAP_PRESETS: dict[str, tuple[str, int]] = {
    "identity": ("inswapper", 2),  # cos_src cao nhất, phủ toàn mặt rộng nhất
    "reconstruction": ("hyperswap", 2),  # self-swap SSIM cao (tái tạo trung thành)
    "expression": ("facedancer", 1),  # giữ biểu cảm & biên mượt nhất (ADR-042)
    # Phase 4 (plan 261220): preset 3D-aware tường minh; thiếu weights thì báo
    # lỗi rõ hoặc fallback chỉ khi caller opt-in allow_fallback=True.
    "3d_shape": ("hififace", 1),
    "live_expression": ("ghost", 1),
    "max_identity": ("reswapper", 1),
    "full_3d_avatar": ("liveportrait4d", 1),
}

# Nguồn chân lý duy nhất cho các tham số ghép mặt thực tế cao (ADR-040/043/045),
# dùng chung giữa swap_for_identity, video_deepfake_demo và Live Demo UI.
DEFAULT_NEURAL_SWAP_KWARGS: dict[str, Any] = {
    "nonrigid_align": False,
    "color_alpha_override": 0.96,
    "alignment_gate": True,
    "neck_taper": 2.5,
    "boundary_detail": 0.5,
    "enhance_blend": 0.45,
}

IDENTITY_GATE_THRESHOLD = 0.5


def identity_ok(
    cos_src: float | None, threshold: float = IDENTITY_GATE_THRESHOLD
) -> bool | None:
    """Cổng danh tính nguồn (W1 12/2026): ``True`` khi ``cos_src >= threshold``.

    ``None`` khi ``cos_src`` là ``None`` (không đo được) — KHÔNG giấu cosine
    thấp: caller luôn nhận giá trị đo được trong meta kèm theo cổng này.
    """
    if cos_src is None:
        return None
    return bool(float(cos_src) >= float(threshold))


def build_swapper(
    goal: str = "identity",
    *,
    allow_fallback: bool = False,
    swapper_options: dict[str, Any] | None = None,
) -> tuple[Any, int]:
    """Trả ``(NeuralFaceSwapper, boost)`` theo ``goal`` — KHÔNG fallback im lặng.

    ``goal="identity"``: InSwapper-128 + pixel-boost 2 (khớp nguồn nhất).
    ``goal="reconstruction"``: HyperSwap-256.

    Thiếu engine mục tiêu → raise ``ValueError`` nêu rõ model thiếu (plan 261210:
    preset identity từng lặng lẽ chạy HyperSwap khiến người dùng tưởng đang dùng
    InSwapper). Caller chấp nhận degraded mode phải opt-in ``allow_fallback=True``
    — khi đó engine thật nằm ở ``swapper.model`` và lý do ở
    ``swapper.fallback_info = {"requested", "reason"}`` để UI/report gán nhãn đúng.
    """
    from imageguard.evaluation.neural_swap import (
        NeuralFaceSwapper,
        neural_swap_error,
    )

    if goal not in SWAP_PRESETS:
        raise ValueError(
            f"goal không hỗ trợ: {goal!r} "
            f"({ '|'.join(SWAP_PRESETS) })"
        )
    model, boost = SWAP_PRESETS[goal]
    if model == "liveportrait4d":
        from imageguard.forensics.ml.liveportrait.ort_4d_engine import (
            LivePortrait4DSwapper,
        )

        options = dict(swapper_options or {})
        adapter = LivePortrait4DSwapper(**options)
        if adapter.available:
            adapter.fallback_info = None
            return adapter, boost
        err = adapter.unavailable_reason
        if not allow_fallback:
            raise ValueError(
                f"engine {model!r} cho preset {goal!r} không khả dụng: {err} — "
                "không fallback im lặng (allow_fallback=True nếu chấp nhận degraded)"
            )
        for other_model in ("hififace", "hyperswap", "inswapper"):
            if neural_swap_error(other_model) is None:
                swapper = NeuralFaceSwapper(model=other_model)
                swapper.fallback_info = {"requested": model, "reason": err}
                return swapper, 1
        raise ValueError(
            "không có model neural swap khả dụng — "
            "chạy scripts/download_neural_swap.py"
        )
    err = neural_swap_error(model)
    if err is not None:
        if not allow_fallback:
            raise ValueError(
                f"engine {model!r} cho preset {goal!r} không khả dụng: {err} — "
                "không fallback im lặng (allow_fallback=True nếu chấp nhận degraded)"
            )
        if model in {"inswapper", "reswapper"}:
            candidates = ("hyperswap", "inswapper")
        elif model in {"hyperswap", "facedancer"}:
            candidates = ("inswapper", "hyperswap")
        else:
            candidates = ("hyperswap", "inswapper")
        other = next(
            (m for m in candidates if m != model and neural_swap_error(m) is None),
            None,
        )
        if other is None:
            raise ValueError(
                "không có model neural swap khả dụng — "
                "chạy scripts/download_neural_swap.py"
            )
        swapper = NeuralFaceSwapper(model=other)
        swapper.fallback_info = {"requested": model, "reason": err}
        return swapper, 2
    swapper = NeuralFaceSwapper(model=model)
    swapper.fallback_info = None
    return swapper, boost


def swap_for_identity(
    target_bgr: np.ndarray,
    donor_bgr: np.ndarray,
    *,
    eye_detail: float = 0.5,
    **swap_kwargs: Any,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ghép mặt **khớp nguồn nhất** (InSwapper-128 boost 2) + chi tiết mắt nguồn.

    ``eye_detail`` (mặc định 0,5): chuyển high-pass mắt từ ảnh nguồn vào ảnh
    ghép — mắt nét gấp 2–3 lần với HyperSwap (mắt mờ sẵn), cos_src gần như
    không đổi. **Lưu ý đo 03/12:** InSwapper-128 đã cho mắt nét sẵn nên bước
    này không cần (đôi khi làm mắt giảm nét: p2 419→318) — với engine
    InSwapper nên truyền ``eye_detail=0``; mặc định giữ 0,5 để tương thích
    hành vi trước đó. ``swap_kwargs`` truyền cho ``NeuralFaceSwapper.swap``.

    W1 (12/2026): khi ``measure_identity`` chạy được, meta thêm ``cos_src``,
    ``cos_tgt``, ``identity_ok`` (cổng ``identity_ok``) — cosine thấp được báo
    rõ, không bị che.
    """
    swapper, boost = build_swapper("identity")
    prepared = swapper.prepare_source(donor_bgr)
    swap_kwargs.setdefault("boost", boost)
    # Nguồn chân lý duy nhất DEFAULT_NEURAL_SWAP_KWARGS (ADR-040/043/045);
    # caller vẫn override được từng khóa qua swap_kwargs.
    for key, val in DEFAULT_NEURAL_SWAP_KWARGS.items():
        swap_kwargs.setdefault(key, val)
    swapped, meta = swapper.swap(target_bgr, prepared, **swap_kwargs)
    try:
        ident = measure_identity(swapped, donor_bgr, target_bgr)
    except Exception:  # noqa: BLE001 - đo thêm, không làm gãy swap chính
        ident = None
    if ident is not None:
        meta = {
            **meta,
            "cos_src": ident["cos_src"],
            "cos_tgt": ident["cos_tgt"],
            "identity_ok": identity_ok(ident["cos_src"]),
            "identity_threshold": IDENTITY_GATE_THRESHOLD,
        }
    if eye_detail > 0.0:
        from imageguard.evaluation.eye_detail import transfer_eye_detail

        swapped, eye_meta = transfer_eye_detail(swapped, donor_bgr, strength=eye_detail)
        meta = {**meta, "eye_detail": eye_meta.get("eye_detail", 0.0)}
    return swapped, meta


def measure_identity(
    swapped_bgr: np.ndarray, donor_bgr: np.ndarray, target_bgr: np.ndarray
) -> dict[str, float | None]:
    """cos_src / cos_tgt (ArcFace) — để báo cáo cùng kết quả ghép."""
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        ARCFACE_MIN_BYTES,
        ARCFACE_PATH,
        _align_face,
        _embedding_from_aligned,
    )
    from imageguard.forensics.ml import face_detect

    if (
        face_detect.yunet_integrity_error() is not None
        or not ARCFACE_PATH.is_file()
        or ARCFACE_PATH.stat().st_size < ARCFACE_MIN_BYTES
    ):
        return {"cos_src": None, "cos_tgt": None}

    def _e(img: np.ndarray) -> np.ndarray | None:
        det = face_detect.detect_primary_face_details(img)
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


def _frame_ssim_gray(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape[:2] != b.shape[:2] or min(a.shape[:2]) < 16:
        return None
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mu_a = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gb, (11, 11), 1.5)
    sa = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu_a * mu_a
    sb = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu_b * mu_b
    sab = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu_a * mu_b
    s = ((2.0 * mu_a * mu_b + c1) * (2.0 * sab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (sa + sb + c2)
    )
    return round(float(np.clip(s.mean(), 0.0, 1.0)), 4)


def compute_facefit_metrics(
    swapped_bgr: np.ndarray,
    donor_bgr: np.ndarray | None,
    target_bgr: np.ndarray,
    *,
    swap_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Đo định lượng chất lượng khớp mặt (ArcFace cos, drift mốc, SSIM nền).

    An toàn khi thiếu ArcFace/YuNet: chỉ bỏ trống trường tương ứng, không raise.
    """
    from imageguard.evaluation.neural_swap import ARCFACE_MIN_BYTES, ARCFACE_PATH
    from imageguard.forensics.ml.face_detect import (
        detect_primary_face_details,
        yunet_integrity_error,
    )

    out: dict[str, Any] = {
        "cos_src": None,
        "cos_tgt": None,
        "identity_ok": None,
        "identity_threshold": IDENTITY_GATE_THRESHOLD,
        "drift_px": None,
        "drift_pct": None,
        "ssim": _frame_ssim_gray(target_bgr, swapped_bgr),
    }
    if swap_meta:
        for k in (
            "engine",
            "boost",
            "blend_mode",
            "alignment_error_px",
            "alignment_fallback",
            "mask_area_frac",
            "semantic_mask",
            "landmarks_68_used",
            "nonrigid_tps_used",
            "glasses_rim_preserved",
            "glasses_frame_preserved",
            "enhanced",
        ):
            if k in swap_meta:
                out[k] = swap_meta[k]

    if yunet_integrity_error() is not None:
        return out
    try:
        det_t = detect_primary_face_details(target_bgr)
        det_s = detect_primary_face_details(swapped_bgr)
        if det_t is not None and det_s is not None:
            pts_t = np.asarray(det_t[2], dtype=np.float32)
            pts_s = np.asarray(det_s[2], dtype=np.float32)
            drift = float(np.mean(np.linalg.norm(pts_s - pts_t, axis=1)))
            diag = max(float(np.hypot(det_t[0][2], det_t[0][3])), 1.0)
            out["drift_px"] = round(drift, 2)
            out["drift_pct"] = round(100.0 * drift / diag, 2)
        if (
            donor_bgr is not None
            and ARCFACE_PATH.is_file()
            and ARCFACE_PATH.stat().st_size >= ARCFACE_MIN_BYTES
        ):
            ident = measure_identity(swapped_bgr, donor_bgr, target_bgr)
            out["cos_src"] = ident["cos_src"]
            out["cos_tgt"] = ident["cos_tgt"]
            out["identity_ok"] = identity_ok(ident["cos_src"])
    except Exception:  # noqa: BLE001 - metric đo bổ sung không làm hỏng pipeline
        return out
    return out
