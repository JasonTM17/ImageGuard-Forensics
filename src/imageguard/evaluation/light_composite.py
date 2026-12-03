"""Compositing giữ chiếu sáng & tương phản của ảnh đích (Naruniec et al., CGF 2020).

Paper "High-Resolution Neural Face Swapping for Visual Effects" (Disney/
Nerwork, Computer Graphics Forum 39(6), 2020), mục 3.3 — dùng cho film VFX.
Ba nguyên lý, áp nguyên văn:

1. **Multi-band blending giữ ánh sáng đích.** Poisson blending (Pérez 2003) cho
   kết quả "tạm được" nhưng khi ánh sáng nguồn ≠ đích sẽ tạo artifact bên trong
   mặt; Laplacian pyramid thuần thì không khớp ánh sáng đích. Paper chép
   NGUYÊN **hai mức thô nhất** (thấp tần = ánh sáng toàn cục) của ảnh ĐÍCH và
   chỉ trộn các mức chi tiết — mặt ghép "mọc" đúng ánh sáng của cảnh.
2. **Làm mượt biên chỉ lan vào TRONG mặt** để viền ngoài khuôn mặt không bị
   làm nhòe (giữ đường nét quai hàm).
3. **Cân bằng tương phản (Global Contrast Factor, Matkovic et al. 2005).**
   Tương phản nguồn và đích khác nhiều → mặt trông "dán vào". Nhân từng pixel
   mặt theo hệ số GFC(đích)/GFC(mặt).

Không phụ thuộc ONNX; dùng cho cả classical lẫn neural swap.
"""

from __future__ import annotations

import cv2
import numpy as np


def _gauss(img: np.ndarray) -> np.ndarray:
    return cv2.pyrDown(img)


def laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr: list[np.ndarray] = []
    cur = img.astype(np.float32)
    for _ in range(levels):
        down = _gauss(cur)
        up = cv2.pyrUp(down, dstsize=(cur.shape[1], cur.shape[0]))
        pyr.append(cur - up)
        cur = down
    pyr.append(cur)
    return pyr


def reconstruct(pyr: list[np.ndarray]) -> np.ndarray:
    cur = pyr[-1]
    for layer in reversed(pyr[:-1]):
        cur = cv2.pyrUp(cur, dstsize=(layer.shape[1], layer.shape[0])) + layer
    return cur


def global_contrast_factor(gray: np.ndarray, *, n_scales: int = 4) -> float:
    """Global Contrast Factor (Matkovic et al. 2005): trung bình có trọng số
    của tương phản cục bộ ở nhiều tỷ lệ."""
    g = gray.astype(np.float32)
    vals = []
    for i in range(n_scales):
        w = max(3, 7 + 4 * i)
        local = cv2.GaussianBlur(g, (0, 0), w)
        vals.append(float(np.mean(np.abs(g - local))))
        g = cv2.pyrDown(g) if min(g.shape[:2]) > 8 else g
    if not vals:
        return 1.0
    weights = np.array([1.0 / (1.0 + i) for i in range(len(vals))], np.float32)
    return float(np.dot(weights, vals) / max(weights.sum(), 1e-6))


def composite_light_preserving(
    target_bgr: np.ndarray,
    face_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    levels: int = 4,
    copy_coarse_levels: int = 2,
    feather_px: int = 6,
    contrast_align: bool = True,
    mask_center: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Dán ``face_bgr`` (đã warp về toạ độ ảnh) vào ``target_bgr``.

    ``copy_coarse_levels=2`` theo paper: 2 mức thấp tần lấy từ ảnh đích.
    Trả ``(ảnh, meta)`` với hệ số tương phản và số mức đã copy.

    **Lưu ý đo 03/12:** ở crop 256px, 2 mức thô nhất của pyramid chứa cả cấu
    trúc khuôn mặt (không chỉ ánh sáng như ở ảnh VFX 1024px+ của paper), nên
    copy từ ảnh đích làm mất danh tính nguồn (cos_src 0,76 → 0,11). Với ảnh
    crop nhỏ nên dùng ``copy_coarse_levels=0`` + ``light_sigma`` bên dưới.
    """
    if copy_coarse_levels >= levels:
        raise ValueError("copy_coarse_levels phải nhỏ hơn levels")
    t = target_bgr.astype(np.float32)
    f = np.ascontiguousarray(face_bgr[:, :, :3]).astype(np.float32)
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if m.ndim == 3:
        m = m[:, :, 0]

    # --- 3) cân bằng tương phản mặt theo đích (chỉ trong mask)
    gfc_ratio = 1.0
    if contrast_align:
        gt = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2GRAY)
        gf = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
        core = cv2.erode((m > 0.5).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if int(core.sum()) > 400:
            ys, xs = np.where(core)
            y0, y1, x0, x1 = (
                int(ys.min()),
                int(ys.max()) + 1,
                int(xs.min()),
                int(xs.max()) + 1,
            )
            core_crop = core[y0:y1, x0:x1]
            c_t = global_contrast_factor(gt[y0:y1, x0:x1] * core_crop)
            c_f = global_contrast_factor(gf[y0:y1, x0:x1] * core_crop)
            if c_f > 1e-6:
                gfc_ratio = float(np.clip(c_t / c_f, 0.75, 1.33))
                mean_f = float(f[core].mean())
                f = (f - mean_f) * gfc_ratio + mean_f
                f = np.clip(f, 0, 255)

    # --- 1) multi-band: copy các mức thô từ ĐÍCH, trộn các mức chi tiết
    pyr_t = laplacian_pyramid(t, levels)
    pyr_f = laplacian_pyramid(f, levels)
    # --- 2) làm mượt biên chỉ lan vào trong: feather mask rồi.erode
    m_soft = cv2.GaussianBlur(m, (0, 0), max(1.0, feather_px / 3.0))
    m_in = cv2.erode(m_soft, np.ones((3, 3), np.uint8))  # không lan ra ngoài
    pyr_m = [cv2.GaussianBlur(m_in, (0, 0), 1.0)]
    for i in range(1, levels + 1):
        pyr_m.append(_gauss(pyr_m[-1]))

    out_pyr: list[np.ndarray] = []
    for i in range(levels + 1):
        lt, lf = pyr_t[i], pyr_f[i]
        if i >= levels - copy_coarse_levels:
            out_pyr.append(lt.copy())  # ánh sáng toàn cục: của ảnh đích
        else:
            mm = np.clip(pyr_m[i], 0.0, 1.0)[:, :, None]
            out_pyr.append(lf * mm + lt * (1.0 - mm))
    out = reconstruct(out_pyr)

    # ngoài mask: giữ nguyên pixel đích
    keep = (1.0 - cv2.GaussianBlur(m, (0, 0), 1.0))[:, :, None]
    out = out * (1.0 - keep) + t * keep
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), {
        "contrast_ratio": round(gfc_ratio, 4),
        "coarse_levels_from_target": copy_coarse_levels,
    }


def match_illumination(
    target_bgr: np.ndarray,
    face_bgr: np.ndarray,
    mask: np.ndarray,
    *,
    sigma: float = 40.0,
    strength: float = 0.7,
) -> tuple[np.ndarray, dict[str, float]]:
    """Chỉ chuyển **trường chiếu sáng rất thấp tần** (σ lớn) của đích vào mặt.

    Khác ``composite_light_preserving`` (copy nguyên mức pyramid → mất cấu trúc
    ở crop nhỏ), hàm này trừ low-pass của mặt rồi cộng low-pass của đích trong
    vùng mask; toàn bộ chi tiết > σ (mắt, mũi, miệng, texture) giữ nguyên nên
    danh tính nguồn không đổi. Đây là bước "phản ánh ánh sáng cảnh đích" mà
    DiffFace/REFace làm bằng diffusion — ở đây làm bằng giải tích tần số.

    ``sigma`` (px, trên ảnh gốc): 40 ≈ khoảng cách mắt→cằm, tức chỉ chỉnh
    shading toàn mặt, không đụng features.
    """
    m = np.clip(mask.astype(np.float32), 0.0, 1.0)
    if m.ndim == 3:
        m = m[:, :, 0]
    m_soft = cv2.GaussianBlur(m, (0, 0), max(2.0, sigma / 4.0))
    den = cv2.GaussianBlur(m_soft, (0, 0), sigma) + 1e-4

    lab_t = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_f = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    out = lab_f.copy()
    deltas = []
    for ch, gain in ((0, strength), (1, 0.5 * strength), (2, 0.5 * strength)):
        f_low = cv2.GaussianBlur(lab_f[:, :, ch] * m_soft, (0, 0), sigma) / den
        t_low = cv2.GaussianBlur(lab_t[:, :, ch] * m_soft, (0, 0), sigma) / den
        delta = (t_low - f_low) * gain
        out[:, :, ch] = np.clip(lab_f[:, :, ch] + delta * m_soft, 0.0, 255.0)
        deltas.append(float(np.mean(np.abs(delta))))
    return cv2.cvtColor(np.rint(out).astype(np.uint8), cv2.COLOR_LAB2BGR), {
        "mean_delta_L": round(deltas[0], 3),
        "sigma": sigma,
        "strength": strength,
    }
