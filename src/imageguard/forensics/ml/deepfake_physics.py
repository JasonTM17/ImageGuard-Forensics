"""Deepfake Physics & Spectral DIP Detector (``deepfake_physics``) — CPU, offline.

Phát hiện ghép mặt Deepfake dựa trên **vật lý cảm biến nguyên bản** (native unwarped
pixel grid) dẫn hướng bởi mặt nạ ngữ nghĩa BiSeNet 19-lớp (Yu et al., ECCV 2018):

1. **Bayer CFA Cross-Channel KV SRM Correlation Gap** (Popescu & Farid, IEEE TSP 2005;
   Fridrich & Kodovský, IEEE TIFS 2012):
   Bất biến cực kỳ quan trọng: tuyệt đối KHÔNG xoay/warp pixel ảnh trước khi lọc SRM,
   vì nội suy bilinear ``warpAffine`` sẽ phá hủy tương quan nội suy Bayer R–G và B–G.
   Thay vào đó, toàn bộ nhân ``5×5 KV SRM`` chạy trên pixel BGR gốc quanh hộp mặt,
   chỉ warp ngược bản đồ nhãn ngữ nghĩa BiSeNet về tọa độ gốc bằng ``INTER_NEAREST``
   để tách vùng da mặt trong (``class == 1``, eroded) và vòng ngoài quanh mặt
   (cổ/tai/tóc, loại trừ nền/áo). Chênh lệch ``cfa_kv_gap = cfa_out - cfa_in`` đo sự
   đứt gãy dấu vết Bayer CFA bên trong mặt ghép neural.
2. **Self-Normalized Color-Difference SRM Ratio** (Li et al., IEEE TIFS 2018):
   Tỷ lệ năng lượng dư ``KV(R−G), KV(B−G)`` chuẩn hóa theo ``KV(Y)`` giữa vùng da mặt
   và vòng ngoài (``cd_srm_ratio = cd_in / cd_out``).
3. **Azimuthal Radial 2D-FFT Log-Power Slope Delta** (Durall et al., CVPR 2020):
   Độ lệch độ dốc phổ log hướng tâm cao tần giữa lõi mặt căn chỉnh và khung ngoài.
4. **Tự động nhận diện subsampling 4:2:0**:
   Đo tỷ lệ sai phân chẵn/lẻ trên kênh sắc độ ``Cr/Cb``. Khi video/ảnh nén 4:2:0
   (mp4v/JPEG gắt), module tự động ghi giới hạn trong ``evidence`` và hạ trần verdict
   xuống tối đa ``INCONCLUSIVE`` nếu thiếu corroboration vật lý nguyên bản.

Thuần NumPy + OpenCV (+ BiSeNet ONNX nếu có, fallback mask giải phẫu YuNet khi thiếu
BiSeNet). Mọi ngưỡng đọc từ ``configs/thresholds.yaml`` (section ``deepfake_physics``).
"""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.forensics.base import cancelled
from imageguard.forensics.ml.face_detect import (
    detect_faces_details,
    yunet_integrity_error,
)

SCORE_DEF = (
    "chỉ số vật lý cảm biến & phổ đa miền (Native-Grid Bayer CFA KV SRM gap, "
    "Color-Difference SRM ratio, Durall 2D-FFT slope) dẫn hướng BiSeNet trong [0,1]"
)

_K_KV = (
    np.array(
        [
            [-1, 2, -2, 2, -1],
            [2, -6, 8, -6, 2],
            [-2, 8, -12, 8, -2],
            [2, -6, 8, -6, 2],
            [-1, 2, -2, 2, -1],
        ],
        dtype=np.float32,
    )
    / 12.0
)

# Template 5 điểm chuẩn ArcFace (phóng cho 384/512) định hướng BiSeNet + FFT.
# Sửa [4, 1] từ 0.73734470 -> 0.72034453 (92.2041 / 128.0) khớp ARC_DST + [8, 0].
_ARC_REF_512 = np.array(
    [
        [0.36167656, 0.40387734],
        [0.63696719, 0.40235469],
        [0.50019687, 0.56044219],
        [0.38710391, 0.72160547],
        [0.61507734, 0.72034453],
    ],
    dtype=np.float32,
) * 320.0 + np.array([96.0, 96.0], dtype=np.float32)
_BISENET_FACE_MASK_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 16:
        return 0.0
    a0 = a.astype(np.float64) - float(np.mean(a))
    b0 = b.astype(np.float64) - float(np.mean(b))
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(np.dot(a0, b0) / denom, -1.0, 1.0))


def _radial_fft_slope(patch_y: np.ndarray) -> float:
    """Độ dốc log-power phổ 2D FFT hướng tâm (Durall et al., CVPR 2020)."""
    h, w = patch_y.shape[:2]
    if min(h, w) < 32:
        return 0.0
    g = patch_y.astype(np.float32) - float(np.mean(patch_y))
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g * win))) ** 2 + 1e-8
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = min(cy, cx)
    bins = np.linspace(4.0, max(6.0, rmax - 2.0), 20)
    vals = []
    for i in range(len(bins) - 1):
        mask = (rr >= bins[i]) & (rr < bins[i + 1])
        vals.append(
            float(np.log(float(np.mean(mag[mask])) + 1e-8)) if np.any(mask) else 0.0
        )
    xs = np.linspace(0.0, 1.0, len(vals))
    start = max(0, len(xs) // 3)
    return float(np.polyfit(xs[start:], vals[start:], 1)[0])


def detect_chroma_420(
    bgr: np.ndarray, *, ratio_thresh: float = 0.72
) -> tuple[bool, float]:
    """Kiểm tra subsampling sắc độ 4:2:0 (cả trục ngang LẪN dọc đều suy giảm)."""
    if bgr.shape[0] < 16 or bgr.shape[1] < 16:
        return False, 1.0
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    eh = oh = ev = ov = 0.0
    for ch in (1, 2):
        c = ycc[:, :, ch]
        h2 = (c.shape[0] // 2) * 2
        w2 = (c.shape[1] // 2) * 2
        if w2 >= 6:
            eh += float(np.mean(np.abs(c[:h2, 0:w2:2] - c[:h2, 1:w2:2])))
            oh += float(np.mean(np.abs(c[:h2, 1 : w2 - 1 : 2] - c[:h2, 2:w2:2])))
        if h2 >= 6:
            ev += float(np.mean(np.abs(c[0:h2:2, :w2] - c[1:h2:2, :w2])))
            ov += float(np.mean(np.abs(c[1 : h2 - 1 : 2, :w2] - c[2:h2:2, :w2])))
    ratio_h = float(eh / oh) if oh > 1e-4 else 1.0
    ratio_v = float(ev / ov) if ov > 1e-4 else 1.0
    is_420 = ratio_h < float(ratio_thresh) and ratio_v < float(ratio_thresh)
    return is_420, round(max(ratio_h, ratio_v), 4)


def _chroma_grid_ratio_masked(ycc: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Đo tỷ lệ sai phân chẵn/lẻ Cr/Cb trong ``mask`` (gốc ROI đã căn chẵn)."""
    h, w = mask.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    if h2 < 6 or w2 < 6:
        return 1.0, 1.0
    eh_list: list[float] = []
    oh_list: list[float] = []
    ev_list: list[float] = []
    ov_list: list[float] = []
    mh_e = mask[:h2, 0:w2:2] & mask[:h2, 1:w2:2]
    mh_o = mask[:h2, 1 : w2 - 1 : 2] & mask[:h2, 2:w2:2]
    mv_e = mask[0:h2:2, :w2] & mask[1:h2:2, :w2]
    mv_o = mask[1 : h2 - 1 : 2, :w2] & mask[2:h2:2, :w2]
    for ch in (1, 2):
        c = ycc[:h2, :w2, ch]
        if int(np.count_nonzero(mh_e)) > 20 and int(np.count_nonzero(mh_o)) > 20:
            eh_list.append(
                float(np.mean(np.abs(c[:, 0:w2:2][mh_e] - c[:, 1:w2:2][mh_e])))
            )
            oh_list.append(
                float(np.mean(np.abs(c[:, 1 : w2 - 1 : 2][mh_o] - c[:, 2:w2:2][mh_o])))
            )
        if int(np.count_nonzero(mv_e)) > 20 and int(np.count_nonzero(mv_o)) > 20:
            ev_list.append(
                float(np.mean(np.abs(c[0:h2:2, :][mv_e] - c[1:h2:2, :][mv_e])))
            )
            ov_list.append(
                float(np.mean(np.abs(c[1 : h2 - 1 : 2, :][mv_o] - c[2:h2:2, :][mv_o])))
            )
    rh = (sum(eh_list) / max(sum(oh_list), 1e-4)) if oh_list else 1.0
    rv = (sum(ev_list) / max(sum(ov_list), 1e-4)) if ov_list else 1.0
    return rh, rv


def _block8_grid_ratio(gray_y: np.ndarray, mask: np.ndarray) -> float:
    """Đo tỷ lệ bất liên tục biên khối 8×8 (MJPG/JPEG BAG) bên trong ``mask``."""
    h, w = gray_y.shape
    if h < 16 or w < 16:
        return 1.0
    dx = np.abs(gray_y[:, 1:] - gray_y[:, :-1])
    dy = np.abs(gray_y[1:, :] - gray_y[:-1, :])
    mx = mask[:, 1:] & mask[:, :-1]
    my = mask[1:, :] & mask[:-1, :]
    gx_b = np.zeros_like(mx)
    gx_b[:, 7::8] = True
    gy_b = np.zeros_like(my)
    gy_b[7::8, :] = True
    b_vals = np.concatenate([dx[mx & gx_b], dy[my & gy_b]])
    i_vals = np.concatenate([dx[mx & (~gx_b)], dy[my & (~gy_b)]])
    if b_vals.size < 20 or i_vals.size < 40:
        return 1.0
    return float(np.mean(b_vals) / (np.mean(i_vals) + 1e-4))


def _haar_hh_2d(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Biến đổi sóng con Haar 2D nhanh trên lưới gốc → ``(LL, HH)``."""
    h, w = (img.shape[0] // 2) * 2, (img.shape[1] // 2) * 2
    x = img[:h, :w]
    a = x[0::2, 0::2]
    b = x[0::2, 1::2]
    c = x[1::2, 0::2]
    d = x[1::2, 1::2]
    return 0.5 * (a + b + c + d), 0.5 * (a - b - c + d)


def _analyze_420_resampling_cues(
    gray_y: np.ndarray, sc_mask: np.ndarray, ou_mask: np.ndarray
) -> tuple[float, float]:
    """Trích 2 đặc trưng bền vững với nén 4:2:0 trên kênh độ chói Y (4:4:4):

    1. ``dwt_hh_deficit``: suy hao tỷ lệ năng lượng chéo Haar HH1/HH2 do warpAffine.
    2. ``dct8_zero_deficit``: lệch độ thưa hệ số AC 8×8 DCT giữa vùng ngoài và trong.
    """
    dwt_hh_deficit = 0.0
    if min(gray_y.shape[:2]) >= 16:
        ll1, hh1 = _haar_hh_2d(gray_y)
        ll2, hh2 = _haar_hh_2d(ll1)
        sc2 = (
            cv2.resize(
                sc_mask.astype(np.uint8),
                (ll1.shape[1], ll1.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        ou2 = (
            cv2.resize(
                ou_mask.astype(np.uint8),
                (ll1.shape[1], ll1.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        sc4 = (
            cv2.resize(
                sc_mask.astype(np.uint8),
                (ll2.shape[1], ll2.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        ou4 = (
            cv2.resize(
                ou_mask.astype(np.uint8),
                (ll2.shape[1], ll2.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
        if int(np.count_nonzero(sc4)) >= 20 and int(np.count_nonzero(ou4)) >= 20:
            r_in = float(
                np.mean(np.abs(hh1[sc2])) / (float(np.mean(np.abs(hh2[sc4]))) + 0.05)
            )
            r_out = float(
                np.mean(np.abs(hh1[ou2])) / (float(np.mean(np.abs(hh2[ou4]))) + 0.05)
            )
            dwt_hh_deficit = float(1.0 - r_in / (r_out + 1e-4))

    bh8, bw8 = gray_y.shape[0] // 8, gray_y.shape[1] // 8
    in_z: list[float] = []
    out_z: list[float] = []
    # Select complete 8x8 blocks in bulk. Keep OpenCV's original 2-D DCT
    # and row-major reduction order, including inner-mask precedence.
    def full_blocks(mask: np.ndarray) -> np.ndarray:
        blocks = mask[: bh8 * 8, : bw8 * 8].reshape(bh8, 8, bw8, 8)
        return blocks.all(axis=(1, 3))

    inside = full_blocks(sc_mask)
    outside = full_blocks(ou_mask) & ~inside
    if np.count_nonzero(inside) < 6 or np.count_nonzero(outside) < 6:
        return dwt_hh_deficit, 0.0
    for selected, values in ((inside, in_z), (outside, out_z)):
        for row, col in np.argwhere(selected):
            y, x = int(row) * 8, int(col) * 8
            dct = cv2.dct(gray_y[y : y + 8, x : x + 8] - 128.0)
            values.append(np.count_nonzero(np.abs(dct).ravel()[1:] < 1.5) / 63.0)
    dct8_zero_deficit = float(np.mean(out_z) - np.mean(in_z))
    return dwt_hh_deficit, dct8_zero_deficit


def _semantic_skin_and_ring(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    pts5: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Tách mask da mặt (inner) & vòng ngoài (outer) trên tọa độ pixel ROI gốc."""
    x0, y0, x1, y1 = roi_bounds
    rh, rw = y1 - y0, x1 - x0
    bx, by, bw, bh = bbox

    bisenet_used = False
    try:
        from imageguard.evaluation.neural_swap import (
            bisenet_available,
            predict_bisenet_classes,
            umeyama_similarity,
        )

        if bisenet_available():
            src = np.asarray(pts5, dtype=np.float32).reshape(5, 2)
            try:
                mat = umeyama_similarity(src, _ARC_REF_512)
            except ValueError:
                mat = None
            if mat is not None:
                crop512 = cv2.warpAffine(
                    bgr,
                    mat,
                    (512, 512),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                cls512 = predict_bisenet_classes(crop512)
                inv_roi = cv2.invertAffineTransform(mat)
                inv_roi[0, 2] -= float(x0)
                inv_roi[1, 2] -= float(y0)
                cls = cv2.warpAffine(
                    cls512,
                    inv_roi,
                    (x1 - x0, y1 - y0),
                    flags=cv2.INTER_NEAREST,
                    borderValue=0,
                )
                skin = cls == 1
                face_all = np.isin(cls, _BISENET_FACE_MASK_CLASSES)
                r_dil = max(15, int(max(bw, bh) * 0.14)) | 1
                k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_dil, r_dil))
                k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                skin_core = cv2.erode(skin.astype(np.uint8), k_ero) > 0
                if int(np.count_nonzero(skin_core)) < 200:
                    skin_core = skin
                outer = (
                    (cv2.dilate(face_all.astype(np.uint8), k_dil) > 0)
                    & (~face_all)
                    & (cls != 16)
                )
                bisenet_used = True
    except Exception:  # noqa: BLE001 - BiSeNet tùy chọn; fallback giải phẫu YuNet bên dưới
        bisenet_used = False

    if not bisenet_used:
        skin_core = np.zeros((rh, rw), dtype=bool)
        face_u8 = np.zeros((rh, rw), dtype=np.uint8)
        cx = round((bx + bw * 0.5) - x0)
        cy = round((by + bh * 0.5) - y0)
        cv2.ellipse(
            face_u8,
            (cx, cy),
            (max(8, int(bw * 0.42)), max(8, int(bh * 0.48))),
            0,
            0,
            360,
            255,
            -1,
        )
        face_all = face_u8 > 0
        skin_core = (
            cv2.erode(face_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        )
        r_dil = max(15, int(max(bw, bh) * 0.16)) | 1
        outer = (
            cv2.dilate(
                face_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r_dil, r_dil))
            )
            > 0
        ) & (~face_all)

    # Cắt mép biên ROI 3px để loại hoàn toàn hiệu ứng viền của kernel 5×5 KV.
    valid = np.zeros((rh, rw), dtype=bool)
    if rh > 6 and rw > 6:
        valid[3:-3, 3:-3] = True
    return skin_core & valid, outer & valid, face_all, bisenet_used


def _scale_band(
    cfg: ThresholdSet,
    phys_raw: dict[str, Any],
    value: float,
    lo_key: str,
    hi_key: str,
    default_lo: float | None = None,
    default_hi: float | None = None,
) -> tuple[float, float, float]:
    """Chuẩn hóa tuyến tính ``value`` về ``[0, 1]`` theo dải ngưỡng [lo, hi]."""
    lo = (
        float(cfg.value("deepfake_physics", lo_key))
        if default_lo is None or lo_key in phys_raw
        else default_lo
    )
    raw_hi = (
        float(cfg.value("deepfake_physics", hi_key))
        if default_hi is None or hi_key in phys_raw
        else default_hi
    )
    hi = max(lo + 1e-4, raw_hi)
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0)), lo, hi


def _compute_xray_seam_gap(
    r_red: np.ndarray,
    r_green: np.ndarray,
    r_blue: np.ndarray,
    face_all: np.ndarray,
    flat: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Face X-ray Boundary CFA Jump (biên 15px giải phẫu trong vs ngoài mặt)."""
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    face_u8 = face_all.astype(np.uint8)
    valid_edge = flat.copy()
    if valid_edge.shape[0] > 6 and valid_edge.shape[1] > 6:
        valid_edge[:3, :] = False
        valid_edge[-3:, :] = False
        valid_edge[:, :3] = False
        valid_edge[:, -3:] = False
    b_in = (face_u8 > 0) & (~(cv2.erode(face_u8, k15) > 0)) & valid_edge
    b_out = (cv2.dilate(face_u8, k15) > 0) & (~(face_u8 > 0)) & valid_edge
    xray_seam_gap = 0.0
    if int(np.count_nonzero(b_in)) >= 60 and int(np.count_nonzero(b_out)) >= 60:
        c_bi = 0.5 * (
            _corr(r_red[b_in], r_green[b_in]) + _corr(r_blue[b_in], r_green[b_in])
        )
        c_bo = 0.5 * (
            _corr(r_red[b_out], r_green[b_out]) + _corr(r_blue[b_out], r_green[b_out])
        )
        xray_seam_gap = float(c_bo - c_bi)
    return xray_seam_gap, b_in, b_out


def _compute_fft_slope_delta(bgr: np.ndarray, pts5: np.ndarray) -> float:
    """Chênh lệch độ dốc phổ radial FFT giữa vùng mặt chuẩn hóa và khung nền."""
    from imageguard.evaluation.neural_swap import umeyama_similarity

    try:
        mat_al = umeyama_similarity(
            np.asarray(pts5, dtype=np.float32).reshape(5, 2),
            _ARC_REF_512 * (256.0 / 512.0),
        )
    except ValueError:
        return 0.0
    al_y = cv2.warpAffine(
        cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY),
        mat_al,
        (256, 256),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return _radial_fft_slope(al_y[64:192, 64:192]) - _radial_fft_slope(al_y)


def _score_physics_components(
    cfg: ThresholdSet,
    raw: dict[str, float],
    chroma_420_sub: bool,
    *,
    cfa_untrusted: bool = False,
) -> tuple[dict[str, float], float, Verdict, float]:
    """Hợp nhất điểm thành phần & quyết định Verdict cho một khuôn mặt."""
    phys_raw = cfg.raw.get("deepfake_physics", {})
    s_cfa, _, _ = _scale_band(
        cfg, phys_raw, raw["cfa_kv_gap"], "cfa_gap_low", "cfa_gap_high"
    )
    s_cd, _, cd_hi = _scale_band(
        cfg, phys_raw, raw["cd_srm_ratio"], "cd_ratio_low", "cd_ratio_high"
    )
    s_fft, _, _ = _scale_band(
        cfg, phys_raw, abs(raw["fft_slope_delta"]), "fft_delta_low", "fft_delta_high"
    )
    s_grid, _, _ = _scale_band(
        cfg,
        phys_raw,
        raw["chroma_grid_gap"],
        "grid_gap_low",
        "grid_gap_high",
        0.22,
        0.58,
    )
    s_bag, _, _ = _scale_band(
        cfg, phys_raw, raw["bag8_gap"], "bag_gap_low", "bag_gap_high", 0.085, 0.18
    )
    s_xray, _, _ = _scale_band(
        cfg,
        phys_raw,
        raw["xray_seam_gap"],
        "xray_gap_low",
        "xray_gap_high",
        0.090,
        0.22,
    )
    s_dwt, _, _ = _scale_band(
        cfg, phys_raw, raw["dwt_hh_deficit"], "dwt_def_low", "dwt_def_high", 0.065, 0.18
    )
    s_dct, _, _ = _scale_band(
        cfg,
        phys_raw,
        raw["dct8_zero_deficit"],
        "dct_def_low",
        "dct_def_high",
        0.005,
        0.035,
    )

    fake_thresh = float(cfg.value("deepfake_physics", "fake_thresh"))
    real_thresh = float(cfg.value("deepfake_physics", "real_thresh"))

    cfa_cd_core = 0.55 * s_cfa + 0.45 * s_cd
    cfa_cd_seam = 0.45 * s_cfa + 0.30 * s_cd + 0.25 * max(s_bag, s_xray)
    lattice = 0.76 * s_grid + 0.12 * max(s_cfa, s_bag) + 0.12 * max(s_cd, s_xray)
    sensor_physics = max(cfa_cd_core, cfa_cd_seam, lattice)

    if not chroma_420_sub or sensor_physics >= fake_thresh:
        score = float(np.clip(sensor_physics + 0.10 * s_fft, 0.0, 1.0))
        # Khi CFA không tin cậy (ảnh màn hình/JPEG mạnh), MỌI cue dựa trên tương
        # quan SRM (cfa/cd/xray/bag) đều là nhiễu: đo pilot CoC q70 03/12, xray
        # bật trên 2/8 ảnh THẬT và 0/8 ảnh giả. Chỉ cue lưới sắc độ (grid) được
        # giữ; không cue nào đạt → abstain (không bao giờ SUSPICIOUS từ nhiễu).
        if cfa_untrusted:
            strong_cue = s_grid >= 0.65
        else:
            strong_cue = (
                s_cfa >= 0.45 or s_cd >= 0.45 or s_grid >= 0.65 or s_bag >= 0.60
            )
        if cfa_untrusted and not strong_cue:
            # Hạ trần về vùng xám / không chỉ báo: điểm SRM không còn ý nghĩa.
            score = float(min(score, max(real_thresh + 1e-3, 0.30 * s_grid)))
        verdict = (
            Verdict.SUSPICIOUS_INDICATION
            if score >= fake_thresh and strong_cue
            else (
                Verdict.NO_INDICATION if score <= real_thresh else Verdict.INCONCLUSIVE
            )
        )
    else:
        # Trên media 4:2:0: suy hao sóng con Haar 2 bậc & độ thưa DCT 8×8 kênh luma.
        resamp_420 = max(
            0.76 * s_dwt + 0.24 * max(s_dct, s_fft),
            0.25 * s_cfa + 0.25 * s_cd + 0.50 * s_fft,
        )
        score = float(np.clip(resamp_420, 0.0, 1.0))
        strong_420 = s_dwt >= 0.65 and (s_dct >= 0.35 or s_fft >= 0.35)
        verdict = (
            Verdict.SUSPICIOUS_INDICATION
            if score >= fake_thresh and strong_420
            else (
                Verdict.NO_INDICATION if score <= real_thresh else Verdict.INCONCLUSIVE
            )
        )

    scores = {
        "s_cfa": s_cfa,
        "s_cd": s_cd,
        "s_fft": s_fft,
        "s_grid": s_grid,
        "s_bag": s_bag,
        "s_xray": s_xray,
        "s_dwt": s_dwt,
        "s_dct": s_dct,
    }
    return scores, score, verdict, cd_hi


def _build_local_physics_heatmap(
    r_rg: np.ndarray,
    r_bg: np.ndarray,
    r_y: np.ndarray,
    cd_out: float,
    cd_hi: float,
    face_all: np.ndarray,
    chroma_420_sub: bool,
    scores: dict[str, float],
    b_in: np.ndarray,
    b_out: np.ndarray,
    score: float,
) -> np.ndarray:
    """Tổng hợp heatmap ROI từ Color-Difference SRM, biên X-ray và Haar DWT 4:2:0."""
    box_rg_bg = cv2.boxFilter(r_rg + r_bg, -1, (15, 15), normalize=True)
    box_y = cv2.boxFilter(r_y, -1, (15, 15), normalize=True)
    local_cd = (box_rg_bg / (2.0 * box_y + 0.20)) / max(cd_out, 0.25) - 1.0
    cd_excess = np.clip(local_cd / max(cd_hi - 1.0, 0.35), 0.0, 1.0) * face_all.astype(
        np.float32
    )
    if chroma_420_sub and scores["s_dwt"] > 0.0:
        cd_excess = np.maximum(
            cd_excess, face_all.astype(np.float32) * (0.45 * scores["s_dwt"])
        )
    seam_ring = ((b_in | b_out).astype(np.float32)) * (
        0.35 * scores["s_xray"] + 0.25 * scores["s_cfa"]
    )
    hm_raw = np.clip(
        (0.65 * cd_excess + seam_ring) * float(max(score, 0.15)), 0.0, 1.0
    ).astype(np.float32)
    return np.clip(cv2.GaussianBlur(hm_raw, (0, 0), 5.0), 0.0, 1.0).astype(np.float32)


def analyze_face_physics_native(
    bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    pts5: np.ndarray,
    cfg: ThresholdSet,
) -> dict[str, Any] | None:
    """Đo các tín hiệu vật lý cảm biến & phổ trên MỘT khuôn mặt trong khung gốc."""
    h_img, w_img = bgr.shape[:2]
    bx, by, bw, bh = bbox
    pad = max(32, int(max(bw, bh) * 0.45))
    # Căn gốc ROI chia hết cho 8 (đồng thời chia hết cho 2) giữ pha 8×8 DCT & 2×2 Cr/Cb.
    x0, y0 = max(0, bx - pad) & ~7, max(0, by - pad) & ~7
    x1, y1 = min(w_img, bx + bw + pad), min(h_img, by + bh + pad)
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None

    skin_core, outer, face_all, bisenet_used = _semantic_skin_and_ring(
        bgr, bbox, pts5, (x0, y0, x1, y1)
    )
    if int(np.count_nonzero(skin_core)) < 150 or int(np.count_nonzero(outer)) < 150:
        return None

    roi_bgr = bgr[y0:y1, x0:x1]
    b_ch = roi_bgr[:, :, 0].astype(np.float32)
    g_ch = roi_bgr[:, :, 1].astype(np.float32)
    r_ch = roi_bgr[:, :, 2].astype(np.float32)
    y_luma = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch

    # Loại trừ biên cạnh sắc (tóc/nền/kính) khỏi phép đo Bayer CFA & Color-Difference.
    gx = cv2.Sobel(y_luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(y_luma, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    flat = gmag <= max(18.0, float(np.percentile(gmag, 75)))
    sc_flat = (
        skin_core & flat
        if int(np.count_nonzero(skin_core & flat)) >= 120
        else skin_core
    )
    ou_flat = outer & flat if int(np.count_nonzero(outer & flat)) >= 120 else outer

    r_b = cv2.filter2D(b_ch, -1, _K_KV)
    r_g = cv2.filter2D(g_ch, -1, _K_KV)
    r_r = cv2.filter2D(r_ch, -1, _K_KV)
    cfa_kv_in = 0.5 * (
        _corr(r_r[sc_flat], r_g[sc_flat]) + _corr(r_b[sc_flat], r_g[sc_flat])
    )
    cfa_kv_out = 0.5 * (
        _corr(r_r[ou_flat], r_g[ou_flat]) + _corr(r_b[ou_flat], r_g[ou_flat])
    )
    cfa_kv_gap = cfa_kv_out - cfa_kv_in

    r_rg = np.abs(cv2.filter2D(r_ch - g_ch, -1, _K_KV))
    r_bg = np.abs(cv2.filter2D(b_ch - g_ch, -1, _K_KV))
    r_y = np.abs(cv2.filter2D(y_luma, -1, _K_KV))
    cd_in = float(
        (np.mean(r_rg[sc_flat]) + np.mean(r_bg[sc_flat]))
        / (2.0 * float(np.mean(r_y[sc_flat])) + 1e-4)
    )
    cd_out = float(
        (np.mean(r_rg[ou_flat]) + np.mean(r_bg[ou_flat]))
        / (2.0 * float(np.mean(r_y[ou_flat])) + 1e-4)
    )
    cd_srm_ratio = cd_in / (cd_out + 1e-4)

    bag8_gap = float(
        _block8_grid_ratio(y_luma, ou_flat) - _block8_grid_ratio(y_luma, sc_flat)
    )
    dwt_hh_deficit, dct8_zero_deficit = _analyze_420_resampling_cues(
        y_luma, sc_flat, ou_flat
    )
    xray_seam_gap, b_in, b_out = _compute_xray_seam_gap(r_r, r_g, r_b, face_all, flat)
    fft_slope_delta = _compute_fft_slope_delta(bgr, pts5)

    c420_thresh = float(cfg.value("deepfake_physics", "chroma_420_ratio_thresh"))
    chroma_420_sub, chroma_420_ratio = detect_chroma_420(
        roi_bgr, ratio_thresh=c420_thresh
    )
    # Guard "CFA không tin cậy": ảnh qua màn hình / JPEG mạnh làm ratio chẵn/lẻ
    # sắc độ giảm xuống 0,6–0,85 (đo pilot CoC 03/12) mà vẫn lọt ngưỡng 4:2:0
    # chặt (0,55) → cfa_kv_gap nhiễu, có ảnh THẬT lên 0,241 và bị báo nhầm.
    # Dưới cfa_trust_ratio, cfa/cd KHÔNG được tự quyết SUSPICIOUS; cần cue khác
    # (grid/bag/xray) đồng ý. Camera lossless ratio >= 1,0 nên không bị ảnh hưởng.
    phys_raw_all = cfg.raw.get("deepfake_physics", {})
    cfa_trust_ratio = (
        float(cfg.value("deepfake_physics", "cfa_trust_ratio"))
        if "cfa_trust_ratio" in phys_raw_all
        else 0.90
    )
    cfa_untrusted = chroma_420_ratio < cfa_trust_ratio
    ycc_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    in_h, in_v = _chroma_grid_ratio_masked(ycc_roi, skin_core)
    out_h, out_v = _chroma_grid_ratio_masked(ycc_roi, outer)
    chroma_grid_gap = float(max(in_h - out_h, in_v - out_v))

    raw_metrics = {
        "cfa_kv_gap": cfa_kv_gap,
        "cd_srm_ratio": cd_srm_ratio,
        "fft_slope_delta": fft_slope_delta,
        "chroma_grid_gap": chroma_grid_gap,
        "bag8_gap": bag8_gap,
        "xray_seam_gap": xray_seam_gap,
        "dwt_hh_deficit": dwt_hh_deficit,
        "dct8_zero_deficit": dct8_zero_deficit,
    }
    scores, score, verdict, cd_hi = _score_physics_components(
        cfg, raw_metrics, chroma_420_sub, cfa_untrusted=cfa_untrusted
    )
    heatmap_local = _build_local_physics_heatmap(
        r_rg,
        r_bg,
        r_y,
        cd_out,
        cd_hi,
        face_all,
        chroma_420_sub,
        scores,
        b_in,
        b_out,
        score,
    )
    sensor_intact = bool(not chroma_420_sub and score <= 0.10)

    return {
        "score": round(score, 4),
        "verdict": verdict,
        "cfa_kv_in": round(cfa_kv_in, 4),
        "cfa_kv_out": round(cfa_kv_out, 4),
        "cfa_kv_gap": round(cfa_kv_gap, 4),
        "cd_in": round(cd_in, 4),
        "cd_out": round(cd_out, 4),
        "cd_srm_ratio": round(cd_srm_ratio, 4),
        "bag8_gap": round(bag8_gap, 4),
        "xray_seam_gap": round(xray_seam_gap, 4),
        "dwt_hh_deficit": round(dwt_hh_deficit, 4),
        "dct8_zero_deficit": round(dct8_zero_deficit, 4),
        "fft_slope_delta": round(fft_slope_delta, 4),
        "chroma_grid_gap": round(chroma_grid_gap, 4),
        "chroma_420_detected": chroma_420_sub,
        "chroma_420_ratio": chroma_420_ratio,
        "cfa_untrusted": bool(cfa_untrusted),
        "bisenet_used": bisenet_used,
        "sensor_intact": sensor_intact,
        **{k: round(v, 4) for k, v in scores.items()},
        "roi_bounds": (x0, y0, x1, y1),
        "face_mask_local": face_all,
        "heatmap_local": heatmap_local,
        "face_bbox": bbox,
    }


def _merge_face_overlays(
    shape_hw: tuple[int, int],
    evaluated: list[dict[str, Any]],
    verdict: Verdict,
    score: float = 0.0,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Ghép mask & heatmap cục bộ từ các khuôn mặt nghi vấn lên tọa độ ảnh gốc."""
    _ = score
    if verdict is not Verdict.SUSPICIOUS_INDICATION:
        return None, None
    suspicious = [
        item for item in evaluated if item["verdict"] is Verdict.SUSPICIOUS_INDICATION
    ]
    if not suspicious:
        return None, None
    mask = np.zeros(shape_hw, dtype=np.uint8)
    heatmap = np.zeros(shape_hw, dtype=np.float32)
    for item in suspicious:
        ix0, iy0, ix1, iy1 = item["roi_bounds"]
        mask[iy0:iy1, ix0:ix1][item["face_mask_local"]] = 255
        hm_loc = item.get("heatmap_local")
        if hm_loc is not None:
            heatmap[iy0:iy1, ix0:ix1] = np.maximum(
                heatmap[iy0:iy1, ix0:ix1], hm_loc
            )
    return mask, heatmap


class DeepfakePhysics:
    """Method registry entry — spec ``deepfake_physics``."""

    name = "deepfake_physics"

    _BASE_LIMITATIONS = (
        (
            "phân tích vật lý cảm biến Bayer CFA + Color-Difference KV SRM + 2D FFT "
            "trên pixel gốc chưa warp"
        ),
        (
            "nén mất dữ liệu 4:2:0 (MP4/JPEG gắt) làm suy giảm dấu vết CFA; "
            "ưu tiên ảnh lossless/FFV1"
        ),
        (
            "SUSPICIOUS_INDICATION là dấu hiệu bất liên tục vật lý cần đối chiếu — "
            "không phải kết luận tuyệt đối"
        ),
    )

    def _preflight_failure(
        self,
        doc: ImageDocument,
        cancel: threading.Event | None,
        t0: float,
        lim: list[str],
        evidence: dict[str, Any],
    ) -> AlgorithmResult | None:
        if doc.capture_layout != "single":
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                [
                    (
                        "deepfake_physics chỉ chạy trực tiếp trên ảnh đơn; "
                        "dùng deepfake_multicam cho ảnh 2 camera"
                    ),
                    *lim,
                ],
                {**evidence, "unavailable_reason": "unsupported_capture_layout"},
            )
        if doc.array.ndim != 3 or doc.array.shape[2] < 3:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                [
                    (
                        "cần ảnh màu RGB/BGR 3 kênh để phân tích tương quan chéo kênh "
                        "Bayer CFA"
                    ),
                    *lim,
                ],
                {**evidence, "unavailable_reason": "grayscale_unsupported"},
            )
        if cancelled(cancel):
            return self._done(
                Verdict.INCONCLUSIVE,
                None,
                t0,
                ["cancelled", *lim],
                {**evidence, "unavailable_reason": "cancelled"},
            )
        yunet_err = yunet_integrity_error()
        if yunet_err is not None:
            verdict = (
                Verdict.NOT_APPLICABLE if yunet_err == "missing" else Verdict.ERROR
            )
            return self._done(
                verdict,
                None,
                t0,
                [f"YuNet chưa sẵn sàng ({yunet_err})", *lim],
                {**evidence, "unavailable_reason": f"yunet_{yunet_err}"},
            )
        return None

    def analyze(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None = None,
    ) -> AlgorithmResult:
        t0 = time.perf_counter()
        lim = list(self._BASE_LIMITATIONS)
        evidence: dict[str, Any] = {"variant": "native_bisenet_cfa_srm_fft_v2"}
        early = self._preflight_failure(doc, cancel, t0, lim, evidence)
        if early is not None:
            return early

        detect_max = int(cfg.value("deepfake_physics", "detect_max_side"))
        max_faces = int(cfg.value("deepfake_physics", "max_faces"))
        faces = detect_faces_details(
            doc.array, detect_max_side=detect_max, max_faces=max_faces, upscale_retry=True
        )
        if not faces:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                [
                    (
                        "không phát hiện khuôn mặt đủ lớn — detector vật lý chỉ áp "
                        "dụng khi có mặt người"
                    ),
                    *lim,
                ],
                {**evidence, "face_detected": False},
            )

        evaluated: list[dict[str, Any]] = []
        for idx, (bbox, _conf, pts5) in enumerate(faces):
            if idx > 0 and cancelled(cancel):
                return self._done(
                    Verdict.INCONCLUSIVE,
                    None,
                    t0,
                    ["cancelled", *lim],
                    {**evidence, "unavailable_reason": "cancelled"},
                )
            res = analyze_face_physics_native(doc.array, bbox, pts5, cfg)
            if res is not None:
                res["face_index"] = idx
                evaluated.append(res)

        if not evaluated:
            return self._done(
                Verdict.INCONCLUSIVE,
                None,
                t0,
                [
                    "vùng mặt hoặc vòng da tham chiếu quá nhỏ để đo CFA/SRM tin cậy",
                    *lim,
                ],
                {
                    **evidence,
                    "face_detected": True,
                    "unavailable_reason": "roi_too_small",
                },
            )

        best = max(evaluated, key=lambda r: float(r["score"]))
        verdict = best["verdict"]
        score = float(best["score"])
        rx0, ry0, rx1, ry1 = best["roi_bounds"]
        mask, heatmap = _merge_face_overlays(
            doc.array.shape[:2], evaluated, verdict, score
        )

        if best["chroma_420_detected"]:
            lim.insert(
                0,
                f"phát hiện nén subsampling 4:2:0 (tỷ lệ chẵn/lẻ "
                f"CrCb={best['chroma_420_ratio']:.2f}) — dấu vết CFA bị suy giảm, "
                "giữ verdict thận trọng",
            )
        elif verdict is Verdict.SUSPICIOUS_INDICATION:
            lim.insert(
                0,
                f"đứt gãy tương quan Bayer CFA (gap={best['cfa_kv_gap']:.3f}) & "
                f"Color-Difference SRM ({best['cd_srm_ratio']:.2f}×) bên trong vùng "
                "mặt ghép",
            )

        evidence.update(
            {
                "face_detected": True,
                "faces_evaluated": len(evaluated),
                "per_face_scores": [
                    {
                        "face_index": int(face.get("face_index", i)),
                        "roi_rect": [int(v) for v in face["face_bbox"]],
                        "score": float(face["score"]),
                        "verdict": face["verdict"].value,
                    }
                    for i, face in enumerate(evaluated)
                ],
                "roi_rect": [int(v) for v in best["face_bbox"]],
                "bisenet_used": best["bisenet_used"],
                "cfa_kv_in": best["cfa_kv_in"],
                "cfa_kv_out": best["cfa_kv_out"],
                "cfa_kv_gap": best["cfa_kv_gap"],
                "cd_in": best["cd_in"],
                "cd_out": best["cd_out"],
                "cd_srm_ratio": best["cd_srm_ratio"],
                "bag8_gap": best["bag8_gap"],
                "xray_seam_gap": best["xray_seam_gap"],
                "dwt_hh_deficit": best["dwt_hh_deficit"],
                "dct8_zero_deficit": best["dct8_zero_deficit"],
                "fft_slope_delta": best["fft_slope_delta"],
                "chroma_grid_gap": best["chroma_grid_gap"],
                "chroma_420_detected": best["chroma_420_detected"],
                "chroma_420_ratio": best["chroma_420_ratio"],
                "cfa_untrusted": bool(best.get("cfa_untrusted", False)),
                "sensor_intact": best["sensor_intact"],
                "components": {
                    k: best[k]
                    for k in (
                        "s_cfa",
                        "s_cd",
                        "s_fft",
                        "s_grid",
                        "s_bag",
                        "s_xray",
                        "s_dwt",
                        "s_dct",
                    )
                },
                "roi_window": [rx0, ry0, rx1, ry1],
            }
        )
        return self._done(
            verdict,
            score,
            t0,
            lim,
            evidence,
            mask=mask,
            heatmap=heatmap,
            params_hash=cfg.snapshot_hash(),
        )

    def _done(
        self,
        verdict: Verdict,
        score: float | None,
        t0: float,
        limitations: list[str],
        evidence: dict[str, Any] | None = None,
        mask: np.ndarray | None = None,
        heatmap: np.ndarray | None = None,
        params_hash: str = "",
    ) -> AlgorithmResult:
        return AlgorithmResult(
            method=MethodName.DEEPFAKE_PHYSICS,
            verdict=verdict,
            score=score,
            score_definition=SCORE_DEF,
            mask=mask,
            heatmap=heatmap,
            evidence=evidence or {},
            limitations=limitations,
            params_hash=params_hash,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
