"""AI-generated image cues — dấu hiệu ảnh tổng hợp full-image (heuristic).

``aigen_cues`` sàng lọc dấu hiệu **ảnh sinh bởi AI** (GAN / diffusion) trên
TOÀN ảnh, khác ``deepfake_cues`` (chỉ đo vùng mặt bị ghép/thay). Ba trụ cột
Xử lý ảnh số thuần NumPy + OpenCV, không thêm model:

1. **Đỉnh phổ lưới upsampling** — ảnh tổng hợp đi qua khối upsampling
   (transposed-conv / pixel-shuffle) để về độ phân giải đầu ra; khối này để
   lại đỉnh tuần hoàn trong phổ FFT azimuthal. Đo bằng: phổ log theo bán kính,
   baseline median-filter địa phương, đếm đỉnh local-max vượt ``peak_z`` σ.
   Nghiên cứu nền tảng: Frank et al. 2020 (GaN fingerprints), Durall &
   Keuper 2020 ("CNN-generated images are surprisingly easy to spot").
2. **Dốc phổ cao tần** — ảnh camera thật có năng lượng giảm dốc theo tần số;
   nhiều ảnh tổng hợp giữ phổ "phẳng" hơn hoặc gắt bất thường ở dải cao.
   Đo slope hồi quy log-spectrum trên dải bán kính ≥ ``hf_band``.
3. **Nhiễu dư đồng nhất** — ảnh camera thật mang nhiễu cảm biến (PRNU) thay đổi
   theo không gian; ảnh tổng hợp thường có phần dư (residual) rất phẳng và
   đồng nhất. Đo σ residual theo block + hệ số biến thiên (CoV).

Contract bắt buộc: thuộc ``AUX_METHODS`` — chỉ trả ``INCONCLUSIVE``,
``NO_INDICATION`` hoặc ``NOT_APPLICABLE``; KHÔNG BAO GIỜ trả
``SUSPICIOUS_INDICATION``. Mọi cue đều có nguồn nhầm có thật (JPEG nén mạnh
làm σ residual thấp; ảnh chụp lại màn hình có phổ phẳng) nên verdict tối đa
là "có dấu hiệu cần đối chiếu thêm", quyết định bỏ cho reviewer.

Ảnh có mặt người vẫn được đo trên toàn ảnh — method không cần ROI mặt.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.core.preprocess import aux_limitation
from imageguard.forensics.base import cancelled

SCORE_DEF = (
    "aigen_index = tỷ lệ cue bật trong 3 trụ cột (đỉnh phổ lưới, dốc phổ "
    "cao tần, nhiễu dư đồng nhất) — chỉ số chưa hiệu chuẩn, KHÔNG phải "
    "xác suất ảnh sinh AI"
)


def _downscale_even(gray: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Downscale đều giữ tỉ lệ; cạnh dài nhất ≤ ``max_side``.

    Trả ``(gray_scaled, scale)`` với ``scale = side_scaled / side_gốc``.
    """
    h, w = gray.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return gray, 1.0
    factor = max_side / float(side)
    nw, nh = max(1, round(w * factor)), max(1, round(h * factor))
    scaled = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    return scaled, factor


def _ring_stats(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Thống kê phổ FFT theo vành bán kính chuẩn hoá [0,1].

    Trả ``(median_profile, top_profile, freqs)``:
    - ``median_profile`` — log-magnitude MEDIAN mỗi vành (mức nền bền vững);
    - ``top_profile`` — mean của top 0,5% lớn nhất mỗi vành (đỉnh nổi bật);
    - ``freqs`` — tâm bán kính chuẩn hoá của mỗi bin.

    Đỉnh lưới upsampling chỉ chiếm tỉ lệ nhỏ pixel của vành nên bị loãng
    nếu lấy mean cả vành; cặp median/top tách "nền phổ" khỏi "đỉnh phổ".
    Cửa sổ Hann 2D chống leakage biên.
    """
    h, w = gray.shape[:2]
    centered = gray.astype(np.float32) - float(gray.mean())
    win = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(centered * win)))

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    # Bán kính chuẩn hoá: 1.0 = góc xa nhất của phổ.
    norm_r = np.sqrt(((yy - cy) / max(cy, 1)) ** 2 + ((xx - cx) / max(cx, 1)) ** 2)
    nbins = max(cy, cx)
    if nbins < 4:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    bin_idx = np.clip((norm_r * nbins).astype(np.int64), 0, nbins - 1).ravel()
    log_mag = np.log1p(mag).ravel()

    order = np.argsort(bin_idx, kind="stable")
    sorted_bins = bin_idx[order]
    sorted_vals = log_mag[order]
    starts = np.searchsorted(sorted_bins, np.arange(nbins))
    ends = np.searchsorted(sorted_bins, np.arange(1, nbins + 1))

    med = np.zeros(nbins, dtype=np.float64)
    top = np.zeros(nbins, dtype=np.float64)
    for b in range(nbins):
        seg = sorted_vals[starts[b]:ends[b]]
        if seg.size == 0:
            continue
        med[b] = float(np.median(seg))
        k = max(1, int(np.ceil(0.005 * seg.size)))
        top[b] = float(np.partition(seg, -k)[-k:].mean())
    freqs = np.arange(nbins, dtype=np.float64) / float(nbins)
    return med, top, freqs


def _count_spectral_peaks(
    top_profile: np.ndarray, freqs: np.ndarray,
    peak_z: float, half_window: int, min_freq: float,
) -> tuple[int, list[float]]:
    """Đếm đỉnh lưới trên profile top-minus-median vượt baseline ``peak_z`` σ.

    Baseline = median filter cửa sổ ``2*half_window+1`` chạy trên hiệu
    top−median (tự hiện thực — không phụ thuộc scipy); σ local = 1.4826·MAD
    phần dư trong cùng cửa sổ. Đỉnh phải là local-max ±2 bin để tránh đếm
    trùng một vành rộng; đỉnh gần nhau ≤ 2 bin gộp làm một.
    """
    n = len(top_profile)
    if n < 5:
        return 0, []
    win = 2 * half_window + 1
    padded = np.pad(top_profile, win, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, win)
    baseline = np.median(windows, axis=1)
    resid = windows - baseline[:, None]
    mad = np.median(np.abs(resid), axis=1)
    sigma = np.maximum(1.4826 * mad, 1e-3)
    z = (top_profile - baseline[:n]) / sigma[:n]

    freq_mask = freqs[:n] >= min_freq
    peak_bins: list[int] = []
    for i in range(2, n - 2):
        if not freq_mask[i]:
            continue
        if z[i] >= peak_z and top_profile[i] >= max(top_profile[i - 2:i + 3]):
            if peak_bins and i - peak_bins[-1] <= 2:
                continue  # gộp đỉnh liền kề của cùng một vành
            peak_bins.append(i)
    return len(peak_bins), [round(float(freqs[i]), 4) for i in peak_bins]


def _hf_slope(
    median_profile: np.ndarray, freqs: np.ndarray, hf_band: float
) -> float:
    """Slope hồi quy tuyến tính log-spectrum (median) trên dải bán kính ≥ ``hf_band``.

    Ảnh thật: slope âm sâu (năng lượng rơi nhanh). Ảnh tổng hợp: phổ phẳng
    hơn (slope ≈ 0) hoặc bất thường. Trả NaN khi dải không đủ điểm đo.
    """
    mask = freqs >= hf_band
    xs = freqs[mask]
    ys = median_profile[mask]
    if len(xs) < 3 or float(np.ptp(xs)) == 0.0:
        return float("nan")
    xs_c = xs - xs.mean()
    denom = float(np.sum(xs_c * xs_c))
    if denom <= 0:
        return float("nan")
    return float(np.sum(xs_c * (ys - ys.mean())) / denom)


def _residual_stats(
    gray: np.ndarray, block: int
) -> tuple[float, float, int]:
    """σ residual (gray − median blur) theo block → (σ_tb, CoV, n_blocks).

    Ảnh camera thật: nhiễu PRNU biến thiên theo vùng → CoV cao hơn.
    Ảnh tổng hợp: residual đồng nhất → σ thấp + CoV rất nhỏ.
    """
    residual = gray.astype(np.float32) - cv2.medianBlur(gray, 5).astype(np.float32)
    h, w = residual.shape
    if h < block or w < block:
        return 0.0, 0.0, 0
    nby, nbx = h // block, w // block
    trimmed = residual[: nby * block, : nbx * block]
    blocks = trimmed.reshape(nby, block, nbx, block).std(axis=(1, 3))
    sigma_mean = float(blocks.mean())
    sigma_cv = float(blocks.std() / max(blocks.mean(), 1e-6))
    return sigma_mean, sigma_cv, int(blocks.size)


class AigenCues:
    """Cue dấu hiệu ảnh sinh bởi AI — AUX, không bao giờ SUSPICIOUS."""

    name = MethodName.AIGEN_CUES.value

    def analyze(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None = None,
    ) -> AlgorithmResult:
        """Chạy 3 trụ cột cue; verdict tối đa INCONCLUSIVE (contract AUX)."""
        t0 = time.perf_counter()
        lim = [
            "cue ảnh-sinh-AI là tín hiệu khám phá — không kết luận ảnh giả",
            "JPEG nén mạnh/chụp lại màn hình có thể bật nhầm cue nhiễu & phổ",
            ("ảnh sạch CHƯA qua nén có noise floor kéo phẳng phổ cao tần — "
             "có thể bật nhầm cue dốc phổ (ảnh camera thật thường đã qua nén JPEG)"),
            "chuỗi AI mới liên tục thay đổi đặc trưng phổ — cue cũ dễ lỗi thời",
        ]
        min_side = int(cfg.value("aigen_cues", "min_side"))
        spec_max_side = int(cfg.value("aigen_cues", "spec_max_side"))
        peak_z = float(cfg.value("aigen_cues", "peak_z"))
        half_window = int(cfg.value("aigen_cues", "peak_window"))
        min_peaks = int(cfg.value("aigen_cues", "min_peaks"))
        peak_min_freq = float(cfg.value("aigen_cues", "peak_min_freq"))
        hf_band = float(cfg.value("aigen_cues", "hf_band"))
        slope_low = float(cfg.value("aigen_cues", "slope_low"))
        slope_high = float(cfg.value("aigen_cues", "slope_high"))
        resid_block = int(cfg.value("aigen_cues", "resid_block"))
        resid_sigma_floor = float(cfg.value("aigen_cues", "resid_sigma_floor"))
        resid_cov = float(cfg.value("aigen_cues", "resid_cov"))
        support_flags = int(cfg.value("aigen_cues", "support_flags"))

        if min(doc.width, doc.height) < min_side:
            return self._done(
                Verdict.NOT_APPLICABLE, None, t0, lim + [
                    (f"cạnh ảnh {min(doc.width, doc.height)}px < min_side={min_side}px "
                     "— không đủ kích thước để đo phổ/nhiễu đáng tin")
                ],
                evidence={"reason": "too_small",
                          "min_side": min(doc.width, doc.height)},
                params_hash=cfg.snapshot_hash(),
            )

        gray = cv2.cvtColor(doc.array, cv2.COLOR_BGR2GRAY)
        # Phẳng tuyệt đối: phổ không có AC để đo — không đo được gì.
        if float(np.ptp(gray)) == 0.0:
            return self._done(
                Verdict.NOT_APPLICABLE, None, t0, lim + [
                    "ảnh phẳng tuyệt đối — không có phổ AC để đo cue"
                ],
                evidence={"reason": "flat_image"},
                params_hash=cfg.snapshot_hash(),
            )

        work, scale = _downscale_even(gray, spec_max_side)
        if scale < 1.0:
            aux_lim = aux_limitation(scale)
            if aux_lim:
                lim.append(aux_lim)

        if cancelled(cancel):
            return self._done(
                Verdict.INCONCLUSIVE, None, t0, ["cancelled"] + lim,
                params_hash=cfg.snapshot_hash(),
            )

        # --- Cue 1: đỉnh phổ lưới upsampling ---
        med_profile, top_profile, freqs = _ring_stats(work)
        contrast_profile = top_profile - med_profile
        n_peaks, peak_freqs = _count_spectral_peaks(
            contrast_profile, freqs, peak_z, half_window, peak_min_freq,
        )
        spectral_flag = n_peaks >= min_peaks

        if cancelled(cancel):
            return self._done(
                Verdict.INCONCLUSIVE, None, t0, ["cancelled"] + lim,
                params_hash=cfg.snapshot_hash(),
            )

        # --- Cue 2: dốc phổ cao tần ---
        slope = _hf_slope(med_profile, freqs, hf_band)
        slope_flag = bool(np.isfinite(slope)) and not (slope_low <= slope <= slope_high)

        # --- Cue 3: nhiễu dư đồng nhất ---
        resid_block_s = max(4, round(resid_block * scale))
        sigma_mean, sigma_cv, n_blocks = _residual_stats(work, resid_block_s)
        # Ảnh nhỏ ít block thì CoV không ổn định — cần tối thiểu 16 block.
        resid_flag = bool(
            n_blocks >= 16
            and (sigma_mean < resid_sigma_floor or sigma_cv < resid_cov)
        )

        flags = {
            "spectral_grid_peaks": spectral_flag,
            "hf_spectrum_slope": slope_flag,
            "residual_uniform": resid_flag,
        }
        n_flags = int(sum(flags.values()))
        index = round(n_flags / 3.0, 4)

        ev = {
            "spectral_peaks": n_peaks,
            "spectral_peak_freqs": peak_freqs[:8],
            "hf_spectrum_slope": None if not np.isfinite(slope) else round(slope, 4),
            "residual_sigma_mean": round(sigma_mean, 4),
            "residual_sigma_cov": round(sigma_cv, 4),
            "residual_blocks": n_blocks,
            "flags": flags,
            "scale": round(scale, 4),
            "cue_thresholds": {
                "min_peaks": min_peaks, "peak_z": peak_z,
                "slope_range": [slope_low, slope_high],
                "resid_sigma_floor": resid_sigma_floor, "resid_cov": resid_cov,
                "support_flags": support_flags,
            },
        }

        if n_flags >= support_flags:
            flagged = [k for k, v in flags.items() if v]
            lim.append(
                f"{len(flagged)}/{3} cue bật ({', '.join(flagged)}) — dấu hiệu "
                "khớp ảnh tổng hợp nhưng cũng gặp ở ảnh nén/chụp lại màn hình; "
                "cần đối chiếu thêm trước khi kết luận"
            )
            return self._done(
                Verdict.INCONCLUSIVE, index, t0, lim,
                evidence=ev, params_hash=cfg.snapshot_hash(),
            )

        lim.append(
            f"{n_flags}/3 cue bật — chưa thấy dấu hiệu phổ/nhiễu đặc trưng ảnh "
            "tổng hợp; không chứng minh ảnh là ảnh thật chụp camera"
        )
        return self._done(
            Verdict.NO_INDICATION, index, t0, lim,
            evidence=ev, params_hash=cfg.snapshot_hash(),
        )

    def _done(
        self, verdict: Verdict, score: float | None, t0: float,
        limitations: list[str], evidence: dict | None = None,
        params_hash: str = "",
    ) -> AlgorithmResult:
        return AlgorithmResult(
            method=MethodName.AIGEN_CUES,
            verdict=verdict,
            score=score,
            score_definition=SCORE_DEF if score is not None else "",
            evidence=evidence or {},
            limitations=limitations,
            params_hash=params_hash,
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
