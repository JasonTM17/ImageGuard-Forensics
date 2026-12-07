"""Định vị cắt ghép (Splicing) & chỉnh sửa ảnh tổng quát mức pixel — **TruFor** (CVPR 2023).

Kiến trúc: **TruFor** (Guillaro et al., CVPR 2023 — *TruFor: Leveraging All-Round
Forgery Traces for Image Manipulation Detection and Localization*, GRIP-UNINA),
kết hợp hai luồng RGB + Noiseprint++ (DnCNN 17 lớp) qua bộ mã hóa **CMX
SegFormer-B2**, đầu giải mã **MLPDecoder** và tầng **Weighted Statistics Pooling**
(``confpool``) xuất đồng thời:
- ``tamper_prob``: bản đồ chỉ số bất thường mức pixel ``(H, W)`` trong ``[0, 1]``.
- ``confidence_map``: bản đồ độ tin cậy pixel ``(H, W)``.
- ``det_score``: điểm bất thường mức ảnh ``[0, 1]`` (chỉ số chưa hiệu chuẩn xác suất).

Kiểm chứng thực nghiệm (ADR-050 — ONNX FP16 I/O float32, SHA-256 pinned):
- Ảnh thật đa nguồn (20 CoMoFoD gốc + 4 webcam thật): ``max = 0,5996``,
  ``0/24 (0,00%)`` báo nhầm tại ngưỡng vận hành ``fake_thresh = 0,65``.
- Cắt ghép liên ảnh khác nguồn kèm nén lại JPEG Q85 (20 cặp): **Image AUC = 1,0000**
  (95% CI ``[1,0000, 1,0000]``), **20/20 (100,0%)** bắt đúng, định vị mức pixel
  đạt **Mean Pixel F1 = 0,9910**.
- Giới hạn đã đo và ghi nhận trung thực: với Copy-Move cùng ảnh (cùng cảm biến,
  cùng Noiseprint++) nên phối hợp ``copy_move_keypoint`` / ``copy_move_block``;
  với xóa vật thể AI nội suy ``LaMa`` cùng ảnh, cần phối hợp ``noise_local``.

Model chạy hoàn toàn offline qua ``ort_runtime`` (CUDA / DirectML / TensorRT / CPU),
bản quyền phi thương mại học thuật GRIP-UNINA; thiếu file trả ``NOT_APPLICABLE``.
"""

from __future__ import annotations

import math
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.core.paths import model_root
from imageguard.forensics.base import cancelled
from imageguard.forensics.ml.face_detect import cached_sha256_file, sha256_file
from imageguard.forensics.ml.ort_runtime import create_onnx_session

MODEL_PATH = model_root() / "models" / "splicing_trufor.onnx"
MODEL_BYTES = 138_940_233
MODEL_SHA256 = "47b7eeb809a0d450a6debd2319f2d107160951ec3837ad9a8a7164615b31e9c1"

SCORE_DEF = (
    "det_score = sigmoid(det_logit) của TruFor (CVPR 2023, CMX SegFormer-B2 + "
    "Noiseprint++) kèm bản đồ xác suất mức pixel — chỉ số chưa hiệu chuẩn xác suất"
)
INSTALL_HINT = (
    "chưa cài model TruFor — đặt tệp ONNX FP16 đã pin vào "
    "models/splicing_trufor.onnx (xem ADR-050 / docs/third-party-models.md)"
)

# Bộ kích thước cố định chia hết cho 32 theo tỉ lệ khung hình (vuông / ngang / dọc)
# giúp bảo toàn pixel nguyên bản qua padding reflect khi ảnh <= bucket và tránh
# biên dịch JIT lặp lại trên GPU CUDA khi đổi độ phân giải liên tục.
_BUCKETS = ((512, 512), (384, 512), (512, 384))


def model_integrity_error() -> str | None:
    """None nếu model TruFor hợp lệ; ``missing`` | ``size-mismatch`` | ``sha256-mismatch``."""
    path = Path(MODEL_PATH)
    if not path.is_file():
        return "missing"
    if path.stat().st_size != MODEL_BYTES:
        return "size-mismatch"
    if cached_sha256_file(path, hash_fn=sha256_file) != MODEL_SHA256:
        return "sha256-mismatch"
    return None


@lru_cache(maxsize=1)
def _session() -> Any:
    """Nạp ONNX session TruFor (một lần mỗi tiến trình)."""
    return create_onnx_session(MODEL_PATH, env_var="IMAGEGUARD_TRUFOR_PROVIDER")


def _select_bucket(oh: int, ow: int, max_side: int) -> tuple[int, int]:
    """Chọn bucket ``(th, tw)`` phù hợp tỉ lệ ảnh, bị chặn bởi ``max_side``."""
    cap = max(256, (int(max_side) // 32) * 32)
    if oh <= 0 or ow <= 0:
        return (min(512, cap), min(512, cap))
    ratio = ow / float(oh)
    if ratio >= 1.2:
        th, tw = 384, 512
    elif ratio <= 1.0 / 1.2:
        th, tw = 512, 384
    else:
        th, tw = 512, 512
    scale_cap = cap / 512.0
    if scale_cap > 1.0 and max(oh, ow) > 512 or scale_cap < 1.0:
        th = max(32, (round(th * scale_cap) // 32) * 32)
        tw = max(32, (round(tw * scale_cap) // 32) * 32)
    return (th, tw)


def preprocess_trufor(
    bgr: np.ndarray,
    *,
    max_side: int = 512,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Chuẩn bị tensor ``(1, 3, th, tw)`` float32 ``RGB / 256.0`` và thông tin cắt ngược.

    Trả ``(tensor, (oh, ow, rh, rw))`` để giải nén bản đồ pixel ``tamper_prob``
    chính xác về kích thước ảnh gốc ``(oh, ow)``.
    """
    oh, ow = bgr.shape[:2]
    th, tw = _select_bucket(oh, ow, max_side)
    scale = min(1.0, min(tw / float(ow), th / float(oh)))
    if scale < 1.0:
        rw = max(32, min(tw, round(ow * scale)))
        rh = max(32, min(th, round(oh * scale)))
        work = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
    else:
        rw, rh = ow, oh
        work = bgr
    ph = max(0, th - rh)
    pw = max(0, tw - rw)
    padded = (
        cv2.copyMakeBorder(work, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
        if (ph > 0 or pw > 0)
        else work
    )
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 256.0
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    return tensor, (oh, ow, rh, rw)


def _cfg_int(cfg: ThresholdSet, section: str, key: str, default: int) -> int:
    try:
        return int(cfg.value(section, key))
    except KeyError:
        return default


def _grid_positions(length: int, win: int, stride: int) -> list[int]:
    """Sinh danh sách tọa độ bắt đầu 1D phủ kín ``[0, length)`` với cửa sổ ``win``."""
    if length <= win:
        return [0]
    pos = list(range(0, max(1, length - win), stride))
    last = length - win
    if not pos or pos[-1] != last:
        pos.append(last)
    return pos


def compute_tile_grid(
    h: int,
    w: int,
    tile_size: int = 512,
    stride: int = 384,
    max_tiles: int = 9,
) -> tuple[list[tuple[int, int, int, int]], float]:
    """Tính lưới ô trượt ``(y0, x0, y1, x1)`` và hệ số tỉ lệ ``work_scale``.

    Khi tổng số ô ở độ phân giải 1:1 ``<= max_tiles``, giữ nguyên ``work_scale = 1.0``.
    Khi ảnh quá lớn (vượt ``max_tiles``), co đều tối thiểu đủ để số ô ``<= max_tiles``.
    """
    tile = max(64, (int(tile_size) // 32) * 32)
    step = max(32, min(tile, (int(stride) // 32) * 32))
    cap = max(1, int(max_tiles))
    ys = _grid_positions(h, tile, step)
    xs = _grid_positions(w, tile, step)
    work_scale = 1.0
    sh, sw = h, w
    if len(ys) * len(xs) > cap:
        est = math.sqrt(cap / float(len(ys) * len(xs)))
        work_scale = min(1.0, max(min(tile / float(max(h, 1)), tile / float(max(w, 1))), est * 0.98))
        for _ in range(12):
            sh = max(min(h, tile), round(h * work_scale))
            sw = max(min(w, tile), round(w * work_scale))
            ys = _grid_positions(sh, tile, step)
            xs = _grid_positions(sw, tile, step)
            if len(ys) * len(xs) <= cap or work_scale <= 0.1:
                break
            work_scale *= 0.90
    boxes = [(y0, x0, min(sh, y0 + tile), min(sw, x0 + tile)) for y0 in ys for x0 in xs]
    return boxes, float(work_scale)


def _tile_blend_window(th: int, tw: int) -> np.ndarray:
    """Cửa sổ cosine 2D giảm mượt trọng số ở mép ô chồng lấn."""
    wy = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, th, endpoint=False, dtype=np.float32))
    wx = 0.5 - 0.5 * np.cos(np.linspace(0.0, 2.0 * math.pi, tw, endpoint=False, dtype=np.float32))
    w2d = np.outer(np.maximum(wy, 0.10), np.maximum(wx, 0.10))
    return np.ascontiguousarray(w2d, dtype=np.float32)


def _infer_tiled(
    bgr: np.ndarray,
    *,
    tile_size: int,
    stride: int,
    max_tiles: int,
    cancel: threading.Event | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, list[float], bool, float]:
    """Chạy TruFor theo lưới ô 512×512 chồng lấn để bảo toàn chi tiết ghép nhỏ."""
    oh, ow = bgr.shape[:2]
    tile = max(64, (int(tile_size) // 32) * 32)
    boxes, work_scale = compute_tile_grid(oh, ow, tile_size=tile, stride=stride, max_tiles=max_tiles)
    sh = max((y1 for _y0, _x0, y1, _x1 in boxes), default=oh)
    sw = max((x1 for _y0, _x0, _y1, x1 in boxes), default=ow)
    work = (
        cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
        if (sh, sw) != (oh, ow)
        else bgr
    )
    prob_acc = np.zeros((sh, sw), dtype=np.float32)
    conf_acc = np.zeros((sh, sw), dtype=np.float32)
    weight_acc = np.zeros((sh, sw), dtype=np.float32)
    win_cache: dict[tuple[int, int], np.ndarray] = {}
    tile_scores: list[float] = []
    for y0, x0, y1, x1 in boxes:
        if cancelled(cancel):
            return None, None, tile_scores, True, work_scale
        crop = work[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        ph = max(0, tile - ch)
        pw = max(0, tile - cw)
        padded = (
            cv2.copyMakeBorder(crop, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            if (ph > 0 or pw > 0)
            else crop
        )
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 256.0
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
        tmap_pad, cmap_pad, det = infer_trufor(tensor)
        tile_scores.append(float(det))
        key = (ch, cw)
        win = win_cache.get(key)
        if win is None:
            win = _tile_blend_window(ch, cw)
            win_cache[key] = win
        prob_acc[y0:y1, x0:x1] += tmap_pad[:ch, :cw] * win
        conf_acc[y0:y1, x0:x1] += cmap_pad[:ch, :cw] * win
        weight_acc[y0:y1, x0:x1] += win

    w_safe = np.maximum(weight_acc, 1e-6)
    prob_work = prob_acc / w_safe
    conf_work = conf_acc / w_safe
    if (sh, sw) != (oh, ow):
        prob_full = cv2.resize(prob_work, (ow, oh), interpolation=cv2.INTER_LINEAR)
        conf_full = cv2.resize(conf_work, (ow, oh), interpolation=cv2.INTER_LINEAR)
    else:
        prob_full = prob_work
        conf_full = conf_work
    return (
        np.clip(prob_full.astype(np.float32), 0.0, 1.0),
        np.clip(conf_full.astype(np.float32), 0.0, 1.0),
        tile_scores,
        False,
        work_scale,
    )


def infer_trufor(
    tensor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Chạy ONNX TruFor → ``(tamper_prob_2d, conf_map_2d, det_score)``."""
    tmap, cmap, det = _session().run(None, {"image": tensor})
    if (
        not isinstance(tmap, np.ndarray)
        or tmap.ndim != 3
        or not np.isfinite(tmap).all()
        or not isinstance(det, np.ndarray)
        or det.size != 1
        or not np.isfinite(det).all()
    ):
        raise ValueError("invalid TruFor outputs")
    return (
        np.clip(tmap[0].astype(np.float32), 0.0, 1.0),
        np.clip(cmap[0].astype(np.float32), 0.0, 1.0),
        float(np.clip(det.reshape(-1)[0], 0.0, 1.0)),
    )


def verdict_for_score(det_score: float, fake_thresh: float, real_thresh: float) -> Verdict:
    if det_score >= fake_thresh:
        return Verdict.SUSPICIOUS_INDICATION
    if det_score <= real_thresh:
        return Verdict.NO_INDICATION
    return Verdict.INCONCLUSIVE


def _build_pixel_mask(
    prob_map: np.ndarray,
    mask_thresh: float,
) -> np.ndarray:
    """Chuyển bản đồ xác suất pixel thành mặt nạ nhị phân sạch nhiễu đốm nhỏ."""
    raw = (prob_map >= float(mask_thresh)).astype(np.uint8) * 255
    if not bool(raw.any()):
        return raw
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)
    return cleaned if bool(cleaned.any()) else raw


class SplicingTruFor:
    """Method registry entry — spec ``splicing_trufor``."""

    name = "splicing_trufor"

    _BASE_LIMITATIONS = (
        "điểm là chỉ số bất thường mức ảnh của TruFor (CVPR 2023) chưa hiệu chuẩn xác suất — không phải kết luận pháp lý",
        "mạnh nhất trên cắt ghép liên ảnh (splicing) khác nguồn và chỉnh sửa cục bộ; với Copy-Move cùng cảm biến hoặc xóa vật thể AI LaMa cần phối hợp copy_move / noise_local",
        "SUSPICIOUS_INDICATION là dấu hiệu nghi vấn cần chuyên gia đối chiếu với ảnh và metadata gốc",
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
            method=MethodName.SPLICING_TRUFOR,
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

    def analyze(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None = None,
    ) -> AlgorithmResult:
        t0 = time.perf_counter()
        lim = list(self._BASE_LIMITATIONS)
        evidence: dict[str, Any] = {
            "variant": "trufor_cvpr2023_cmx_b2_np_fp16_onnx",
            "model_available": False,
        }
        if doc.capture_layout != "single":
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["TruFor chỉ áp dụng cho ảnh đơn — ảnh ghép đa camera làm sai lệch Noiseprint++", *lim],
                {**evidence, "unavailable_reason": "unsupported_capture_layout"},
            )
        if cancelled(cancel):
            return self._done(
                Verdict.INCONCLUSIVE,
                None,
                t0,
                ["cancelled", *lim],
                {**evidence, "unavailable_reason": "cancelled"},
            )
        integrity = model_integrity_error()
        if integrity == "missing":
            return self._done(Verdict.NOT_APPLICABLE, None, t0, [INSTALL_HINT, *lim], evidence)
        if integrity is not None:
            return self._done(
                Verdict.ERROR,
                None,
                t0,
                [f"file model TruFor sai integrity ({integrity}) — kiểm tra lại đúng bản pin", *lim],
                evidence,
            )
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["thiếu onnxruntime — cài 'pip install onnxruntime'", *lim],
                evidence,
            )

        oh, ow = doc.array.shape[:2]
        if min(oh, ow) < 64:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["ảnh quá nhỏ (<64 px) không đủ tín hiệu Noiseprint++ cho TruFor", *lim],
                {**evidence, "unavailable_reason": "image_too_small"},
            )

        max_side = int(cfg.value("splicing_trufor", "max_side"))
        fake_thresh = float(cfg.value("splicing_trufor", "fake_thresh"))
        real_thresh = float(cfg.value("splicing_trufor", "real_thresh"))
        mask_thresh = float(cfg.value("splicing_trufor", "mask_thresh"))
        tile_size = _cfg_int(cfg, "splicing_trufor", "tile_size", 512)
        tile_stride = _cfg_int(cfg, "splicing_trufor", "tile_stride", 384)
        max_tiles = _cfg_int(cfg, "splicing_trufor", "max_tiles", 9)

        tensor, (orig_h, orig_w, rh, rw) = preprocess_trufor(doc.array, max_side=max_side)
        if cancelled(cancel):
            return self._done(
                Verdict.INCONCLUSIVE,
                None,
                t0,
                ["cancelled", *lim],
                {**evidence, "unavailable_reason": "cancelled"},
            )
        try:
            tmap_pad, cmap_pad, global_det_score = infer_trufor(tensor)
        except Exception as exc:  # noqa: BLE001 - inference boundary
            return self._done(
                Verdict.ERROR,
                None,
                t0,
                ["detector TruFor không trả được đầu ra hợp lệ", *lim],
                {**evidence, "error_stage": "inference", "error_type": type(exc).__name__},
            )

        prob_crop = tmap_pad[:rh, :rw]
        conf_crop = cmap_pad[:rh, :rw]
        if (rh, rw) != (orig_h, orig_w):
            prob_full = cv2.resize(prob_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            conf_full = cv2.resize(conf_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        else:
            prob_full = prob_crop
            conf_full = conf_crop
        prob_full = np.clip(prob_full.astype(np.float32), 0.0, 1.0)
        det_score = float(global_det_score)

        tiled_mode = False
        tiles_evaluated = 0
        tile_max_det: float | None = None
        tile_work_scale = 1.0
        if max(orig_h, orig_w) > max_side and max_tiles > 0:
            try:
                tile_prob, tile_conf, tile_scores, was_cancelled, tile_work_scale = _infer_tiled(
                    doc.array,
                    tile_size=tile_size,
                    stride=tile_stride,
                    max_tiles=max_tiles,
                    cancel=cancel,
                )
            except Exception:  # noqa: BLE001 - fallback cleanly to global bucket
                tile_prob = None
                tile_conf = None
                tile_scores = []
                was_cancelled = False
            if was_cancelled:
                return self._done(
                    Verdict.INCONCLUSIVE,
                    None,
                    t0,
                    ["cancelled", *lim],
                    {**evidence, "unavailable_reason": "cancelled"},
                )
            if tile_prob is not None and tile_scores:
                tiled_mode = True
                tiles_evaluated = len(tile_scores)
                tile_max_det = float(max(tile_scores))
                prob_full = np.maximum(prob_full, tile_prob)
                if tile_conf is not None:
                    conf_full = np.maximum(conf_full, tile_conf)
                tile_area_frac = float(np.mean(tile_prob >= mask_thresh))
                if (
                    tile_max_det >= fake_thresh and tile_area_frac >= 0.002
                ) or tile_max_det < fake_thresh:
                    det_score = max(det_score, tile_max_det)

        verdict = verdict_for_score(det_score, fake_thresh, real_thresh)
        mask: np.ndarray | None = None
        heatmap: np.ndarray | None = None
        tampered_area_frac = 0.0
        if verdict is Verdict.SUSPICIOUS_INDICATION:
            mask = _build_pixel_mask(prob_full, mask_thresh)
            heatmap = prob_full
            tampered_area_frac = float(np.mean(mask > 0))
        elif verdict is Verdict.INCONCLUSIVE:
            heatmap = prob_full

        evidence.update(
            {
                "model_available": True,
                "det_score": round(det_score, 6),
                "global_det_score": round(float(global_det_score), 6),
                "tile_max_det_score": round(tile_max_det, 6) if tile_max_det is not None else None,
                "tiles_evaluated": tiles_evaluated,
                "tiled_mode": tiled_mode,
                "tile_work_scale": round(float(tile_work_scale), 4),
                "max_pixel_prob": round(float(prob_full.max()), 4),
                "mean_confidence": round(float(conf_full.mean()), 4),
                "tampered_area_frac": round(tampered_area_frac, 6),
                "heatmap_scale": "probability_0_1",
                "bucket_hw": [int(tensor.shape[2]), int(tensor.shape[3])],
                "model_sha256_16": MODEL_SHA256[:16],
                "fake_thresh": fake_thresh,
                "real_thresh": real_thresh,
                "mask_thresh": mask_thresh,
            }
        )
        if verdict is Verdict.SUSPICIOUS_INDICATION:
            lim.insert(
                0,
                f"TruFor (RGB + Noiseprint++) ghi nhận dấu hiệu cắt ghép/chỉnh sửa cục bộ "
                f"(det_score={det_score:.2f} ≥ {fake_thresh:.2f}, vùng nghi vấn={tampered_area_frac * 100:.1f}% ảnh)",
            )
        elif verdict is Verdict.INCONCLUSIVE:
            lim.insert(
                0,
                f"det_score vùng xám ({det_score:.2f} trong ({real_thresh:.2f}, {fake_thresh:.2f})) — chưa đủ cơ sở kết luận",
            )
        return self._done(
            verdict,
            det_score,
            t0,
            lim,
            evidence,
            mask=mask,
            heatmap=heatmap,
            params_hash=cfg.config_hash,
        )
