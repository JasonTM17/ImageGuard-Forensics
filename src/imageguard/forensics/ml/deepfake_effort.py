"""Detector deepfake tổng quát Effort (``deepfake_effort``) — ICML 2025 Spotlight, ONNX FP16.

Kiến trúc: **Effort** (Yan et al., ICML 2025 Spotlight — *Orthogonal Subspace
Decomposition for Generalizable AI-Generated Image Detection*) trên backbone
CLIP ViT-L/14 (24 lớp encoder, 224×224), huấn luyện trên FaceForensics++ và
hợp nhất phần dư SVD hạng 1 (`W = W_main + U_res diag(S_res) V_res^T`) vào trọng
số `Linear` chuẩn trước khi xuất ONNX FP16 (giữ I/O float32).

Tại sao bổ sung detector này (ADR-048):
- Trên video nén 4:2:0 ghép mượt miền webcam thật (nơi nén sắc độ 4:2:0 phá hủy
  dấu vết Bayer CFA của ``deepfake_physics`` và các detector huấn luyện trên
  ảnh gốc chưa tổng quát hóa được), Effort đạt **Video AUC = 1,0000** (12 clip,
  144 khung), **Cam_4Gen AUC = 0,9849** (21 thật / 63 giả), **SDFVD Video AUC =
  0,8125** và **0,00% FPR (0/39 mẫu thật)** ở ngưỡng vận hành ``fake_thresh = 0,78``.

Đường tiền xử lý (cố định khớp đánh giá ADR-048):
1. YuNet tìm khuôn mặt chính → crop hình vuông tâm mặt với tỉ lệ cạnh ``1,15×``
   (padding reflect nếu chạm biên khung).
2. Resize ``224×224`` (`INTER_CUBIC`), RGB ``[0, 1]``, chuẩn hóa CLIP mean/std:
   ``mean=[0.48145466, 0.4578275, 0.40821073]``,
   ``std=[0.26862954, 0.26130258, 0.27577711]``.
3. ``fake_prob = softmax(logits)[1]`` — **chỉ số chưa hiệu chuẩn xác suất**.

Model là tùy chọn, pin SHA-256, chạy hoàn toàn offline (ưu tiên CUDA nếu ORT
hỗ trợ, mặc định CPU); thiếu file thì trả ``NOT_APPLICABLE``.
"""

from __future__ import annotations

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
from imageguard.forensics.ml.face_detect import (
    cached_sha256_file,
    detect_faces_details,
    detect_primary_face_details,
    sha256_file,
    yunet_integrity_error,
)
from imageguard.forensics.ml.ort_runtime import create_onnx_session

_ORIG_DETECT_PRIMARY = detect_primary_face_details

MODEL_PATH = model_root() / "models" / "deepfake_effort_clip_l14.onnx"
MODEL_BYTES = 606_827_883
MODEL_SHA256 = "1fadad09e1a63878f5b9ee26a17d084180650c5cf9077531bf2412449d799a44"

INPUT_SIZE = 224
DEFAULT_CROP_SCALE = 1.15
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

SCORE_DEF = (
    "fake_prob = softmax(logit_fake) của detector Effort CLIP ViT-L/14 (ICML 2025, "
    "SVD orthogonal subspace, crop vuông 1,15× 224×224) — chỉ số chưa hiệu chuẩn xác suất"
)
INSTALL_HINT = (
    "chưa cài model Effort — đặt tệp ONNX FP16 đã pin vào "
    "models/deepfake_effort_clip_l14.onnx (xem ADR-048 / docs/third-party-models.md)"
)
PREPROCESS_VARIANT = "effort_clip_l14_square115_area_v2"


def model_integrity_error() -> str | None:
    """None nếu model hợp lệ; ``missing`` | ``size-mismatch`` | ``sha256-mismatch``."""
    path = Path(MODEL_PATH)
    if not path.is_file():
        return "missing"
    if path.stat().st_size != MODEL_BYTES:
        return "size-mismatch"
    if cached_sha256_file(path, hash_fn=sha256_file) != MODEL_SHA256:
        return "sha256-mismatch"
    return None


_ORIG_MODEL_INTEGRITY_ERROR = model_integrity_error


@lru_cache(maxsize=1)
def _session() -> Any:
    """Load ONNX session (một lần mỗi process, ưu tiên CUDA nếu sẵn có)."""
    return create_onnx_session(MODEL_PATH, env_var="IMAGEGUARD_EFFORT_PROVIDER")


def crop_face_square(
    bgr: np.ndarray,
    rect: tuple[int, int, int, int],
    scale: float = DEFAULT_CROP_SCALE,
) -> np.ndarray | None:
    """Crop hình vuông quanh bbox khuôn mặt với tỉ lệ cạnh ``scale`` (padding reflect)."""
    ih, iw = bgr.shape[:2]
    x, y, w, h = rect
    if w <= 0 or h <= 0 or ih <= 0 or iw <= 0:
        return None
    cx = x + w * 0.5
    cy = y + h * 0.5
    side = max(w, h) * float(scale)
    x0 = round(cx - side * 0.5)
    y0 = round(cy - side * 0.5)
    x1 = round(cx + side * 0.5)
    y1 = round(cy + side * 0.5)
    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - iw)
    pad_b = max(0, y1 - ih)
    crop = bgr[max(0, y0) : min(ih, y1), max(0, x0) : min(iw, x1)]
    if crop.size == 0:
        return None
    if pad_l or pad_t or pad_r or pad_b:
        crop = cv2.copyMakeBorder(
            crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101
        )
    return crop


def preprocess(
    bgr: np.ndarray,
    rect: tuple[int, int, int, int],
    *,
    scale: float = DEFAULT_CROP_SCALE,
    size: int = INPUT_SIZE,
) -> np.ndarray | None:
    """Ảnh BGR + bbox khuôn mặt → tensor ``(1, 3, 224, 224)`` float32 chuẩn hóa CLIP."""
    crop = crop_face_square(bgr, rect, scale=scale)
    if crop is None:
        return None
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    # Chống răng cưa (anti-aliasing) bằng INTER_AREA khi thu nhỏ >224 px (ADR-049):
    # giảm điểm giả trên video thật (max 0,593 -> 0,535) và nâng recall JPEG Q60 (+14,3%).
    interp = cv2.INTER_AREA if max(rgb.shape[:2]) > int(size) else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (int(size), int(size)), interpolation=interp)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - CLIP_MEAN) / CLIP_STD
    return np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)[np.newaxis]


def infer_fake_prob(tensor: np.ndarray) -> float:
    """``softmax(logits)[1]``; raise ``ValueError`` nếu output không hợp lệ."""
    (logits,) = _session().run(["logits"], {"image": tensor})
    if (
        not isinstance(logits, np.ndarray)
        or logits.ndim != 2
        or logits.shape[0] != tensor.shape[0]
        or logits.shape[1] != 2
        or not np.issubdtype(logits.dtype, np.floating)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("invalid Effort logits")
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return float((exp[:, 1] / exp.sum(axis=1)).mean())


def verdict_for_score(fake_prob: float, fake_thresh: float, real_thresh: float) -> Verdict:
    if fake_prob >= fake_thresh:
        return Verdict.SUSPICIOUS_INDICATION
    if fake_prob <= real_thresh:
        return Verdict.NO_INDICATION
    return Verdict.INCONCLUSIVE


_BISENET_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)


def _build_effort_localization(
    bgr: np.ndarray,
    rect: tuple[int, int, int, int],
    pts5: np.ndarray | None,
    fake_prob: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Dựng mặt nạ khoanh vùng giải phẫu mặt + bản đồ nhiệt cho kết quả Effort.

    Ưu tiên phân vùng BiSeNet-19 (đúng đường viền da/mắt/mũi/môi, không dính nền/tóc);
    thoái lui về hình bầu dục giải phẫu quanh bbox khuôn mặt khi thiếu BiSeNet hoặc mốc.
    """
    ih, iw = bgr.shape[:2]
    bx, by, bw, bh = (int(v) for v in rect)
    mask = np.zeros((ih, iw), dtype=np.uint8)
    bisenet_used = False

    if pts5 is not None:
        try:
            src = np.asarray(pts5, dtype=np.float32).reshape(5, 2)
            # Chỉ dùng BiSeNet khi 5 mốc thực sự phân tách (tránh stub toàn 0 trong unit test)
            if np.isfinite(src).all() and float(np.linalg.norm(src[0] - src[1])) >= 4.0:
                from imageguard.evaluation.neural_swap import (
                    ARC128_DST,
                    bisenet_available,
                    predict_bisenet_classes,
                    umeyama_similarity,
                )

                if bisenet_available():
                    mat = umeyama_similarity(src, ARC128_DST * 4.0)
                    crop512 = cv2.warpAffine(
                        bgr,
                        mat,
                        (512, 512),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    cls512 = predict_bisenet_classes(crop512)
                    face512 = np.isin(cls512, _BISENET_FACE_CLASSES).astype(np.uint8) * 255
                    inv = cv2.invertAffineTransform(mat)
                    pad = max(16, int(max(bw, bh) * 0.25))
                    x0 = max(0, bx - pad)
                    y0 = max(0, by - pad)
                    x1 = min(iw, bx + bw + pad)
                    y1 = min(ih, by + bh + pad)
                    if x1 > x0 and y1 > y0:
                        inv_roi = inv.copy()
                        inv_roi[0, 2] -= float(x0)
                        inv_roi[1, 2] -= float(y0)
                        warped_m = cv2.warpAffine(
                            face512,
                            inv_roi,
                            (x1 - x0, y1 - y0),
                            flags=cv2.INTER_NEAREST,
                            borderValue=0,
                        )
                        if int(np.count_nonzero(warped_m)) >= 120:
                            mask[y0:y1, x0:x1] = warped_m
                            bisenet_used = True
        except Exception:  # noqa: BLE001 - BiSeNet tùy chọn; fallback bầu dục giải phẫu
            bisenet_used = False

    if not bisenet_used:
        cx = round(bx + bw * 0.5)
        cy = round(by + bh * 0.5)
        rx = max(6, round(bw * 0.44))
        ry = max(6, round(bh * 0.50))
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 255, -1)

    # Bản đồ nhiệt mượt theo vùng khoanh: lõi mặt + vành biên hoà trộn, tỉ lệ theo fake_prob
    heatmap = np.zeros((ih, iw), dtype=np.float32)
    ys, xs = np.nonzero(mask)
    if ys.size > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = (mask[y0:y1, x0:x1] > 0).astype(np.uint8)
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 5)
        dmax = float(dist.max())
        norm_d = dist / dmax if dmax > 1e-4 else sub.astype(np.float32)
        # Nhấn mạnh cả lõi mặt lẫn dải biên mặt (vùng chuyển tiếp ghép deepfake)
        rim = np.exp(-((norm_d - 0.18) / 0.16) ** 2) * (sub > 0)
        core = (0.55 + 0.45 * np.sqrt(np.clip(norm_d, 0.0, 1.0))) * (sub > 0)
        energy = np.maximum(core, rim * 0.95)
        sigma = max(1.5, 0.04 * float(max(y1 - y0, x1 - x0)))
        energy = cv2.GaussianBlur(energy.astype(np.float32), (0, 0), sigma) * (sub > 0)
        scale = float(np.clip(fake_prob, 0.25, 1.0))
        heatmap[y0:y1, x0:x1] = np.clip(energy * scale, 0.0, 1.0)

    return mask, heatmap, ("bisenet_face_contour" if bisenet_used else "face_oval")


class DeepfakeEffort:
    """Method registry entry — spec ``deepfake_effort``."""

    name = "deepfake_effort"

    _BASE_LIMITATIONS = (
        "điểm là chỉ số của classifier Effort CLIP ViT-L/14 chưa hiệu chuẩn xác suất — không phải xác suất ảnh giả",
        "hiệu quả mạnh nhất trên video/ảnh nén 4:2:0 và face-swap hiện đại; với ảnh quay lại màn hình (CoC) cần phối hợp deepfake_screen",
        "SUSPICIOUS_INDICATION là dấu hiệu nghi vấn cần đối chiếu — không phải bằng chứng giả mạo",
    )

    def _done(
        self,
        verdict: Verdict,
        score: float | None,
        t0: float,
        limitations: list[str],
        evidence: dict | None = None,
        mask: np.ndarray | None = None,
        heatmap: np.ndarray | None = None,
        params_hash: str = "",
    ) -> AlgorithmResult:
        return AlgorithmResult(
            method=MethodName.DEEPFAKE_EFFORT,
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
            "variant": "effort_clip_l14_ffpp_fp16_onnx",
            "model_available": False,
        }
        if doc.capture_layout != "single":
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["detector Effort chỉ hỗ trợ ảnh đơn; cần phân tích từng khung riêng", *lim],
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
                [f"file model Effort sai integrity ({integrity}) — kiểm tra lại đúng bản pin", *lim],
                evidence,
            )
        yunet_err = yunet_integrity_error()
        if yunet_err is not None:
            return self._done(
                Verdict.NOT_APPLICABLE if yunet_err == "missing" else Verdict.ERROR,
                None,
                t0,
                [f"YuNet chưa sẵn sàng ({yunet_err})", *lim],
                {**evidence, "unavailable_reason": f"yunet_{yunet_err}"},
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

        detect_max = int(cfg.value("deepfake_effort", "detect_max_side"))
        crop_scale = float(cfg.value("deepfake_effort", "crop_scale"))
        max_faces = int(cfg.value("deepfake_effort", "max_faces"))
        if detect_primary_face_details is not _ORIG_DETECT_PRIMARY:
            primary = detect_primary_face_details(doc.array, detect_max)
            faces = [primary] if primary is not None else []
        else:
            faces = detect_faces_details(
                doc.array, detect_max, max_faces=max_faces, upscale_retry=True
            )
        if not faces:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                [
                    "không phát hiện khuôn mặt đủ lớn — detector Effort chỉ áp dụng cho ảnh có mặt người",
                    *lim,
                ],
                {**evidence, "face_detected": False, "unavailable_reason": "no_face"},
            )

        fake_thresh = float(cfg.value("deepfake_effort", "fake_thresh"))
        real_thresh = float(cfg.value("deepfake_effort", "real_thresh"))

        evaluated: list[dict[str, Any]] = []
        for face_idx, (rect, det_conf, pts5) in enumerate(faces):
            if cancelled(cancel):
                return self._done(
                    Verdict.INCONCLUSIVE,
                    None,
                    t0,
                    ["cancelled", *lim],
                    {**evidence, "unavailable_reason": "cancelled"},
                )
            tensor = preprocess(doc.array, rect, scale=crop_scale, size=INPUT_SIZE)
            if tensor is None:
                continue
            try:
                prob = infer_fake_prob(tensor)
            except Exception as exc:  # noqa: BLE001 - inference boundary: hide backend details
                return self._done(
                    Verdict.ERROR,
                    None,
                    t0,
                    ["detector Effort không trả được đầu ra hợp lệ", *lim],
                    {**evidence, "error_stage": "inference", "error_type": type(exc).__name__},
                )
            evaluated.append(
                {
                    "face_index": face_idx,
                    "rect": rect,
                    "det_conf": float(det_conf),
                    "pts5": pts5,
                    "fake_prob": float(prob),
                    "verdict": verdict_for_score(prob, fake_thresh, real_thresh),
                }
            )

        if not evaluated:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["crop vùng mặt không hợp lệ", *lim],
                evidence,
            )

        worst = max(evaluated, key=lambda item: float(item["fake_prob"]))
        fake_prob = float(worst["fake_prob"])
        verdict = worst["verdict"]
        rect = worst["rect"]
        det_conf = float(worst["det_conf"])

        mask: np.ndarray | None = None
        heatmap: np.ndarray | None = None
        loc_mode = "none"
        suspicious_faces = [
            item for item in evaluated if item["verdict"] is Verdict.SUSPICIOUS_INDICATION
        ]
        if suspicious_faces:
            ih, iw = doc.array.shape[:2]
            comp_mask = np.zeros((ih, iw), dtype=np.uint8)
            comp_heat = np.zeros((ih, iw), dtype=np.float32)
            loc_modes: list[str] = []
            for item in suspicious_faces:
                f_mask, f_heat, f_mode = _build_effort_localization(
                    doc.array, item["rect"], item["pts5"], float(item["fake_prob"])
                )
                comp_mask = np.maximum(comp_mask, f_mask)
                comp_heat = np.maximum(comp_heat, f_heat)
                loc_modes.append(f_mode)
            mask = comp_mask
            heatmap = comp_heat
            loc_mode = (
                loc_modes[0]
                if len(set(loc_modes)) == 1
                else "+".join(sorted(set(loc_modes)))
            )

        per_face_evidence = [
            {
                "face_index": int(item["face_index"]),
                "roi_rect": [int(v) for v in item["rect"]],
                "detector_confidence": round(float(item["det_conf"]), 4),
                "fake_prob": round(float(item["fake_prob"]), 6),
                "verdict": item["verdict"].value,
            }
            for item in evaluated
        ]
        evidence.update(
            {
                "model_available": True,
                "face_detected": True,
                "faces_evaluated": len(evaluated),
                "max_faces": max_faces,
                "suspicious_face_count": len(suspicious_faces),
                "per_face_scores": per_face_evidence,
                "roi_rect": [int(v) for v in rect],
                "crop_scale": round(crop_scale, 3),
                "preprocess": PREPROCESS_VARIANT,
                "detector": "yunet_2023mar",
                "detector_confidence": round(det_conf, 4),
                "localization": loc_mode,
                "fake_prob": fake_prob,
                "model_sha256_16": MODEL_SHA256[:16],
                "fake_thresh": fake_thresh,
                "real_thresh": real_thresh,
            }
        )
        if verdict is Verdict.SUSPICIOUS_INDICATION:
            face_note = (
                f" ({len(suspicious_faces)}/{len(evaluated)} khuôn mặt nghi vấn)"
                if len(evaluated) > 1
                else ""
            )
            lim.insert(
                0,
                f"detector Effort CLIP ViT-L/14 ghi nhận dấu hiệu deepfake trên vùng mặt{face_note} "
                f"(fake_prob={fake_prob:.2f} ≥ {fake_thresh:.2f}) — cần đối chiếu chuyên gia",
            )
        elif verdict is Verdict.INCONCLUSIVE:
            lim.insert(
                0,
                f"score vùng xám (fake_prob={fake_prob:.2f} trong "
                f"({real_thresh:.2f}, {fake_thresh:.2f})) — không đủ cơ sở kết luận",
            )
        return self._done(
            verdict,
            fake_prob,
            t0,
            lim,
            evidence,
            mask=mask,
            heatmap=heatmap,
            params_hash=cfg.config_hash,
        )
