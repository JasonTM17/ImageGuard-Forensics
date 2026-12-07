"""Detector deepfake tổng quát SBI (``deepfake_sbi``) — ONNX, CPU, offline.

Model do chính đồ án huấn luyện bằng **Self-Blended Images** (Shiohara &
Yamasaki, CVPR 2022 Oral) trên kho ảnh thật CelebA-HQ theo đúng công thức của
repo chính thức ``mapooon/SelfBlendedImages`` — xem
``scripts/train_sbi_detector.py`` và tài liệu
``docs/deepfake-generalization-research.md``. Model **chỉ thấy ảnh thật và
ảnh tự hoà trộn**, không thấy output của generator deepfake nào, nên dấu hiệu
nó học là dấu hiệu hoà trộn chung thay vì vết riêng của một generator.

Đường tiền xử lí (đúng lúc train, xem ``forensics/ml/sbi_crop.py``):

1. YuNet tìm mặt → 2DFAN-4 lấy 68 mốc.
2. Khung mặt quanh 68 mốc, nề 1/8 cạnh mỗi phía (chế độ val/test của SBI).
3. Resize 256×256, RGB trong [0, 1]; chuẩn hoá ImageNet nằm ngay trong graph
   ONNX.
4. ``fake_prob = softmax(logits)[1]`` — **chỉ số chưa hiệu chuẩn xác suất**.

Method là ML nên CÓ THỂ trả ``SUSPICIOUS_INDICATION`` khi điểm vượt
``fake_thresh``; vẫn là *dấu hiệu nghi vấn* cần đối chiếu chuyên gia. Model
là tuỳ chọn, pin SHA-256, không bao giờ tải lúc runtime; thiếu file thì trả
``NOT_APPLICABLE``.

Licence: trọng số train trên CelebA-HQ — chỉ dùng nghiên cứu phi thương mại.
"""

from __future__ import annotations

import os
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.core.paths import model_root
from imageguard.forensics.base import cancelled
from imageguard.forensics.ml.face_detect import (
    cached_sha256_file,
    detect_primary_face_details,
    sha256_file,
    yunet_integrity_error,
)
from imageguard.forensics.ml.sbi_crop import (
    DEFAULT_SIZE,
    crop_sbi_input,
    face_box_from_landmarks68,
)

MODEL_PATH = model_root() / "models" / "deepfake_sbi_efficientnet_b0.onnx"
# Pin của bản train 2026-12-05 (run ``sbi_b0_256``, bước 2000, val AUC 0,9898)
# — xem docs/deepfake-sbi-evaluation.md. Train lại bằng script thì phải cập
# nhật lại kích thước + SHA này.
MODEL_BYTES = 16_034_277
MODEL_SHA256 = "699a4124d479d7e28258b2f986c7af9a0c4b782fbc90449bf7255dea39c41a40"

INPUT_SIZE = DEFAULT_SIZE
SCORE_DEF = (
    "fake_prob = softmax(logit_fake) của detector SBI EfficientNet-B0 trên crop "
    "mặt 256×256 (khung 68 mốc nề 1/8) — chỉ số chưa hiệu chuẩn xác suất"
)
INSTALL_HINT = (
    "chưa cài model SBI — chạy scripts/train_sbi_detector.py rồi chép "
    "detector.onnx vào models/deepfake_sbi_efficientnet_b0.onnx "
    "(xem docs/third-party-models.md)"
)
PREPROCESS_VARIANT = "sbi_crop_68pt_margin18_v1"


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


def _intra_op_threads() -> int:
    return max(1, min(8, (os.cpu_count() or 1) // 2))


@lru_cache(maxsize=1)
def _session() -> Any:
    """Load ONNX session (một lần mỗi process; ưu tiên CUDA nếu có)."""
    from imageguard.forensics.ml.ort_runtime import create_onnx_session

    return create_onnx_session(MODEL_PATH, env_var="IMAGEGUARD_ML_PROVIDER")


def preprocess(bgr: np.ndarray, box: np.ndarray, size: int = INPUT_SIZE) -> np.ndarray | None:
    """Ảnh BGR + khung mặt → tensor (1, 3, size, size) float32 RGB [0, 1]."""
    x = crop_sbi_input(bgr, box, size)
    if x is None:
        return None
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)[np.newaxis]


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
        raise ValueError("invalid SBI logits")
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return float((exp[:, 1] / exp.sum(axis=1)).mean())


def verdict_for_score(fake_prob: float, fake_thresh: float, real_thresh: float) -> Verdict:
    if fake_prob >= fake_thresh:
        return Verdict.SUSPICIOUS_INDICATION
    if fake_prob <= real_thresh:
        return Verdict.NO_INDICATION
    return Verdict.INCONCLUSIVE


def face_box_sbi(
    bgr: np.ndarray, detect_max_side: int
) -> tuple[np.ndarray, tuple[int, int, int, int], float] | str:
    """Khung mặt SBI (68 mốc) + bbox YuNet; chuỗi lý do khi không dựng được.

    Lý do: ``no_face`` (YuNet không thấy mặt), ``landmarks_unavailable`` (thiếu
    model 2DFAN-4), ``landmarks_failed`` (2DFAN-4 trả mốc không hợp lệ).
    """
    det = detect_primary_face_details(bgr, detect_max_side)
    if det is None:
        return "no_face"
    rect, conf, pts5 = det
    try:
        from imageguard.evaluation.neural_swap import (
            fan68_available,
            refine_landmarks_68,
        )

        if not fan68_available():
            return "landmarks_unavailable"
        _r5, pts68 = refine_landmarks_68(bgr, rect, pts5)
    except Exception:  # noqa: BLE001 - thiếu model mốc thì method không áp dụng
        return "landmarks_unavailable"
    if pts68 is None:
        return "landmarks_failed"
    return face_box_from_landmarks68(pts68), rect, conf


class DeepfakeSBI:
    """Method registry entry — spec ``deepfake_sbi``."""

    name = "deepfake_sbi"

    _BASE_LIMITATIONS = (
        "điểm là chỉ số của classifier SBI chưa hiệu chuẩn xác suất — không phải xác suất ảnh giả",
        "train trên ảnh thật CelebA-HQ; miền ảnh cảm biến/video nén, ảnh quay lại màn hình chưa được đảm bảo",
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
        params_hash: str = "",
    ) -> AlgorithmResult:
        return AlgorithmResult(
            method=MethodName.DEEPFAKE_SBI,
            verdict=verdict,
            score=score,
            score_definition=SCORE_DEF,
            mask=mask,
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
        evidence: dict[str, Any] = {"variant": "sbi_efficientnet_b0_onnx", "model_available": False}
        if doc.capture_layout != "single":
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["detector SBI chỉ hỗ trợ ảnh đơn; cần phân tích từng ảnh camera riêng", *lim],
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
                [f"file model SBI sai integrity ({integrity}) — train/chép lại đúng bản pin", *lim],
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
                ["thiếu onnxruntime — cài extra 'lama' hoặc 'pip install onnxruntime'", *lim],
                evidence,
            )

        detect_max = int(cfg.value("deepfake_sbi", "detect_max_side"))
        found = face_box_sbi(doc.array, detect_max)
        if not isinstance(found, tuple):
            reason = found if isinstance(found, str) else "no_face"
            note = {
                "no_face": "không phát hiện khuôn mặt đủ lớn — detector SBI chỉ áp dụng cho ảnh có mặt người",
                "landmarks_unavailable": "thiếu model 2DFAN-4 (68 mốc) — chạy scripts/download_neural_swap.py để dùng detector SBI",
                "landmarks_failed": "không dựng được 68 mốc hợp lệ trên ảnh này",
            }[reason]
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                [note, *lim],
                {
                    **evidence,
                    "face_detected": reason != "no_face",
                    "unavailable_reason": reason,
                },
            )
        if cancelled(cancel):
            return self._done(
                Verdict.INCONCLUSIVE,
                None,
                t0,
                ["cancelled", *lim],
                {**evidence, "unavailable_reason": "cancelled"},
            )
        box, rect, det_conf = found
        tensor = preprocess(doc.array, box, INPUT_SIZE)
        if tensor is None:
            return self._done(
                Verdict.NOT_APPLICABLE,
                None,
                t0,
                ["crop vùng mặt không hợp lệ", *lim],
                evidence,
            )
        try:
            fake_prob = infer_fake_prob(tensor)
        except Exception as exc:  # noqa: BLE001 - inference boundary: hide backend details
            return self._done(
                Verdict.ERROR,
                None,
                t0,
                ["detector SBI không trả được đầu ra hợp lệ", *lim],
                {**evidence, "error_stage": "inference", "error_type": type(exc).__name__},
            )

        fake_thresh = float(cfg.value("deepfake_sbi", "fake_thresh"))
        real_thresh = float(cfg.value("deepfake_sbi", "real_thresh"))
        verdict = verdict_for_score(fake_prob, fake_thresh, real_thresh)
        mask = None
        if verdict is not Verdict.NO_INDICATION:
            mask = np.zeros(doc.array.shape[:2], dtype=np.uint8)
            x, y, w, h = rect
            mask[y : y + h, x : x + w] = 255
        evidence.update(
            {
                "model_available": True,
                "face_detected": True,
                "roi_rect": [int(v) for v in rect],
                "face_box": [round(float(v), 1) for v in box],
                "preprocess": PREPROCESS_VARIANT,
                "detector": "yunet_2023mar+2dfan4",
                "detector_confidence": round(det_conf, 4),
                "fake_prob": fake_prob,
                "model_sha256_16": MODEL_SHA256[:16],
                "fake_thresh": fake_thresh,
                "real_thresh": real_thresh,
            }
        )
        if verdict is Verdict.SUSPICIOUS_INDICATION:
            lim.insert(
                0,
                f"detector SBI ghi nhận dấu hiệu deepfake trên vùng mặt "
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
            params_hash=cfg.snapshot_hash(),
        )
