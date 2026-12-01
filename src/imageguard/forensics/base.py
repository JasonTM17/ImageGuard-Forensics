"""Method protocol — hợp đồng chung mọi phương pháp forensic phải tuân."""

from __future__ import annotations

import threading
import time
from typing import Protocol

import numpy as np

from imageguard.core import limits
from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument


class Method(Protocol):
    """Protocol tối thiểu: nhận ImageDocument + thresholds, trả AlgorithmResult.

    `cancel` là cooperative cancellation — method KIỂM TRA giữa các stage
    (không bắt buộc mọi vòng lặp) và trả sớm verdict hiện có hoặc INCONCLUSIVE
    kèm limitations nếu bị huỷ giữa chừng.
    """

    name: str

    def analyze(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None = None,
    ) -> AlgorithmResult:
        ...


def cancelled(cancel: threading.Event | None) -> bool:
    return cancel is not None and cancel.is_set()


def analyze_dual_isolated(
    method: Method,
    doc: ImageDocument,
    cfg: ThresholdSet,
    cancel: threading.Event | None = None,
) -> AlgorithmResult | None:
    """Run ``method.analyze`` separately on left/right sensors when ``dual_side_by_side``.

    Returns ``None`` for single-sensor documents so the caller runs normally.
    Prevents cross-sensor false matches across the boundary of two cameras.
    """
    if doc.capture_layout != "dual_side_by_side":
        return None
    t0 = time.perf_counter()
    split_x = doc.capture_split_x if doc.capture_split_x is not None else doc.width // 2
    min_side = cfg.limit("min_side", limits.MIN_SIDE)
    try:
        method_enum = MethodName(getattr(method, "name", MethodName.COPY_MOVE_KEYPOINT.value))
    except ValueError:
        method_enum = MethodName.COPY_MOVE_KEYPOINT
    if (
        not isinstance(split_x, int)
        or isinstance(split_x, bool)
        or not (0 < split_x < doc.width)
        or split_x < min_side
        or (doc.width - split_x) < min_side
    ):
        return AlgorithmResult(
            method=method_enum,
            verdict=Verdict.INCONCLUSIVE,
            score=None,
            score_definition="",
            limitations=[
                (
                    f"bố cục dual_side_by_side có split_x={split_x!r} không hợp lệ hoặc "
                    f"nửa cảm biến hẹp hơn min_side={min_side}px — không so khớp chéo hai camera"
                )
            ],
            evidence={
                "dual_camera_isolated": False,
                "capture_split_x": split_x,
                "reason": "invalid_or_narrow_dual_split",
            },
            params_hash=cfg.snapshot_hash(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )

    halves = []
    for x0, x1 in ((0, split_x), (split_x, doc.width)):
        arr = doc.array[:, x0:x1]
        sub = ImageDocument(
            array=arr, width=x1 - x0, height=doc.height, channels=doc.channels,
            image_format=doc.image_format, sha256=doc.sha256,
            file_bytes=doc.file_bytes, file_name=doc.file_name, exif=doc.exif,
            capture_layout="single", capture_split_x=None,
        )
        halves.append(method.analyze(sub, cfg, cancel))

    left, right = halves
    if Verdict.SUSPICIOUS_INDICATION in (left.verdict, right.verdict):
        verdict = Verdict.SUSPICIOUS_INDICATION
    elif Verdict.INCONCLUSIVE in (left.verdict, right.verdict):
        verdict = Verdict.INCONCLUSIVE
    elif Verdict.ERROR in (left.verdict, right.verdict):
        verdict = Verdict.ERROR
    elif Verdict.NO_INDICATION in (left.verdict, right.verdict):
        verdict = Verdict.NO_INDICATION
    else:
        verdict = Verdict.NOT_APPLICABLE

    mask = None
    if left.mask is not None or right.mask is not None:
        m_l = left.mask if left.mask is not None else np.zeros((doc.height, split_x), dtype=np.uint8)
        m_r = right.mask if right.mask is not None else np.zeros((doc.height, doc.width - split_x), dtype=np.uint8)
        mask = np.hstack([m_l, m_r])
    heat = None
    if left.heatmap is not None or right.heatmap is not None:
        h_l = left.heatmap if left.heatmap is not None else np.zeros((doc.height, split_x), dtype=np.float32)
        h_r = right.heatmap if right.heatmap is not None else np.zeros((doc.height, doc.width - split_x), dtype=np.float32)
        heat = np.hstack([h_l, h_r])

    scores = [r.score for r in halves if r.score is not None]
    if left.method is MethodName.COPY_MOVE_BLOCK and mask is not None and scores and verdict is not Verdict.ERROR:
        score = float(np.count_nonzero(mask)) / mask.size
    else:
        score = float(max(scores)) if scores else None

    evidence: dict[str, object] = {
        "dual_camera_isolated": True,
        "capture_split_x": split_x,
        "left_verdict": left.verdict.value,
        "right_verdict": right.verdict.value,
        "left_score": left.score,
        "right_score": right.score,
    }
    for key in ("n_keypoints", "n_verified", "n_blocks", "n_clusters"):
        if key in left.evidence or key in right.evidence:
            lv = left.evidence.get(key)
            rv = right.evidence.get(key)
            evidence[key] = (int(lv) if isinstance(lv, (int, float)) else 0) + (
                int(rv) if isinstance(rv, (int, float)) else 0
            )
    if left.evidence.get("cancelled") or right.evidence.get("cancelled"):
        evidence["cancelled"] = True
    pi_l = left.evidence.get("pairs_image")
    pi_r = right.evidence.get("pairs_image")
    if isinstance(pi_l, np.ndarray) or isinstance(pi_r, np.ndarray):
        img_l = pi_l if isinstance(pi_l, np.ndarray) else doc.array[:, :split_x]
        img_r = pi_r if isinstance(pi_r, np.ndarray) else doc.array[:, split_x:]
        if img_l.ndim == 3 and img_r.ndim == 3 and img_l.shape[0] == img_r.shape[0] and img_l.shape[2] == img_r.shape[2]:
            evidence["pairs_image"] = np.hstack([img_l, img_r])

    limitations = list(dict.fromkeys([
        f"cô lập hai camera tại split_x={split_x}px — không so khớp chéo giữa hai cảm biến",
        *left.limitations,
        *right.limitations,
    ]))
    return AlgorithmResult(
        method=left.method,
        verdict=verdict,
        score=score,
        score_definition=left.score_definition,
        mask=mask,
        heatmap=heat,
        evidence=evidence,
        limitations=limitations,
        params_hash=cfg.snapshot_hash(),
        duration_ms=int((time.perf_counter() - t0) * 1000),
    )
