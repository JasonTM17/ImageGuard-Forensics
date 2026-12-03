"""Mini-benchmark deepfake_physics trên ảnh có sẵn và bản nén JPEG."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.forensics.ml.deepfake_physics import analyze_face_physics_native
from imageguard.forensics.ml.face_detect import detect_primary_face_details


def jpeg_roundtrip(bgr: np.ndarray, quality: int) -> np.ndarray:
    """Mã hóa JPEG rồi giải mã lại. ``quality`` là mức OpenCV 1..100."""
    q = int(quality)
    if q < 1 or q > 100:
        raise ValueError("quality phải nằm trong 1..100")
    ok, buf = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q]
    )
    if not ok:
        raise RuntimeError("Không mã hóa được JPEG")
    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if out is None:
        raise RuntimeError("Không giải mã được JPEG")
    return out


def score_bgr(bgr: np.ndarray, cfg: ThresholdSet) -> dict[str, Any] | None:
    """Chấm physics trên mặt chính. ``None`` khi không có mặt hoặc đo không ra."""
    found = detect_primary_face_details(bgr)
    if found is None:
        return None
    bbox, confidence, pts5 = found
    measured = analyze_face_physics_native(bgr, bbox, pts5, cfg)
    if measured is None:
        return None
    verdict = measured["verdict"]
    verdict_val = verdict.value if hasattr(verdict, "value") else str(verdict)
    return {
        "score": float(measured["score"]),
        "verdict": verdict_val,
        "face_confidence": round(float(confidence), 4),
        "cfa_kv_gap": measured.get("cfa_kv_gap"),
        "cd_srm_ratio": measured.get("cd_srm_ratio"),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Gom điểm physics theo nhãn nén. Bỏ qua hàng không có mặt."""
    buckets: dict[str, list[float]] = defaultdict(list)
    flagged: dict[str, int] = defaultdict(int)
    missed_face = 0
    for row in rows:
        if row.get("score") is None:
            missed_face += 1
            continue
        label = str(row["encode"])
        buckets[label].append(float(row["score"]))
        if row.get("verdict") == "suspicious_indication":
            flagged[label] += 1
    groups = []
    for label, scores in buckets.items():
        groups.append(
            {
                "encode": label,
                "n": len(scores),
                "mean_score": round(sum(scores) / len(scores), 4),
                "min_score": round(min(scores), 4),
                "max_score": round(max(scores), 4),
                "suspicious": int(flagged[label]),
            }
        )
    groups.sort(key=lambda item: item["encode"])
    return {"groups": groups, "no_face": missed_face, "rows": len(rows)}
