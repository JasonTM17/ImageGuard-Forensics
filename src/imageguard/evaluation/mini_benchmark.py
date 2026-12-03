"""Mini-benchmark deepfake_physics trên ảnh có sẵn và bản nén JPEG."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.forensics.ml.deepfake_physics import analyze_face_physics_native
from imageguard.forensics.ml.face_detect import detect_primary_face_details


def configuration_id_from_member(member: str) -> str:
    """Lấy mã cấu hình từ đường dẫn ``benchmark_inputs/<cấu hình>/real|fake``."""
    marker = "benchmark_inputs/"
    if marker not in member:
        raise ValueError(f"member không có {marker}: {member}")
    rest = member.split(marker, 1)[1]
    for split in ("/real/", "/fake/"):
        if split in rest:
            return rest.split(split, 1)[0]
    raise ValueError(f"member không có nhánh real/fake: {member}")


def load_angle_table(csv_path: Path) -> dict[str, dict[str, int | None]]:
    """Đọc góc từ configurations.csv. Ô trống giữ ``None``, không suy diễn."""
    table: dict[str, dict[str, int | None]] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            config_id = row.get("configuration_id") or ""
            if not config_id:
                continue

            def _angle(raw: str | None) -> int | None:
                text = (raw or "").strip()
                if not text:
                    return None
                return int(text)

            table[config_id] = {
                "horizontal_angle_deg": _angle(row.get("horizontal_angle_deg")),
                "vertical_angle_deg": _angle(row.get("vertical_angle_deg")),
            }
    return table


def case_tags(case: dict[str, Any], angles: dict[str, dict[str, int | None]]) -> dict[str, Any]:
    """Nhãn lấy từ cases.json và configurations.csv. Không bịa kính hay góc."""
    config = configuration_id_from_member(str(case["member"]))
    tags: dict[str, Any] = {
        "source": f"data/deepfake-coc-pilot/{case['file']}",
        "member": case["member"],
        "label": case["label"],
        "condition": case["condition"],
        "configuration": config,
        "source_video_id": case.get("source_video_id"),
    }
    known = angles.get(config)
    if known is not None:
        if known["horizontal_angle_deg"] is not None:
            tags["horizontal_angle_deg"] = known["horizontal_angle_deg"]
        if known["vertical_angle_deg"] is not None:
            tags["vertical_angle_deg"] = known["vertical_angle_deg"]
    if "glasses" in case:
        tags["glasses"] = case["glasses"]
    return tags


def load_case_index(path: Path) -> dict[str, dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    return {str(item["file"]): item for item in cases}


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
