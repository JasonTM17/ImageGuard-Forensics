"""Chấm deepfake_physics trên ảnh CoC có sẵn, rồi nén JPEG q95 và q70.

Kết quả ghi vào docs/report/mini_benchmark.json và biểu đồ cột cạnh đó.
Ảnh lấy từ data/deepfake-coc-pilot (người khác, nhiều góc), không dùng ảnh
camera của máy tác giả.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from imageguard.core.config import load_thresholds
from imageguard.evaluation.mini_benchmark import (
    case_tags,
    jpeg_roundtrip,
    load_angle_table,
    load_case_index,
    score_bgr,
    summarize_rows,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "deepfake-coc-pilot"
OUT_JSON = ROOT / "docs" / "report" / "mini_benchmark.json"
OUT_CHART = ROOT / "docs" / "report" / "figures" / "v2" / "fig_23_mini_benchmark.png"
ENCODES = (("png", None), ("jpeg_q95", 95), ("jpeg_q70", 70))


def _load_bgr(path: Path) -> np.ndarray | None:
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def collect_sources(limit: int = 18) -> list[Path]:
    files = sorted(SOURCE_DIR.glob("case-*.png"))
    return files[:limit]


def run(limit: int = 18) -> dict:
    cfg = load_thresholds()
    case_index = load_case_index(SOURCE_DIR / "cases.json")
    angles = load_angle_table(SOURCE_DIR / "configurations.csv")
    rows: list[dict] = []
    for path in collect_sources(limit):
        case = case_index.get(path.name)
        if case is None:
            continue
        tags = case_tags(case, angles)
        bgr = _load_bgr(path)
        if bgr is None:
            continue
        for label, quality in ENCODES:
            view = bgr if quality is None else jpeg_roundtrip(bgr, quality)
            measured = score_bgr(view, cfg)
            rows.append(
                {
                    **tags,
                    "file": path.name,
                    "encode": label,
                    "score": None if measured is None else measured["score"],
                    "verdict": None if measured is None else measured["verdict"],
                    "face_confidence": None
                    if measured is None
                    else measured["face_confidence"],
                    "cfa_kv_gap": None if measured is None else measured["cfa_kv_gap"],
                    "cd_srm_ratio": None
                    if measured is None
                    else measured["cd_srm_ratio"],
                }
            )
            print(path.name, label, rows[-1]["verdict"], rows[-1]["score"], flush=True)
    summary = summarize_rows(rows)
    payload = {
        "source": "data/deepfake-coc-pilot/case-*.png",
        "detector": "deepfake_physics",
        "note": (
            "Ảnh Caught on Camera có sẵn trong repo, không phải ảnh webcam tác giả. "
            "JPEG q95 và q70 là nén lại từ PNG gốc. Đây là sàng lọc kỹ thuật, "
            "không phải chứng nhận mọi khuôn mặt ngoài đời."
        ),
        "summary": summary,
        "rows": rows,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _draw_chart(summary["groups"], OUT_CHART)
    return payload


def _draw_chart(groups: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 960, 480
    image = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, width, 56], fill=(15, 23, 42))
    draw.text(
        (24, 16),
        "deepfake_physics trên ảnh CoC (người khác) — PNG / JPEG q95 / JPEG q70",
        fill=(248, 250, 252),
    )
    if not groups:
        draw.text((24, 100), "Không có mặt để chấm.", fill=(15, 23, 42))
        image.save(path)
        return
    top = 90
    base = 400
    span = base - top
    peak = max(item["mean_score"] for item in groups) or 1.0
    peak = max(peak, 0.05)
    gap = 40
    bar_w = 120
    origin_x = 80
    for index, item in enumerate(groups):
        x0 = origin_x + index * (bar_w + gap)
        bar_h = int(span * (item["mean_score"] / peak))
        y0 = base - bar_h
        draw.rectangle([x0, y0, x0 + bar_w, base], fill=(30, 64, 175))
        draw.text((x0, base + 12), item["encode"], fill=(15, 23, 42))
        draw.text(
            (x0, y0 - 22),
            f"{item['mean_score']:.3f}".replace(".", ","),
            fill=(15, 23, 42),
        )
        draw.text(
            (x0, base + 32),
            f"nghi vấn {item['suspicious']}/{item['n']}",
            fill=(71, 85, 105),
        )
    image.save(path)


if __name__ == "__main__":
    run()
