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
    OUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _draw_chart(summary["groups"], OUT_CHART)
    return payload


def _draw_chart(groups: list[dict], path: Path) -> None:
    from imageguard.evaluation.face_swap_demo import _load_plate_font

    path.parent.mkdir(parents=True, exist_ok=True)
    width, height = 960, 480
    image = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(image)

    title_font = _load_plate_font(20, bold=True)
    sub_font = _load_plate_font(13)
    label_font = _load_plate_font(15, bold=True)
    val_font = _load_plate_font(15, bold=True)
    small_font = _load_plate_font(13)

    draw.rectangle([0, 0, width, 68], fill=(15, 23, 42))
    draw.text(
        (28, 12),
        "Mini-benchmark deepfake_physics trên 16 ảnh Caught on Camera (người khác)",
        fill=(248, 250, 252),
        font=title_font,
    )
    draw.text(
        (28, 40),
        "So sánh điểm trung bình và tỉ lệ nghi vấn theo mức nén: PNG gốc → JPEG q95 → JPEG q70",
        fill=(148, 163, 184),
        font=sub_font,
    )
    if not groups:
        draw.text(
            (28, 110), "Không có khuôn mặt để chấm.", fill=(15, 23, 42), font=label_font
        )
        image.save(path)
        return

    order = ("png", "jpeg_q95", "jpeg_q70")
    by_enc = {str(item["encode"]): item for item in groups}
    ordered = [by_enc[k] for k in order if k in by_enc] + [
        item for item in groups if str(item["encode"]) not in order
    ]
    labels_vi = {
        "png": "PNG gốc",
        "jpeg_q95": "JPEG q95",
        "jpeg_q70": "JPEG q70",
    }
    colors = {
        "png": (21, 128, 61),
        "jpeg_q95": (29, 78, 216),
        "jpeg_q70": (217, 119, 6),
    }

    plot_left, plot_right = 110, width - 70
    top, base = 115, 375
    span = base - top
    y_max = 0.20
    peak = max([item["mean_score"] for item in ordered] + [0.05])
    while peak > y_max - 0.02:
        y_max = round(y_max + 0.05, 2)

    for step_idx in range(5):
        tick_val = y_max * step_idx / 4.0
        ty = base - round(span * (tick_val / y_max))
        line_c = (148, 163, 184) if step_idx == 0 else (226, 232, 240)
        draw.line([(plot_left, ty), (plot_right, ty)], fill=line_c, width=1)
        tick_txt = f"{tick_val:.2f}".replace(".", ",")
        draw.text((48, ty - 8), tick_txt, fill=(71, 85, 105), font=small_font)

    bar_w = 150
    gap = 120
    n_bars = len(ordered)
    total_w = n_bars * bar_w + max(0, n_bars - 1) * gap
    origin_x = plot_left + max(20, (plot_right - plot_left - total_w) // 2)

    for index, item in enumerate(ordered):
        enc = str(item["encode"])
        x0 = origin_x + index * (bar_w + gap)
        x1 = x0 + bar_w
        cx = (x0 + x1) // 2
        val = float(item["mean_score"])
        bar_h = max(4, round(span * (val / y_max)))
        y0 = base - bar_h
        bar_col = colors.get(enc, (30, 64, 175))
        draw.rectangle([x0, y0, x1, base], fill=bar_col)

        val_txt = f"{val:.3f}".replace(".", ",")
        draw.text(
            (cx, y0 - 24),
            val_txt,
            fill=(15, 23, 42),
            font=val_font,
            anchor="ma",
        )
        draw.text(
            (cx, base + 12),
            labels_vi.get(enc, enc),
            fill=(15, 23, 42),
            font=label_font,
            anchor="ma",
        )
        draw.text(
            (cx, base + 36),
            f"Nghi vấn: {item['suspicious']}/{item['n']}",
            fill=(71, 85, 105),
            font=small_font,
            anchor="ma",
        )

    draw.text(
        (28, height - 28),
        "Nguồn: 16 ảnh người khác trong data/deepfake-coc-pilot (nén 4:2:0 làm tăng điểm nền JPEG và suy giảm CFA).",
        fill=(100, 116, 139),
        font=small_font,
    )
    image.save(path)


if __name__ == "__main__":
    run()
