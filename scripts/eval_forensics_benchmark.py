"""Bộ chạy đánh giá chuẩn & hiệu chuẩn xác suất cho các detector ImageGuard.

Hỗ trợ cả bộ dữ liệu cục bộ lẫn các tập benchmark có bản quyền khi người dùng
tự cung cấp đường dẫn (``FaceForensics++``, ``DFDC``, ``WildDeepfake``,
``ModelForge``, hoặc manifest JSON/CSV tùy chỉnh).

Báo cáo đầy đủ:
- ROC-AUC (+ Cluster Bootstrap 95% CI theo video/danh tính), PR-AUC (AP), EER.
- TPR@FPR=1%, TPR@FPR=5%, TPR/FPR tại ngưỡng vận hành (+ Wilson 95% CI).
- Expected Calibration Error (ECE) và Brier Score trước/sau Temperature Scaling.
- Pixel F1 / IoU trung bình khi manifest có ground-truth mask.
- Cờ tuân thủ cỡ mẫu cổng thống kê Gates C/E (``n_clusters >= 299``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from imageguard.core.config import load_thresholds
from imageguard.core.models import ImageDocument
from imageguard.evaluation.benchmark_calibration import (
    BenchmarkItem,
    calibrate_and_summarize,
    load_dataset_manifest,
    pixel_f1_iou,
)
from imageguard.forensics.registry import load_method


def _read_bgr(path: Path) -> np.ndarray | None:
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _sample_video_frames(path: Path, n_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        frames: list[np.ndarray] = []
        while len(frames) < n_frames:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            frames.append(fr)
        cap.release()
        return frames
    indices = np.linspace(0, max(0, total - 1), num=min(n_frames, total), dtype=int)
    out: list[np.ndarray] = []
    for idx in indices.tolist():
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        if ok and fr is not None:
            out.append(fr)
    cap.release()
    return out


def _make_doc(path: Path, bgr: np.ndarray) -> ImageDocument:
    ext = path.suffix.lstrip(".").lower() or "png"
    fmt = "jpeg" if ext == "jpg" else ext
    return ImageDocument(
        array=bgr,
        width=int(bgr.shape[1]),
        height=int(bgr.shape[0]),
        channels=int(bgr.shape[2]) if bgr.ndim == 3 else 1,
        image_format=fmt,
        sha256="",
        file_bytes=path.stat().st_size if path.is_file() else 0,
        file_name=path.name,
    )


def evaluate_items(
    method_spec: str,
    items: list[BenchmarkItem],
    *,
    op_thresh: float | None = None,
    video_frames: int = 8,
    limit: int | None = None,
    n_bootstrap: int = 1000,
) -> dict[str, Any]:
    cfg = load_thresholds()
    detector = load_method(method_spec)
    if op_thresh is None:
        try:
            op_thresh = float(cfg.value(method_spec, "fake_thresh"))
        except KeyError:
            op_thresh = 0.5

    scores: list[float] = []
    labels: list[int] = []
    clusters: list[str] = []
    pixel_f1s: list[float] = []
    pixel_ious: list[float] = []
    skipped = 0
    rows = items[:limit] if limit is not None else items

    for item in rows:
        if item.media_type == "video":
            frames = _sample_video_frames(item.path, video_frames)
            f_scores: list[float] = []
            for fr in frames:
                res = detector.analyze(_make_doc(item.path, fr), cfg)
                if res.score is not None and np.isfinite(res.score):
                    f_scores.append(float(res.score))
            if not f_scores:
                skipped += 1
                continue
            sc = float(np.mean(f_scores))
        else:
            bgr = _read_bgr(item.path)
            if bgr is None:
                skipped += 1
                continue
            res = detector.analyze(_make_doc(item.path, bgr), cfg)
            if res.score is None or not np.isfinite(res.score):
                skipped += 1
                continue
            sc = float(res.score)
            if item.mask_path and item.mask_path.is_file() and res.heatmap is not None:
                gt = cv2.imdecode(
                    np.fromfile(str(item.mask_path), dtype=np.uint8),
                    cv2.IMREAD_GRAYSCALE,
                )
                if gt is not None:
                    if gt.shape != res.heatmap.shape:
                        gt = cv2.resize(
                            gt,
                            (res.heatmap.shape[1], res.heatmap.shape[0]),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    pm = pixel_f1_iou(res.heatmap, gt, threshold=0.5)
                    pixel_f1s.append(pm["f1"])
                    pixel_ious.append(pm["iou"])
        scores.append(sc)
        labels.append(item.label)
        clusters.append(item.cluster)

    summary = (
        calibrate_and_summarize(
            scores,
            labels,
            clusters,
            op_thresh=op_thresh,
            n_bootstrap=n_bootstrap,
        )
        if scores
        else {"n_total": 0}
    )
    summary["method"] = method_spec
    summary["skipped"] = skipped
    if pixel_f1s:
        summary["pixel_f1_mean"] = round(float(np.mean(pixel_f1s)), 4)
        summary["pixel_iou_mean"] = round(float(np.mean(pixel_ious)), 4)
        summary["pixel_n"] = len(pixel_f1s)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Đánh giá & hiệu chuẩn detector ImageGuard.")
    parser.add_argument("--method", required=True, help="Tên method trong registry (vd. deepfake_effort, splicing_trufor)")
    parser.add_argument("--dataset", type=Path, required=True, help="Đường dẫn thư mục dataset hoặc manifest JSON/CSV")
    parser.add_argument(
        "--layout",
        default="auto",
        choices=("auto", "json", "csv", "ffpp", "dfdc", "wilddeepfake", "modelforge"),
    )
    parser.add_argument("--op-thresh", type=float, default=None)
    parser.add_argument("--video-frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None, help="Lưu báo cáo JSON")
    args = parser.parse_args(argv)

    items = load_dataset_manifest(args.dataset, layout=args.layout)
    report = evaluate_items(
        args.method,
        items,
        op_thresh=args.op_thresh,
        video_frames=args.video_frames,
        limit=args.limit,
        n_bootstrap=args.bootstrap,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
