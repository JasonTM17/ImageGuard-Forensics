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
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from imageguard.core import limits
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.models import ImageDocument
from imageguard.evaluation.benchmark_calibration import (
    BenchmarkItem,
    calibrate_and_summarize,
    load_dataset_manifest,
    pixel_f1_iou,
)
from imageguard.forensics.registry import load_method

_METHOD_THRESHOLD_KEYS: dict[str, tuple[str, str]] = {
    "keypoint": ("keypoint", "t_susp"),
    "block": ("block", "min_area_frac"),
    "ela": ("ela", "indication_p99"),
    "freq": ("freq", "blockiness_t"),
    "noise": ("noise", "min_outlier_frac"),
    "noise_local": ("noise", "local_min_frac"),
    "splicing": ("splicing", "overlap_frac"),
    "splicing_trufor": ("splicing_trufor", "fake_thresh"),
    "deepfake": ("deepfake", "score_thresh"),
    "deepfake_ml": ("deepfake_ml", "fake_thresh"),
    "deepfake_screen": ("deepfake_screen_coc", "fake_thresh"),
    "deepfake_sbi": ("deepfake_sbi", "fake_thresh"),
    "deepfake_effort": ("deepfake_effort", "fake_thresh"),
    "deepfake_ensemble": ("deepfake_ensemble", "fake_thresh"),
    "deepfake_physics": ("deepfake_physics", "fake_thresh"),
}


def resolve_op_thresh(method_spec: str, cfg: ThresholdSet) -> float:
    """Tra ngưỡng vận hành chuẩn xác từ ``configs/thresholds.yaml`` theo method."""
    if method_spec not in _METHOD_THRESHOLD_KEYS:
        raise KeyError(
            f"Không có ánh xạ op_thresh trong thresholds.yaml cho method {method_spec!r}"
        )
    section, key = _METHOD_THRESHOLD_KEYS[method_spec]
    return float(cfg.value(section, key))


def _normalize_score_and_thresh(
    method_spec: str,
    raw_scores: list[float],
    raw_op_thresh: float,
    cfg: ThresholdSet,
) -> tuple[list[float], float]:
    """Chuẩn hóa điểm heuristic không thuộc [0, 1] (vd. đếm inliers ``keypoint``)."""
    if method_spec != "keypoint":
        return raw_scores, float(raw_op_thresh)
    ref = float(cfg.value("keypoint", "t_susp"))
    scale = ref if ref > 0.0 else 1.0
    norm_scores = [
        max(0.0, float(s)) / (max(0.0, float(s)) + scale) for s in raw_scores
    ]
    t_pos = max(0.0, float(raw_op_thresh))
    norm_thresh = t_pos / (t_pos + scale)
    return norm_scores, norm_thresh


def _read_image_bounded(path: Path, flags: int) -> np.ndarray | None:
    """Đọc và giải mã ảnh có kiểm tra giới hạn kích thước file và pixel header."""
    if not path.is_file():
        return None
    try:
        if path.stat().st_size > limits.MAX_FILE_BYTES:
            return None
        chunks: list[bytes] = []
        total = 0
        with path.open("rb") as fh:
            while total <= limits.MAX_FILE_BYTES:
                chunk = fh.read(min(1024 * 1024, limits.MAX_FILE_BYTES - total + 1))
                if not chunk:
                    break
                total += len(chunk)
                if total > limits.MAX_FILE_BYTES:
                    return None
                chunks.append(chunk)
        raw = b"".join(chunks)
    except OSError:
        return None
    if not raw:
        return None
    try:
        with Image.open(BytesIO(raw)) as probe:
            w, h = probe.size
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
        return None
    if (
        w <= 0
        or h <= 0
        or w * h > limits.MAX_PIXELS
        or max(w, h) > limits.MAX_DECODE_SIDE
    ):
        return None
    return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), flags)


def _read_bgr(path: Path) -> np.ndarray | None:
    return _read_image_bounded(path, cv2.IMREAD_COLOR)


def _read_gray(path: Path) -> np.ndarray | None:
    return _read_image_bounded(path, cv2.IMREAD_GRAYSCALE)


def _sample_video_frames(path: Path, n_frames: int) -> list[np.ndarray]:
    if n_frames <= 0:
        return []
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return []
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            frames: list[np.ndarray] = []
            while len(frames) < n_frames:
                if not cap.grab():
                    break
                ok, fr = cap.retrieve()
                if not ok or fr is None or fr.size == 0:
                    break
                frames.append(fr)
            return frames
        targets = sorted(
            set(
                np.linspace(
                    0, max(0, total - 1), num=min(n_frames, total), dtype=int
                ).tolist()
            )
        )
        out: list[np.ndarray] = []
        target_set = set(targets)
        max_idx = targets[-1] if targets else -1
        cur = 0
        while cur <= max_idx:
            if not cap.grab():
                break
            if cur in target_set:
                ok, fr = cap.retrieve()
                if ok and fr is not None and fr.size > 0:
                    out.append(fr)
            cur += 1
        return out
    finally:
        cap.release()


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
    temperature: float | None = None,
) -> dict[str, Any]:
    cfg = load_thresholds()
    detector = load_method(method_spec)
    raw_op_thresh = (
        float(op_thresh)
        if op_thresh is not None
        else resolve_op_thresh(method_spec, cfg)
    )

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
            if item.label == 1 and item.mask_path and item.mask_path.is_file():
                gt = _read_gray(item.mask_path)
                if gt is not None:
                    if res.heatmap is None:
                        pixel_f1s.append(0.0)
                        pixel_ious.append(0.0)
                    else:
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

    norm_scores, norm_op_thresh = _normalize_score_and_thresh(
        method_spec, scores, raw_op_thresh, cfg
    )
    summary = (
        calibrate_and_summarize(
            norm_scores,
            labels,
            clusters,
            op_thresh=norm_op_thresh,
            n_bootstrap=n_bootstrap,
            temperature=temperature,
        )
        if norm_scores
        else {"n_total": 0}
    )
    summary["method"] = method_spec
    summary["skipped"] = skipped
    if method_spec == "keypoint":
        summary["op_thresh_raw"] = round(raw_op_thresh, 4)
        summary["score_normalization"] = "x / (x + keypoint.t_susp)"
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
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Nhiệt độ Temperature Scaling đã fit trên validation split (ADR-014)",
    )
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
        temperature=args.temperature,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
