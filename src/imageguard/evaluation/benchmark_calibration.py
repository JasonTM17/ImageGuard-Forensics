"""Đánh giá hiệu chuẩn xác suất, khoảng tin cậy 95% và bộ nạp chuẩn dữ liệu ngoài.

Mở rộng ``imageguard.evaluation.deepfake_metrics`` cho chuẩn báo cáo học thuật
(Gates C/E: FaceForensics++, DFDC, WildDeepfake, CASIA v2.0, ModelForge):
- **Brier Score** + **Expected Calibration Error (ECE)** trước/sau Temperature Scaling.
- **Wilson 95% CI** cho tỷ lệ TPR / FPR tại ngưỡng vận hành.
- **Cluster Bootstrap 95% CI** theo video / danh tính (chống rò rỉ khung hình).
- **Pixel F1 / IoU** cho bản đồ định vị vùng giả mạo (`TruFor`, Copy-Move, BiSeNet).
- **Bộ nạp manifest chuẩn** cho `FaceForensics++`, `DFDC`, `WildDeepfake`,
  `ModelForge` và tệp JSON/CSV tùy chỉnh.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from imageguard.evaluation.deepfake_metrics import (
    apply_temperature,
    auc_rank,
    average_precision,
    cluster_bootstrap_ci,
    eer,
    expected_calibration_error,
    fit_temperature,
    tpr_at_fpr,
)

GATE_C_MIN_CLUSTERS = 299  # Ngưỡng cỡ mẫu video/danh tính cho cổng thống kê Gates C/E
_Z_95 = 1.959963984540054


@dataclass(frozen=True, slots=True)
class BenchmarkItem:
    """Một mẫu đánh giá có nhãn (ảnh hoặc video) kèm nhóm cụm (video/danh tính)."""

    path: Path
    label: int  # 0 = authentic/real, 1 = manipulated/fake
    cluster: str
    mask_path: Path | None = None
    subset: str = ""
    media_type: str = "image"  # "image" | "video"


def brier_score(
    probs: np.ndarray | list[float],
    labels: np.ndarray | list[int],
) -> float:
    """Brier score ``mean((p - y)^2)`` (càng thấp càng tốt; 0 là hoàn hảo)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.ndim != 1 or p.size == 0 or p.size != y.size:
        raise ValueError("probs và labels phải là mảng 1D cùng độ dài khác rỗng")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("probs và labels không được chứa NaN/inf")
    return float(np.mean((p - y) ** 2))


def wilson_ci(successes: int, total: int, z: float = _Z_95) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score (mặc định 95%) cho tỷ lệ ``successes / total``."""
    if total <= 0:
        return (float("nan"), float("nan"))
    if successes < 0 or successes > total:
        raise ValueError(f"successes={successes} ngoài miền [0, {total}]")
    n = float(total)
    p = float(successes) / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def prob_to_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Chuyển xác suất ``[0, 1]`` sang logit ổn định số học cho Temperature Scaling."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def pixel_f1_iou(
    prob_map: np.ndarray,
    gt_mask: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Tính F1, IoU, Precision, Recall mức pixel giữa bản đồ dự đoán và ground-truth."""
    pred = np.asarray(prob_map, dtype=np.float32) >= float(threshold)
    gt = np.asarray(gt_mask) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"shape lệch: pred={pred.shape} vs gt={gt.shape}")
    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    return {
        "f1": round(f1, 4),
        "iou": round(iou, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def calibrate_and_summarize(
    scores: np.ndarray | list[float],
    labels: np.ndarray | list[int],
    clusters: np.ndarray | list[str] | None = None,
    *,
    op_thresh: float = 0.5,
    is_logit: bool = False,
    n_bootstrap: int = 1000,
    seed: int = 20261207,
) -> dict[str, Any]:
    """Tổng hợp đầy đủ chỉ số phân loại, hiệu chuẩn (Temperature Scaling) và 95% CI."""
    raw = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if is_logit:
        logits = raw
        probs = apply_temperature(logits, 1.0)
    else:
        probs = np.clip(raw, 0.0, 1.0)
        logits = prob_to_logit(probs)

    n_total = len(y)
    n_fake = int((y == 1).sum())
    n_real = int((y == 0).sum())
    cl = (
        np.asarray(clusters)
        if clusters is not None
        else np.asarray([f"item_{i}" for i in range(n_total)])
    )
    n_clusters = len(set(cl.tolist()))

    auc = float(auc_rank(probs, y))
    ap = float(average_precision(probs, y))
    err_rate = float(eer(probs, y))
    tpr_1 = float(tpr_at_fpr(probs, y, 0.01))
    tpr_5 = float(tpr_at_fpr(probs, y, 0.05))

    if n_clusters >= 4 and n_fake > 0 and n_real > 0:
        ci_lo, ci_hi = cluster_bootstrap_ci(
            probs, y, cl, auc_rank, n=n_bootstrap, seed=seed
        )
        auc_ci95 = [round(float(ci_lo), 4), round(float(ci_hi), 4)]
    else:
        auc_ci95 = [None, None]

    tp = int(((probs >= op_thresh) & (y == 1)).sum())
    fp = int(((probs >= op_thresh) & (y == 0)).sum())
    op_tpr = tp / n_fake if n_fake else float("nan")
    op_fpr = fp / n_real if n_real else float("nan")
    tpr_ci = wilson_ci(tp, n_fake) if n_fake else (float("nan"), float("nan"))
    fpr_ci = wilson_ci(fp, n_real) if n_real else (float("nan"), float("nan"))

    ece_raw = float(expected_calibration_error(probs, y))
    brier_raw = brier_score(probs, y)
    if n_fake > 0 and n_real > 0:
        temp = float(fit_temperature(logits, y))
        cal_probs = apply_temperature(logits, temp)
        ece_cal = float(expected_calibration_error(cal_probs, y))
        brier_cal = brier_score(cal_probs, y)
    else:
        temp = 1.0
        ece_cal = ece_raw
        brier_cal = brier_raw

    return {
        "n_total": n_total,
        "n_real": n_real,
        "n_fake": n_fake,
        "n_clusters": n_clusters,
        "gate_c_min_clusters": GATE_C_MIN_CLUSTERS,
        "gate_c_power_met": n_clusters >= GATE_C_MIN_CLUSTERS,
        "auc": round(auc, 4) if math.isfinite(auc) else None,
        "auc_ci95": auc_ci95,
        "ap": round(ap, 4) if math.isfinite(ap) else None,
        "eer": round(err_rate, 4) if math.isfinite(err_rate) else None,
        "tpr_at_fpr_1pct": round(tpr_1, 4) if math.isfinite(tpr_1) else None,
        "tpr_at_fpr_5pct": round(tpr_5, 4) if math.isfinite(tpr_5) else None,
        "op_thresh": round(float(op_thresh), 4),
        "op_tp": tp,
        "op_fp": fp,
        "op_tpr": round(op_tpr, 4) if math.isfinite(op_tpr) else None,
        "op_tpr_wilson95": [round(tpr_ci[0], 4), round(tpr_ci[1], 4)]
        if math.isfinite(tpr_ci[0])
        else [None, None],
        "op_fpr": round(op_fpr, 4) if math.isfinite(op_fpr) else None,
        "op_fpr_wilson95": [round(fpr_ci[0], 4), round(fpr_ci[1], 4)]
        if math.isfinite(fpr_ci[0])
        else [None, None],
        "ece_raw": round(ece_raw, 4),
        "brier_raw": round(brier_raw, 4),
        "temperature": round(temp, 4),
        "ece_calibrated": round(ece_cal, 4),
        "brier_calibrated": round(brier_cal, 4),
    }


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def load_dataset_manifest(
    root: Path | str,
    *,
    layout: str = "auto",
) -> list[BenchmarkItem]:
    """Nạp danh sách mẫu có nhãn từ manifest JSON/CSV hoặc cây thư mục chuẩn.

    Hỗ trợ các chuẩn dữ liệu có bản quyền (khi người dùng tự cấp đường dẫn cục bộ):
    - ``ffpp``: FaceForensics++ (``original_sequences/`` + ``manipulated_sequences/``).
    - ``dfdc``: Deepfake Detection Challenge (``metadata.json`` có ``label: REAL|FAKE``).
    - ``wilddeepfake``: ``{train,test}/{real,fake}/...``.
    - ``modelforge``: cặp ``*_O.*``, ``*_F.*``, ``*_M.*`` kèm ground-truth mask.
    - ``json`` / ``csv``: manifest tường minh ``path,label[,cluster,mask_path,subset]``.
    """
    base = Path(root)
    if not base.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn dataset: {base}")

    resolved = layout.strip().lower()
    if resolved == "auto":
        if base.is_file() and base.suffix.lower() == ".json":
            resolved = "json"
        elif base.is_file() and base.suffix.lower() == ".csv":
            resolved = "csv"
        elif (base / "metadata.json").is_file():
            resolved = "dfdc"
        elif (base / "original_sequences").is_dir() and (
            base / "manipulated_sequences"
        ).is_dir():
            resolved = "ffpp"
        elif any((base / split / "real").is_dir() for split in ("test", "train")) or (
            (base / "real").is_dir() and (base / "fake").is_dir()
        ):
            resolved = "wilddeepfake"
        elif list(base.glob("*_F.*")):
            resolved = "modelforge"
        else:
            raise ValueError(
                f"Không nhận diện được layout dataset tại {base}; chỉ định rõ layout=..."
            )

    items: list[BenchmarkItem] = []
    if resolved == "json":
        rows = json.loads(base.read_text(encoding="utf-8"))
        parent = base.parent
        for row in rows:
            p = Path(row["path"])
            if not p.is_absolute():
                p = parent / p
            mp = row.get("mask_path")
            mask_p = (parent / mp if not Path(mp).is_absolute() else Path(mp)) if mp else None
            mtype = "video" if p.suffix.lower() in _VIDEO_EXTS else "image"
            items.append(
                BenchmarkItem(
                    path=p,
                    label=int(row["label"]),
                    cluster=str(row.get("cluster", p.stem)),
                    mask_path=mask_p,
                    subset=str(row.get("subset", "")),
                    media_type=mtype,
                )
            )
        return items

    if resolved == "csv":
        parent = base.parent
        with base.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                p = Path(row["path"])
                if not p.is_absolute():
                    p = parent / p
                mp = row.get("mask_path") or ""
                mask_p = (
                    (parent / mp if not Path(mp).is_absolute() else Path(mp))
                    if mp
                    else None
                )
                mtype = "video" if p.suffix.lower() in _VIDEO_EXTS else "image"
                items.append(
                    BenchmarkItem(
                        path=p,
                        label=int(row["label"]),
                        cluster=str(row.get("cluster") or p.stem),
                        mask_path=mask_p,
                        subset=str(row.get("subset") or ""),
                        media_type=mtype,
                    )
                )
        return items

    if resolved == "dfdc":
        meta = json.loads((base / "metadata.json").read_text(encoding="utf-8"))
        for fname, info in sorted(meta.items()):
            p = base / fname
            if not p.is_file():
                continue
            lbl = 1 if str(info.get("label", "")).upper() == "FAKE" else 0
            orig = str(info.get("original") or fname)
            items.append(
                BenchmarkItem(
                    path=p,
                    label=lbl,
                    cluster=Path(orig).stem,
                    subset="dfdc",
                    media_type="video" if p.suffix.lower() in _VIDEO_EXTS else "image",
                )
            )
        return items

    if resolved == "ffpp":
        for folder, lbl in (
            (base / "original_sequences", 0),
            (base / "manipulated_sequences", 1),
        ):
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.suffix.lower() in (_VIDEO_EXTS | _IMAGE_EXTS):
                    subset = p.relative_to(folder).parts[0] if p != folder else "ffpp"
                    # Video FF++ tên dạng 000_003.mp4 → cluster theo ID gốc đầu tiên
                    cluster = p.stem.split("_")[0]
                    items.append(
                        BenchmarkItem(
                            path=p,
                            label=lbl,
                            cluster=cluster,
                            subset=subset,
                            media_type="video"
                            if p.suffix.lower() in _VIDEO_EXTS
                            else "image",
                        )
                    )
        return items

    if resolved == "wilddeepfake":
        roots = [base / "test", base / "train"]
        if not any(r.is_dir() for r in roots):
            roots = [base]
        for subroot in roots:
            for cls_name, lbl in (("real", 0), ("fake", 1)):
                cls_dir = subroot / cls_name
                if not cls_dir.is_dir():
                    continue
                for p in sorted(cls_dir.rglob("*")):
                    if p.is_file() and p.suffix.lower() in (_IMAGE_EXTS | _VIDEO_EXTS):
                        cluster = p.parent.name if p.parent != cls_dir else p.stem
                        items.append(
                            BenchmarkItem(
                                path=p,
                                label=lbl,
                                cluster=cluster,
                                subset=f"{subroot.name}/{cls_name}",
                                media_type="video"
                                if p.suffix.lower() in _VIDEO_EXTS
                                else "image",
                            )
                        )
        return items

    if resolved == "modelforge":
        for orig in sorted(base.glob("*_O.*")):
            if orig.suffix.lower() not in _IMAGE_EXTS:
                continue
            stem = orig.stem[:-2]
            items.append(
                BenchmarkItem(
                    path=orig,
                    label=0,
                    cluster=stem,
                    subset="authentic",
                    media_type="image",
                )
            )
        for forged in sorted(base.glob("*_F.*")):
            if forged.suffix.lower() not in _IMAGE_EXTS:
                continue
            stem = forged.stem[:-2]
            mask_candidates = list(base.glob(f"{stem}_M.*"))
            mask_p = mask_candidates[0] if mask_candidates else None
            subset = stem.split("_")[0]
            items.append(
                BenchmarkItem(
                    path=forged,
                    label=1,
                    cluster=stem,
                    mask_path=mask_p,
                    subset=subset,
                    media_type="image",
                )
            )
        return items

    raise ValueError(f"layout không hỗ trợ: {layout!r}")
