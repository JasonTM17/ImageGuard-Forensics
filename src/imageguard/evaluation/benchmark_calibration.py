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
_MAX_MANIFEST_BYTES = 32 * 1024 * 1024  # 32 MiB — chặn manifest JSON/CSV phình lớn
_MAX_MANIFEST_ROWS = 100_000
_CALIBRATION_INSAMPLE_NOTE = (
    "temperature fit in-sample trên chính tập đang chấm — KHÔNG phải hiệu chuẩn "
    "validation (ADR-014); ece_calibrated_insample chỉ để chẩn đoán. Muốn có "
    "ece_calibrated thật: truyền temperature= (đã fit trên validation split)."
)
_CALIBRATION_VAL_NOTE = (
    "temperature truyền vào đã fit trên validation split (out-of-sample, ADR-014)"
)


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
    temperature: float | None = None,
) -> dict[str, Any]:
    """Tổng hợp đầy đủ chỉ số phân loại, hiệu chuẩn (Temperature Scaling) và 95% CI.

    Tuân thủ ADR-014: chỉ khi ``temperature`` (đã fit trên validation tách biệt)
    được truyền vào thì ``temperature`` / ``ece_calibrated`` / ``brier_calibrated``
    mới có giá trị số; mặc định (``None``) giữ các trường đó là ``None`` và ghi
    kết quả fit tại chỗ vào ``*_insample*`` kèm ``calibration_note``.
    """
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
    if temperature is not None:
        cal_probs = apply_temperature(logits, temperature)
        temp_out: float | None = round(float(temperature), 4)
        ece_cal_out: float | None = round(float(expected_calibration_error(cal_probs, y)), 4)
        brier_cal_out: float | None = round(brier_score(cal_probs, y), 4)
        temp_insample_out: float | None = None
        ece_insample_out: float | None = None
        brier_insample_out: float | None = None
        calib_note = _CALIBRATION_VAL_NOTE
    else:
        if n_fake > 0 and n_real > 0:
            t_fit = float(fit_temperature(logits, y))
            cal_probs = apply_temperature(logits, t_fit)
            ece_insample = float(expected_calibration_error(cal_probs, y))
            brier_insample = brier_score(cal_probs, y)
        else:
            t_fit = 1.0
            ece_insample = ece_raw
            brier_insample = brier_raw
        temp_out = None
        ece_cal_out = None
        brier_cal_out = None
        temp_insample_out = round(t_fit, 4)
        ece_insample_out = round(ece_insample, 4)
        brier_insample_out = round(brier_insample, 4)
        calib_note = _CALIBRATION_INSAMPLE_NOTE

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
        "temperature": temp_out,
        "ece_calibrated": ece_cal_out,
        "brier_calibrated": brier_cal_out,
        "temperature_insample_fit": temp_insample_out,
        "ece_calibrated_insample": ece_insample_out,
        "brier_calibrated_insample": brier_insample_out,
        "calibration_note": calib_note,
    }


_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def _read_manifest_text(path: Path, *, max_bytes: int | None = None) -> str:
    """Đọc tệp manifest với giới hạn kích thước byte chống DoS bộ nhớ."""
    limit = _MAX_MANIFEST_BYTES if max_bytes is None else max_bytes
    size = path.stat().st_size
    if size > limit:
        raise ValueError(
            f"Manifest quá lớn ({size} bytes > giới hạn {limit} bytes): {path.name}"
        )
    chunks: list[bytes] = []
    total = 0
    with path.open("rb") as fh:
        while total <= limit:
            chunk = fh.read(min(1024 * 1024, limit - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(
                    f"Manifest vượt giới hạn kích thước {limit} bytes: {path.name}"
                )
            chunks.append(chunk)
    return b"".join(chunks).decode("utf-8")


def _resolve_under_root(
    root_resolved: Path, raw_path: str | Path, *, label: str
) -> Path:
    """Giải đường dẫn mẫu/mask và bắt buộc nằm trọn trong ``root_resolved``."""
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise ValueError(f"Đường dẫn {label} trong manifest không được rỗng")
    cand = Path(raw_str)
    resolved = cand.resolve() if cand.is_absolute() else (root_resolved / cand).resolve()
    if resolved == root_resolved or not resolved.is_relative_to(root_resolved):
        raise ValueError(f"Đường dẫn {label} vượt khỏi thư mục dataset: {raw_path!r}")
    return resolved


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
        dataset_root = base.parent.resolve()
        rows = json.loads(_read_manifest_text(base))
        if not isinstance(rows, list):
            raise ValueError("Manifest JSON phải là mảng các đối tượng")
        if len(rows) > _MAX_MANIFEST_ROWS:
            raise ValueError(
                f"Manifest vượt giới hạn số dòng ({len(rows)} > {_MAX_MANIFEST_ROWS})"
            )
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError("Mỗi phần tử trong manifest JSON phải là object")
            p = _resolve_under_root(dataset_root, row["path"], label="mẫu")
            mp = row.get("mask_path")
            mask_p = (
                _resolve_under_root(dataset_root, mp, label="mask") if mp else None
            )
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
        dataset_root = base.parent.resolve()
        csv_text = _read_manifest_text(base)
        for row_idx, row in enumerate(csv.DictReader(csv_text.splitlines()), start=1):
            if row_idx > _MAX_MANIFEST_ROWS:
                raise ValueError(
                    f"Manifest CSV vượt giới hạn số dòng (>{_MAX_MANIFEST_ROWS})"
                )
            p = _resolve_under_root(dataset_root, row["path"], label="mẫu")
            mp = row.get("mask_path") or ""
            mask_p = (
                _resolve_under_root(dataset_root, mp, label="mask") if mp else None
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
        dataset_root = base.resolve()
        meta_path = dataset_root / "metadata.json"
        if not meta_path.resolve().is_relative_to(dataset_root):
            raise ValueError("Đường dẫn metadata.json vượt khỏi thư mục dataset")
        meta = json.loads(_read_manifest_text(meta_path))
        if not isinstance(meta, dict):
            raise ValueError("DFDC metadata.json phải là mapping JSON")
        if len(meta) > _MAX_MANIFEST_ROWS:
            raise ValueError(
                f"DFDC metadata vượt giới hạn số mục ({len(meta)} > {_MAX_MANIFEST_ROWS})"
            )
        for fname, info in sorted(meta.items()):
            if not isinstance(info, dict):
                raise TypeError("Mỗi mục trong DFDC metadata.json phải là object")
            p = _resolve_under_root(dataset_root, fname, label="dfdc")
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
        dataset_root = base.resolve()
        for folder, lbl in (
            (base / "original_sequences", 0),
            (base / "manipulated_sequences", 1),
        ):
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob("*")):
                if p.is_file() and p.suffix.lower() in (_VIDEO_EXTS | _IMAGE_EXTS):
                    if not p.resolve().is_relative_to(dataset_root):
                        raise ValueError(
                            f"Đường dẫn mẫu vượt khỏi thư mục dataset: {p.name!r}"
                        )
                    if len(items) >= _MAX_MANIFEST_ROWS:
                        raise ValueError(
                            f"Dataset vượt giới hạn số mục (>{_MAX_MANIFEST_ROWS})"
                        )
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
        dataset_root = base.resolve()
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
                        if not p.resolve().is_relative_to(dataset_root):
                            raise ValueError(
                                f"Đường dẫn mẫu vượt khỏi thư mục dataset: {p.name!r}"
                            )
                        if len(items) >= _MAX_MANIFEST_ROWS:
                            raise ValueError(
                                f"Dataset vượt giới hạn số mục (>{_MAX_MANIFEST_ROWS})"
                            )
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
        dataset_root = base.resolve()
        for orig in sorted(base.glob("*_O.*")):
            if orig.suffix.lower() not in _IMAGE_EXTS:
                continue
            if not orig.resolve().is_relative_to(dataset_root):
                raise ValueError(
                    f"Đường dẫn mẫu vượt khỏi thư mục dataset: {orig.name!r}"
                )
            if len(items) >= _MAX_MANIFEST_ROWS:
                raise ValueError(
                    f"Dataset vượt giới hạn số mục (>{_MAX_MANIFEST_ROWS})"
                )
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
            if not forged.resolve().is_relative_to(dataset_root):
                raise ValueError(
                    f"Đường dẫn mẫu vượt khỏi thư mục dataset: {forged.name!r}"
                )
            if len(items) >= _MAX_MANIFEST_ROWS:
                raise ValueError(
                    f"Dataset vượt giới hạn số mục (>{_MAX_MANIFEST_ROWS})"
                )
            stem = forged.stem[:-2]
            mask_candidates = list(base.glob(f"{stem}_M.*"))
            mask_p = mask_candidates[0] if mask_candidates else None
            if mask_p is not None and not mask_p.resolve().is_relative_to(dataset_root):
                raise ValueError(
                    f"Đường dẫn mask vượt khỏi thư mục dataset: {mask_p.name!r}"
                )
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
