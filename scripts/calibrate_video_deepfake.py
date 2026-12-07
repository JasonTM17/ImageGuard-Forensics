"""Hiệu chuẩn (calibration) ngưỡng model deepfake trên dữ liệu video CÓ NHÃN.

Không train lại mạng — đo đúng thứ khoa học cần: với từng detector, tính
ROC-AUC trên điểm từng khung của các video real/fake đã biết nhãn, rồi chọn
ngưỡng tối đa Youden J (TPR−FPR) và xuất ``video_calibration.json`` để
scanner dùng qua ``python -m imageguard video --calibration <json>``.

Nguồn nhãn tự động (không cần gán tay):
  - SDFVD: ``sdfvd_real_vN.mp4`` = real, ``sdfvd_fake_vsN.mp4`` = fake
    (tải bằng scripts/fetch_deepfake_video_samples.py).
  - Clip tự quay: ``devN_recorded.mp4`` = real,
    ``devN_video/devN_recorded_deepfake.mp4`` = fake
    (tạo bởi scripts/demo_camera_video_deepfake.py).

Chạy:
  .\\.venv\\Scripts\\python.exe scripts\\calibrate_video_deepfake.py
  # rồi dùng ngưỡng đã hiệu chuẩn:
  .\\.venv\\Scripts\\python.exe -m imageguard video <clip.mp4> `
    --calibration data\\video_demo\\video_calibration.json

Cảnh báo phương pháp (ghi trong output): frame cùng video tương quan nên
AUC cấp khung lạc quan hơn thực tế; cỡ mẫu nhỏ — chỉ số minh hoạ quy trình,
không phải benchmark độ chính xác.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imageguard import __version__
from imageguard.core.config import Threshold, ThresholdSet, load_thresholds
from imageguard.core.paths import data_root
from imageguard.evaluation.deepfake_study import score_roc_auc
from imageguard.forensics.video import VideoDeepfakeScanner

CALIBRATION_METHODS = ("deepfake_ml", "deepfake_screen", "deepfake_effort")
_YAML_SECTION_BY_METHOD: dict[str, str] = {
    "deepfake_ml": "deepfake_ml",
    "deepfake_screen": "deepfake_screen_coc",
    "deepfake_effort": "deepfake_effort",
}
_MIN_FAKE_THRESH = 0.3  # sàn range khai báo của deepfake_ml.fake_thresh
_MAX_FAKE_THRESH = 1.0
# AUC dưới mức này thì ngưỡng Youden không đáng tin để override config
# (vd CoC Xception trên video camera thường — đúng domain màn hình).
_MIN_AUC_FOR_OVERRIDE = 0.6


def best_threshold(scores: list[float], labels: list[bool]) -> dict | None:
    """Ngưỡng tối đa Youden J trên tập điểm có nhãn (None khi thiếu lớp)."""
    if len(scores) != len(labels):
        raise ValueError("score và label lệch độ dài")
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    best = None
    for t in sorted(set(scores)):
        tp = sum(1 for s, y in zip(scores, labels, strict=True) if y and s >= t)
        fp = sum(1 for s, y in zip(scores, labels, strict=True) if not y and s >= t)
        tpr = tp / positives
        fpr = fp / negatives
        j = tpr - fpr
        candidate = {
            "threshold": round(float(t), 4),
            "tpr": round(tpr, 4),
            "fpr": round(fpr, 4),
            "youden_j": round(j, 4),
            "balanced_accuracy": round((tpr + (1.0 - fpr)) / 2.0, 4),
        }
        if (
            best is None
            or candidate["youden_j"] > best["youden_j"]
            or (
                candidate["youden_j"] == best["youden_j"]
                and candidate["threshold"] > best["threshold"]
            )
        ):
            best = candidate
    return best


def _pairs_from_sdfvd(samples_dir: Path) -> list[tuple[Path, bool]]:
    items: list[tuple[Path, bool]] = []
    items += [(p, False) for p in sorted(samples_dir.glob("sdfvd_real_v*.mp4"))]
    items += [(p, True) for p in sorted(samples_dir.glob("sdfvd_fake_vs*.mp4"))]
    return items


def _pairs_from_recorded(clips_dir: Path) -> list[tuple[Path, bool]]:
    items: list[tuple[Path, bool]] = []
    for p in sorted(clips_dir.glob("dev*_recorded.mp4")):
        items.append((p, False))
    for p in sorted(clips_dir.glob("dev*_video/*_deepfake.mp4")):
        items.append((p, True))
    return items


def collect_scores(
    pairs: list[tuple[Path, bool]],
    max_frames: int,
    cfg,
    progress=None,
) -> dict[str, dict[str, list]]:
    """Quét từng video → điểm từng khung theo detector + nhãn khung."""
    scanner = VideoDeepfakeScanner(cfg)
    data: dict[str, dict[str, list]] = {
        spec: {"scores": [], "labels": [], "videos": {}} for spec in CALIBRATION_METHODS
    }
    for i, (path, is_fake) in enumerate(pairs):
        if progress is not None:
            progress(i, len(pairs), path.name, is_fake)
        result = scanner.scan(path, methods=list(CALIBRATION_METHODS), max_frames=max_frames)
        if hasattr(result, "code"):
            print(f"  bỏ qua {path.name}: {result}")
            continue
        for fr in result.frame_results:
            for outcome in fr.outcomes:
                spec = outcome.spec
                if spec not in data or outcome.score is None:
                    continue
                data[spec]["scores"].append(float(outcome.score))
                data[spec]["labels"].append(is_fake)
        for spec in CALIBRATION_METHODS:
            scores = [
                float(o.score) for fr in result.frame_results
                for o in fr.outcomes if o.spec == spec and o.score is not None
            ]
            if scores:
                import numpy as np

                data[spec]["videos"][path.name] = {
                    "label": "fake" if is_fake else "real",
                    "mean_score": round(float(np.mean(scores)), 4),
                }
    return data


def build_overrides(
    detectors: dict,
    cfg: ThresholdSet | None = None,
) -> dict[str, dict[str, float]]:
    """Đổi threshold đo được → override config khi có bằng chứng đủ mạnh.

    Bỏ qua detector khi: AUC < ``_MIN_AUC_FOR_OVERRIDE`` (không phân biệt
    được hai lớp) hoặc ngưỡng Youden đo được nằm NGOÀI range khai báo trong
    ``thresholds.yaml`` (vd CoC ~0,0003 hoặc < 0,5 cho ``deepfake_screen_coc`` —
    không clamp để tránh kích hoạt model không có bằng chứng). Ánh xạ tên
    method sang đúng section YAML (``deepfake_screen`` → ``deepfake_screen_coc``).
    """
    active_cfg = cfg if cfg is not None else load_thresholds()
    overrides: dict[str, dict[str, float]] = {}
    for spec, info in detectors.items():
        section = _YAML_SECTION_BY_METHOD.get(spec)
        if section is None or section not in active_cfg.raw:
            continue
        best = info.get("best_threshold")
        auc = info.get("auc_frame_level")
        if not best or auc is None or float(auc) < _MIN_AUC_FOR_OVERRIDE:
            continue
        measured = float(best["threshold"])
        fake_th = active_cfg.get(section, "fake_thresh")
        real_th = active_cfg.get(section, "real_thresh")
        f_lo, f_hi = (
            fake_th.range
            if fake_th.range is not None
            else (_MIN_FAKE_THRESH, _MAX_FAKE_THRESH)
        )
        if measured < float(f_lo) or measured > float(f_hi):
            continue
        fake_t = round(measured, 4)
        if fake_t < float(f_lo) or fake_t > float(f_hi):
            continue
        real_t = round(min(0.3, max(0.0, fake_t - 0.3)), 4)
        if real_th.range is not None:
            r_lo, r_hi = real_th.range
            real_t = round(min(float(r_hi), max(float(r_lo), real_t)), 4)
        if real_t >= fake_t:
            continue
        Threshold(value=fake_t, source="calibration", range=fake_th.range).validate()
        Threshold(value=real_t, source="calibration", range=real_th.range).validate()
        overrides[section] = {
            "fake_thresh": fake_t,
            "real_thresh": real_t,
        }
    return overrides


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=Path,
                    default=data_root() / "external" / "deepfake_videos",
                    help="thư mục SDFVD đã tải (mặc định data/external/deepfake_videos)")
    ap.add_argument("--clips", type=Path, default=data_root() / "camera_demo",
                    help="thư mục clip tự quay real/deepfake (mặc định data/camera_demo)")
    ap.add_argument("--max-frames", type=int, default=12,
                    help="số khung lấy mẫu mỗi video (mặc định 12)")
    ap.add_argument("--out", type=Path,
                    default=data_root() / "video_demo" / "video_calibration.json",
                    help="file JSON calibration đầu ra")
    args = ap.parse_args()

    pairs: list[tuple[Path, bool]] = []
    if args.samples.is_dir():
        pairs += _pairs_from_sdfvd(args.samples)
    if args.clips.is_dir():
        pairs += _pairs_from_recorded(args.clips)
    if len(pairs) < 4:
        print("Cần ≥ 4 video có nhãn (chạy fetch_deepfake_video_samples.py "
              "và/hoặc demo_camera_video_deepfake.py trước).")
        return 2

    cfg = load_thresholds()
    print(f"Hiệu chuẩn trên {len(pairs)} video có nhãn …")

    def _progress(i: int, n: int, name: str, is_fake: bool) -> None:
        label = "fake" if is_fake else "real"
        print(f"  [{i + 1}/{n}] {label:4s} {name}")

    data = collect_scores(pairs, args.max_frames, cfg, _progress)

    detectors: dict[str, dict] = {}
    for spec in CALIBRATION_METHODS:
        scores = data[spec]["scores"]
        labels = data[spec]["labels"]
        auc = score_roc_auc(scores, labels) if scores else None
        best = best_threshold(scores, labels) if scores else None
        detectors[spec] = {
            "auc_frame_level": None if auc is None else round(float(auc), 4),
            "n_frames": len(scores),
            "n_real_frames": sum(1 for y in labels if not y),
            "n_fake_frames": sum(1 for y in labels if y),
            "best_threshold": best,
            "video_level": data[spec]["videos"],
        }

    payload = {
        "kind": "video_deepfake_calibration",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "n_videos": len(pairs),
        "max_frames": args.max_frames,
        "detectors": detectors,
        "recommended_overrides": build_overrides(detectors, cfg=cfg),
        "limitations": [
            "frame cùng một video tương quan — AUC cấp khung lạc quan hơn thực tế",
            "cỡ mẫu nhỏ (mục đích: minh hoạ quy trình, không phải benchmark)",
            ("SDFVD face-swap thương mại + clip tự quay Poisson — khác phân phối "
             "deepfake diffusion ngoài đời"),
            "ngưỡng khuyến nghị bị kẹp trong range khai báo của thresholds.yaml",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8",
    )
    print()
    for spec, info in detectors.items():
        auc = info["auc_frame_level"]
        best = info["best_threshold"]
        print(f"  {spec:16s} AUC={auc}  n={info['n_frames']} khung  "
              f"ngưỡng tốt nhất={None if not best else best['threshold']} "
              f"(J={None if not best else best['youden_j']})")
    print(f"  Overrides khuyến nghị: {json.dumps(payload['recommended_overrides'], ensure_ascii=False)}")
    print(f"  Calibration: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
