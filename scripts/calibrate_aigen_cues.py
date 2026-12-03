"""Calibrate ``aigen_cues`` on labeled real/fake image folders (no training).

The method is AUX-only: it can never return SUSPICIOUS, and its default
thresholds in ``configs/thresholds.yaml`` are uncalibrated.  This script
measures ROC-AUC and Youden operating points for each continuous cue, plus
flag-count operating points (support_flags = 1/2/3), and writes a JSON report.
It never edits the YAML automatically — a human decides whether to adopt a
threshold after checking the cohort size and domain match.

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\calibrate_aigen_cues.py `
    --real data/aigen/real --fake data/aigen/fake `
    --out data/aigen_calibration.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from imageguard import __version__
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.errors import ErrorResult
from imageguard.core.io import safe_open
from imageguard.evaluation.deepfake_study import score_roc_auc
from imageguard.forensics.auxiliary.aigen_cues import AigenCues

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES)


def _slope_out(slope: float | None, low: float, high: float) -> float:
    if slope is None:
        return 0.0
    return max(0.0, low - slope, slope - high)


def _residual_anom(sigma: float, cov: float, floor: float, cov_floor: float) -> float:
    return max(
        0.0,
        (floor - sigma) / max(floor, 1e-6),
        (cov - cov_floor) / max(cov_floor, 1e-6),
    )


def _youden(scores: list[float], labels: list[bool]) -> dict[str, float] | None:
    if not scores or len(set(labels)) < 2:
        return None
    candidates = sorted(set(scores))
    best: tuple[float, float, float, float] | None = None
    for threshold in candidates:
        tp = sum(1 for s, y in zip(scores, labels, strict=True) if y and s >= threshold)
        fp = sum(1 for s, y in zip(scores, labels, strict=True) if not y and s >= threshold)
        pos = sum(labels)
        neg = len(labels) - pos
        tpr = tp / pos if pos else 0.0
        fpr = fp / neg if neg else 0.0
        j = tpr - fpr
        if best is None or j > best[0] or (j == best[0] and threshold > best[1]):
            best = (j, threshold, tpr, fpr)
    assert best is not None
    return {
        "threshold": round(float(best[1]), 6),
        "youden_j": round(float(best[0]), 6),
        "tpr": round(float(best[2]), 6),
        "fpr": round(float(best[3]), 6),
    }


def _operating_point(
    rows: list[dict[str, object]], labels: list[bool], support: int
) -> dict[str, float]:
    flagged = [int(row["n_flags"]) >= support for row in rows]
    pos = sum(labels)
    neg = len(labels) - pos
    tp = sum(1 for f, y in zip(flagged, labels, strict=True) if f and y)
    fp = sum(1 for f, y in zip(flagged, labels, strict=True) if f and not y)
    return {
        "support_flags": support,
        "tpr": round(tp / pos, 6) if pos else 0.0,
        "fpr": round(fp / neg, 6) if neg else 0.0,
        "flagged_real": fp,
        "flagged_fake": tp,
    }


def calibrate(
    real_dir: Path,
    fake_dir: Path,
    *,
    cfg: ThresholdSet | None = None,
    out_path: Path | None = None,
) -> dict[str, object]:
    cfg = cfg or load_thresholds()
    method = AigenCues()
    rows: list[dict[str, object]] = []
    labels: list[bool] = []
    errors: list[dict[str, str]] = []

    for label, root in ((False, real_dir), (True, fake_dir)):
        for path in _images(root):
            doc = safe_open(path, cfg)
            if isinstance(doc, ErrorResult):
                errors.append({"file": path.name, "error": doc.code.value})
                continue
            try:
                result = method.analyze(doc, cfg)
            except Exception as exc:  # noqa: BLE001 - one bad image must not abort the cohort
                errors.append({"file": path.name, "error": type(exc).__name__})
                continue
            ev = result.evidence
            flags = ev.get("flags") or {}
            row = {
                "file": path.name,
                "label": "fake" if label else "real",
                "verdict": result.verdict.value,
                "aigen_index": float(result.score or 0.0),
                "n_flags": int(sum(bool(v) for v in flags.values())),
                "spectral_peaks": float(ev.get("spectral_peaks") or 0.0),
                "slope_out": round(
                    _slope_out(
                        ev.get("hf_spectrum_slope"),
                        float(cfg.value("aigen_cues", "slope_low")),
                        float(cfg.value("aigen_cues", "slope_high")),
                    ),
                    6,
                ),
                "residual_anom": round(
                    _residual_anom(
                        float(ev.get("residual_sigma_mean") or 0.0),
                        float(ev.get("residual_sigma_cov") or 0.0),
                        float(cfg.value("aigen_cues", "resid_sigma_floor")),
                        float(cfg.value("aigen_cues", "resid_cov")),
                    ),
                    6,
                ),
                "flags": flags,
            }
            rows.append(row)
            labels.append(label)

    cues = {
        "aigen_index": [float(r["aigen_index"]) for r in rows],
        "spectral_peaks": [float(r["spectral_peaks"]) for r in rows],
        "slope_out": [float(r["slope_out"]) for r in rows],
        "residual_anom": [float(r["residual_anom"]) for r in rows],
    }
    per_cue = {}
    for name, scores in cues.items():
        per_cue[name] = {
            "auc": score_roc_auc(scores, labels),
            "youden": _youden(scores, labels),
        }
    operating_points = [_operating_point(rows, labels, s) for s in (1, 2, 3)]
    # Conservative recommendation: highest TPR among points with FPR <= 0.10
    # and at least some true positives (a 0/0 point is not useful).
    eligible = [
        p for p in operating_points if p["fpr"] <= 0.10 and p["tpr"] > 0.0
    ]
    recommended = max(eligible, key=lambda p: (p["tpr"], -p["support_flags"])) if eligible else None

    payload: dict[str, object] = {
        "kind": "aigen_cues_calibration",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "tool_version": __version__,
        "config_hash": cfg.snapshot_hash(),
        "real_dir": real_dir.name,
        "fake_dir": fake_dir.name,
        "n_real": labels.count(False),
        "n_fake": labels.count(True),
        "n_errors": len(errors),
        "per_cue": per_cue,
        "operating_points": operating_points,
        "recommendation": {
            "support_flags": recommended["support_flags"] if recommended else None,
            "tpr": recommended["tpr"] if recommended else None,
            "fpr": recommended["fpr"] if recommended else None,
            "apply": False,
            "reason": (
                "Chỉ đề xuất khi cohort đủ lớn và cùng miền; script không tự sửa "
                "configs/thresholds.yaml. aigen_cues vẫn tối đa INCONCLUSIVE."
            ),
        },
        "errors": errors[:50],
        "limitations": [
            "Nhãn do người dùng cung cấp; script không xác minh nguồn/generator.",
            "AUC trên ảnh cùng nguồn có thể lạc quan; cần tách nhóm nguồn khi đánh giá.",
            "aigen_cues là cue AUX, không phải classifier xác suất; operating point chỉ là tham khảo.",
            "Cohort nhỏ hoặc lệch miền (JPEG mạnh, chụp lại màn hình) làm ngưỡng không chuyển giao.",
        ],
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", type=Path, required=True, help="thư mục ảnh thật")
    parser.add_argument("--fake", type=Path, required=True, help="thư mục ảnh sinh/AI")
    parser.add_argument("--out", type=Path, default=Path("data/aigen_calibration.json"))
    args = parser.parse_args(argv)
    for label, path in (("real", args.real), ("fake", args.fake)):
        if not path.is_dir():
            print(f"error: --{label} không phải thư mục: {path}", file=sys.stderr)
            return 2
    payload = calibrate(args.real, args.fake, out_path=args.out)
    print(f"kind={payload['kind']} real={payload['n_real']} fake={payload['n_fake']} errors={payload['n_errors']}")
    for name, cue in payload["per_cue"].items():
        print(f"  {name}: auc={cue['auc']} youden={cue['youden']}")
    print(f"  operating_points={payload['operating_points']}")
    print(f"  recommendation={payload['recommendation']}")
    print(f"  wrote {args.out}")
    return 0 if payload["n_real"] and payload["n_fake"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
