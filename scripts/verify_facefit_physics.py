"""Đối chứng ca trực: face-fit của engine NEURAL + khả năng tách lớp của
``deepfake_physics`` — trên assets camera thật, in bảng số đúng như
``docs/deepfake-facefit-validation-2026-12-02.md``.

Chạy:
  .\\.venv\\Scripts\\python.exe scripts\\verify_facefit_physics.py [--target X]
  [--donor Y]

Yêu cầu: models neural swap đã tải (scripts/download_neural_swap.py) và
YuNet + GenConViT/CoC (tùy chọn — thiếu thì lane ML bỏ qua, không lỗi).
Không mở camera; chỉ đọc assets trong data/.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DEFAULT_TARGET = REPO / "data/captures/camera_dev0_20261124T133733Z_bd08a084.png"
DEFAULT_DONOR = REPO / "data/deepfake-coc-pilot/case-03.png"


def _read(path: Path) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Không đọc được ảnh: {path}")
    return img


def _face_doc(bgr: np.ndarray, name: str):
    from imageguard.core.models import ImageDocument

    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr,
        width=w,
        height=h,
        channels=3,
        image_format="png",
        sha256=hashlib.sha256(np.ascontiguousarray(bgr)).hexdigest(),
        file_bytes=bgr.nbytes,
        file_name=name,
        exif={},
    )


def _verify_physics_separation(swaps: list[tuple[str, np.ndarray]]) -> None:
    """Đo phân tách lớp thật/giả bằng ``DeepfakePhysics`` & ``DeepfakeEnsemble``."""
    from imageguard.core.config import load_thresholds
    from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble
    from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics

    cfg = load_thresholds()
    ph = DeepfakePhysics()
    ens = DeepfakeEnsemble()
    cap_dir = REPO / "data/captures"
    for p in sorted(cap_dir.glob("camera_burst_dev0_f00*.png"))[:3]:
        doc = _face_doc(_read(p), p.name)
        r = ph.analyze(doc, cfg)
        e = r.evidence
        print(
            f"THẬT {p.name[:44]:44s} {r.verdict.value:22s} "
            f"cfa={e.get('cfa_kv_gap')} cd={e.get('cd_srm_ratio')}"
        )
    for label, swapped in swaps:
        doc = _face_doc(swapped, f"swap_{label}")
        r = ph.analyze(doc, cfg)
        re = ens.analyze(doc, cfg)
        e = r.evidence
        mask_ok = "mask=OK" if re.mask is not None else "mask=NONE"
        promo = re.evidence.get("promoted_from_member")
        print(
            f"GIẢ  {label:44s} ph={r.verdict.value:22s} "
            f"ens={re.verdict.value} ({mask_ok}, promo={promo}) "
            f"cfa={e.get('cfa_kv_gap')} cd={e.get('cd_srm_ratio')} "
            f"grid={e.get('chroma_grid_gap')}"
        )


def _audit_neural_facefit(
    target: np.ndarray, donor: np.ndarray
) -> list[tuple[str, np.ndarray]]:
    """Chạy cả 2 preset (identity=InSwapper-128 & reconstruction=HyperSwap-256)."""
    from imageguard.evaluation.swap_goals import (
        SWAP_PRESETS,
        build_swapper,
        compute_facefit_metrics,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    det_t = detect_primary_face_details(target)
    if det_t is None:
        print("Ảnh đích không có mặt — chọn ảnh khác")
        return []
    diag = float(np.hypot(det_t[0][2], det_t[0][3]))

    swaps: list[tuple[str, np.ndarray]] = []
    for goal in SWAP_PRESETS:
        try:
            swapper, default_boost = build_swapper(goal)
        except Exception as exc:  # noqa: BLE001 - model preset tùy chọn
            print(f"Preset {goal}: bỏ qua ({exc})")
            continue
        prepared = swapper.prepare_source(donor)
        for boost in sorted({1, default_boost}):
            swapped, meta = swapper.swap(target, prepared, boost=boost, enhance=False)
            if detect_primary_face_details(swapped) is None:
                print(f"{goal} b={boost}: MẤT MẶT sau swap (fail)")
                continue
            fit = compute_facefit_metrics(swapped, donor, target, swap_meta=meta)
            cos_src = float(fit.get("cos_src") or 0.0)
            cos_tgt = float(fit.get("cos_tgt") or 0.0)
            drift = float(fit.get("drift_px") or 0.0)
            ssim = float(fit.get("ssim") or 0.0)
            label = f"{goal}/{meta.get('engine', '?')} b={boost}"
            swaps.append((label, swapped))
            print(
                f"{label:32s} mask={meta['mask_area_frac']:.4f} "
                f"rim={meta.get('glasses_rim_preserved')} "
                f"drift={drift:.1f}px ({100 * drift / diag:.1f}%) "
                f"cos_src={cos_src:+.3f} cos_tgt={cos_tgt:+.3f} ssim={ssim:.4f}"
            )
            ok = (
                cos_src > 0.30
                and cos_src > cos_tgt + 0.10
                and drift < 0.15 * diag
                and ssim > 0.90
            )
            print(f"   → {'ĐẠT chuẩn sát khuôn mặt' if ok else 'KHÔNG ĐẠT chuẩn'}")
    return swaps


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--donor", type=Path, default=DEFAULT_DONOR)
    args = ap.parse_args()
    for p in (args.target, args.donor):
        if not p.is_file():
            print(f"Thiếu asset: {p}")
            return 2

    from imageguard.evaluation.neural_swap import neural_swap_error

    if neural_swap_error() is not None:
        print("Model neural swap chưa sẵn sàng — chạy scripts/download_neural_swap.py")
        return 2

    target = _read(args.target)
    donor = _read(args.donor)
    print("== 1. Face-fit engine NEURAL full-face ==")
    swaps = _audit_neural_facefit(target, donor)
    if not swaps:
        return 1

    print("\n== 2. deepfake_physics tách lớp THẬT↔GIẢ trên cùng assets ==")
    try:
        _verify_physics_separation(swaps)
    except Exception as exc:  # noqa: BLE001 - lane vật lý bổ sung, không chặn face-fit
        print(f"deepfake_physics bỏ qua: {type(exc).__name__}")

    print("\nSố liệu chi tiết: docs/deepfake-facefit-validation-2026-12-02.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
