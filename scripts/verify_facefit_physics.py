"""Đối chứng ca trực: face-fit của engine NEURAL + khả năng tách lớp của
``deepfake_physics`` — trên assets camera thật, in bảng số đúng như
``docs/deepfake-facefit-validation-2026-12-02.md``.

Chạy:  .\\.venv\\Scripts\\python.exe scripts\\verify_facefit_physics.py [--target ảnh] [--donor ảnh]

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


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float64)
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(gb, (11, 11), 1.5)
    sa = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu_a * mu_a
    sb = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu_b * mu_b
    sab = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu_a * mu_b
    s = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (sa + sb + c2)
    )
    return float(s.mean())


def _face_doc(bgr: np.ndarray, name: str):
    from imageguard.core.models import ImageDocument

    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr, width=w, height=h, channels=3, image_format="png",
        sha256=hashlib.sha256(np.ascontiguousarray(bgr)).hexdigest(),
        file_bytes=bgr.nbytes, file_name=name, exif={},
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, default=DEFAULT_TARGET)
    ap.add_argument("--donor", type=Path, default=DEFAULT_DONOR)
    args = ap.parse_args()
    for p in (args.target, args.donor):
        if not p.is_file():
            print(f"Thiếu asset: {p}")
            return 2

    from imageguard.core.config import load_thresholds
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        NeuralFaceSwapper,
        _align_face,
        _embedding_from_aligned,
        neural_swap_error,
    )
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    if neural_swap_error() is not None:
        print("Model neural swap chưa sẵn sàng — chạy scripts/download_neural_swap.py")
        return 2

    target = _read(args.target)
    donor = _read(args.donor)
    det_t = detect_primary_face_details(target)
    if det_t is None:
        print("Ảnh đích không có mặt — chọn ảnh khác")
        return 2

    def _emb(img: np.ndarray) -> np.ndarray:
        det = detect_primary_face_details(img)
        if det is None:
            return np.zeros(512, np.float32)
        aligned, _ = _align_face(img, det[2], ARC_DST, 112)
        e = _embedding_from_aligned(aligned).reshape(-1)
        return (e / max(float(np.linalg.norm(e)), 1e-9)).astype(np.float32)

    swapper = NeuralFaceSwapper()
    prepared = swapper.prepare_source(donor)
    emb_donor, emb_tgt = _emb(donor), _emb(target)

    print("== 1. Face-fit engine NEURAL full-face ==")
    swaps = []
    for boost in (1, 2):
        swapped, meta = swapper.swap(target, prepared, boost=boost)
        det_s = detect_primary_face_details(swapped)
        if det_s is None:
            print(f"boost={boost}: MẤT MẶT sau swap (fail)")
            continue
        drift = float(np.mean(np.linalg.norm(np.asarray(meta["landmarks"]) - np.asarray(det_t[2]), axis=1)))
        diag = float(np.hypot(det_t[0][2], det_t[0][3]))
        cos_src = float(_emb(swapped) @ emb_donor)
        cos_tgt = float(_emb(swapped) @ emb_tgt)
        ssim = _ssim_gray(target, swapped)
        swaps.append((boost, swapped))
        print(
            f"boost={boost} mask={meta['mask_area_frac']:.4f} semantic={meta['semantic_mask']} "
            f"drift={drift:.1f}px ({100 * drift / diag:.1f}%) cos_src={cos_src:+.3f} "
            f"cos_tgt={cos_tgt:+.3f} ssim={ssim:.4f}"
        )
        ok = cos_src > 0.30 and cos_src > cos_tgt + 0.10 and drift < 0.15 * diag and ssim > 0.90
        print(f"   → {'ĐẠT chuẩn sát khuôn mặt' if ok else 'KHÔNG ĐẠT chuẩn'}")
    if not swaps:
        return 1

    print("\n== 2. deepfake_physics tách lớp THẬT↔GIẢ trên cùng assets ==")
    try:
        from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics

        cfg = load_thresholds()
        ph = DeepfakePhysics()
        for p in sorted((REPO / "data/captures").glob("camera_burst_dev0_f00*.png"))[:3]:
            r = ph.analyze(_face_doc(_read(p), p.name), cfg)
            e = r.evidence
            print(
                f"THẬT {p.name[:44]:44s} {r.verdict.value:20s} "
                f"cfa={e.get('cfa_kv_gap')} cd={e.get('cd_srm_ratio')}"
            )
        for boost, swapped in swaps:
            r = ph.analyze(_face_doc(swapped, f"swap_b{boost}"), cfg)
            e = r.evidence
            print(
                f"GIẢ swap boost={boost}{' ' * 27}{r.verdict.value:20s} "
                f"cfa={e.get('cfa_kv_gap')} cd={e.get('cd_srm_ratio')} grid={e.get('chroma_grid_gap')}"
            )
    except Exception as exc:  # noqa: BLE001 - lane vật lý là bổ sung, không chặn face-fit
        print(f"deepfake_physics bỏ qua: {type(exc).__name__}")

    print("\nSố liệu chi tiết: docs/deepfake-facefit-validation-2026-12-02.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
