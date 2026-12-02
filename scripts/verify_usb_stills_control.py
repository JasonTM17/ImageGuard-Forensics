"""Đối chứng Deepfake trên ẢNH TĨNH USB lossless — không cần người trước camera.

Vì sao cần: khi hiện trường không có mặt trước camera USB (dev1), vòng live
``demo_camera_deepfake.py --camera 1`` correctly fail "không khung nào có mặt".
Script này đóng lane USB bằng bằng chứng THẬT khác: các PNG capture trực tiếp
từ cảm biến USB (``data/captures/camera_dev1_*``, lossless — không qua mp4v
4:2:0 nên mọi cue vật lý Bayer/SRM còn nguyên).

Luồng:
  1. Chân THẬT: chạy deepfake_physics + deepfake_ml + deepfake_screen trên
     frame gốc dev1 (USB) và dev0 (webcam).
  2. Ghép mặt NEURAL full-face (engine shipped) vào frame USB → đo face-fit
     (cos_src/cos_tgt/drift/SSIM) → chạy lại 3 bộ dò.
  3. Đối chiếu chéo cảm biến ``analyze_dual_camera_pair`` (deepfake_multicam):
     (dev0 thật ↔ dev1 thật) phải khớp danh tính; (dev0 thật ↔ dev1 ghép)
     phải báo lệch danh tính + quy kết luồng nghi vấn.
  4. Evidence pack JSON + PNG trong ``data/camera_demo/usb_stills_control/``.

Chạy:  .\\.venv\\Scripts\\python.exe scripts\\verify_usb_stills_control.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

DISCLAIMER = (
    "Đối chứng trên ảnh tĩnh capture TRỰC TIẾP từ cảm biến USB (PNG lossless, "
    "pixel gốc từ camera) ghép mặt bằng engine neural của dự án — minh hoạ phản "
    "ứng của bộ dò trên kịch bản tự tạo, không phải benchmark dataset độc lập."
)


def _doc(img: np.ndarray, name: str, layout: str = "single"):
    from imageguard.core.models import ImageDocument

    h, w = img.shape[:2]
    return ImageDocument(
        array=img,
        width=w,
        height=h,
        channels=3,
        image_format="png",
        sha256=hashlib.sha256(np.ascontiguousarray(img)).hexdigest(),
        file_bytes=int(img.nbytes),
        file_name=name,
        exif={},
        capture_layout=layout,
    )


def _leg(bgr: np.ndarray, name: str, specs: list[str], cfg) -> dict:
    from imageguard.forensics.registry import load_method

    out = {"name": name, "methods": {}}
    for spec in specs:
        r = load_method(spec).analyze(_doc(bgr, name), cfg)
        out["methods"][spec] = {
            "verdict": r.verdict.value,
            "score": None if r.score is None else round(float(r.score), 4),
            **{
                k: r.evidence[k]
                for k in (
                    "cfa_kv_gap",
                    "cd_srm_ratio",
                    "chroma_grid_gap",
                    "chroma_420_detected",
                    "sensor_intact",
                )
                if k in r.evidence
            },
        }
    out["suspicious"] = any(
        v["verdict"] == "suspicious_indication" for v in out["methods"].values()
    )
    return out


def main() -> int:
    dev1 = REPO / "data/camera_demo/dev1/camera_orig_f00.png"
    dev0 = REPO / "data/camera_demo/dev0/camera_orig_f00.png"
    donor_p = REPO / "data/deepfake-coc-pilot/case-04.png"
    if not dev1.is_file() or not dev0.is_file():
        # fallback: capture tĩnh tháng 11 (dev1 640×480 cũ)
        dev1 = REPO / "data/captures/camera_dev1_20261113T134341Z_6039eda2.png"
        dev0 = REPO / "data/captures/camera_dev0_20261113T134341Z_d4a933da.png"
    for p in (dev1, dev0, donor_p):
        if not p.is_file():
            print(f"Thiếu asset: {p.name}")
            return 2

    from imageguard.core.config import load_thresholds
    from imageguard.evaluation.neural_swap import (
        ARC_DST,
        NeuralFaceSwapper,
        _align_face,
        _embedding_from_aligned,
        neural_swap_error,
    )
    from imageguard.forensics.ml.face_detect import (
        detect_primary_face_details,
        yunet_integrity_error,
    )
    from imageguard.forensics.ml.multi_camera_forensics import (
        analyze_dual_camera_pair,
    )

    if yunet_integrity_error() is not None or neural_swap_error() is not None:
        print("Model YuNet/neural swap chưa sẵn sàng — scripts/download_neural_swap.py")
        return 2

    cfg = load_thresholds()
    usb1 = cv2.imread(str(dev1))
    usb0 = cv2.imread(str(dev0))
    donor = cv2.imread(str(donor_p))
    det1 = detect_primary_face_details(usb1)
    det0 = detect_primary_face_details(usb0)
    if det1 is None or det0 is None:
        print("Cả 2 frame capture phải có mặt — asset lỗi?")
        return 1

    def _emb(img: np.ndarray) -> np.ndarray | None:
        det = detect_primary_face_details(img)
        if det is None:
            return None
        aligned, _ = _align_face(img, det[2], ARC_DST, 112)
        e = _embedding_from_aligned(aligned).reshape(-1)
        return (e / max(float(np.linalg.norm(e)), 1e-9)).astype(np.float32)

    swapper = NeuralFaceSwapper()
    prep = swapper.prepare_source(donor)
    swapped, swap_meta = swapper.swap(usb1, prep, boost=2)

    emb_s, emb_d, emb_t = _emb(swapped), _emb(donor), _emb(usb1)
    fit = {"engine": swap_meta["engine"], "semantic": swap_meta["semantic_mask"]}
    if emb_s is not None and emb_d is not None:
        fit["cos_src"] = round(float(emb_s @ emb_d), 4)
    if emb_s is not None and emb_t is not None:
        fit["cos_tgt"] = round(float(emb_s @ emb_t), 4)
    det_now = detect_primary_face_details(swapped)
    if det_now is not None:
        drift = float(
            np.mean(
                np.linalg.norm(
                    np.asarray(swap_meta["landmarks"]) - np.asarray(det1[2]), axis=1
                )
            )
        )
        fit["drift_px"] = round(drift, 2)

    specs = ["deepfake_physics", "deepfake_ml", "deepfake_screen"]
    legs = {
        "usb_real": _leg(usb1, "dev1_real", specs, cfg),
        "usb_fake": _leg(swapped, "dev1_neural_swap", specs, cfg),
        "webcam_real": _leg(usb0, "dev0_real", specs, cfg),
    }

    pair_clean = analyze_dual_camera_pair(usb0, usb1, cfg)
    pair_tampered = analyze_dual_camera_pair(usb0, swapped, cfg)

    out_dir = REPO / "data/camera_demo/usb_stills_control"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _save(img: np.ndarray, name: str) -> None:
        ok, buf = cv2.imencode(".png", img)
        if ok:
            (out_dir / name).write_bytes(buf.tobytes())

    _save(usb1, "dev1_real.png")
    _save(swapped, "dev1_neural_swap.png")

    payload = {
        "kind": "usb_stills_deepfake_control",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "assets": {"dev1": dev1.name, "dev0": dev0.name, "donor": donor_p.name},
        "face_fit": fit,
        "legs": legs,
        "cross_sensor": {
            "real_pair": {
                "verdict": pair_clean["verdict"].value,
                "cos_id": pair_clean["cos_id"],
                "identity_status": pair_clean["identity_status"],
                "suspect_camera": pair_clean["suspect_camera"],
            },
            "tampered_pair": {
                "verdict": pair_tampered["verdict"].value,
                "cos_id": pair_tampered["cos_id"],
                "identity_status": pair_tampered["identity_status"],
                "suspect_camera": pair_tampered["suspect_camera"],
            },
        },
        "disclaimer": DISCLAIMER,
    }
    (out_dir / "usb_stills_control.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    print("== FACE-FIT trên pixel USB ==")
    print(" ", fit)
    print("== LANES ==")
    for key in ("usb_real", "usb_fake", "webcam_real"):
        L = legs[key]
        print(
            f"  {key:12s} suspicious={L['suspicious']} "
            + " ".join(
                f"{m}={v['verdict']}/{v['score']}" for m, v in L["methods"].items()
            )
        )
    print("== CROSS-SENSOR (deepfake_multicam) ==")
    print(
        f"  dev0↔dev1 thật   : {pair_clean['verdict'].value} cos_id={pair_clean['cos_id']} status={pair_clean['identity_status']}"
    )
    print(
        f"  dev0↔dev1 GHÉP mặt: {pair_tampered['verdict'].value} cos_id={pair_tampered['cos_id']} status={pair_tampered['identity_status']} suspect={pair_tampered['suspect_camera']}"
    )
    print(f"Evidence: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
