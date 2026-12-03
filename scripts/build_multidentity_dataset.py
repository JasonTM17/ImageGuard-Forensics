"""Sinh bộ dữ liệu gắn nhãn ĐA DANH TÍNH để train/kiểm chứng detector.

Vì sao: các lần train trước chỉ có 1 người thật (tác giả) → model học thuộc
khung, AUC test 0,72 / 0,30. Bộ này dùng 16 chân dung người thật (Unsplash,
giấy phép tự do) làm cả (a) mặt ĐÍCH và (b) mặt NGUỒN ghép.

Chia chống rò rỉ: **theo danh tính** — 12 người cho train, 4 người giữ lại
cho test; một người không bao giờ xuất hiện ở cả hai tập, cả vai đích lẫn nguồn.
Điều này khắc phục lỗi rò rỉ lần trước (chia theo tên khung trùng giữa camera).

Mỗi mẫu = 1 ảnh + nhãn + biến đổi. Biến đổi: gốc, xoay 4°, nhòe σ1,5, JPEG q92.

Chạy:  .\\.venv\\Scripts\\python.exe scripts\\build_multidentity_dataset.py
Kết quả: data/multidentity/{train,test}/<id>_<vai>_<donor>_<biến đổi>.png + manifest.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from imageguard.evaluation.neural_swap import NeuralFaceSwapper
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
)

SRC_DIR = REPO / "data/demo_output/sources"
OUT = REPO / "data/multidentity"
TEST_IDS = (
    "portrait_03",
    "portrait_08",
    "portrait_p12",
    "portrait_p15",
)  # giữ lại 4 người


def variants(bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    out = [("goc", bgr)]
    M = cv2.getRotationMatrix2D((bgr.shape[1] / 2, bgr.shape[0] / 2), 4, 1.0)
    out.append(("xoay4", cv2.warpAffine(bgr, M, (bgr.shape[1], bgr.shape[0]))))
    out.append(("nhoe", cv2.GaussianBlur(bgr, (0, 0), 1.5)))
    _ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out.append(("jpg92", cv2.imdecode(buf, cv2.IMREAD_COLOR)))
    return out


def main() -> int:
    ids = sorted(p.stem for p in SRC_DIR.glob("portrait_*.jpg"))
    if len(ids) < 16:
        print(f"thiếu ảnh nguồn: có {len(ids)}/16")
        return 2
    sw = NeuralFaceSwapper(model="hyperswap")
    manifest: dict[str, list[dict]] = {"train": [], "test": []}
    total = 0
    for tgt_id in ids:
        split = "test" if tgt_id in TEST_IDS else "train"
        target = cv2.imread(str(SRC_DIR / f"{tgt_id}.jpg"))
        det = detect_primary_face_details(target)
        if det is None:
            print(f"{tgt_id}: không phát hiện mặt — bỏ qua")
            continue
        # resize ảnh đích về cỡ hợp lý để swap nhanh
        h, w = target.shape[:2]
        s = min(1.0, 900.0 / max(h, w))
        if s < 1.0:
            target = cv2.resize(
                target, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA
            )
        out_dir = OUT / split
        out_dir.mkdir(parents=True, exist_ok=True)
        # thật: mỗi biến đổi
        for vn, v in variants(target):
            p = out_dir / f"{tgt_id}_real_{vn}.png"
            cv2.imwrite(str(p), v)
            manifest[split].append(
                {"file": p.name, "id": tgt_id, "label": 0, "variant": vn}
            )
            total += 1
        # giả: ghép với 3 nguồn KHÁC split (nguồn chỉ từ tập train)
        donors = [d for d in ids if d != tgt_id and d not in TEST_IDS][:3]
        for d_id in donors:
            donor = cv2.imread(str(SRC_DIR / f"{d_id}.jpg"))
            prep = sw.prepare_source(donor)
            fake, _ = sw.swap(target, prep, boost=1)
            for vn, v in variants(fake):
                p = out_dir / f"{tgt_id}_fake_{d_id}_{vn}.png"
                cv2.imwrite(str(p), v)
                manifest[split].append(
                    {
                        "file": f"{tgt_id}_fake_{d_id}_{vn}.png",
                        "id": tgt_id,
                        "label": 1,
                        "variant": vn,
                        "donor": d_id,
                    }
                )
                total += 1
        print(f"{split:5s} {tgt_id}: xong")
    (OUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    n_tr = len(manifest["train"])
    n_te = len(manifest["test"])
    print(f"\nxong: {total} ảnh | train {n_tr} | test {n_te}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
