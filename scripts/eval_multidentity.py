"""Đánh giá mọi detector hiện có trên bộ đa danh tính (test set, 4 người chưa thấy).
In kết quả theo từng biến đổi — đây là mốc so sánh trước khi train."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from imageguard.core.config import load_thresholds
from imageguard.core.models import ImageDocument
from imageguard.forensics.ml.deepfake_ensemble import DeepfakeEnsemble
from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics

cfg = load_thresholds()
SUS = "suspicious_indication"
man = json.loads((REPO / "data/multidentity/manifest.json").read_text(encoding="utf-8"))
lanes = {
    "physics": DeepfakePhysics(),
    "genconvit": DeepfakeGenConViT(),
    "ensemble": DeepfakeEnsemble(),
}


def doc(img, name):
    return ImageDocument(
        array=img,
        width=img.shape[1],
        height=img.shape[0],
        channels=3,
        image_format="png",
        sha256=hashlib.sha256(np.ascontiguousarray(img)).hexdigest(),
        file_bytes=int(img.nbytes),
        file_name=name,
        exif={},
    )


for split in ("test",):
    rows = man[split]
    print(
        f"== {split}: {len(rows)} ảnh ({sum(r['label'] for r in rows)} giả / {sum(1 - r['label'] for r in rows)} thật) =="
    )
    print(f"{'biến đổi':8s} " + " ".join(f"{k:>22s}" for k in lanes))
    print(f"{'':8s} " + " ".join(f"{'thật-nhầm / giả-bắt':>22s}" for _ in lanes))
    for vn in ("goc", "xoay4", "nhoe", "jpg92"):
        cells = []
        for name, lane in lanes.items():
            fp = tp = nr = nf = 0
            for r in rows:
                if r["variant"] != vn:
                    continue
                img = cv2.imread(str(REPO / "data/multidentity" / split / r["file"]))
                res = lane.analyze(doc(img, r["file"]), cfg)
                hit = res.verdict.value == SUS
                if r["label"] == 1:
                    nf += 1
                    tp += int(hit)
                else:
                    nr += 1
                    fp += int(hit)
            cells.append(f"{fp}/{nr} FP · {tp}/{nf} TP")
        print(f"{vn:8s} " + " ".join(f"{c:>22s}" for c in cells))
