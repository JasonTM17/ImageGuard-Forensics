"""Train + đánh giá classifier trên bộ đa danh tính (chia theo NGƯỜI).
Đặc trưng: dùng chính điểm các lane hiện có + đặc trưng thủ công; học logistic.
Báo cáo theo từng biến đổi trên test set (4 người chưa thấy)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from train_swap_classifier import extract_features

from imageguard.core.config import load_thresholds
from imageguard.core.models import ImageDocument
from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics

cfg = load_thresholds()
ph, ml = DeepfakePhysics(), DeepfakeGenConViT()


def doc(img, name):
    return ImageDocument(
        array=img,
        width=img.shape[1],
        height=img.shape[0],
        channels=3,
        image_format="png",
        sha256="0" * 64,
        file_bytes=img.nbytes,
        file_name=name,
        exif={},
    )


def feat(img, name):
    rp = ph.analyze(doc(img, name), cfg)
    rm = ml.analyze(doc(img, name), cfg)
    e = rm.evidence
    hc = extract_features(img)
    hc = np.zeros(12) if hc is None else hc
    return np.concatenate(
        [
            [rp.score or 0.0, e.get("fake_frac", 0.5), e.get("mean_sig_fake", 0.5)],
            hc,
        ]
    )


def load(split):
    man = json.loads(
        (REPO / "data/multidentity/manifest.json").read_text(encoding="utf-8")
    )[split]
    X, y, vn = [], [], []
    for r in man:
        img = cv2.imread(str(REPO / "data/multidentity" / split / r["file"]))
        if img is None:
            continue
        X.append(feat(img, r["file"]))
        y.append(r["label"])
        vn.append(r["variant"])
    return np.array(X), np.array(y), vn


Xtr, ytr, _ = load("train")
Xte, yte, vte = load("test")
print(
    f"train {len(ytr)} ({int(ytr.sum())} giả) | test {len(yte)} ({int(yte.sum())} giả) | {Xtr.shape[1]} đặc trưng"
)
med = np.median(Xtr, axis=0)
iqr = np.percentile(Xtr, 75, axis=0) - np.percentile(Xtr, 25, axis=0)
iqr[iqr < 1e-6] = 1.0
Xtr_s, Xte_s = (Xtr - med) / iqr, (Xte - med) / iqr
w, b = np.zeros(Xtr.shape[1]), 0.0
for _ in range(600):
    p = 1 / (1 + np.exp(-(Xtr_s @ w + b)))
    w -= 0.3 * (Xtr_s.T @ (p - ytr) / len(ytr) + 0.05 * w / len(ytr))
    b -= 0.3 * float(np.mean(p - ytr))
s_tr, s_te = Xtr_s @ w + b, Xte_s @ w + b


def auc(s, y):
    pos, neg = s[y == 1], s[y == 0]
    return float(
        sum(float(a > c) + 0.5 * float(a == c) for a in pos for c in neg)
        / (len(pos) * len(neg))
    )


print(f"AUC train={auc(s_tr, ytr):.3f} | TEST={auc(s_te, yte):.3f}")
vte = np.array(vte)
print(
    f"{'biến đổi':8s} {'thật-nhầm':>10s} {'giả-bắt':>10s}   (ngưỡng FPR<=10% trên train)"
)
thr = float(np.percentile(s_tr[ytr == 0], 90))
for v in ("goc", "xoay4", "nhoe", "jpg92"):
    m = vte == v
    tp = int(((s_te[m] >= thr) & (yte[m] == 1)).sum())
    fp = int(((s_te[m] >= thr) & (yte[m] == 0)).sum())
    print(
        f"{v:8s} {fp}/{int((yte[m] == 0).sum()):<8d} {tp}/{int((yte[m] == 1).sum()):<8d}"
    )
