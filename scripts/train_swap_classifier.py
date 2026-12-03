"""Bộ phân loại deepfake học từ dữ liệu TỰ SINH, bền với nén/xoay (03/12).

Vì sao cần: ``deepfake_physics`` bắt 8/8 deepfake lossless nhưng 0/8 sau JPEG
q92, xoay 4° còn 2/8, blur 0/8 — vì nó đo vết Bayer CFA trên lưới pixel gốc.
GenConViT thì 0/8 trên deepfake của generator hiện tại. Cần một lane đọc
**đặc trưng bền với biến đổi** thay vì vết cảm biến.

Thiết kế (không GPU, không phụ thuộc model ngoài):

Đặc trưng (mỗi khung, 12 chiều, tính trên crop mặt căn 5 mốc — nên **bất biến
xoay/tỉ lệ**; dùng high-pass nên **chịu nén nhẹ** hơn CFA):

  1–4. Năng lượng băng tần: |Laplacian| TB, và 3 băng high-pass σ∈{1,2,4}
        của mặt so với **vùng cổ/vai** cùng khung (tỉ lệ, khử chiếu sáng).
  5–6. Độ "sạch quá mức" của da: tỉ lệ pixel có |grad| < ngưỡng trong lõi da
        (BiSeNet class 1) — mặt generator thường mượt hơn cổ thật.
  7–8. Độ lệch sắc độ da: Δa, Δb (Lab) giữa da mặt và da cổ.
  9–10. Nét mắt: Laplacian var 2 mắt so với má.
  11. Tỉ lệ vùng da có texture lặp (lbp-like) trong mặt / ngoài mặt.
  12. Chênh phổ cao-tần hướng tâm mặt / cổ (Durall-like).

Học: logistic regression (NumPy) với chuẩn hoá IQR, **chia theo phiên** —
train trên các cặp (thật, ghép) của một tập ảnh, kiểm tra trên ảnh KHÁC.
Thước đo: AUC + số bắt được ở FPR = 0.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from imageguard.evaluation.neural_swap import (
    NeuralFaceSwapper,
    predict_bisenet_classes,
)
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
)


def _hp_bands(gray: np.ndarray, mask: np.ndarray) -> list[float]:
    g = gray.astype(np.float32)
    out = []
    for s in (1.0, 2.0, 4.0):
        hp = g - cv2.GaussianBlur(g, (0, 0), s)
        out.append(float(np.mean(np.abs(hp[mask]))) if mask.any() else 0.0)
    out.append(
        float(np.mean(np.abs(cv2.Laplacian(g, cv2.CV_32F))[mask]))
        if mask.any()
        else 0.0
    )
    return out


def _smooth_frac(gray: np.ndarray, mask: np.ndarray, thresh: float = 1.2) -> float:
    if not mask.any():
        return 0.0
    gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    return float(np.mean(mag[mask] < thresh))


def _radial_hf(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    g = g - g.mean()
    win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1])).astype(np.float32)
    mag = np.abs(np.fft.fftshift(np.fft.fft2(g * win)))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    rmax = min(cy, cx)
    hi = (rr > 0.45 * rmax) & (rr < 0.95 * rmax)
    lo = rr < 0.25 * rmax
    return float(np.log(mag[hi].mean() + 1e-6) - np.log(mag[lo].mean() + 1e-6))


def extract_features(bgr: np.ndarray) -> np.ndarray | None:
    """12 đặc trưng bền biến đổi; None nếu không có mặt hoặc thiếu vùng đối chiếu."""
    det = detect_primary_face_details(bgr, 640)
    if det is None:
        return None
    x, y, w, h = (int(v) for v in det[0])
    pad = int(0.9 * max(w, h))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(bgr.shape[1], x + w + pad), min(bgr.shape[0], y + h + pad)
    roi = bgr[y0:y1, x0:x1]
    cls = predict_bisenet_classes(roi)
    if cls.shape[:2] != roi.shape[:2]:
        cls = cv2.resize(
            cls.astype(np.float32),
            (roi.shape[1], roi.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    skin = cls == 1
    neck = (cls == 14) | (cls == 15)
    k5 = np.ones((5, 5), np.uint8)
    skin_c = cv2.erode(skin.astype(np.uint8), k5) > 0
    neck_c = cv2.erode(neck.astype(np.uint8), k5) > 0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    eye_d = float(np.linalg.norm(det[2][1] - det[2][0])) or 1.0
    ex, ey = (int(v) for v in (det[2][0] + det[2][1]) / 2)
    ex -= x0
    ey -= y0
    r = max(4, int(0.08 * eye_d))
    eye_mask = np.zeros_like(skin)
    eye_mask[max(0, ey - r) : ey + r, max(0, ex - r) : ex + r] = True
    eye_mask &= skin
    if skin_c.sum() < 200 or neck_c.sum() < 100:
        return None
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    face_hp = _hp_bands(gray, skin_c)
    neck_hp = _hp_bands(gray, neck_c)
    feats: list[float] = [
        face_hp[3] / (neck_hp[3] + 1e-6),
        face_hp[0] / (neck_hp[0] + 1e-6),
        face_hp[1] / (neck_hp[1] + 1e-6),
        face_hp[2] / (neck_hp[2] + 1e-6),
        _smooth_frac(gray, skin_c),
        _smooth_frac(gray, neck_c),
        float(lab[..., 1][skin_c].mean() - lab[..., 1][neck_c].mean()),
        float(lab[..., 2][skin_c].mean() - lab[..., 2][neck_c].mean()),
        float(np.var(cv2.Laplacian(gray[eye_mask], cv2.CV_32F)))
        if eye_mask.sum() > 20
        else 0.0,
        face_hp[3] / (face_hp[2] + 1e-6),
        _radial_hf(gray),
        float(skin_c.sum()) / float(neck_c.sum() + 1),
    ]
    return np.asarray(feats, dtype=np.float64)


def variants(bgr: np.ndarray) -> list[tuple[str, np.ndarray]]:
    out = [("goc", bgr)]
    M = cv2.getRotationMatrix2D((bgr.shape[1] / 2, bgr.shape[0] / 2), 4, 1.0)
    out.append(("xoay4", cv2.warpAffine(bgr, M, (bgr.shape[1], bgr.shape[0]))))
    out.append(("nhoe", cv2.GaussianBlur(bgr, (0, 0), 1.5)))
    _ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out.append(("jpg92", cv2.imdecode(buf, cv2.IMREAD_COLOR)))
    return out


def build_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sinh (X, y, groups): thật = khung camera, giả = ghép 3 nguồn ngoài.

    ``groups`` = ``<camera>/<frame>|<donor|real>|<biến đổi>`` — tên ĐẦY ĐỦ
    (camera + khung) để chia train/test theo khung gốc, tránh rò rỉ: lần chạy
    đầu chỉ dùng ``p.stem`` nên ``camera_orig_f00`` của dev0 và dev1 trùng nhau,
    cùng một khung rơi vào cả train lẫn test → AUC 1,000 giả tạo.
    """
    donors = [
        cv2.imread(str(REPO / f"data/demo_output/sources/portrait_0{i}.jpg"))
        for i in range(1, 5)
    ]
    donors = [d for d in donors if d is not None]
    sw = NeuralFaceSwapper(model="hyperswap")
    X, y, groups = [], [], []
    reals = sorted(REPO.glob("data/camera_demo/dev*/camera_orig_f*.png")) + sorted(
        REPO.glob("data/captures/camera_burst_dev0_f0*.png")
    )
    for p in reals:
        img = cv2.imread(str(p))
        if img is None:
            continue
        stem = f"{p.parent.name}/{p.stem}"
        for vn, v in variants(img):
            f = extract_features(v)
            if f is not None:
                X.append(f)
                y.append(0)
                groups.append(f"{stem}|real|{vn}")
    for p in reals[:14]:
        img = cv2.imread(str(p))
        if img is None:
            continue
        stem = f"{p.parent.name}/{p.stem}"
        for j, donor in enumerate(donors[:3]):
            prep = sw.prepare_source(donor)
            fake, _ = sw.swap(img, prep, boost=1)
            for vn, v in variants(fake):
                f = extract_features(v)
                if f is not None:
                    X.append(f)
                    y.append(1)
                    groups.append(f"{stem}|d{j}|{vn}")
    return np.asarray(X), np.asarray(y), groups


def _logreg_fit(
    X: np.ndarray, y: np.ndarray, *, l2: float = 1.0, iters: int = 400
) -> tuple[np.ndarray, float]:
    w = np.zeros(X.shape[1])
    b = 0.0
    for _ in range(iters):
        z = X @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        gw = X.T @ (p - y) / len(y) + l2 * w / len(y)
        gb = float(np.mean(p - y))
        w -= 0.5 * gw
        b -= 0.5 * gb
    return w, b


def _auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    wins = sum(float(s > n) + 0.5 * float(s == n) for s in pos for n in neg)
    return float(wins / (len(pos) * len(neg)))


def main() -> int:
    X, y, groups = build_dataset()
    print(
        f"dataset: {len(y)} mẫu ({int(y.sum())} giả / {int((1 - y).sum())} thật), {X.shape[1]} đặc trưng"
    )
    # chia theo NGUỒN ẢNH: train trên các ảnh chẵn, test trên ảnh lẻ (theo stem)
    stems = sorted({g.split("|")[0] for g in groups})
    test_stems = set(stems[1::2])
    te = np.array([g.split("|")[0] in test_stems for g in groups])
    tr = ~te
    med = np.median(X[tr], axis=0)
    iqr = np.percentile(X[tr], 75, axis=0) - np.percentile(X[tr], 25, axis=0)
    iqr[iqr < 1e-6] = 1.0
    Xs = (X - med) / iqr
    w, b = _logreg_fit(Xs[tr], y[tr].astype(float))
    s_tr = Xs[tr] @ w + b
    s_te = Xs[te] @ w + b
    print(f"train AUC = {_auc(s_tr, y[tr]):.3f} | TEST AUC = {_auc(s_te, y[te]):.3f}")
    # ngưỡng ở FPR=0 trên train
    thr = float(s_tr[y[tr] == 0].max()) if (y[tr] == 0).any() else 0.0
    tp = int(((s_te >= thr) & (y[te] == 1)).sum())
    fp = int(((s_te >= thr) & (y[te] == 0)).sum())
    npos = int((y[te] == 1).sum())
    nneg = int((y[te] == 0).sum())
    print(f"TEST @FPR=0: bắt {tp}/{npos} giả, báo nhầm {fp}/{nneg} thật")
    print("trọng số đặc trưng:", np.round(w, 2).tolist())
    out = REPO / "data/demo_output/learned_detector.json"
    out.write_text(
        json.dumps(
            {
                "w": w.tolist(),
                "b": b,
                "med": med.tolist(),
                "iqr": iqr.tolist(),
                "thr": thr,
                "test_auc": _auc(s_te, y[te]),
                "test_tp": tp,
                "test_fp": fp,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print("saved", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
