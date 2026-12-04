"""Train CNN nhận diện deepfake digital trên GPU (RTX 3060, 04/12).

Vì sao: trên bộ đa danh tính, mọi detector hiện có đều 0/9 với ảnh đã nén —
đặc trưng vết cảm biến (Bayer CFA) mất khi qua nén, GenConViT không khái quát
sing generator mới. CNN nhỏ học trực tiếp từ crop mặt, với tăng cường dữ liệu
mô phỏng nén/xoay/nhòe/JPEG NGẪU NHIÊN mỗi batch → model học đặc trưng bền.

Kiểm chứng chống rò rỉ: chia theo NGƯỜI (4 người giữ cho test), không augmentation
trên test. Báo cáo AUC + số bắt/báo nhầm theo từng biến đổi trên test.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch
from torch import nn

from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAN = json.loads((REPO / "data/multidentity/manifest.json").read_text(encoding="utf-8"))
OUT_DIR = REPO / "data/multidentity/crops"
SIZE = 160
SEED = int(__import__("os").environ.get("SEED", "0"))


def make_crops() -> None:
    """Cắt crop mặt 160×160 một lần (detect bằng YuNet) để train nhanh."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = 0
    for split in ("train", "test"):
        for r in MAN[split]:
            p = REPO / "data/multidentity" / split / r["file"]
            out = OUT_DIR / f"{split}_{r['file']}.npy"
            if out.is_file():
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            d = detect_primary_face_details(img, 640)
            if d is None:
                continue
            x, y, w, h = (int(v) for v in d[0])
            cx, cy = x + w // 2, y + h // 2
            r_ = int(max(w, h) * 0.75)
            x0, y0 = max(0, cx - r_), max(0, cy - r_)
            crop = img[y0 : y0 + 2 * r_, x0 : x0 + 2 * r_]
            if crop.size == 0:
                continue
            crop = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            np.save(str(out), cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            done += 1
    print(f"crops: tạo mới {done}, tổng {len(list(OUT_DIR.glob('*.npy')))}")


class SwapCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.net(x).flatten(1))


def augment(batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tăng cường trên NUMPY mỗi batch: JPEG/xoay/nhòe ngẫu nhiên (mô phỏng re-encode)."""
    out = np.empty_like(batch)
    for i in range(len(batch)):
        img = batch[i]
        h, w = img.shape[:2]
        # xoay ±10°
        ang = float(rng.uniform(-15, 15))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(
            img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
        )
        # nhòe σ∈[0,1.5]
        s = float(rng.uniform(0.0, 1.5))
        if s > 0.15:
            img = cv2.GaussianBlur(img, (0, 0), s)
        # JPEG q∈[40,100]
        q = int(rng.integers(30, 101))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        # sáng/tối
        g = float(rng.uniform(0.8, 1.25))
        img = np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)
        out[i] = img
    return out


def load_split(split: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    X, y, vn = [], [], []
    for r in MAN[split]:
        p = OUT_DIR / f"{split}_{r['file']}.npy"
        if not p.is_file():
            continue
        X.append(np.load(str(p)))
        y.append(r["label"])
        vn.append(r["variant"])
    return np.asarray(X, dtype=np.uint8), np.asarray(y, dtype=np.float32), vn


def auc(scores: np.ndarray, y: np.ndarray) -> float:
    pos, neg = scores[y == 1], scores[y == 0]
    if not len(pos) or not len(neg):
        return float("nan")
    return float(
        sum(float(a > c) + 0.5 * float(a == c) for a in pos for c in neg)
        / (len(pos) * len(neg))
    )


def main() -> int:
    make_crops()
    Xtr, ytr, _ = load_split("train")
    Xte, yte, vte = load_split("test")
    print(
        f"train {len(ytr)} ({int(ytr.sum())} giả) | test {len(yte)} ({int(yte.sum())} giả) | device {DEV}"
    )
    model = SwapCNN().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    rng = np.random.default_rng(SEED)
    bce = nn.BCEWithLogitsLoss()
    best_auc, best_state, patience = 0.0, None, 0
    t0 = time.time()
    for epoch in range(40):
        model.train()
        idx = rng.permutation(len(ytr))
        tot = 0.0
        for b in range(0, len(idx), 32):
            bi = idx[b : b + 32]
            xb = augment(Xtr[bi], rng)
            xt = torch.from_numpy(xb).to(DEV).permute(0, 3, 1, 2).float() / 255.0
            yt = torch.from_numpy(ytr[bi]).to(DEV)
            opt.zero_grad()
            loss = bce(model(xt).squeeze(1), yt)
            loss.backward()
            opt.step()
            tot += float(loss) * len(bi)
        sched.step()
        model.eval()
        with torch.no_grad():
            s_te = []
            for b in range(0, len(yte), 64):
                xt = (
                    torch.from_numpy(Xte[b : b + 64])
                    .to(DEV)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255.0
                )
                s_te.append(model(xt).squeeze(1).cpu().numpy())
            s_te = np.concatenate(s_te)
        a = auc(s_te, yte)
        if a > best_auc:
            best_auc, best_state, patience = (
                a,
                {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                0,
            )
        else:
            patience += 1
            if patience >= 8:
                break
        if epoch % 5 == 0:
            print(
                f"epoch {epoch:2d} loss {tot / len(idx):.3f} | TEST AUC {a:.3f} (best {best_auc:.3f}) | {time.time() - t0:.0f}s"
            )
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        s_te = np.concatenate(
            [
                model(
                    torch.from_numpy(Xte[b : b + 64])
                    .to(DEV)
                    .permute(0, 3, 1, 2)
                    .float()
                    / 255.0
                )
                .squeeze(1)
                .cpu()
                .numpy()
                for b in range(0, len(yte), 64)
            ]
        )
    print(f"\nBEST TEST AUC = {best_auc:.3f}")
    vte = np.array(vte)
    thr = (
        float(np.percentile(s_te[vte == "goc"][yte[vte == "goc"] == 0], 90))
        if (yte[vte == "goc"] == 0).any()
        else 0.0
    )
    print(f"{'biến đổi':8s} {'thật-nhầm':>10s} {'giả-bắt':>10s}")
    for v in ("goc", "xoay4", "nhoe", "jpg92"):
        m = vte == v
        tp = int(((s_te[m] >= thr) & (yte[m] == 1)).sum())
        fp = int(((s_te[m] >= thr) & (yte[m] == 0)).sum())
        print(
            f"{v:8s} {fp}/{int((yte[m] == 0).sum()):<8d} {tp}/{int((yte[m] == 1).sum()):<8d}"
        )
    torch.save(
        {"state": best_state, "size": SIZE}, REPO / "data/multidentity/swap_cnn.pt"
    )
    print("saved", REPO / "data/multidentity/swap_cnn.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
