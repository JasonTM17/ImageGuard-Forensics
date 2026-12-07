"""P2 — fine-tune / train SBI-EfficientNet-B0 trên miền CAMERA (WildDeepfake).

Vì sao: detector SBI hiện tại đo thật AUC 0.57 trên khung camera (domain shift) dù val
in-domain được công bố 0.9898 (chưa kiểm chứng). WildDeepfake (7.314 face sequence / 707 video,
internet wild) đúng miền camera và đủ >=299 video cho bound FPR 95% <1%.

ĐIỀU KIỆN PHÁP LÝ: WildDeepfake là research-only, phải ký agreement + xác minh email học thuật
(https://github.com/OpenTAI/wild-deepfake). Script KHÔNG tự tải; đọc từ --data-root do người
 dùng cung cấp sau khi ký. Không nhúng token/credential.

Chạy (GPU venv có torch):
  C:/ImageGuard_GPU/venv/Scripts/python.exe scripts/finetune_sbi_camera_domain.py \
      --data-root <path>/deepfake_in_the_wild --epochs 8 --out data/runs/sbi_camera

Cấu trúc mong đợi (theo repo WildDeepfake): real train/, real test/, fake train/, fake test/,
mỗi thư mục con là một face sequence (= một video). Sequence = đơn vị video cho split/eval.

Metric báo cáo dùng module chung imageguard.evaluation.deepfake_metrics (AUC/AP/TPR@1%/EER/ECE
+ CI bootstrap theo video). Calibration temperature fit trên VAL, không in-sample.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from imageguard.evaluation.deepfake_metrics import (  # noqa: E402
    apply_temperature,
    average_precision,
    auc_rank,
    cluster_bootstrap_ci,
    eer,
    expected_calibration_error,
    fit_temperature,
    tpr_at_fpr,
)


def _log(msg: str) -> None:
    print(msg, flush=True)


def list_sequences(root: Path, split: str, label: int) -> list[dict]:
    """Mỗi thư mục con = 1 sequence/video; trả về dict frames + video id + label."""
    base = root / ("real" if label == 0 else "fake") / split
    if not base.is_dir():
        return []
    out = []
    for seq in sorted(base.iterdir()):
        if not seq.is_dir():
            continue
        frames = sorted(seq.glob("*.jpg")) + sorted(seq.glob("*.png"))
        if frames:
            out.append(dict(video=seq.name, label=label, frames=[str(f) for f in frames]))
    return out


def build_split(seqs: list[dict], val_frac: float, seed: int) -> dict:
    """Chia theo VIDEO (không theo frame) để không rò rỉ frame giữa train/val/test."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(seqs))
    n_val = max(1, int(round(val_frac * len(seqs))))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return {
        "train": [seqs[i] for i in train_idx],
        "val": [seqs[i] for i in val_idx],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--frames-per-video", type=int, default=32)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=20261205)
    p.add_argument("--out", type=Path, default=REPO / "data" / "runs" / "sbi_camera")
    p.add_argument("--eval-only", type=Path, default=None, help="checkpoint .pt để chỉ eval")
    args = p.parse_args(argv)

    if not args.data_root.is_dir():
        _log(f"KHÔNG thấy data-root {args.data_root}. WildDeepfake cần agreement; xem docstring.")
        return 2

    import cv2
    import torch
    from torch import nn

    from train_sbi_detector import SbiNet  # noqa: E402  (kiến trúc B0 + NPR tuỳ chọn)

    real_tr = list_sequences(args.data_root, "train", 0)
    fake_tr = list_sequences(args.data_root, "train", 1)
    real_te = list_sequences(args.data_root, "test", 0)
    fake_te = list_sequences(args.data_root, "test", 1)
    _log(f"sequences: real_tr={len(real_tr)} fake_tr={len(fake_tr)} "
         f"real_te={len(real_te)} fake_te={len(fake_te)}")
    if not real_tr or not fake_tr:
        _log("Thiếu sequence train real/fake — dừng.")
        return 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log(f"device={device}")

    def load_batch(seqs: list[dict], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for s in seqs:
            picks = rng.choice(len(s["frames"]), size=min(args.frames_per_video, len(s["frames"])),
                               replace=False)
            for i in picks:
                img = cv2.imread(s["frames"][int(i)])
                if img is None:
                    continue
                img = cv2.resize(img, (args.size, args.size))
                xs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
                ys.append(s["label"])
        return np.stack(xs), np.array(ys, dtype=np.int64)

    split = build_split(real_tr + fake_tr, args.val_frac, args.seed)
    net = SbiNet(channels=3, size=args.size).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()

    if args.eval_only:
        ck = torch.load(args.eval_only, map_location=device, weights_only=False)
        net.load_state_dict(ck["state"])
    else:
        rng = np.random.default_rng(args.seed)
        for ep in range(args.epochs):
            net.train()
            order = rng.permutation(len(split["train"]))
            tot = 0.0
            for st in range(0, len(order), args.batch):
                batch = [split["train"][i] for i in order[st:st + args.batch]]
                x, y = load_batch(batch, rng)
                xt = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
                yt = torch.from_numpy(y).to(device)
                opt.zero_grad()
                loss = lossf(net(xt), yt)
                loss.backward()
                opt.step()
                tot += float(loss)
            _log(f"epoch {ep}: loss={tot / max(1, len(order) // args.batch):.4f}")
        args.out.mkdir(parents=True, exist_ok=True)
        torch.save({"state": net.state_dict(), "size": args.size, "channels": 3},
                   args.out / "detector.pt")

    # ---- eval held-out TEST, aggregate theo VIDEO (mean + max logit) ----
    net.eval()
    rng = np.random.default_rng(args.seed + 1)
    per_video: dict[str, dict] = {}
    with torch.no_grad():
        for s in real_te + fake_te:
            x, y = load_batch([s], rng)
            xt = torch.from_numpy(x).permute(0, 3, 1, 2).to(device)
            logits = net(xt).float().cpu().numpy()
            per_video[s["video"]] = dict(label=int(s["label"]),
                                         mean_logit=float(logits[:, 1].mean() - logits[:, 0].mean()),
                                         max_logit=float((logits[:, 1] - logits[:, 0]).max()))
    # temperature fit trên VAL (không in-sample)
    vx, vy = load_batch(split["val"], np.random.default_rng(args.seed + 2))
    with torch.no_grad():
        vl = net(torch.from_numpy(vx).permute(0, 3, 1, 2).to(device)).float().cpu().numpy()
    T = fit_temperature(vl[:, 1] - vl[:, 0], vy)

    scores = np.array([v["mean_logit"] for v in per_video.values()])
    labels = np.array([v["label"] for v in per_video.values()])
    probs = 1.0 / (1.0 + np.exp(-scores))
    cal = apply_temperature(scores, T)
    clusters = np.array(list(per_video.keys()))
    lo, hi = cluster_bootstrap_ci(probs, labels, clusters, auc_rank, n=1000, seed=args.seed)
    report = dict(
        n_videos=len(per_video), n_real=int((labels == 0).sum()), n_fake=int((labels == 1).sum()),
        auc=round(float(auc_rank(probs, labels)), 4),
        ap=round(float(average_precision(probs, labels)), 4),
        tpr_at_fpr_1pct=round(float(tpr_at_fpr(probs, labels, 0.01)), 4),
        eer=round(float(eer(probs, labels)), 4),
        ece_raw=round(float(expected_calibration_error(probs, labels)), 4),
        temperature_val=round(float(T), 4),
        ece_calibrated=round(float(expected_calibration_error(cal, labels)), 4),
        auc_ci95=[round(float(lo), 4), round(float(hi), 4)],
    )
    _log(json.dumps(report, indent=1))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "eval_camera_domain.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
