"""Train bộ dò Deepfake Dual-Channel SBI (CVPR 2022) + NPR (CVPR 2024) trên GPU RTX 3060.

Khắc phục triệt để 3 lỗi khiến bản CNN trước suy biến hằng số (AUC 0,5819):
1. Mất cân bằng lớp 5:1 (260 giả / 52 thật) → lấy mẫu cân bằng 50/50 mỗi batch.
2. Mạng tự xây từ đầu trên 12 danh tính + augment 100% làm mờ/JPEG q30 nặng → thay bằng
   EfficientNet-B0 pretrained (6 kênh: RGB chuẩn hoá ImageNet + phần dư lân cận NPR
   CVPR 2024) kết hợp Self-Blended Images (SBI, CVPR 2022 Oral) và augment xác suất
   đúng chuẩn RGB↔BGR.
3. Rò rỉ tập test khi chọn epoch/ngưỡng → tách 3 tầng không trùng danh tính lẫn donor:
   10 danh tính train / 3 danh tính val / 3 danh tính test (giữ nguyên toàn bộ test).

Đánh giá 4 kịch bản độc lập ở cuối (lưu ``data/multidentity/sbi_npr_eval.json``):
- Regime 1: 3 danh tính unseen (``data/multidentity/test``, HyperSwap-256, 4 biến đổi).
- Regime 2: 3 danh tính unseen + generator unseen ``InSwapper-128`` (gốc & JPEG q92).
- Regime 3: Khung camera thật ``dev0``/``dev1`` (PNG, JPEG q92, JPEG q80) + ghép neural.
- Regime 4: Pilot ngoài ``data/deepfake-coc-pilot`` (8 thật / 8 giả quay màn hình CoC).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch
import torch.nn.functional as F
from torch import nn

from imageguard.evaluation.swap_goals import build_swapper
from imageguard.forensics.ml.face_detect import detect_primary_face_details

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAN_PATH = REPO / "data/multidentity/manifest.json"
OUT_CROPS = REPO / "data/multidentity/crops_224"
MODEL_OUT = REPO / "data/multidentity/sbi_npr_detector.pt"
EVAL_OUT = REPO / "data/multidentity/sbi_npr_eval.json"
SIZE = 224
SEED = int(os.environ.get("SEED", "20261204"))
EPOCHS = int(os.environ.get("EPOCHS", "28"))
BATCH_SIZE = 32

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _extract_face_crop_rgb(bgr: np.ndarray, size: int = SIZE) -> np.ndarray | None:
    """Cắt crop vuông quanh hộp mặt YuNet (+lề 0.75×), trả RGB uint8 (size×size)."""
    if bgr is None or bgr.size == 0:
        return None
    det = detect_primary_face_details(bgr, 640)
    if det is None:
        return None
    x, y, w, h = (int(v) for v in det[0])
    cx, cy = x + w // 2, y + h // 2
    r_ = max(16, int(max(w, h) * 0.75))
    x0, y0 = max(0, cx - r_), max(0, cy - r_)
    x1, y1 = min(bgr.shape[1], cx + r_), min(bgr.shape[0], cy + r_)
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0 or min(crop.shape[:2]) < 16:
        return None
    interp = cv2.INTER_AREA if min(crop.shape[:2]) >= size else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (size, size), interpolation=interp)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def make_crops(manifest: dict[str, list[dict[str, Any]]]) -> None:
    """Chuẩn bị cache crop 224×224 RGB một lần cho toàn bộ multidentity."""
    OUT_CROPS.mkdir(parents=True, exist_ok=True)
    done = 0
    for split in ("train", "test"):
        for r in manifest[split]:
            src_path = REPO / "data/multidentity" / split / r["file"]
            out_path = OUT_CROPS / f"{split}_{r['file']}.npy"
            if out_path.is_file():
                continue
            img = cv2.imdecode(
                np.fromfile(str(src_path), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            crop_rgb = _extract_face_crop_rgb(img, SIZE)
            if crop_rgb is None:
                continue
            np.save(str(out_path), crop_rgb)
            done += 1
    total = len(list(OUT_CROPS.glob("*.npy")))
    print(f"crops_224: tạo mới {done}, tổng {total}")


def split_multidentity(
    manifest: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Tách 13 danh tính train -> 10 train + 3 val không trùng target/donor; giữ nguyên test."""
    train_ids = sorted({str(r["id"]) for r in manifest["train"]})
    val_ids = set(train_ids[-3:])  # ('portrait_p13', 'portrait_p14', 'portrait_p16')
    tr_rows = [r for r in manifest["train"] if str(r["id"]) not in val_ids]
    va_rows = [r for r in manifest["train"] if str(r["id"]) in val_ids]
    te_rows = list(manifest["test"])
    tr_donors = {str(r.get("donor", "")) for r in tr_rows if r.get("donor")}
    assert not (val_ids & tr_donors), (
        f"Val IDs leak into train donors: {val_ids & tr_donors}"
    )
    print(
        f"split zero-leakage: train_ids={len(train_ids) - len(val_ids)} ({len(tr_rows)} ảnh), "
        f"val_ids={sorted(val_ids)} ({len(va_rows)} ảnh), "
        f"test_ids={sorted({str(r['id']) for r in te_rows})} ({len(te_rows)} ảnh)"
    )
    return tr_rows, va_rows, te_rows


def load_rows_crops(
    split_dir: str, rows: list[dict[str, Any]]
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    xs, ys, vs = [], [], []
    for r in rows:
        p = OUT_CROPS / f"{split_dir}_{r['file']}.npy"
        if not p.is_file():
            continue
        xs.append(np.load(str(p)))
        ys.append(int(r["label"]))
        vs.append(str(r["variant"]))
    return np.asarray(xs, dtype=np.uint8), np.asarray(ys, dtype=np.float32), vs


def make_sbi_sample(rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tạo mẫu giả tự hòa trộn SBI (Shiohara & Yamasaki, CVPR 2022 Oral) từ crop thật."""
    h, w = rgb.shape[:2]
    src = rgb.astype(np.float32)

    # 1. Dịch chuyển affine nhẹ (~±2.5% kích thước mặt) tạo lệch biên giới cấu trúc.
    tx = float(rng.uniform(-0.025, 0.025)) * w
    ty = float(rng.uniform(-0.025, 0.025)) * h
    scale = float(rng.uniform(0.96, 1.04))
    ang = float(rng.uniform(-2.5, 2.5))
    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    src_w = cv2.warpAffine(
        src,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    # 2. Lệch phân bố màu/sáng Lab & độ sắc nét giữa mặt nguồn giả và nền đích.
    src_u8 = np.clip(np.rint(src_w), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(src_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip(
        lab[:, :, 0] * float(rng.uniform(0.92, 1.08)) + float(rng.uniform(-10.0, 10.0)),
        0.0,
        255.0,
    )
    lab[:, :, 1] = np.clip(lab[:, :, 1] + float(rng.uniform(-6.0, 6.0)), 0.0, 255.0)
    lab[:, :, 2] = np.clip(lab[:, :, 2] + float(rng.uniform(-6.0, 6.0)), 0.0, 255.0)
    src_w = cv2.cvtColor(np.rint(lab).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(
        np.float32
    )

    if rng.random() < 0.65:
        sig = float(rng.uniform(0.5, 1.3))
        src_w = cv2.GaussianBlur(src_w, (0, 0), sig)
    else:
        blur = cv2.GaussianBlur(src_w, (0, 0), 1.0)
        amt = float(rng.uniform(0.3, 0.8))
        src_w = np.clip(src_w + amt * (src_w - blur), 0.0, 255.0)

    # 3. Mặt nạ elip nội mặt mềm ngẫu nhiên (feather mạnh theo SBI).
    mask = np.zeros((h, w), dtype=np.float32)
    cx = round(w * (0.5 + float(rng.uniform(-0.04, 0.04))))
    cy = round(h * (0.52 + float(rng.uniform(-0.04, 0.04))))
    ax = max(16, round(w * float(rng.uniform(0.25, 0.37))))
    ay = max(20, round(h * float(rng.uniform(0.29, 0.42))))
    ell_ang = float(rng.uniform(-8.0, 8.0))
    cv2.ellipse(mask, (cx, cy), (ax, ay), ell_ang, 0, 360, 1.0, -1)
    feather = float(rng.uniform(5.0, 15.0))
    mask = np.clip(cv2.GaussianBlur(mask, (0, 0), feather), 0.0, 1.0)[:, :, None]

    out = rgb.astype(np.float32) * (1.0 - mask) + src_w * mask
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def augment_batch(batch_rgb: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Tăng cường xác suất giữ đúng không gian màu RGB↔BGR khi nén JPEG."""
    out = np.empty_like(batch_rgb)
    for i in range(len(batch_rgb)):
        img = batch_rgb[i].copy()
        h, w = img.shape[:2]
        if rng.random() < 0.80:
            # Cắt/dịch ngẫu nhiên ±8% và scale 0.85–1.15: buộc model nhìn dấu hiệu
            # CỤC BỘ thay vì nhận dạng danh tính. Đo 04/12: không có bước này,
            # ảnh thật của người lạ bị chấm theo DANH TÍNH (p12 0,88, p15 0,56).
            s = float(rng.uniform(0.85, 1.15))
            cx = 0.5 + float(rng.uniform(-0.08, 0.08))
            cy = 0.5 + float(rng.uniform(-0.08, 0.08))
            # affine: quanh tâm (cx*w, cy*h), scale s
            mat = np.array(
                [[s, 0, cx * w - s * cx * w], [0, s, cy * h - s * cy * h]], np.float64
            )
            img = cv2.warpAffine(
                img,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        if rng.random() < 0.50:
            img = np.ascontiguousarray(img[:, ::-1])
        if rng.random() < 0.40:
            ang = float(rng.uniform(-10.0, 10.0))
            mat = cv2.getRotationMatrix2D(
                (w * 0.5, h * 0.5), ang, float(rng.uniform(0.95, 1.05))
            )
            img = cv2.warpAffine(
                img,
                mat,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
        if rng.random() < 0.35:
            sig = float(rng.uniform(0.3, 1.5))
            img = cv2.GaussianBlur(img, (0, 0), sig)
        if rng.random() < 0.40:
            gain = float(rng.uniform(0.82, 1.20))
            bias = float(rng.uniform(-10.0, 10.0))
            img = np.clip(img.astype(np.float32) * gain + bias, 0.0, 255.0).astype(
                np.uint8
            )
        if rng.random() < 0.55:
            q = int(rng.integers(60, 99))
            bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if dec is not None:
                    img = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        out[i] = img
    return out


class SbiNprDetector(nn.Module):
    """Dual-Channel [RGB ImageNet + NPR Residual] EfficientNet-B0 / ResNet-18."""

    def __init__(self, *, pretrained: bool = True) -> None:
        super().__init__()
        import torchvision.models as tvm

        self.register_buffer(
            "rgb_mean",
            torch.tensor(_IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "rgb_std",
            torch.tensor(_IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.backbone_name = "efficientnet_b0"
        self.pretrained_loaded = False

        backbone = None
        if pretrained:
            try:
                backbone = tvm.efficientnet_b0(
                    weights=tvm.EfficientNet_B0_Weights.DEFAULT
                )
                self.pretrained_loaded = True
            except (OSError, RuntimeError) as exc:
                print(
                    f"[WARN] Không tải được EfficientNet-B0 pretrained ({exc}); thử ResNet-18"
                )
                try:
                    backbone = tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)
                    self.backbone_name = "resnet18"
                    self.pretrained_loaded = True
                except (OSError, RuntimeError) as exc2:
                    print(
                        f"[WARN] Không tải được ResNet-18 pretrained ({exc2}); fallback weights=None"
                    )
        if backbone is None:
            backbone = tvm.efficientnet_b0(weights=None)

        if self.backbone_name == "efficientnet_b0":
            old_conv: nn.Conv2d = backbone.features[0][0]
            new_conv = _expand_conv_to_6ch(old_conv)
            backbone.features[0][0] = new_conv
            in_feats = backbone.classifier[1].in_features
            backbone.classifier = nn.Sequential(
                nn.Dropout(p=0.30, inplace=True),
                nn.Linear(in_feats, 1),
            )
            self.head_params = list(new_conv.parameters()) + list(
                backbone.classifier.parameters()
            )
        else:
            old_conv = backbone.conv1
            new_conv = _expand_conv_to_6ch(old_conv)
            backbone.conv1 = new_conv
            in_feats = backbone.fc.in_features
            backbone.fc = nn.Sequential(
                nn.Dropout(p=0.30),
                nn.Linear(in_feats, 1),
            )
            self.head_params = list(new_conv.parameters()) + list(
                backbone.fc.parameters()
            )

        head_ids = {id(p) for p in self.head_params}
        self.backbone_params = [
            p for p in backbone.parameters() if id(p) not in head_ids
        ]
        self.backbone = backbone

    def forward(self, x_01: torch.Tensor) -> torch.Tensor:
        """Nhận tensor RGB [0, 1] cỡ (N, 3, 224, 224) → trả logits (N,)."""
        down = F.interpolate(x_01, scale_factor=0.5, mode="nearest")
        up = F.interpolate(down, size=x_01.shape[-2:], mode="nearest")
        npr = torch.clamp((x_01 - up) * 4.0, -1.0, 1.0)
        rgb_norm = (x_01 - self.rgb_mean) / self.rgb_std
        feat_6ch = torch.cat([rgb_norm, npr], dim=1)
        return self.backbone(feat_6ch).squeeze(1)


def _expand_conv_to_6ch(old_conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        6,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        new_conv.weight[:, :3].copy_(old_conv.weight)
        new_conv.weight[:, 3:6].copy_(old_conv.weight * 0.5)
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diffs = pos[:, None] - neg[None, :]
    return float(np.mean((diffs > 0) + 0.5 * (diffs == 0)))


def predict_crops_rgb(model: nn.Module, crops_rgb: np.ndarray) -> np.ndarray:
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(crops_rgb), 64):
            xb = torch.from_numpy(crops_rgb[start : start + 64]).to(DEV)
            xt = xb.permute(0, 3, 1, 2).float() / 255.0
            preds.append(torch.sigmoid(model(xt)).cpu().numpy())
    return np.concatenate(preds) if preds else np.zeros((0,), dtype=np.float32)


def select_val_threshold(
    scores: np.ndarray, labels: np.ndarray, variants: list[str]
) -> dict[str, float]:
    """Chọn ngưỡng chỉ trên validation split (tuyệt đối không chạm tập test)."""
    v_arr = np.array(variants)
    real_goc = scores[(labels == 0) & (v_arr == "goc")]
    real_all = scores[labels == 0]
    p90_real = float(np.percentile(real_goc if len(real_goc) else real_all, 90))
    # Youden-J trên validation
    cands = np.unique(np.round(scores, 4))
    best_j, best_thr = -1.0, float(np.median(scores))
    for t in cands:
        tpr = float(np.mean(scores[labels == 1] >= t)) if np.any(labels == 1) else 0.0
        fpr = float(np.mean(scores[labels == 0] >= t)) if np.any(labels == 0) else 0.0
        j = tpr - fpr
        if j > best_j:
            best_j, best_thr = j, float(t)
    return {
        "youden_thr": round(best_thr, 4),
        "val_youden_j": round(best_j, 4),
        "val_p90_real_thr": round(p90_real, 4),
    }


def _eval_by_variants(
    scores: np.ndarray,
    labels: np.ndarray,
    variants: list[str],
    thr: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_total": len(labels),
        "n_real": int(np.sum(labels == 0)),
        "n_fake": int(np.sum(labels == 1)),
        "auc_overall": round(compute_auc(scores, labels), 4),
        "thr_used": round(float(thr), 4),
        "per_variant": {},
    }
    v_arr = np.array(variants)
    for v in sorted(set(variants)):
        m = v_arr == v
        r_m = m & (labels == 0)
        f_m = m & (labels == 1)
        fp = int(np.sum(scores[r_m] >= thr)) if np.any(r_m) else 0
        nr = int(np.sum(r_m))
        tp = int(np.sum(scores[f_m] >= thr)) if np.any(f_m) else 0
        nf = int(np.sum(f_m))
        out["per_variant"][v] = {
            "auc": round(compute_auc(scores[m], labels[m]), 4),
            "fp": fp,
            "nr": nr,
            "tp": tp,
            "nf": nf,
            "real_mean": round(float(np.mean(scores[r_m])), 4) if nr else None,
            "fake_mean": round(float(np.mean(scores[f_m])), 4) if nf else None,
        }
    return out


def eval_regime_2_inswapper(
    model: nn.Module,
    test_ids: list[str],
    thr: float,
) -> dict[str, Any]:
    """Regime 2: 3 danh tính unseen + generator unseen InSwapper-128 (gốc & JPEG q92)."""
    sw, boost = build_swapper("identity")
    donors = ["portrait_01", "portrait_02", "portrait_04"]
    preps = []
    for d in donors:
        d_bgr = cv2.imread(str(REPO / f"data/demo_output/sources/{d}.jpg"))
        if d_bgr is not None:
            preps.append(sw.prepare_source(d_bgr))

    crops, labels, variants = [], [], []
    for tid in test_ids:
        real_path = REPO / f"data/multidentity/test/{tid}_real_goc.png"
        real_bgr = cv2.imread(str(real_path))
        if real_bgr is None:
            continue
        for v_name, q in (("goc", None), ("jpg92", 92)):
            view = real_bgr
            if q is not None:
                ok, buf = cv2.imencode(".jpg", real_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
                if ok:
                    view = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            cr = _extract_face_crop_rgb(view)
            if cr is not None:
                crops.append(cr)
                labels.append(0)
                variants.append(v_name)

        for prep in preps[:3]:
            fake_bgr, _ = sw.swap(real_bgr, prep, boost=boost, enhance=False)
            for v_name, q in (("goc", None), ("jpg92", 92)):
                view = fake_bgr
                if q is not None:
                    ok, buf = cv2.imencode(
                        ".jpg", fake_bgr, [cv2.IMWRITE_JPEG_QUALITY, q]
                    )
                    if ok:
                        view = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                cr = _extract_face_crop_rgb(view)
                if cr is not None:
                    crops.append(cr)
                    labels.append(1)
                    variants.append(v_name)

    arr_x = np.asarray(crops, dtype=np.uint8)
    arr_y = np.asarray(labels, dtype=np.float32)
    scores = predict_crops_rgb(model, arr_x)
    return _eval_by_variants(scores, arr_y, variants, thr)


def eval_regime_3_camera(model: nn.Module, thr: float) -> dict[str, Any]:
    """Regime 3: Ảnh camera thật dev0/dev1 vs ghép InSwapper-128 & HyperSwap-256."""
    donor_p = REPO / "data/deepfake-coc-pilot/case-04.png"
    donor_bgr = cv2.imdecode(
        np.fromfile(str(donor_p), dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if donor_bgr is None:
        return {"error": "missing case-04.png"}

    cam_paths: list[Path] = []
    for pat in (
        sorted((REPO / "data/captures").glob("camera_dev0_*.png"))[-2:],
        sorted((REPO / "data/camera_demo/dev0").glob("camera_orig_f*.png"))[:2],
        sorted((REPO / "data/camera_demo/dev1").glob("camera_orig_f*.png"))[:2],
    ):
        cam_paths.extend(pat)

    sw_id, b_id = build_swapper("identity")
    sw_rec, b_rec = build_swapper("reconstruction")
    prep_id = sw_id.prepare_source(donor_bgr)
    prep_rec = sw_rec.prepare_source(donor_bgr)

    crops, labels, variants = [], [], []
    for p in cam_paths:
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None or detect_primary_face_details(bgr, 640) is None:
            continue
        f_id, _ = sw_id.swap(bgr, prep_id, boost=b_id, enhance=False)
        f_rec, _ = sw_rec.swap(bgr, prep_rec, boost=b_rec, enhance=False)
        for v_name, q in (("png", None), ("jpg92", 92), ("jpg80", 80)):
            for lbl, src_img in ((0, bgr), (1, f_id), (1, f_rec)):
                view = src_img
                if q is not None:
                    ok, buf = cv2.imencode(
                        ".jpg", src_img, [cv2.IMWRITE_JPEG_QUALITY, q]
                    )
                    if ok:
                        view = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                cr = _extract_face_crop_rgb(view)
                if cr is not None:
                    crops.append(cr)
                    labels.append(lbl)
                    variants.append(v_name)

    arr_x = np.asarray(crops, dtype=np.uint8)
    arr_y = np.asarray(labels, dtype=np.float32)
    scores = predict_crops_rgb(model, arr_x)
    return _eval_by_variants(scores, arr_y, variants, thr)


def eval_regime_4_coc_pilot(model: nn.Module, thr: float) -> dict[str, Any]:
    """Regime 4: 16 ảnh Caught on Camera (8 thật / 8 giả quay màn hình)."""
    coc_dir = REPO / "data/deepfake-coc-pilot"
    cases = json.loads((coc_dir / "cases.json").read_text(encoding="utf-8"))
    crops, labels, variants = [], [], []
    for c in cases:
        p = coc_dir / c["file"]
        bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        cr = _extract_face_crop_rgb(bgr)
        if cr is None:
            continue
        crops.append(cr)
        labels.append(1 if c["label"] == "fake" else 0)
        variants.append("coc_pilot")
    arr_x = np.asarray(crops, dtype=np.uint8)
    arr_y = np.asarray(labels, dtype=np.float32)
    scores = predict_crops_rgb(model, arr_x)
    return _eval_by_variants(scores, arr_y, variants, thr)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    manifest = json.loads(MAN_PATH.read_text(encoding="utf-8"))
    make_crops(manifest)
    tr_rows, va_rows, te_rows = split_multidentity(manifest)

    X_tr, y_tr, _ = load_rows_crops("train", tr_rows)
    X_va, y_va, v_va = load_rows_crops("train", va_rows)
    X_te, y_te, v_te = load_rows_crops("test", te_rows)

    real_tr = X_tr[y_tr == 0]
    fake_tr = X_tr[y_tr == 1]
    print(
        f"crops loaded | train real={len(real_tr)}, fake={len(fake_tr)} (+SBI) | "
        f"val={len(y_va)} ({int(y_va.sum())} fake) | test={len(y_te)} ({int(y_te.sum())} fake) | dev={DEV}"
    )

    model = SbiNprDetector(pretrained=True).to(DEV)
    print(f"model={model.backbone_name} pretrained={model.pretrained_loaded}")

    opt = torch.optim.AdamW(
        [
            {"params": model.backbone_params, "lr": 1e-4},
            {"params": model.head_params, "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    bce = nn.BCEWithLogitsLoss()

    steps_per_epoch = max(12, len(fake_tr) // 16 + 4)
    best_val_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    patience = 0
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps_per_epoch):
            r_idx = rng.integers(0, len(real_tr), size=16)
            f_idx = rng.integers(0, len(fake_tr), size=8)
            s_idx = rng.integers(0, len(real_tr), size=8)

            xb_real = real_tr[r_idx]
            xb_neural = fake_tr[f_idx]
            xb_sbi = np.stack([make_sbi_sample(real_tr[k], rng) for k in s_idx], axis=0)

            xb = np.concatenate([xb_real, xb_neural, xb_sbi], axis=0)
            yb = np.concatenate(
                [np.zeros(16, dtype=np.float32), np.ones(16, dtype=np.float32)], axis=0
            )
            perm = rng.permutation(len(xb))
            xb = augment_batch(xb[perm], rng)
            # Label smoothing 0.05 (y ∈ {0.05, 0.95}) chống tự tin thái quá.
            yb_smooth = yb[perm] * 0.90 + 0.05

            xt = torch.from_numpy(xb).to(DEV).permute(0, 3, 1, 2).float() / 255.0
            yt = torch.from_numpy(yb_smooth).to(DEV)

            opt.zero_grad()
            loss = bce(model(xt), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach())

        sched.step()
        val_scores = predict_crops_rgb(model, X_va)
        val_auc = compute_auc(val_scores, y_va)
        if val_auc > best_val_auc + 1e-4:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            patience = 0
        else:
            patience += 1

        if epoch == 1 or epoch % 4 == 0 or patience == 0:
            print(
                f"epoch {epoch:02d}/{EPOCHS} loss={tot_loss / steps_per_epoch:.4f} | "
                f"VAL AUC={val_auc:.4f} (best={best_val_auc:.4f} @ep{best_epoch}) | {time.time() - t0:.1f}s"
            )
        if epoch >= 12 and patience >= 9:
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Ngưỡng chọn strictly trên VAL (không chạm test).
    val_scores = predict_crops_rgb(model, X_va)
    val_stats = select_val_threshold(val_scores, y_va, v_va)
    thr = val_stats["youden_thr"]

    print("\n=== ĐÁNH GIÁ 4 KỊCH BẢN ĐỘC LẬP ===")
    print(
        f"Validation split (3 unseen IDs): AUC={best_val_auc:.4f}, thresholds={val_stats}"
    )

    reg1 = _eval_by_variants(predict_crops_rgb(model, X_te), y_te, v_te, thr)
    test_ids = sorted({str(r["id"]) for r in te_rows})
    reg2 = eval_regime_2_inswapper(model, test_ids, thr)
    reg3 = eval_regime_3_camera(model, thr)
    reg4 = eval_regime_4_coc_pilot(model, thr)

    summary = {
        "backbone": model.backbone_name,
        "pretrained_loaded": model.pretrained_loaded,
        "seed": SEED,
        "best_epoch": best_epoch,
        "val_auc": round(best_val_auc, 4),
        "val_thresholds": val_stats,
        "threshold_used": thr,
        "regime_1_unseen_ids_hyperswap": reg1,
        "regime_2_unseen_ids_inswapper": reg2,
        "regime_3_camera_dev0_dev1": reg3,
        "regime_4_external_coc_pilot": reg4,
    }

    for name, reg in (
        ("Regime 1 (Unseen IDs, HyperSwap-256)", reg1),
        ("Regime 2 (Unseen IDs, InSwapper-128)", reg2),
        ("Regime 3 (Camera dev0/dev1, both gens)", reg3),
        ("Regime 4 (External CoC Pilot)", reg4),
    ):
        print(
            f"\n-- {name}: AUC={reg.get('auc_overall')} (real={reg.get('n_real')}, fake={reg.get('n_fake')}) --"
        )
        for vn, st in reg.get("per_variant", {}).items():
            print(
                f"   {vn:10s}: AUC={st['auc']:.4f} | FP={st['fp']}/{st['nr']} (mean={st['real_mean']}) | "
                f"TP={st['tp']}/{st['nf']} (mean={st['fake_mean']})"
            )

    torch.save(
        {
            "state": best_state,
            "backbone": model.backbone_name,
            "size": SIZE,
            "threshold": thr,
            "val_thresholds": val_stats,
            "val_auc": round(best_val_auc, 4),
        },
        MODEL_OUT,
    )
    EVAL_OUT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nSaved checkpoint: {MODEL_OUT}")
    print(f"Saved metrics   : {EVAL_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
