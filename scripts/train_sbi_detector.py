"""Huấn luyện detector Deepfake tổng quát bằng Self-Blended Images (SBI) chính thức.

Paper: Kaede Shiohara, Toshihiko Yamasaki — *Detecting Deepfakes with
Self-Blended Images* (CVPR 2022, Oral). Ý tưởng: chỉ cần ảnh THẬT, tự hoà
trộn một phiên bản biến đổi của chính khuôn mặt vào ảnh gốc để tạo ảnh giả
giả lập; model học dấu hiệu hoà trộn nên tổng quát sang generator chưa thấy.

Mã này dịch công thức của repo chính thức ``mapooon/SelfBlendedImages``
(``utils/sbi.py``, ``utils/blend.py``, ``utils/funcs.py``, ``model.py``,
``utils/sam.py``) sang torchvision + albumentations. Phần toán học thuần
NumPy/OpenCV (mặt nạ bao lồi Face X-ray bốn kiểu ``dfl_full/components/``
``extended/facehull``, hoà trộn động, lật 68 mốc, lề cắt) nằm ở
``imageguard.evaluation.sbi_synthesis`` và được kiểm thử bởi
``tests/test_sbi_synthesis.py``.

Chỉ chạy trong môi trường GPU (PyTorch cu126, Python 3.13)::

    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\train_sbi_detector.py

Tiến trình lưu ``last.pt``/``top_*.pt``/``progress.json`` sau mỗi lần đánh giá
val; nếu bị ngắt thì chạy lại với ``--resume``. ``--boost-priority`` nâng tiến
trình train + worker lên ABOVE_NORMAL trên Windows khi máy bị chiếm CPU.

Dữ liệu: ``data/sbi_real`` do ``scripts/prepare_sbi_realpool.py`` tạo (crop
ngữ cảnh + 68 mốc + khung mặt + cụm danh tính, chia train/val/test không trùng
danh tính). Ảnh test KHÔNG được đọc ở đây.

Khác biệt so với mã gốc (có chủ đích, ghi để tái hiện):
1. EfficientNet-B0 256 px thay EfficientNet-B4 (advprop) 380 px — GPU 6 GB;
   trọng số ImageNet của torchvision, chuẩn hoá ImageNet thực hiện trong model.
2. Lịch train theo bước (``--steps``), LR giữ nguyên rồi giảm tuyến tính về 0
   ở 25 % cuối (đúng hình dạng ``LinearDecayLR`` của mã gốc).
3. Lấy mẫu cân bằng theo danh tính (mỗi cụm ArcFace có xác suất bằng nhau) để
   giảm phụ thuộc danh tính — nguyên nhân gốc E1 của detector trước.
4. Mã gốc cho ElasticTransform biến dạng MẶT NẠ chứ không biến dạng ảnh nguồn
   (``img`` không được gán lại sau biến đổi đàn hồi). Giữ nguyên hành vi đó.
5. Tăng cường AMP (fp16) để train nhanh hơn; phép nhiễu SAM không đổi vì tỉ
   lệ ``rho / ||grad||`` triệt tiêu hệ số scale của GradScaler.
6. Luật chọn checkpoint giữ đúng mã gốc: trong 5 checkpoint có val AUC cao
   nhất, lấy checkpoint xa nhất (muộn nhất). Ảnh test không tham gia chọn.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import albumentations as alb  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from imageguard.forensics.ml.sbi_crop import (  # noqa: E402
    face_box_from_landmarks68,
    sbi_crop_bounds,
)
from imageguard.evaluation.sbi_synthesis import (  # noqa: E402
    crop_face_bbox,
    crop_margins,
    dynamic_blend,
    hflip68,
    random_get_hull,
    rgb_to_input,
)

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)
DATA = REPO / "data" / "sbi_real"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Biến đổi ảnh nguồn / chung cần albumentations (mã gốc ``utils/sbi.py``).
# ---------------------------------------------------------------------------
class RandomDownScale(alb.core.transforms_interface.ImageOnlyTransform):
    """Nearest-downscale 2× hoặc 4× rồi phóng lại bằng linear (mã gốc)."""

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        h, w = img.shape[:2]
        r = (2, 4)[np.random.randint(2)]
        img_ds = cv2.resize(img, (int(w / r), int(h / r)), interpolation=cv2.INTER_NEAREST)
        return cv2.resize(img_ds, (w, h), interpolation=cv2.INTER_LINEAR)


def build_source_transforms() -> alb.Compose:
    return alb.Compose(
        [
            alb.Compose(
                [
                    alb.RGBShift((-20, 20), (-20, 20), (-20, 20), p=0.3),
                    alb.HueSaturationValue(
                        hue_shift_limit=(-0.3, 0.3),
                        sat_shift_limit=(-0.3, 0.3),
                        val_shift_limit=(-0.3, 0.3),
                        p=1,
                    ),
                    alb.RandomBrightnessContrast(
                        brightness_limit=(-0.1, 0.1), contrast_limit=(-0.1, 0.1), p=1
                    ),
                ],
                p=1,
            ),
            alb.OneOf(
                [
                    RandomDownScale(p=1),
                    alb.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1),
                ],
                p=1,
            ),
        ],
        p=1.0,
    )


def build_joint_transforms(camera_aug: bool = False) -> alb.Compose:
    """Áp dụng cho CẢ ảnh thật lẫn ảnh giả (cùng một lời gọi) — đúng mã gốc.

    ``camera_aug=True``: thêm nén JPEG mạnh + blur + downscale mô phỏng miền camera
    (ảnh quay lại, nén 4:2:0, mờ ống kính) để detector không chỉ học dấu self-blend
    trên ảnh sạch. Đo thật 12/2026: SBI train ảnh sạch cho AUC 0.57 trên khung camera.
    """
    ops = [
        alb.RGBShift((-20, 20), (-20, 20), (-20, 20), p=0.3),
        alb.HueSaturationValue(
            hue_shift_limit=(-0.3, 0.3),
            sat_shift_limit=(-0.3, 0.3),
            val_shift_limit=(-0.3, 0.3),
            p=0.3,
        ),
        alb.RandomBrightnessContrast(
            brightness_limit=(-0.3, 0.3), contrast_limit=(-0.3, 0.3), p=0.3
        ),
        alb.ImageCompression(quality_range=(40, 100), p=0.5),
    ]
    if camera_aug:
        ops += [
            alb.ImageCompression(quality_range=(50, 95), p=0.6),
            alb.GaussianBlur(blur_limit=(3, 3), p=0.2),
            alb.GaussNoise(std_range=(0.005, 0.02), p=0.35),
        ]
    return alb.Compose(ops, additional_targets={"image1": "image"}, p=1.0)


class SbiSynthesizer:
    """Tạo cặp (ảnh thật, ảnh SBI) từ một crop ngữ cảnh RGB uint8."""

    def __init__(self, camera_aug: bool = False) -> None:
        self.source_tf = build_source_transforms()
        self.joint_tf = build_joint_transforms(camera_aug=camera_aug)
        self.affine = alb.Affine(
            translate_percent={"x": (-0.03, 0.03), "y": (-0.015, 0.015)},
            scale=[0.95, 1 / 0.95],
            fit_output=False,
            p=1,
        )
        self.elastic = alb.ElasticTransform(alpha=50, sigma=7, p=1)

    def _randaffine(
        self, img: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        out = self.affine(image=img, mask=mask)
        img = out["image"]
        mask = out["mask"]
        # Giữ hành vi mã gốc: chỉ MẶT NẠ nhận biến dạng đàn hồi (kết quả biến
        # dạng ảnh nguồn bị mã gốc bỏ qua).
        mask = self.elastic(image=img, mask=mask)["mask"]
        return img, mask

    def self_blending(self, img: np.ndarray, landmark: np.ndarray) -> np.ndarray:
        mask = random_get_hull(landmark, img)
        source = img.copy()
        if np.random.rand() < 0.5:
            source = self.source_tf(image=source)["image"]
        else:
            img = self.source_tf(image=img)["image"]
        source, mask = self._randaffine(source, mask)
        img_blended, _ = dynamic_blend(source, img, mask)
        return np.clip(np.rint(img_blended), 0, 255).astype(np.uint8)

    def pair(
        self, img_rgb: np.ndarray, landmark: np.ndarray, train: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        fake = self.self_blending(img_rgb, landmark)
        if train:
            out = self.joint_tf(image=fake, image1=img_rgb)
            return out["image1"], out["image"]
        return img_rgb, fake


class SbiPairDataset(torch.utils.data.Dataset):
    """Trả (ảnh thật, ảnh SBI) — cả hai CHW float32 [0,1], size×size."""

    def __init__(
        self,
        names: list[str],
        landmarks: np.ndarray,
        bboxes: np.ndarray,
        *,
        size: int,
        train: bool,
        camera_aug: bool = False,
    ) -> None:
        self.names = names
        self.lm = landmarks
        self.bbox = bboxes
        self.size = size
        self.train = train
        self.camera_aug = camera_aug
        self._syn: SbiSynthesizer | None = None

    def __len__(self) -> int:
        return len(self.names)

    def _synth(self) -> SbiSynthesizer:
        if self._syn is None:
            self._syn = SbiSynthesizer(camera_aug=self.camera_aug)
        return self._syn

    def _load(self, idx: int) -> np.ndarray:
        raw = np.fromfile(str(DATA / "pool" / self.names[idx]), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"không đọc được {self.names[idx]}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng()
        last_exc: Exception | None = None
        for _ in range(4):
            try:
                img = self._load(idx)
                lm = self.lm[idx].copy()
                if self.train and np.random.rand() < 0.5:
                    img, lm = hflip68(img, lm)
                bbox = face_box_from_landmarks68(lm)
                real, fake = self._synth().pair(img, lm, self.train)
                k = crop_margins(self.train, rng)
                real_c = crop_face_bbox(real, bbox, k)
                fake_c = crop_face_bbox(fake, bbox, k)
                if real_c is None or fake_c is None:
                    raise ValueError("crop rỗng")
                return rgb_to_input(real_c, self.size), rgb_to_input(fake_c, self.size)
            except Exception as exc:  # noqa: BLE001 - đổi ảnh khác nếu mẫu hỏng
                last_exc = exc
                idx = int(rng.integers(0, len(self)))
        raise RuntimeError(f"không tạo được mẫu SBI: {last_exc}")


def collate_pairs(
    batch: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, torch.Tensor]:
    reals, fakes = zip(*batch)
    return {
        "img": torch.from_numpy(np.concatenate([np.stack(reals), np.stack(fakes)], 0)),
        "label": torch.tensor([0] * len(reals) + [1] * len(fakes), dtype=torch.long),
    }


def _boost_priority() -> None:
    """Windows: nâng tiến trình hiện tại lên ABOVE_NORMAL (chỉ khi bật cờ).

    Máy đang chạy nhiều ứng dụng khác: worker tải dữ liệu chỉ nhận ~6 % một
    nhân ở quyền NORMAL khiến GPU đói dữ liệu. ABOVE_NORMAL (không phải
    HIGH/REALTIME) vẫn để các tiến trình khác chạy bình thường trên các nhân
    còn lại; tiến trình kết thúc thì hết hiệu lực.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        # Khai báo kiểu rõ ràng: HANDLE 64-bit (pseudo-handle -1 bị cắt nếu
        # truyền như int 32-bit → SetPriorityClass trả lỗi "invalid handle").
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00008000)
    except Exception:  # noqa: BLE001 - không bắt buộc
        pass


def seed_worker(_worker_id: int) -> None:
    if os.environ.get(_BOOST_ENV) == "1":
        _boost_priority()
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    # Tránh tranh chấp luồng: mỗi worker chạy tuần tự trên 1 luồng (ảnh nhỏ nên
    # song song hoá trong OpenCV/torch chỉ gây overhead khi có nhiều worker).
    cv2.setNumThreads(0)
    torch.set_num_threads(1)


# Cờ nâng quyền ưu tiên truyền sang worker (process spawn import lại module).
_BOOST_ENV = "IMAGEGUARD_TRAIN_BOOST_PRIORITY"


class SbiNet(nn.Module):
    """EfficientNet-B0 (ImageNet) nhận RGB [0,1]; tuỳ chọn thêm 3 kênh NPR."""

    def __init__(self, *, channels: int = 3, size: int = 256) -> None:
        super().__init__()
        import torchvision.models as tvm

        self.channels = int(channels)
        self.size = int(size)
        net = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)
        if self.channels == 6:
            old: nn.Conv2d = net.features[0][0]
            new = nn.Conv2d(
                6,
                old.out_channels,
                old.kernel_size,
                old.stride,
                old.padding,
                bias=False,
            )
            with torch.no_grad():
                new.weight[:, :3].copy_(old.weight)
                nn.init.zeros_(new.weight[:, 3:])
            net.features[0][0] = new
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, 2)
        self.net = net
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        rgb = (x01 - self.mean) / self.std
        if self.channels == 6:
            down = F.interpolate(x01, scale_factor=0.5, mode="nearest")
            up = F.interpolate(down, size=x01.shape[-2:], mode="nearest")
            rgb = torch.cat([rgb, torch.clamp((x01 - up) * 4.0, -1.0, 1.0)], dim=1)
        return self.net(rgb)


class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization (Foret et al., ICML 2021) — theo ``utils/sam.py``.

    Khác mã gốc chỉ ở cách triển khai: dùng phép ``torch._foreach_*`` để gộp
    thao tác theo từng tham số (ít kernel launch hơn) và trả ``False`` khi
    gradient lượt một tràn số (inf/nan) để không nhiễu trọng số.
    """

    def __init__(self, params: Any, base_optimizer: type, rho: float = 0.05, **kwargs: Any) -> None:
        assert rho >= 0.0
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self._e_ws: list[Any] = []

    def _grad_groups(self) -> list[tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]]:
        """[(params, grads, rho trên GPU)] cho các nhóm có gradient — tính một lần mỗi bước."""
        out: list[tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]] = []
        for group in self.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            rho = torch.as_tensor(
                group["rho"], dtype=torch.float32, device=params[0].device
            )
            out.append((params, [p.grad for p in params], rho))
        return out

    @torch.no_grad()
    def first_step(self) -> bool:
        """Nhiễu ``w ← w + e(w)``; trả False (không nhiễu) nếu gradient tràn số."""
        groups = self._grad_groups()
        all_grads = [g for _p, grads, _r in groups for g in grads]
        grad_norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(all_grads)))
        if not bool(torch.isfinite(grad_norm).item()):  # đồng bộ duy nhất trong bước
            self._e_ws = []
            return False
        inv = 1.0 / (grad_norm + 1e-12)
        e_ws: list[torch.Tensor] = []
        all_params: list[torch.Tensor] = []
        for params, grads, rho in groups:
            e_w = torch._foreach_mul(grads, rho * inv)
            torch._foreach_add_(params, e_w)
            e_ws.extend(e_w)
            all_params.extend(params)
        self._e_ws = e_ws
        return True

    @torch.no_grad()
    def restore(self) -> None:
        """Trả trọng số về ``w`` (bỏ nhiễu ``e_w``) mà KHÔNG gọi optimizer step."""
        if self._e_ws:
            params = [
                p for group in self.param_groups for p in group["params"] if p.grad is not None
            ]
            torch._foreach_sub_(params, self._e_ws)
            self._e_ws = []

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        self.restore()
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC dạng rank (Mann–Whitney), xử lý điểm hoà bằng rank trung bình."""
    scores = np.asarray(scores, np.float64)
    labels = np.asarray(labels)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    n1, n0 = len(pos), len(neg)
    if n1 == 0 or n0 == 0:
        return float("nan")
    allv = np.concatenate([neg, pos])
    _, inv, counts = np.unique(allv, return_inverse=True, return_counts=True)
    rank_avg = np.cumsum(counts) - (counts - 1) / 2.0
    rp = rank_avg[inv[n0:]].sum()
    return float((rp - n1 * (n1 + 1) / 2.0) / (n1 * n0))


@torch.no_grad()
def predict_logits(
    model: nn.Module, images: np.ndarray, device: torch.device, bs: int = 64
) -> np.ndarray:
    model.eval()
    out: list[np.ndarray] = []
    for s in range(0, len(images), bs):
        x = torch.from_numpy(images[s : s + bs]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x)
        l_f = logits.float()
        out.append((l_f[:, 1] - l_f[:, 0]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


@torch.no_grad()
def predict(
    model: nn.Module, images: np.ndarray, device: torch.device, bs: int = 64
) -> np.ndarray:
    diff = predict_logits(model, images, device, bs=bs)
    return 1.0 / (1.0 + np.exp(-diff))


def build_val_arrays(
    split: dict[str, Any], meta: Any, limit: int, size: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Val cố định: ảnh thật + SBI val (lề cố định, không tăng cường màu/nén)."""
    name_to_idx = {str(n): i for i, n in enumerate(meta["names"])}
    val_names = split["val"]
    rng = np.random.default_rng(seed)
    pick = sorted(
        rng.choice(len(val_names), size=min(limit, len(val_names)), replace=False).tolist()
    )
    syn = SbiSynthesizer()
    xs: list[np.ndarray] = []
    ys: list[int] = []
    for k, vi in enumerate(pick):
        name = val_names[vi]
        i = name_to_idx[name]
        random.seed(seed + k)
        np.random.seed((seed + k) % (2**32))
        raw = np.fromfile(str(DATA / "pool" / name), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        box = meta["bbox"][i]
        try:
            real, fake = syn.pair(rgb, meta["landmarks"][i], train=False)
            left, top, right, bottom = sbi_crop_bounds(box, rgb.shape[1], rgb.shape[0])
        except Exception:  # noqa: BLE001 - một ảnh val hỏng không làm gãy train
            continue
        xs.append(rgb_to_input(real[top:bottom, left:right], size))
        ys.append(0)
        xs.append(rgb_to_input(fake[top:bottom, left:right], size))
        ys.append(1)
    arr = np.stack(xs).astype(np.float32)  # (N, 3, size, size)
    return arr, np.asarray(ys, np.int64)


def select_thresholds(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Ngưỡng chọn TRÊN VAL: Youden và ngưỡng 0-FPR (max điểm thật + một bước)."""
    real = scores[labels == 0]
    fake = scores[labels == 1]
    step = 1e-4
    best_j, best_t = -1.0, 0.5
    for t in np.arange(0.0, 1.0 + step, step):
        j = float(np.mean(fake >= t)) - float(np.mean(real >= t))
        if j > best_j:
            best_j, best_t = j, float(t)
    return {
        "youden_thr": round(best_t, 4),
        "val_youden_j": round(best_j, 4),
        "val_zero_fpr_thr": round(float(real.max()) + step, 4),
    }


def export_onnx(model: nn.Module, path: Path, size: int) -> dict[str, Any]:
    """Xuất ONNX (opset 17) rồi tự kiểm chứng với onnxruntime trên 8 ảnh ngẫu nhiên."""
    import onnxruntime as ort

    model.eval().cpu()
    dummy = torch.rand(1, 3, size, size)
    torch.onnx.export(
        model,
        dummy,
        str(path),
        opset_version=17,
        input_names=["image"],
        output_names=["logits"],
        dynamo=False,
    )
    exporter = "torchscript"
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    test = np.random.default_rng(7).random((8, 3, size, size)).astype(np.float32)
    with torch.no_grad():
        ref = torch.softmax(model(torch.from_numpy(test)), dim=1).numpy()
    got = np.concatenate([sess.run(None, {name: test[s : s + 1]})[0] for s in range(len(test))])
    got = got.reshape(len(test), -1)
    got = np.exp(got - got.max(axis=1, keepdims=True))
    got = got / got.sum(axis=1, keepdims=True)
    err = float(np.abs(ref - got).max())
    if err > 2e-3:
        raise RuntimeError(f"ONNX lệch torch {err:.4f}")
    return {"exporter": exporter, "max_abs_diff": round(err, 6), "bytes": path.stat().st_size}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", default="sbi_b0_256")
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--channels", type=int, choices=(3, 6), default=3)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--pairs-per-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--sam-rho", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--val-limit", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261204)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-sam", action="store_true")
    p.add_argument(
        "--camera-aug",
        action="store_true",
        help="Thêm nén JPEG mạnh + blur + downscale cho CẢ hai lớp (miền camera)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Tiếp tục từ progress.json/last.pt của cùng --name (sau khi bị ngắt)",
    )
    p.add_argument(
        "--boost-priority",
        action="store_true",
        help="Windows: chạy tiến trình train và worker ở quyền ABOVE_NORMAL khi "
        "máy bị chiếm CPU bởi ứng dụng khác",
    )
    args = p.parse_args(argv)
    if args.boost_priority:
        os.environ[_BOOST_ENV] = "1"
        _boost_priority()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = DATA / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    split = json.loads((DATA / "split.json").read_text(encoding="utf-8"))
    meta = np.load(DATA / "pool_meta.npz", allow_pickle=False)
    names = meta["names"].astype(str)
    name_to_idx = {n: i for i, n in enumerate(names)}
    train_names = list(split["train"])
    tr_idx = np.asarray([name_to_idx[n] for n in train_names], dtype=np.int64)
    # Cân bằng theo danh tính: mỗi ảnh nặng 1 / số ảnh của cụm (ArcFace).
    cluster = split["cluster"]
    cluster_size: dict[int, int] = {}
    for n in train_names:
        cluster_size[cluster[n]] = cluster_size.get(cluster[n], 0) + 1
    weights = np.asarray([1.0 / cluster_size[cluster[n]] for n in train_names], np.float64)
    _log(
        f"train: {len(tr_idx)} ảnh / {len(cluster_size)} danh tính | "
        f"val: {len(split['val'])} | test: {len(split['test'])} (không đọc) | dev={device}"
    )
    ds = SbiPairDataset(
        train_names, meta["landmarks"][tr_idx], meta["bbox"][tr_idx], size=args.size, train=True,
        camera_aug=args.camera_aug,
    )
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.from_numpy(weights),
        num_samples=args.steps * args.pairs_per_batch,
        replacement=True,
    )
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.pairs_per_batch,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=collate_pairs,
        worker_init_fn=seed_worker,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
        prefetch_factor=4 if args.workers > 0 else None,
    )

    _log("dựng val cố định (SBI val) …")
    vx, vy = build_val_arrays(split, meta, args.val_limit, args.size, args.seed)
    _log(f"val: {len(vy)} ảnh ({int((vy == 1).sum())} SBI)")

    model = SbiNet(channels=args.channels, size=args.size).to(device)
    opt = SAM(model.parameters(), torch.optim.SGD, rho=args.sam_rho, lr=args.lr, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    # Scale khởi đầu thấp (2^12) để hạn chế bước bị bỏ vì tràn số fp16 ở đầu train.
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=2**12, enabled=not args.no_amp and device.type == "cuda"
    )

    top_k: list[tuple[float, int, dict[str, torch.Tensor]]] = []  # (val_auc, step, state)
    history: list[dict[str, Any]] = []
    t0 = time.time()
    loss_sum_gpu = torch.zeros((), device=device)
    loss_n = 0
    skipped = 0
    decay_start = int(0.75 * args.steps)
    start_step = 0
    prog_path = out_dir / "progress.json"
    if args.resume and prog_path.is_file() and (out_dir / "last.pt").is_file():
        # Tiếp tục sau gián đoạn: nạp trọng số gần nhất + danh sách top-5 đã lưu.
        # Optimiser/momentum khởi tạo lại (không lưu) — ghi vào báo cáo.
        prog = json.loads(prog_path.read_text(encoding="utf-8"))
        last = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(last["state"])
        start_step = int(last["step"])
        top_k = [
            (float(a), int(s), torch.load(out_dir / f"top_{i}.pt", map_location="cpu", weights_only=False))
            for i, (a, s) in enumerate(prog["top"])
        ]
        history = list(prog.get("history", []))
        _log(f"resume từ bước {start_step} (top-{len(top_k)} đã nạp lại)")
    for step, batch in enumerate(loader, start=1 + start_step):
        if step > args.steps:
            break
        lr = (
            args.lr
            if step <= decay_start
            else args.lr * (args.steps - step) / (args.steps - decay_start)
        )
        for g in opt.base_optimizer.param_groups:
            g["lr"] = lr
        model.train()
        img = batch["img"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        use_amp = scaler.is_enabled()
        # Không có phép đồng bộ host–device trong bước train: GPU chạy liên tục,
        # inf do tràn số fp16 do GradScaler tự ghi nhận và bỏ bước.
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            loss = criterion(model(img), target)
        scaler.scale(loss).backward()
        if args.no_sam:
            scaler.step(opt.base_optimizer)
            scaler.update()
        else:
            # e_w = grad * rho/||grad||: hệ số scale của GradScaler triệt tiêu
            # trong tỉ lệ nên phép nhiễu SAM đúng bằng khi train fp32. Lượt hai
            # tính gradient tại w + e_w; GradScaler unscale rồi tự bỏ step nếu
            # gradient tràn số.
            opt.first_step()
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss2 = criterion(model(img), target)
            scaler.scale(loss2).backward()
            scaler.unscale_(opt.base_optimizer)
            opt.restore()  # w + e_w → w, chưa step
            scaler.step(opt.base_optimizer)  # step SGD nếu grad hữu hạn, không thì bỏ
            scaler.update()
        opt.zero_grad()
        loss_sum_gpu += loss.detach().float()
        loss_n += 1

        if step % args.eval_every == 0 or step == args.steps:
            scores = predict(model, vx, device)
            val_auc = compute_auc(scores, vy)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            cand = (val_auc, step, state)
            if len(top_k) < 5:
                top_k.append(cand)
            elif val_auc >= min(t[0] for t in top_k):
                worst = min(range(len(top_k)), key=lambda i: top_k[i][0])
                top_k[worst] = cand
            mean_loss = float(loss_sum_gpu.item()) / max(loss_n, 1)
            history.append(
                {
                    "step": step,
                    "loss": round(mean_loss, 4),
                    "val_auc": round(val_auc, 4),
                    "lr": lr,
                    "grad_scaler_scale": float(scaler.get_scale()),
                    "sec": round(time.time() - t0, 1),
                }
            )
            _log(
                f"step {step}/{args.steps} loss={mean_loss:.4f} "
                f"val_auc={val_auc:.4f} lr={lr:.5f} elapsed={time.time() - t0:.0f}s"
            )
            # Lưu tiến độ để tiếp tục được nếu tiến trình bị ngắt.
            for i, (_a, _s, st) in enumerate(top_k):
                torch.save(st, out_dir / f"top_{i}.pt")
            torch.save({"state": state, "step": step}, out_dir / "last.pt")
            prog_path.write_text(
                json.dumps(
                    {
                        "top": [[round(a, 6), int(s)] for a, s, _ in top_k],
                        "history": history,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            loss_sum_gpu.zero_()
            loss_n = 0
            if not np.isfinite(val_auc):
                raise RuntimeError("val AUC NaN — dừng train")

    # Luật chọn checkpoint của mã gốc: trong 5 checkpoint có val AUC cao nhất,
    # lấy checkpoint MUỘN NHẤT.
    final = max(top_k, key=lambda t: t[1])
    model.load_state_dict(final[2])
    final_logits = predict_logits(model, vx, device)
    final_scores = 1.0 / (1.0 + np.exp(-final_logits))
    final_auc = compute_auc(final_scores, vy)
    from imageguard.evaluation.deepfake_metrics import (
        apply_temperature,
        expected_calibration_error,
        fit_temperature,
    )

    val_temp = float(fit_temperature(final_logits, vy))
    val_ece_raw = float(expected_calibration_error(final_scores, vy, n_bins=10))
    val_ece_cal = float(
        expected_calibration_error(apply_temperature(final_logits, val_temp), vy, n_bins=10)
    )
    ckpt = out_dir / "detector.pt"
    torch.save(
        {
            "state": final[2],
            "channels": args.channels,
            "size": args.size,
            "step": final[1],
            "val_auc": final_auc,
            "val_temperature": val_temp,
            "val_thresholds": select_thresholds(final_scores, vy),
            "seed": args.seed,
        },
        ckpt,
    )
    onnx_path = out_dir / "detector.onnx"
    try:
        export_info: dict[str, Any] = export_onnx(model, onnx_path, args.size)
    except Exception as exc:  # noqa: BLE001 - checkpoint đã lưu; export sửa được sau
        export_info = {"error": f"{type(exc).__name__}: {exc}"}
    report = {
        "name": args.name,
        "channels": args.channels,
        "size": args.size,
        "steps": args.steps,
        "pairs_per_batch": args.pairs_per_batch,
        "lr": args.lr,
        "sam_rho": 0.0 if args.no_sam else args.sam_rho,
        "amp": not args.no_amp,
        "seed": args.seed,
        "n_train_images": int(len(tr_idx)),
        "n_train_identities": len(cluster_size),
        "n_val_images": int(len(vy)),
        "final_step": final[1],
        "final_val_auc": round(final_auc, 4),
        "val_temperature": round(val_temp, 4),
        "val_ece_raw": round(val_ece_raw, 4),
        "val_ece_calibrated": round(val_ece_cal, 4),
        "camera_aug": bool(args.camera_aug),
        "top5": sorted([(round(a, 4), s) for a, s, _ in top_k], key=lambda t: -t[0]),
        "history": history,
        "resumed_from_step": int(start_step),
        "grad_scaler_final_scale": float(scaler.get_scale()),
        "train_seconds": round(time.time() - t0, 1),
        "export": export_info,
        "checkpoint_sha256": sha256_file(ckpt),
        "onnx_sha256": sha256_file(onnx_path) if onnx_path.is_file() else None,
    }
    (out_dir / "train_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for stale in ("last.pt", "progress.json", *(f"top_{i}.pt" for i in range(5))):
        try:
            (out_dir / stale).unlink()
        except OSError:
            pass
    _log(f"xong: final step {final[1]} val_auc={final_auc:.4f} → {ckpt} / {onnx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
