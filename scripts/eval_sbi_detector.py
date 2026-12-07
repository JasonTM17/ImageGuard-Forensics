"""Đánh giá detector deepfake trên benchmark đa generator (chạy trong môi trường GPU).

    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\eval_sbi_detector.py \
        --source pool --models sbi:sbi_b0_256 sbi_npr_baseline genconvit coc

Benchmark do ``scripts/build_generator_benchmark.py`` tạo (ảnh đích thuộc
danh tính test; donor thuộc danh tính train). Mỗi ảnh (thật và giả) qua cùng
một biến đổi rồi đi đúng đường tiền xử lí của app: YuNet → 2DFAN-4 → khung
mặt → crop. Điểm các model được ghi từng ảnh; tổng hợp AUC, TPR tại ngưỡng
chọn trên VAL, TPR tại FPR 5 % (ngưỡng chọn trên chính benchmark — chỉ để so
sánh khả năng tách, không dùng làm ngưỡng vận hành) và khoảng tin cậy
bootstrap theo cụm danh tính.

Các model so sánh:
- ``sbi:<tên run>``  — detector SBI của đồ án (``data/sbi_real/runs/<tên>/detector.pt``).
- ``sbi_npr_baseline`` — detector SBI+NPR trước (``data/multidentity/sbi_npr_detector.pt``).
- ``genconvit``      — GenConViT-ED ONNX của app (cùng tiền xử lí, chạy CUDA).
- ``coc``            — CoC Xception ONNX của app (cùng tiền xử lí, chạy CUDA).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from imageguard.forensics.ml.face_detect import detect_primary_face_details  # noqa: E402
from imageguard.forensics.ml.sbi_crop import (  # noqa: E402
    crop_sbi_input,
    face_box_from_landmarks68,
)
from imageguard.evaluation.deepfake_metrics import (  # noqa: E402
    apply_temperature,
    auc_rank,
    average_precision,
    eer,
    expected_calibration_error,
    fit_temperature,
    tpr_at_fpr,
)

DATA = REPO / "data" / "sbi_real"
BENCH = REPO / "data" / "sbi_bench"
VARIANTS = ("goc", "jpg92", "jpg70", "nhoe", "xoay4")
ECE_N_BINS = 10
# W3-D1 (12/2026): temperature fit ngay trên split đang chấm là hiệu chuẩn in-sample,
# không phải hiệu chuẩn trên validation. Gắn nhãn để không ai trích dẫn nhầm.
CALIBRATION_INSAMPLE_NOTE = (
    "temperature fit in-sample trên chính split đang chấm — KHÔNG phải hiệu chuẩn "
    "validation; ece_calibrated_insample chỉ là chẩn đoán, không được báo cáo như "
    "số đã hiệu chuẩn. Muốn có ece_calibrated thật: truyền temperature= (fit trên val)."
)


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _read(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def apply_variant(bgr: np.ndarray, variant: str) -> np.ndarray:
    """Cùng một biến đổi cho ảnh thật và ảnh giả."""
    if variant == "goc":
        return bgr
    if variant.startswith("jpg"):
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, int(variant[3:])])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else bgr
    if variant == "nhoe":
        return cv2.GaussianBlur(bgr, (0, 0), 1.5)
    if variant == "xoay4":
        h, w = bgr.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), 4.0, 1.0)
        return cv2.warpAffine(
            bgr, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
    raise ValueError(f"biến đổi không hỗ trợ: {variant!r}")


def _gpu_session(model_path: Path):
    import onnxruntime as ort

    ort.preload_dlls()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


class Landmarker:
    """YuNet (CPU) + 2DFAN-4 (CUDA) → khung mặt SBI 68 mốc (như app)."""

    def __init__(self) -> None:
        self.fan = _gpu_session(REPO / "models" / "2dfan4.onnx")
        self._name = self.fan.get_inputs()[0].name

    def detect(self, bgr: np.ndarray) -> tuple[Any, np.ndarray] | None:
        det = detect_primary_face_details(bgr, 1280)
        if det is None:
            return None
        (bx, by, bw, bh), conf, pts5 = det
        if min(bw, bh) < 32:
            return None
        return det, self._landmarks68(bgr, (bx, by, bw, bh))

    def _landmarks68(self, bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        x, y, w, h = (float(v) for v in bbox)
        cx, cy = x + w / 2.0, y + h / 2.0
        scale = 195.0 / max(w, h, 1.0)
        mat = cv2.getRotationMatrix2D((cx, cy), 0.0, scale)
        mat[0, 2] += 128.0 - cx
        mat[1, 2] += 128.0 - cy
        crop = cv2.warpAffine(
            bgr, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        inp = np.ascontiguousarray(
            (crop[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        )
        lm = np.asarray(self.fan.run(None, {self._name: inp})[0])[0]
        if lm.shape[0] < 68 or not np.isfinite(lm[:, :2]).all():
            return None
        if lm.shape[1] >= 3 and float(np.mean(lm[:, 2])) < 0.45:
            return None
        pts_crop = lm[:68, :2].astype(np.float32) * 4.0
        inv = cv2.invertAffineTransform(mat)
        return (np.hstack([pts_crop, np.ones((68, 1), np.float32)]) @ inv.T).astype(np.float32)


class ModelBank:
    """Nạp các model và chấm điểm theo lô (batch)."""

    def __init__(self, specs: list[str]) -> None:
        # torch chỉ cần cho checkpoint .pt (sbi / sbi_npr_baseline). Các spec ONNX
        # (genconvit, coc) phải chạy được trên máy không có torch — nên import trễ.
        self.torch: Any = None
        self.device: Any = "cpu"
        self.specs = specs
        self.nets: dict[str, Any] = {}
        self.sessions: dict[str, Any] = {}
        self.thresholds: dict[str, dict[str, float]] = {}
        if any(s.partition(":")[0] in ("sbi", "sbi_npr_baseline") for s in specs):
            import torch

            self.torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        for spec in specs:
            kind, _, run = spec.partition(":")
            if kind == "sbi":
                from train_sbi_detector import SbiNet

                ck = torch.load(
                    DATA / "runs" / run / "detector.pt", map_location="cpu", weights_only=False
                )
                net = SbiNet(channels=int(ck["channels"]), size=int(ck["size"]))
                net.load_state_dict(ck["state"])
                self.nets[spec] = {"net": net.eval().to(self.device), "size": int(ck["size"])}
                self.thresholds[spec] = dict(ck.get("val_thresholds", {}))
            elif kind == "sbi_npr_baseline":
                from train_cnn_gpu import SbiNprDetector

                ck = torch.load(
                    REPO / "data/multidentity/sbi_npr_detector.pt",
                    map_location="cpu",
                    weights_only=False,
                )
                net = SbiNprDetector(pretrained=True)
                net.load_state_dict(ck["state"])
                self.nets[spec] = {"net": net.eval().to(self.device), "size": int(ck.get("size", 224))}
                self.thresholds[spec] = dict(ck.get("val_thresholds", {}))
            elif kind in ("genconvit", "coc"):
                import imageguard.forensics.ml.deepfake_genconvit as gmod
                import imageguard.forensics.ml.deepfake_screen_coc as cmod

                mod = gmod if kind == "genconvit" else cmod
                sess = _gpu_session(mod.MODEL_PATH)
                self.sessions[spec] = {"sess": sess, "in": sess.get_inputs()[0].name, "mod": mod}
            else:
                raise ValueError(f"model không hỗ trợ: {spec!r}")
        _log(f"models: {specs} | dev={self.device}")

    # --- dựng input cho từng model từ ảnh + kết quả dò ---
    def prepare(self, spec: str, bgr: np.ndarray, det: Any, box: np.ndarray | None) -> np.ndarray | None:
        kind = spec.partition(":")[0]
        if kind == "sbi":
            if box is None:
                return None
            x = crop_sbi_input(bgr, box, self.nets[spec]["size"])
            return None if x is None else (x * 255).astype(np.uint8)
        if kind == "sbi_npr_baseline":
            h, w = bgr.shape[:2]
            use = det if max(h, w) <= 640 else detect_primary_face_details(bgr, 640)
            if use is None:
                return None
            x, y, fw, fh = (int(v) for v in use[0])
            cx, cy = x + fw // 2, y + fh // 2
            r = max(16, int(max(fw, fh) * 0.75))
            x0, y0 = max(0, cx - r), max(0, cy - r)
            x1, y1 = min(w, cx + r), min(h, cy + r)
            crop = bgr[y0:y1, x0:x1]
            if crop.size == 0 or min(crop.shape[:2]) < 16:
                return None
            interp = cv2.INTER_AREA if min(crop.shape[:2]) >= 224 else cv2.INTER_CUBIC
            return cv2.cvtColor(cv2.resize(crop, (224, 224), interpolation=interp), cv2.COLOR_BGR2RGB)
        if det is None:
            return None
        if kind == "genconvit":
            return self.sessions[spec]["mod"].crop_face(bgr, det[0], 224)
        aligned = self.sessions[spec]["mod"].align_face_coc(bgr, det[2])
        return aligned

    # --- chấm điểm theo lô ---
    def score_batch(self, spec: str, crops: list[np.ndarray]) -> list[float | None]:
        kind = spec.partition(":")[0]
        if kind == "sbi":
            t = self.torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0).to(self.device)
            t = t.permute(0, 3, 1, 2)
            with self.torch.no_grad(), self.torch.autocast("cuda", dtype=self.torch.float16):
                logits = self.nets[spec]["net"](t)
            return self.torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy().tolist()
        if kind == "sbi_npr_baseline":
            from train_cnn_gpu import predict_crops_rgb

            return predict_crops_rgb(self.nets[spec]["net"], np.stack(crops)).tolist()
        mod = self.sessions[spec]["mod"]
        sess = self.sessions[spec]["sess"]
        if kind == "genconvit":
            tensors = np.concatenate(
                [mod.preprocess_crop(c) for c in crops], axis=0
            )
            (logits,) = sess.run(["output"], {"input": tensors})
            s = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
            return (s[:, 0] / (s[:, 0] + s[:, 1])).tolist()
        # CoC ONNX xuất cố định batch 1 → chạy từng ảnh (cùng phép tính với app).
        name = self.sessions[spec]["in"]
        out: list[float | None] = []
        for c in crops:
            (logits,) = sess.run(["logits"], {name: mod.preprocess_aligned(c)})
            row = logits[0].astype(np.float64)
            e = np.exp(row - row.max())
            out.append(float((e / e.sum())[1]))
        return out


def _temperature_scaled_probs(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[float, np.ndarray]:
    """Fit T on clipped logits of probability scores; return (T, calibrated probs).

    Temperature scaling needs logits; the benchmark records softmax probabilities,
    so ``logit = log(p / (1-p))`` (binary softmax difference). Clipping at 1e-6
    keeps saturated 0/1 scores finite; the reported ECE raw uses the unclipped
    probabilities.
    """
    clipped = np.clip(scores.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    temperature = fit_temperature(logits, labels)
    return temperature, apply_temperature(logits, temperature)


def summarize(
    real: dict[str, float | None],
    fake: dict[str, float | None],
    clusters: dict[str, str],
    thresholds: dict[str, float],
    videos: dict[str, str] | None = None,
    temperature: float | None = None,
    level: str = "image",
) -> dict[str, Any]:
    """``real``/``fake``: tên ảnh → điểm; ``clusters``: tên ảnh → cụm danh tính.

    ``videos`` (tuỳ chọn): tên ảnh → id video; khi có, báo thêm ``n_videos``.
    ``temperature``: nhiệt độ đã fit trên VALIDATION; khi ``None`` thì chỉ fit
    in-sample để chẩn đoán và gắn nhãn rõ (W3-D1). ``level`` ghi rõ các chỉ số
    đang ở mức ``"image"`` hay ``"video"`` (W3-D3) để không ai đọc nhầm số
    frame-level thành video-level.
    """
    names = sorted(set(real) | set(fake))
    sc, lb, cl, scored = [], [], [], []
    n_none_real = n_none_fake = 0
    for nm in names:
        if nm in real and real[nm] is not None:
            sc.append(real[nm])
            lb.append(0)
            cl.append(clusters[nm])
            scored.append(nm)
        elif nm in real:
            n_none_real += 1
        if nm in fake and fake[nm] is not None:
            sc.append(fake[nm])
            lb.append(1)
            cl.append(clusters[nm])
            scored.append(nm)
        elif nm in fake:
            n_none_fake += 1
    sc_a, lb_a, cl_a = np.asarray(sc, np.float64), np.asarray(lb), np.asarray(cl)
    r, f = sc_a[lb_a == 0], sc_a[lb_a == 1]
    out: dict[str, Any] = {
        "n_real": int(len(r)),
        "n_fake": int(len(f)),
        "n_unscored_real": n_none_real,
        "n_unscored_fake": n_none_fake,
        "auc": round(auc_rank(sc_a, lb_a), 4) if len(sc_a) else float("nan"),
        "real_mean": round(float(r.mean()), 4) if len(r) else None,
        "fake_mean": round(float(f.mean()), 4) if len(f) else None,
        "at_threshold": {},
        "n_identities": int(len(set(cl_a))) if len(cl_a) else 0,
        "level": level,
        "ece_n_bins": ECE_N_BINS,
        "n_videos": (
            int(len({videos[nm] for nm in scored if nm in videos}))
            if videos is not None
            else None
        ),
    }
    if len(sc_a):
        out["ap"] = round(float(average_precision(sc_a, lb_a)), 4)
        out["tpr_at_fpr_1pct"] = round(float(tpr_at_fpr(sc_a, lb_a, fpr=0.01)), 4)
        out["eer"] = round(float(eer(sc_a, lb_a)), 4)
        out["ece_raw"] = round(
            float(expected_calibration_error(sc_a, lb_a, n_bins=ECE_N_BINS)), 4
        )
        if temperature is None:
            # W3-D1: fit in-sample chỉ để chẩn đoán; KHÔNG gọi là hiệu chuẩn.
            t_fit, calibrated = _temperature_scaled_probs(sc_a, lb_a)
            out["temperature"] = None
            out["temperature_insample_fit"] = round(float(t_fit), 4)
            out["ece_calibrated"] = None
            out["ece_calibrated_insample"] = round(
                float(expected_calibration_error(calibrated, lb_a, n_bins=ECE_N_BINS)), 4
            )
            out["calibration_note"] = CALIBRATION_INSAMPLE_NOTE
        else:
            clipped = np.clip(sc_a, 1e-6, 1.0 - 1e-6)
            logits = np.log(clipped / (1.0 - clipped))
            calibrated = apply_temperature(logits, float(temperature))
            out["temperature"] = round(float(temperature), 4)
            out["temperature_insample_fit"] = None
            out["ece_calibrated"] = round(
                float(expected_calibration_error(calibrated, lb_a, n_bins=ECE_N_BINS)), 4
            )
            out["ece_calibrated_insample"] = None
            out["calibration_note"] = "temperature truyền vào đã fit trên validation split"
    else:
        for key in (
            "ap",
            "tpr_at_fpr_1pct",
            "eer",
            "ece_raw",
            "temperature",
            "temperature_insample_fit",
            "ece_calibrated",
            "ece_calibrated_insample",
        ):
            out[key] = None
        out["calibration_note"] = "không có điểm nào để chấm"
    for tname, t in thresholds.items():
        out["at_threshold"][tname] = {
            "thr": t,
            "fpr": round(float(np.mean(r >= t)), 4) if len(r) else None,
            "tpr": round(float(np.mean(f >= t)), 4) if len(f) else None,
        }
    if len(r) and len(f):
        t5 = float(np.quantile(r, 0.95))
        out["tpr_at_bench_fpr5_oracle"] = round(float(np.mean(f >= t5)), 4)
    # Chỉ số bổ sung (AP, EER, TPR@FPR 1 %) dùng module metric chung của đồ án
    # nếu có; thiếu module thì vẫn báo bộ chỉ số chính ở trên.
    # LƯU Ý (sửa 12/2026): phải import THEO MODULE, không `from ... import tên`.
    # Import tên trong thân hàm biến tên đó thành local của CẢ hàm, nên lần dùng
    # ở phía trên (out["ap"] = average_precision(...)) ném UnboundLocalError.
    try:
        from imageguard.evaluation import deepfake_metrics as _dm

        out["ap"] = round(float(_dm.average_precision(sc_a, lb_a)), 4)
        out["eer"] = round(float(_dm.eer(sc_a, lb_a)), 4)
        out["tpr_at_fpr1_oracle"] = round(float(_dm.tpr_at_fpr(sc_a, lb_a, 0.01)), 4)
    except Exception:  # noqa: BLE001 - module metric tuỳ chọn
        pass
    uniq = sorted(set(cl_a))
    if len(uniq) >= 3:
        groups = {u: np.where(cl_a == u)[0] for u in uniq}
        rng = np.random.default_rng(20261204)
        aucs = []
        for _ in range(1000):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([groups[u] for u in pick])
            boot_labels = lb_a[idx]
            if boot_labels.min() == boot_labels.max():
                continue
            aucs.append(auc_rank(sc_a[idx], boot_labels))
        if aucs:
            out["auc_ci95_cluster_bootstrap"] = [
                round(float(np.percentile(aucs, 2.5)), 4),
                round(float(np.percentile(aucs, 97.5)), 4),
            ]
            out["n_clusters"] = len(uniq)
    return out


def eval_coc_stress(bank: ModelBank, lm: Landmarker, specs: list[str]) -> dict[str, Any]:
    """Stress test miền quay lại màn hình: ảnh CoC dev có nhãn (khung đầy đủ).

    Dataset: Caught on Camera (ScreenDeepfakeBench), Ảnh thật và ảnh giả đều
    là ảnh MÀN HÌNH được camera quay lại — miền của CoC Xception. Số đo ở đây
    cho biết detector SBI có báo nhầm ảnh thật quay màn hình không.
    """
    root = REPO / "data" / "deepfake-coc-train"
    man_path = root / "manifest.json"
    if not man_path.is_file():
        return {"error": "missing CoC manifest"}
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    samples = [
        s for s in manifest["samples"] if (root / "images" / s["path"]).is_file()
    ]
    out: dict[str, Any] = {"n_samples": len(samples)}
    for m in specs:
        crops: dict[int, list[np.ndarray]] = {0: [], 1: []}
        names: dict[int, list[str]] = {0: [], 1: []}
        for s in samples:
            bgr = _read(root / "images" / s["path"])
            if bgr is None:
                continue
            found = lm.detect(bgr)
            det = None
            box = None
            if found is not None:
                det, pts68 = found
                if pts68 is not None:
                    box = face_box_from_landmarks68(pts68)
            c = bank.prepare(m, bgr, det, box)
            if c is None:
                continue
            label = 1 if s["label"] == "fake" else 0
            crops[label].append(c)
            names[label].append(s["id"])
        scores: dict[int, dict[str, float | None]] = {0: {}, 1: {}}
        for label in (0, 1):
            arr, nm = crops[label], names[label]
            for s in range(0, len(arr), 32):
                vals = bank.score_batch(m, arr[s : s + 32])
                for k, v in zip(nm[s : s + 32], vals):
                    scores[label][k] = None if v is None else round(float(v), 6)
        clusters = {s["id"]: s["source_group"] for s in samples}
        out[m] = summarize(scores[0], scores[1], clusters, bank.thresholds.get(m, {}))
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--source", choices=("pool", "camera"), default="pool")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--variants", nargs="*", default=list(VARIANTS))
    p.add_argument("--limit-targets", type=int, default=None)
    p.add_argument("--tag", default="run")
    p.add_argument(
        "--coc-stress",
        action="store_true",
        help="Thêm phép đo trên ảnh CoC dev có nhãn (ảnh quay lại màn hình)",
    )
    args = p.parse_args(argv)

    manifest = json.loads((BENCH / f"bench_manifest_{args.source}.json").read_text(encoding="utf-8"))
    targets = manifest["targets"]
    if args.limit_targets:
        targets = targets[: args.limit_targets]
    gens = [g for g, info in manifest["fakes"].items() if info.get("made", 0) > 0]
    lm = Landmarker()
    bank = ModelBank(args.models)
    clusters = {t["name"]: t["cluster"] for t in targets}
    results: dict[str, Any] = {
        "source": args.source,
        "models": args.models,
        "variants": args.variants,
        "generators": gens,
        "n_targets": len(targets),
        "thresholds": bank.thresholds,
        "per_generator_variant": {},
        "scores": {},
    }
    t0 = time.time()

    def _prepare_all(img: np.ndarray) -> dict[str, Any]:
        found = lm.detect(img)
        det = None
        box = None
        if found is not None:
            det, pts68 = found
            if pts68 is not None:
                box = face_box_from_landmarks68(pts68)
        return {m: bank.prepare(m, img, det, box) for m in args.models}

    for variant in args.variants:
        # Ảnh thật sau biến đổi giống nhau cho mọi generator → dò + cắt một lần.
        real_prep: dict[str, dict[str, Any]] = {}
        for t in targets:
            real_bgr = _read(REPO / t["real"])
            if real_bgr is not None:
                real_prep[t["name"]] = _prepare_all(apply_variant(real_bgr, variant))
        for gen in gens:
            crops: dict[str, dict[int, list[np.ndarray]]] = {m: {0: [], 1: []} for m in args.models}
            kept: dict[str, dict[int, list[str]]] = {m: {0: [], 1: []} for m in args.models}
            for t in targets:
                nm = t["name"]
                if nm not in real_prep:
                    continue
                fake_bgr = _read(BENCH / "fakes" / args.source / gen / f"{Path(nm).stem}.png")
                if fake_bgr is None:
                    continue
                fake_prep = _prepare_all(apply_variant(fake_bgr, variant))
                for m in args.models:
                    if real_prep[nm][m] is not None:
                        crops[m][0].append(real_prep[nm][m])
                        kept[m][0].append(nm)
                    if fake_prep[m] is not None:
                        crops[m][1].append(fake_prep[m])
                        kept[m][1].append(nm)
            for m in args.models:
                scores: dict[int, dict[str, float | None]] = {0: {}, 1: {}}
                for label in (0, 1):
                    arr = crops[m][label]
                    names = kept[m][label]
                    for s in range(0, len(arr), 32):
                        vals = bank.score_batch(m, arr[s : s + 32])
                        for k, v in zip(names[s : s + 32], vals):
                            scores[label][k] = None if v is None else round(float(v), 6)
                    for t in targets:  # ảnh không chấm được vẫn giữ trong mẫu số
                        scores[label].setdefault(t["name"], None)
                key = f"{gen}/{variant}/{m}"
                results["per_generator_variant"][key] = summarize(
                    scores[0], scores[1], clusters, bank.thresholds.get(m, {})
                )
                results["scores"][key] = {"real": scores[0], "fake": scores[1]}
            _log(f"{gen}/{variant} xong ({time.time() - t0:.0f}s)")
        for key, s in results["per_generator_variant"].items():
            if f"/{variant}/" in key:
                _log(f"{key}: AUC={s['auc']} real={s['real_mean']} fake={s['fake_mean']}")

    # Tổng hợp theo generator (gộp mọi biến đổi) và theo biến đổi (gộp mọi generator).
    agg: dict[str, Any] = {}
    variants = args.variants
    for m in args.models:
        for gen in gens:
            real_all: dict[str, float | None] = {}
            fake_all: dict[str, float | None] = {}
            for variant in variants:
                s = results["scores"].get(f"{gen}/{variant}/{m}")
                if not s:
                    continue
                for nm, v in s["real"].items():
                    real_all[f"{nm}@{variant}"] = v
                for nm, v in s["fake"].items():
                    fake_all[f"{nm}@{variant}"] = v
            cl2 = {f"{nm}@{variant}": clusters[nm] for nm in clusters for variant in variants}
            agg[f"by_generator/{gen}/{m}"] = summarize(real_all, fake_all, cl2, bank.thresholds.get(m, {}))
        for variant in variants:
            real_all, fake_all = {}, {}
            for gen in gens:
                s = results["scores"].get(f"{gen}/{variant}/{m}")
                if not s:
                    continue
                for nm, v in s["real"].items():
                    real_all[f"{nm}@{gen}"] = v
                for nm, v in s["fake"].items():
                    fake_all[f"{nm}@{gen}"] = v
            cl2 = {f"{nm}@{gen}": clusters[nm] for nm in clusters for gen in gens}
            agg[f"by_variant/{variant}/{m}"] = summarize(real_all, fake_all, cl2, bank.thresholds.get(m, {}))
    results["aggregate"] = agg
    if args.coc_stress:
        results["coc_stress"] = eval_coc_stress(bank, lm, args.models)
        for m in args.models:
            s = results["coc_stress"].get(m, {})
            _log(
                f"coc_stress/{m}: AUC={s.get('auc')} real={s.get('real_mean')} "
                f"fake={s.get('fake_mean')} at={s.get('at_threshold')}"
            )

    out_path = BENCH / f"eval_{args.source}_{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    _log(f"xong → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
