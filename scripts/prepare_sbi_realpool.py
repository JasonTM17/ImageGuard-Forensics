"""Chuẩn bị kho ảnh THẬT cho huấn luyện SBI + benchmark đa generator.

Chạy trong môi trường GPU (PyTorch cu126, Python 3.13)::

    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\prepare_sbi_realpool.py --stage extract
    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\prepare_sbi_realpool.py --stage split

Nguồn ảnh: CelebA-HQ (30 000 ảnh chân dung, ``bitmind/celeb-a-hq`` trên
Hugging Face, parquet). Chỉ dùng **ảnh thật** — huấn luyện SBI (Shiohara &
Yamasaki, CVPR 2022) không cần ảnh giả nào.

Ba bước, mỗi bước ghi kết quả đĩa để bước sau tái dùng:

``extract``
    Với mỗi ảnh: YuNet tìm mặt → 2DFAN-4 lấy 68 mốc → cắt **crop ngữ cảnh**
    đúng quy tắc ``crop_face(margin=True, crop_by_bbox=False)`` của mã SBI
    chính thức (lề trái/phải = w/2, trên = h, dưới = 0,4·h với (w, h) là khung
    68 mốc) → lưu JPEG q95 (cạnh bbox dài = 224 px), mốc 68 điểm và bbox trong
    toạ độ crop, embedding ArcFace w600k_r50 (512-D) để cụm danh tính.
``split``
    Cụm danh tính bằng cosine ArcFace (ngưỡng ``--id-cos``), chia cụm vào
    train/val/test sao cho **không một danh tính nào xuất hiện ở hai split**.
    In ra cosine lớn nhất giữa hai split để kiểm chứng.

Licence: CelebA-HQ chỉ dùng nghiên cứu phi thương mại; không phân phối lại
ảnh trong repo (``data/`` đã gitignore).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from imageguard.evaluation.deepfake_metrics import assert_disjoint_splits  # noqa: E402
from imageguard.evaluation.neural_swap import ARC_DST  # noqa: E402
from imageguard.forensics.ml.face_detect import (  # noqa: E402
    detect_primary_face_details,
)

ROOT = REPO / "data" / "sbi_real"
PARQUET_DIR = ROOT / "parquet"
POOL_DIR = ROOT / "pool"
META_PATH = ROOT / "pool_meta.npz"
SPLIT_PATH = ROOT / "split.json"
BBOX_SIDE = 224  # cạnh dài bbox trong crop ngữ cảnh đã lưu
FAN_MIN_CONF = 0.45
_Q95 = [cv2.IMWRITE_JPEG_QUALITY, 95]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _gpu_session(model_path: Path):
    import onnxruntime as ort

    ort.preload_dlls()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDAExecutionProvider không khả dụng")
    return sess


class _Extractors:
    """Ba mạng ONNX dùng khi trích xuất: 2DFAN-4 (68 mốc), ArcFace (embedding)."""

    def __init__(self) -> None:
        self.fan = _gpu_session(REPO / "models" / "2dfan4.onnx")
        self.arc = _gpu_session(REPO / "models" / "w600k_r50.onnx")

    def landmarks68(self, bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """68 mốc trên ảnh gốc từ bbox (chuẩn crop 256 của 2DFAN-4)."""
        x, y, w, h = (float(v) for v in bbox)
        if min(w, h) < 16.0:
            return None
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
        lm = np.asarray(self.fan.run(None, {self.fan.get_inputs()[0].name: inp})[0])[0]
        if lm.shape[0] < 68 or not np.isfinite(lm[:, :2]).all():
            return None
        if lm.shape[1] >= 3 and float(np.mean(lm[:, 2])) < FAN_MIN_CONF:
            return None
        pts_crop = lm[:68, :2].astype(np.float32) * 4.0
        inv = cv2.invertAffineTransform(mat)
        ones = np.ones((68, 1), dtype=np.float32)
        pts68 = (np.hstack([pts_crop, ones]) @ inv.T).astype(np.float32)
        # Mốc phải nằm gần bbox (trong bán kính 0,5·max(w,h) quanh tâm).
        d = np.linalg.norm(pts68 - np.array([cx, cy], np.float32), axis=1)
        if float(np.median(d)) > 0.75 * max(w, h):
            return None
        return pts68

    def embedding(self, bgr: np.ndarray, pts5: np.ndarray) -> np.ndarray | None:
        src = np.asarray(pts5, dtype=np.float32)
        mat, _ = cv2.estimateAffinePartial2D(src, ARC_DST, method=cv2.RANSAC)
        if mat is None:
            return None
        aligned = cv2.warpAffine(
            bgr, mat, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5), swapRB=True, crop=False
        )
        emb = np.asarray(self.arc.run(None, {self.arc.get_inputs()[0].name: blob})[0])
        return np.asarray(emb, dtype=np.float32).reshape(-1)


def context_crop_bounds(pts68: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """Crop ngữ cảnh = ``crop_face(margin=True, crop_by_bbox=False)`` của SBI."""
    x0, y0 = float(pts68[:, 0].min()), float(pts68[:, 1].min())
    x1, y1 = float(pts68[:, 0].max()), float(pts68[:, 1].max())
    w, h = x1 - x0, y1 - y0
    return (
        max(0, int(x0 - w / 2)),
        max(0, int(y0 - h)),
        min(width, int(x1 + w / 2) + 1),
        min(height, int(y1 + 0.4 * h) + 1),
    )


def _pts5_from68(pts68: np.ndarray) -> np.ndarray:
    return np.vstack(
        [pts68[36:42].mean(axis=0), pts68[42:48].mean(axis=0), pts68[30], pts68[48], pts68[54]]
    ).astype(np.float32)


def process_one(
    bgr: np.ndarray,
    ex: _Extractors,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float, float], np.ndarray] | None:
    """Trả (crop BGR, mốc 68 trong crop, bbox (x0,y0,x1,y1) trong crop, embedding)."""
    det = detect_primary_face_details(bgr, 1280)
    if det is None:
        return None
    (bx, by, bw, bh), _conf, _pts5 = det
    if min(bw, bh) < 64:
        return None
    pts68 = ex.landmarks68(bgr, (bx, by, bw, bh))
    if pts68 is None:
        return None
    height, width = bgr.shape[:2]
    cx0, cy0, cx1, cy1 = context_crop_bounds(pts68, width, height)
    if cx1 - cx0 < 32 or cy1 - cy0 < 32:
        return None
    crop = bgr[cy0:cy1, cx0:cx1].copy()
    lm = pts68 - np.array([cx0, cy0], np.float32)
    # bbox trong toạ độ crop = khung 68 mốc nới 15% (≈ bbox dlib quanh mặt).
    lx0, ly0, lx1, ly1 = lm[:, 0].min(), lm[:, 1].min(), lm[:, 0].max(), lm[:, 1].max()
    lw, lh = lx1 - lx0, ly1 - ly0
    bbox = (lx0 - 0.15 * lw, ly0 - 0.35 * lh, lx1 + 0.15 * lw, ly1 + 0.15 * lh)
    # Chuẩn hoá kích thước: cạnh dài bbox = BBOX_SIDE.
    scale = BBOX_SIDE / max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    if scale < 1.0:
        nw, nh = max(32, int(round(crop.shape[1] * scale))), max(32, int(round(crop.shape[0] * scale)))
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
        lm = lm * scale
        bbox = tuple(v * scale for v in bbox)  # type: ignore[assignment]
    emb = ex.embedding(bgr, _pts5_from68(pts68))
    if emb is None:
        return None
    return crop, lm.astype(np.float32), bbox, emb


def _iter_parquet_images(shards: list[Path]):
    import pyarrow.parquet as pq

    for shard in shards:
        pf = pq.ParquetFile(str(shard))
        for batch in pf.iter_batches(batch_size=64, columns=["image"]):
            col = batch.column("image")
            for item in col:
                raw = item["bytes"].to_pybytes() if hasattr(item["bytes"], "to_pybytes") else item["bytes"]
                name = str(item.get("path", ""))
                yield shard.stem, name, raw


def stage_extract(shards: list[Path], limit: int | None) -> None:
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    ex = _Extractors()
    rows_lm: list[np.ndarray] = []
    rows_bbox: list[np.ndarray] = []
    rows_emb: list[np.ndarray] = []
    names: list[str] = []
    stats = {"total": 0, "no_face": 0, "no_lm": 0, "saved": 0, "too_small": 0}
    t0 = time.time()

    def _decode(raw: bytes) -> np.ndarray | None:
        return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    def _encode(name: str, crop: np.ndarray) -> None:
        cv2.imencode(".jpg", crop, _Q95)[1].tofile(str(POOL_DIR / name))

    pool = ThreadPoolExecutor(max_workers=8)
    for shard_stem, _name, raw in _iter_parquet_images(shards):
        stats["total"] += 1
        out_name = f"{shard_stem[-18:]}_{stats['total']:05d}.jpg"
        exists = (POOL_DIR / out_name).is_file()
        bgr = pool.submit(_decode, raw).result()
        if bgr is None:
            stats["no_face"] += 1
            continue
        res = process_one(bgr, ex)
        if res is None:
            stats["no_lm"] += 1
            continue
        crop, lm, bbox, emb = res
        if not exists:
            pool.submit(_encode, out_name, crop)
        names.append(out_name)
        rows_lm.append(lm)
        rows_bbox.append(np.asarray(bbox, np.float32))
        rows_emb.append(emb.astype(np.float16))
        stats["saved"] += 1
        if stats["total"] % 500 == 0:
            _log(
                f"processed {stats['total']} | saved {stats['saved']} | "
                f"no_face {stats['no_face']} no_lm {stats['no_lm']} | {time.time() - t0:.0f}s"
            )
        if limit is not None and stats["saved"] >= limit:
            break
    pool.shutdown(wait=True)
    np.savez_compressed(
        META_PATH,
        names=np.asarray(names),
        landmarks=np.asarray(rows_lm, np.float32),
        bbox=np.asarray(rows_bbox, np.float32),
        embedding=np.asarray(rows_emb, np.float16),
    )
    (ROOT / "extract_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    _log(f"extract xong: {stats} → {META_PATH}")


def verify_split_disjoint(
    names: np.ndarray, assign: np.ndarray, split: np.ndarray
) -> dict[str, Any]:
    """Khẳng định split không rò rỉ ở CẢ mức ảnh và mức danh tính (D2 / W3).

    ``names`` tên ảnh, ``assign`` id cụm danh tính, ``split`` 0=train/1=val/2=test.
    Raise ``ValueError`` (từ ``assert_disjoint_splits``) nêu đúng id trùng nếu có
    bất kỳ ảnh hoặc danh tính nào xuất hiện ở hai split. Trả report nhỏ để ghi vào
    ``split.json`` làm bằng chứng.
    """
    tr = names[split == 0].tolist()
    va = names[split == 1].tolist()
    te = names[split == 2].tolist()
    assert_disjoint_splits(tr, va, te)
    ctr = sorted({int(c) for c in assign[split == 0]})
    cva = sorted({int(c) for c in assign[split == 1]})
    cte = sorted({int(c) for c in assign[split == 2]})
    assert_disjoint_splits(ctr, cva, cte)
    return {
        "image_disjoint": True,
        "identity_disjoint": True,
        "n_train": len(tr),
        "n_val": len(va),
        "n_test": len(te),
        "clusters_train": len(ctr),
        "clusters_val": len(cva),
        "clusters_test": len(cte),
    }


def stage_split(
    id_cos: float, test_frac: float, val_frac: float, seed: int, leak_cos: float = 0.55
) -> None:
    meta = np.load(META_PATH, allow_pickle=False)
    names = meta["names"].astype(str)
    emb = meta["embedding"].astype(np.float32)
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)
    n = len(names)

    # Cụm tham lam theo centroid: ảnh thuộc cụm đầu tiên có cosine ≥ id_cos.
    dim = emb.shape[1]
    cent = np.zeros((n, dim), np.float32)
    centroids_sum = np.zeros((n, dim), np.float32)
    counts = np.zeros(n, np.int64)
    assign = np.full(n, -1, dtype=np.int64)
    order = np.random.default_rng(seed).permutation(n)
    n_clusters = 0
    for i in order:
        if n_clusters:
            sims = cent[:n_clusters] @ emb[i]
            j = int(np.argmax(sims))
            if sims[j] >= id_cos:
                assign[i] = j
                counts[j] += 1
                centroids_sum[j] += emb[i]
                c = centroids_sum[j] / counts[j]
                cent[j] = c / (np.linalg.norm(c) + 1e-9)
                continue
        assign[i] = n_clusters
        cent[n_clusters] = emb[i]
        centroids_sum[n_clusters] = emb[i]
        counts[n_clusters] = 1
        n_clusters += 1

    # Gộp cụm có centroid quá giống nhau (cùng danh tính bị tách do centroid trôi).
    parent = np.arange(n_clusters)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    cc = cent[:n_clusters] @ cent[:n_clusters].T
    ii, jj = np.where(np.triu(cc >= id_cos, k=1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra
    roots = np.array([_find(c) for c in range(n_clusters)], dtype=np.int64)
    _, cluster_id = np.unique(roots, return_inverse=True)
    assign = cluster_id[assign]
    n_clusters = int(cluster_id.max()) + 1
    sizes = np.bincount(assign, minlength=n_clusters)

    # Ưu tiên cụm nhiều ảnh vào train; test/val lấy cụm đủ lớn (≥ 2 ảnh) để đo
    # "cùng người nhiều ảnh" và chia ngẫu nhiên theo seed.
    rng = np.random.default_rng(seed + 1)
    big = np.where(sizes >= 2)[0]
    rng.shuffle(big)
    n_test = max(1, int(round(test_frac * n)))
    n_val = max(1, int(round(val_frac * n)))
    test_c, val_c, acc_t, acc_v = [], [], 0, 0
    for c in big:
        if acc_t < n_test:
            test_c.append(int(c))
            acc_t += int(sizes[c])
        elif acc_v < n_val:
            val_c.append(int(c))
            acc_v += int(sizes[c])
        if acc_t >= n_test and acc_v >= n_val:
            break
    test_set, val_set = set(test_c), set(val_c)
    split = np.where(np.isin(assign, list(test_set)), 2, np.where(np.isin(assign, list(val_set)), 1, 0))

    # Rào chống rò: cụm val/test có ảnh quá giống một ảnh train (cosine ≥
    # leak_cos — cùng danh tính bị cụm tách lệch) bị chuyển TOÀN CỤM sang train.
    moved_total = 0
    for _ in range(4):
        tr_idx = np.where(split == 0)[0]
        bad_clusters: set[int] = set()
        for s in (1, 2):
            idx = np.where(split == s)[0]
            for st in range(0, len(idx), 256):
                rows = idx[st : st + 256]
                best = (emb[rows] @ emb[tr_idx].T).max(axis=1)
                bad_clusters.update(int(c) for c in assign[rows[best >= leak_cos]])
        if not bad_clusters:
            break
        mask = np.isin(assign, list(bad_clusters)) & (split != 0)
        moved_total += int(mask.sum())
        split[mask] = 0

    # Kiểm chứng: cosine lớn nhất giữa các split.
    tr = emb[split == 0]
    te = emb[split == 2]
    va = emb[split == 1]

    def _max_cross(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) == 0 or len(b) == 0:
            return float("nan")
        best = 0.0
        for s in range(0, len(a), 512):
            best = max(best, float((a[s : s + 512] @ b.T).max()))
        return best

    def _n_clusters_of(s: int) -> int:
        return int(len(np.unique(assign[split == s])))

    report = {
        "n_images": int(n),
        "n_clusters": int(n_clusters),
        "id_cos": id_cos,
        "leak_cos": leak_cos,
        "moved_to_train_by_leak_guard": int(moved_total),
        "sizes": {
            "train": int((split == 0).sum()),
            "val": int((split == 1).sum()),
            "test": int((split == 2).sum()),
        },
        "clusters": {
            "train": _n_clusters_of(0),
            "val": _n_clusters_of(1),
            "test": _n_clusters_of(2),
        },
        "max_cos_train_vs_test": round(_max_cross(tr, te), 4),
        "max_cos_train_vs_val": round(_max_cross(tr, va), 4),
        "max_cos_val_vs_test": round(_max_cross(va, te), 4),
        "seed": seed,
        "singletons": int((sizes == 1).sum()),
    }
    payload = {
        "report": report,
        "train": names[split == 0].tolist(),
        "val": names[split == 1].tolist(),
        "test": names[split == 2].tolist(),
        "cluster": {nm: int(c) for nm, c in zip(names, assign)},
    }
    # D2 (W3 must-fix): kiểm tra rò rỉ ở CẢ mức ảnh và mức danh tính TRƯỚC khi ghi.
    # Không có bước này thì một cụm trùng giữa train/test vẫn được ghi im lặng và
    # mọi AUC/AP về sau đều lạc quan.
    report["leak_check"] = verify_split_disjoint(names, assign, split)
    SPLIT_PATH.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    _log(f"split xong: {json.dumps(report, ensure_ascii=False)}")


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", choices=("extract", "split"), required=True)
    p.add_argument("--shards", nargs="*", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None, help="Số ảnh tối đa mỗi lần chạy")
    p.add_argument("--id-cos", type=float, default=0.40)
    p.add_argument("--leak-cos", type=float, default=0.55)
    p.add_argument("--test-frac", type=float, default=0.12)
    p.add_argument("--val-frac", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=20261204)
    args = p.parse_args(argv)
    if args.stage == "extract":
        shards = sorted(PARQUET_DIR.glob("*.parquet")) if args.shards is None else args.shards
        stage_extract(shards, args.limit)
        return 0
    stage_split(args.id_cos, args.test_frac, args.val_frac, args.seed, args.leak_cos)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
