"""Self-matching — bản chất copy-move: vùng bị copy có descriptor GIỐNG vùng
nguồn trong cùng ảnh, nên ta match ảnh với chính nó.

Pipeline filter (mỗi stage log số match còn lại vào `stats`):
  k=3 knnMatch → bỏ match tự nhiên (queryIdx==trainIdx, dist≈0)
  → Lowe ratio d1/d2 < ρ (ρ=0.8, Lowe 2004) — descriptor nhất quán thì
    nearest-neighbor phải gần hơn hẳn runner-up
  → spatial distance ≥ min_match_dist — cặp keypoint sát nhau thường là
    cùng một cấu trúc cục bộ, không phải copy.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.forensics.base import cancelled


@dataclass(slots=True)
class MatchPairs:
    """Cặp index keypoint (i, j) qua mọi filter — i: source, j: destination
    theo convention (không chứng minh được hướng thật, chỉ là ký hiệu)."""

    pairs: np.ndarray  # (N, 2) int — cột [i, j]
    stats: dict[str, int] = field(default_factory=dict)


def _exact_l2_self_match(
    desc: np.ndarray,
    pts: np.ndarray,
    rho: float,
    min_dist: float,
    cancel: threading.Event | None = None,
) -> list[tuple[int, int]]:
    """Chunked float32 BLAS SGEMM exact k=3 self-match with mean-centering."""
    d32 = np.ascontiguousarray(desc, dtype=np.float32)
    n = len(d32)
    if n < 3:
        return []
    # Mean-center descriptors to avoid float32 catastrophic cancellation when ||q||^2 is large.
    centered = np.ascontiguousarray(d32 - d32.mean(axis=0, keepdims=True), dtype=np.float32)
    norms_sq = np.einsum("ij,ij->i", centered, centered)
    rho_sq = float(rho * rho)
    min_dist_sq = float(min_dist * min_dist)
    chunk_size = 1024
    pairs: list[tuple[int, int]] = []

    for q0 in range(0, n, chunk_size):
        if cancelled(cancel):
            return []
        q1 = min(n, q0 + chunk_size)
        m = q1 - q0
        # ||q - t||^2 = ||q||^2 + ||t||^2 - 2 q·t
        d2 = norms_sq[q0:q1, None] + norms_sq[None, :] - 2.0 * (centered[q0:q1] @ centered.T)
        np.maximum(d2, 0.0, out=d2)
        rows = np.arange(m)
        d2[rows, q0 + rows] = np.inf

        top2_idx = np.argpartition(d2, 2, axis=1)[:, :2]
        d_a = d2[rows, top2_idx[:, 0]]
        d_b = d2[rows, top2_idx[:, 1]]
        swap = d_b < d_a
        j1 = np.where(swap, top2_idx[:, 1], top2_idx[:, 0])
        d1_sq = np.where(swap, d_b, d_a)
        d2_sq = np.where(swap, d_a, d_b)

        ratio_ok = np.isfinite(d2_sq) & (d1_sq < rho_sq * d2_sq)
        if not np.any(ratio_ok):
            continue
        q_idx = q0 + rows[ratio_ok]
        t_idx = j1[ratio_ok]
        diff = pts[q_idx] - pts[t_idx]
        dist_sq = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
        keep = dist_sq >= min_dist_sq
        for qi, ti in zip(q_idx[keep].tolist(), t_idx[keep].tolist(), strict=True):
            pairs.append((qi, ti))
    return pairs


def self_match(
    kps: list[cv2.KeyPoint],
    desc: np.ndarray,
    cfg: ThresholdSet,
    norm: int = cv2.NORM_L2,
    cancel: threading.Event | None = None,
) -> MatchPairs:
    """So khớp descriptor của ảnh với chính nó (copy-move: nguồn ≈ đích).

    Dùng chunked ``cv2.BFMatcher(norm).knnMatch(..., k=3)`` (OpenCV C++ SIMD đa
    luồng, không mất độ chính xác dấu chấm động ở norm lớn và hỗ trợ ``cancel``
    giữa các chunk).
    """
    rho = float(cfg.value("keypoint", "ratio_rho"))
    min_dist = float(cfg.value("keypoint", "min_match_dist"))
    stats: dict[str, int] = {}
    pts = np.array([k.pt for k in kps], dtype=np.float32)

    bf = cv2.BFMatcher(norm, crossCheck=False)
    n = len(desc)
    chunk_size = 2048
    min_dist_sq = float(min_dist * min_dist)
    pts_x = pts[:, 0]
    pts_y = pts[:, 1]
    pairs: list[tuple[int, int]] = []
    knn_raw = 0
    for q0 in range(0, n, chunk_size):
        if cancelled(cancel):
            return MatchPairs(
                pairs=np.empty((0, 2), dtype=np.int32),
                stats={"knn_raw": knn_raw, "after_ratio_spatial": 0, "unique_pairs": 0},
            )
        q1 = min(n, q0 + chunk_size)
        # k=3: [self(dist≈0), nearest, runner-up] — ratio cần 2 neighbour thật.
        raw = bf.knnMatch(desc[q0:q1], desc, k=3)
        knn_raw += len(raw)
        for local_q, triplet in enumerate(raw):
            q_idx = q0 + local_q
            real = [m for m in triplet if m.trainIdx != q_idx]
            if len(real) < 2:
                continue
            m1, m2 = real[0], real[1]
            if m1.distance >= rho * m2.distance:
                continue
            dx = float(pts_x[q_idx] - pts_x[m1.trainIdx])
            dy = float(pts_y[q_idx] - pts_y[m1.trainIdx])
            if dx * dx + dy * dy >= min_dist_sq:
                pairs.append((q_idx, int(m1.trainIdx)))
    stats["knn_raw"] = knn_raw

    stats["after_ratio_spatial"] = len(pairs)
    if not pairs:
        stats["unique_pairs"] = 0
        return MatchPairs(pairs=np.empty((0, 2), dtype=np.int32), stats=stats)

    # Dedupe (i,j)/(j,i) theo bán phẳng trục dịch chuyển chi phối để tránh chia
    # đôi tập inlier khi vùng copy dịch chuyển theo phương thẳng đứng/xoay.
    deltas = np.abs(pts[[j for _, j in pairs]] - pts[[i for i, _ in pairs]])
    vertical_dom = bool(np.median(deltas[:, 1]) > 2.0 * np.median(deltas[:, 0]))
    canon: set[tuple[int, int]] = set()
    for i, j in pairs:
        dx, dy = pts[j] - pts[i]
        forward = (dy > 0 or (dy == 0 and dx > 0)) if vertical_dom else (dx > 0 or (dx == 0 and dy > 0))
        canon.add((i, j) if forward else (j, i))
    stats["unique_pairs"] = len(canon)
    return MatchPairs(pairs=np.array(sorted(canon), dtype=np.int32), stats=stats)
