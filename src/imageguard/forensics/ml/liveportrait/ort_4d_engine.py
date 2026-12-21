"""LivePortrait 4D-ONNX runtime — pure NumPy + ONNX Runtime (zero PyTorch).

Bối cảnh: ``WarpingNetwork.deform_input`` của LivePortrait gọi ``F.grid_sample``
5-D trên khối đặc trưng ``f_s: [1, 32, 16, 64, 64]``. ONNX Runtime CUDA chỉ có
kernel ``GridSample`` 4-D, nên bản torch phải chạy ngoài ``.venv`` Python 3.14.
Module này phân rã toán tử 5-D thành:

1. ``GridSample`` 4-D (bilinear, ``padding_mode='zeros'``) trên
   ``f_s.reshape(1, C*D, H, W)`` với lưới ``(x, y)`` đã trải phẳng trục
   ``D_out``;
2. ``GatherElements`` theo trục độ sâu ``D`` cho hai lát ``z0 = floor(z_idx)``,
   ``z1 = z0 + 1`` với ``z_idx = ((z + 1) * D - 1) / 2`` (``align_corners=False``);
3. nội suy tuyến tính ``(1 - wz) * m0 * V[z0] + wz * m1 * V[z1]`` với mặt nạ
   biên ``m0, m1`` (lattice z nằm trong ``[0, D - 1]``);
4. tùy chọn **Depth Micro-Tiling** ``chunk_d = 4`` (mỗi tile FP16 chỉ ~16 MiB
   thay vì 128 MiB FP32 cho toàn khối ``D_out = 16``, vừa L2 cache GA106).

Các hàm ``*_np`` là bản tham chiếu/kiểm chứng thuần NumPy dùng cho self-test
và test hồi quy. Runtime thật (``LivePortrait4DOnnxEngine``) chỉ gọi
``onnxruntime.InferenceSession`` trên file ``warping_spade_4d_fp16.onnx`` đã
được xuất bởi ``scripts/export_liveportrait_4d_onnx.py``. Nếu file model chưa
có, engine ở trạng thái ``available=False`` với metadata lý do rõ ràng và
không bao giờ tự tải hay bịa SHA-256.

Module tuyệt đối không import ``torch``.
"""

from __future__ import annotations

import hashlib
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from imageguard.core.paths import model_root

DEFAULT_ONNX_NAME = "warping_spade_4d_fp16.onnx"
FALLBACK_ONNX_NAME = "warping_spade_4d.onnx"
LIVEPORTRAIT_DIR_ENV = "IMAGEGUARD_LIVEPORTRAIT_DIR"
LIVEPORTRAIT_ONNX_ENV = "IMAGEGUARD_LP_4D_ONNX"

# Hình học cố định của LivePortrait W+G (xem liveportrait/engine.py).
FEATURE_SHAPE = (1, 32, 16, 64, 64)
KEYPOINT_SHAPE = (1, 21, 3)

# Alias tên input ONNX chấp nhận cho 3 tensor logic.
_INPUT_ALIASES: dict[str, tuple[str, ...]] = {
    "f_s": ("f_s", "feature", "feature_3d", "feature_map", "fs", "input_feature"),
    "kp_source": ("kp_source", "x_s", "kp_s", "source_kp", "kp_source_3d"),
    "kp_driving": ("kp_driving", "x_d", "kp_d", "driving_kp", "kp_driving_3d"),
}
_LOGICAL_ORDER = ("f_s", "kp_source", "kp_driving")


class LivePortrait4DUnavailableError(RuntimeError):
    """Không thể chạy LivePortrait 4D-ONNX (thiếu model hoặc session lỗi)."""


# ---------------------------------------------------------------------------
# Đường dẫn model: model_root()/models/liveportrait + env override
# ---------------------------------------------------------------------------


def liveportrait_dir() -> Path:
    """Thư mục weight LivePortrait (env ``IMAGEGUARD_LIVEPORTRAIT_DIR`` ghi đè)."""
    override = os.environ.get(LIVEPORTRAIT_DIR_ENV, "").strip()
    if override:
        return Path(override)
    return model_root() / "models" / "liveportrait"


def resolve_liveportrait_4d_onnx_path(model_path: str | Path | None = None) -> Path:
    """Xác định file ONNX 4D: tham số > env > file ưu tiên trong thư mục model."""
    if model_path is not None:
        return Path(model_path)
    override = os.environ.get(LIVEPORTRAIT_ONNX_ENV, "").strip()
    if override:
        return Path(override)
    base = liveportrait_dir()
    for name in (DEFAULT_ONNX_NAME, FALLBACK_ONNX_NAME):
        candidate = base / name
        if candidate.is_file():
            return candidate
    return base / DEFAULT_ONNX_NAME


def liveportrait_4d_available(model_path: str | Path | None = None) -> bool:
    """True khi file ONNX 4D tồn tại và không rỗng (không tự tải)."""
    path = resolve_liveportrait_4d_onnx_path(model_path)
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def sha256_file(path: str | Path) -> str:
    """SHA-256 thật của file trên đĩa (không bao giờ bịa khi thiếu file)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def liveportrait_4d_status(
    model_path: str | Path | None = None, *, include_sha256: bool = False
) -> dict[str, Any]:
    """Trạng thái model 4D-ONNX: available, lý do, kích thước, SHA thật (nếu có)."""
    path = resolve_liveportrait_4d_onnx_path(model_path)
    status: dict[str, Any] = {
        "available": False,
        "path": str(path),
        "name": path.name,
        "reason": "missing_liveportrait_4d_onnx",
        "size_bytes": 0,
        "sha256": None,
    }
    try:
        if not path.is_file():
            return status
        size = int(path.stat().st_size)
    except OSError:
        return status
    status["size_bytes"] = size
    if size <= 0:
        status["reason"] = "empty_liveportrait_4d_onnx"
        return status
    status["available"] = True
    status["reason"] = "ok"
    if include_sha256:
        try:
            status["sha256"] = sha256_file(path)
        except OSError:
            status["sha256"] = None
    return status


# ---------------------------------------------------------------------------
# Toán học thuần NumPy: 5D trilinear ↔ 4D GridSample + GatherElements Z
# ---------------------------------------------------------------------------


def _validate_5d_feature(feature: Any, *, name: str = "feature") -> np.ndarray:
    arr = np.asarray(feature)
    if arr.ndim != 5:
        raise ValueError(f"{name} phải có 5 chiều [N,C,D,H,W], nhận shape {arr.shape}")
    if min(arr.shape) <= 0:
        raise ValueError(f"{name} có chiều rỗng: {arr.shape}")
    return arr


def _validate_5d_grid(grid: Any, *, batch: int) -> np.ndarray:
    arr = np.asarray(grid)
    if arr.ndim != 5 or arr.shape[-1] != 3:
        raise ValueError(
            f"grid phải có shape [N,D_out,H_out,W_out,3], nhận {arr.shape}"
        )
    if min(arr.shape) <= 0:
        raise ValueError(f"grid có chiều rỗng: {arr.shape}")
    if arr.shape[0] != batch:
        raise ValueError(
            f"batch grid ({arr.shape[0]}) khác batch feature ({batch})"
        )
    return arr


def _validate_chunk_d(chunk_d: int) -> int:
    if isinstance(chunk_d, bool) or not isinstance(chunk_d, (int, np.integer)):
        raise TypeError(f"chunk_d phải là số nguyên dương, nhận {chunk_d!r}")
    value = int(chunk_d)
    if value < 1:
        raise ValueError(f"chunk_d phải >= 1, nhận {value}")
    return value


def _to_lattice_grid(grid_np: np.ndarray, width: int, height: int) -> dict[str, np.ndarray]:
    """Chuẩn hoá (x, y) kiểu ``align_corners=False`` và tách 4 góc bilinear."""
    gx = grid_np[..., 0].astype(np.float64, copy=False)
    gy = grid_np[..., 1].astype(np.float64, copy=False)
    ix = ((gx + 1.0) * float(width) - 1.0) * 0.5
    iy = ((gy + 1.0) * float(height) - 1.0) * 0.5
    x0 = np.floor(ix)
    y0 = np.floor(iy)
    return {
        "x0": x0,
        "y0": y0,
        "wx": ix - x0,
        "wy": iy - y0,
    }


def grid_sample_4d_bilinear_np(
    feature_4d: np.ndarray, grid_xy: np.ndarray
) -> np.ndarray:
    """``GridSample`` 4-D bilinear/zeros/``align_corners=False`` thuần NumPy.

    ``feature_4d``: ``[N, C, H, W]``; ``grid_xy``: ``[N, H_out, W_out, 2]``
    với thứ tự toạ độ ``(x, y)`` chuẩn hoá ``[-1, 1]``.
    """
    feat = np.asarray(feature_4d)
    if feat.ndim != 4:
        raise ValueError(f"feature_4d phải 4 chiều [N,C,H,W], nhận {feat.shape}")
    grid = np.asarray(grid_xy)
    if grid.ndim != 4 or grid.shape[-1] != 2:
        raise ValueError(f"grid_xy phải [N,H_out,W_out,2], nhận {grid.shape}")
    if grid.shape[0] != feat.shape[0]:
        raise ValueError("batch của grid_xy và feature_4d khác nhau")
    n, c, h, w = feat.shape
    ho, wo = int(grid.shape[1]), int(grid.shape[2])
    out_dtype = np.result_type(feat.dtype, np.float32)
    lattice = _to_lattice_grid(grid, w, h)
    x0 = lattice["x0"]
    y0 = lattice["y0"]
    wx = lattice["wx"]
    wy = lattice["wy"]
    x0i = x0.astype(np.int64)
    y0i = y0.astype(np.int64)

    feat_flat = feat.reshape(n, c, h * w)

    def _gather(y_idx: np.ndarray, x_idx: np.ndarray) -> np.ndarray:
        flat = (y_idx * w + x_idx).reshape(n, ho * wo)
        idx = np.broadcast_to(flat[:, None, :], (n, c, ho * wo))
        vals = np.take_along_axis(feat_flat, idx, axis=2)
        return vals.reshape(n, c, ho, wo)

    total = np.zeros((n, c, ho, wo), dtype=out_dtype)
    for dy, yi in ((0, y0i), (1, y0i + 1)):
        for dx, xi in ((0, x0i), (1, x0i + 1)):
            valid = (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
            if not bool(valid.any()):
                continue
            yc = np.clip(yi, 0, h - 1)
            xc = np.clip(xi, 0, w - 1)
            vals = _gather(yc, xc).astype(out_dtype, copy=False)
            weight = (wx if dx else (1.0 - wx)) * (wy if dy else (1.0 - wy))
            coeff = (valid.astype(np.float64) * weight).astype(out_dtype)
            total += vals * coeff[:, None, :, :]
    return total


def decompose_depth_grid(grid: np.ndarray, depth: int) -> dict[str, np.ndarray]:
    """Phân rã trục Z của lưới 5-D thành ``z0, z1, wz, m0, m1``.

    ``z_idx = ((z + 1) * D - 1) / 2`` (``align_corners=False``).
    ``m0``/``m1`` là mặt nạ lattice hợp lệ trong ``[0, D - 1]`` — khớp đúng
    kiểm tra biên từng góc của ``grid_sample`` với ``padding_mode='zeros'``.
    """
    g = np.asarray(grid)
    if g.ndim != 5 or g.shape[-1] != 3:
        raise ValueError(f"grid phải [N,D_out,H_out,W_out,3], nhận {g.shape}")
    if int(depth) < 1:
        raise ValueError(f"depth phải >= 1, nhận {depth}")
    z = g[..., 2].astype(np.float64, copy=False)
    z_idx = ((z + 1.0) * float(depth) - 1.0) * 0.5
    z0 = np.floor(z_idx)
    wz = z_idx - z0
    z1 = z0 + 1.0
    z0i = z0.astype(np.int64)
    z1i = z1.astype(np.int64)
    m0 = (z0i >= 0) & (z0i < int(depth))
    m1 = (z1i >= 0) & (z1i < int(depth))
    return {"z_idx": z_idx, "z0": z0i, "z1": z1i, "wz": wz, "m0": m0, "m1": m1}


def grid_sample_5d_factorized_np(
    feature: np.ndarray, grid: np.ndarray, *, chunk_d: int = 4
) -> np.ndarray:
    """Bản phân rã 5-D → 4-D ``GridSample`` + ``GatherElements`` + nội suy Z.

    ``chunk_d`` chia trục ``D_out`` thành các micro-tile (mặc định 4) để kiểm
    chứng tương đương số học với ``grid_sample_5d_trilinear_np``.
    """
    feat = _validate_5d_feature(feature)
    g = _validate_5d_grid(grid, batch=feat.shape[0])
    tile = _validate_chunk_d(chunk_d)
    n, c, d, h, w = feat.shape
    d_out, h_out, w_out = (int(g.shape[1]), int(g.shape[2]), int(g.shape[3]))
    out_dtype = np.result_type(feat.dtype, np.float32)
    depth_info = decompose_depth_grid(g, d)
    feat_4d = feat.reshape(n, c * d, h, w)
    pieces: list[np.ndarray] = []

    for start in range(0, d_out, tile):
        end = min(d_out, start + tile)
        k = end - start
        g_chunk = g[:, start:end]
        grid_xy = g_chunk[..., :2].reshape(n, k * h_out, w_out, 2)
        sampled = grid_sample_4d_bilinear_np(feat_4d, grid_xy)
        sampled = sampled.reshape(n, c, d, k, h_out, w_out)

        z0 = np.clip(depth_info["z0"][:, start:end], 0, d - 1)
        z1 = np.clip(depth_info["z1"][:, start:end], 0, d - 1)
        gather_shape = (n, c, 1, k, h_out, w_out)
        idx0 = np.broadcast_to(z0[:, None, None, :, :, :], gather_shape)
        idx1 = np.broadcast_to(z1[:, None, None, :, :, :], gather_shape)
        val0 = np.take_along_axis(sampled, idx0, axis=2)[:, :, 0]
        val1 = np.take_along_axis(sampled, idx1, axis=2)[:, :, 0]

        wz = depth_info["wz"][:, start:end].astype(out_dtype)[:, None, :, :, :]
        m0 = depth_info["m0"][:, start:end].astype(out_dtype)[:, None, :, :, :]
        m1 = depth_info["m1"][:, start:end].astype(out_dtype)[:, None, :, :, :]
        z_out = (1.0 - wz) * m0 * val0 + wz * m1 * val1
        pieces.append(z_out.astype(out_dtype, copy=False))

    return np.concatenate(pieces, axis=2).astype(out_dtype, copy=False)


def grid_sample_5d_trilinear_np(feature: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Tham chiếu 5-D trilinear/zeros/``align_corners=False`` (8 góc lưới)."""
    feat = _validate_5d_feature(feature)
    g = _validate_5d_grid(grid, batch=feat.shape[0])
    n, c, d, h, w = feat.shape
    d_out, h_out, w_out = (int(g.shape[1]), int(g.shape[2]), int(g.shape[3]))
    out_dtype = np.result_type(feat.dtype, np.float32)

    gx = g[..., 0].astype(np.float64, copy=False)
    gy = g[..., 1].astype(np.float64, copy=False)
    gz = g[..., 2].astype(np.float64, copy=False)
    ix = ((gx + 1.0) * float(w) - 1.0) * 0.5
    iy = ((gy + 1.0) * float(h) - 1.0) * 0.5
    iz = ((gz + 1.0) * float(d) - 1.0) * 0.5
    x0 = np.floor(ix)
    y0 = np.floor(iy)
    z0 = np.floor(iz)
    wx = ix - x0
    wy = iy - y0
    wz = iz - z0
    x0i = x0.astype(np.int64)
    y0i = y0.astype(np.int64)
    z0i = z0.astype(np.int64)

    feat_flat = feat.reshape(n, c, d * h * w)
    total = np.zeros((n, c, d_out, h_out, w_out), dtype=out_dtype)
    for dz in (0, 1):
        zi = z0i + dz
        wz_term = wz if dz else (1.0 - wz)
        for dy in (0, 1):
            yi = y0i + dy
            wy_term = wy if dy else (1.0 - wy)
            for dx in (0, 1):
                xi = x0i + dx
                wx_term = wx if dx else (1.0 - wx)
                valid = (
                    (zi >= 0)
                    & (zi < d)
                    & (yi >= 0)
                    & (yi < h)
                    & (xi >= 0)
                    & (xi < w)
                )
                if not bool(valid.any()):
                    continue
                zc = np.clip(zi, 0, d - 1)
                yc = np.clip(yi, 0, h - 1)
                xc = np.clip(xi, 0, w - 1)
                flat = ((zc * h + yc) * w + xc).reshape(n, d_out * h_out * w_out)
                idx = np.broadcast_to(flat[:, None, :], (n, c, d_out * h_out * w_out))
                vals = np.take_along_axis(feat_flat, idx, axis=2)
                vals = vals.reshape(n, c, d_out, h_out, w_out).astype(
                    out_dtype, copy=False
                )
                weight = wx_term * wy_term * wz_term
                coeff = (valid.astype(np.float64) * weight).astype(out_dtype)
                total += vals * coeff[:, None, :, :, :]
    return total


def verify_5d_4d_factorization(
    feature: np.ndarray, grid: np.ndarray, *, chunk_d: int = 4
) -> dict[str, Any]:
    """So sánh bản phân rã 4-D với tham chiếu 5-D; trả ``max_abs_diff``."""
    reference = grid_sample_5d_trilinear_np(feature, grid)
    candidate = grid_sample_5d_factorized_np(feature, grid, chunk_d=chunk_d)
    diff = float(np.max(np.abs(reference - candidate))) if reference.size else 0.0
    return {
        "max_abs_diff": diff,
        "passed": bool(diff < 1e-4),
        "chunk_d": int(chunk_d),
        "feature_shape": list(np.shape(feature)),
        "grid_shape": list(np.shape(grid)),
        "output_shape": list(candidate.shape),
    }


def estimate_factorization_tile(
    *,
    c: int = 32,
    d: int = 16,
    h: int = 64,
    w: int = 64,
    h_out: int = 64,
    w_out: int = 64,
    d_out: int = 16,
    chunk_d: int = 4,
    itemsize: int = 2,
) -> dict[str, Any]:
    """Ước tính bộ nhớ tensor trung gian mỗi micro-tile và toàn khối.

    Mặc định LivePortrait (C=32, D=16, 64×64, D_out=16) với ``chunk_d=4`` FP16
    cho tile 4-D sampled ~16 MiB (toàn khối FP32 ~128 MiB) — vừa L2 GA106.
    """
    tile = _validate_chunk_d(chunk_d)
    sampled_tile_elems = int(c * d * (tile * h_out) * w_out)
    sampled_full_elems = int(c * d * (d_out * h_out) * w_out)
    grid_tile_elems = int(tile * h_out * w_out * 2)
    return {
        "chunk_d": tile,
        "itemsize": int(itemsize),
        "sampled_tile_bytes": sampled_tile_elems * int(itemsize),
        "sampled_tile_mib": round(sampled_tile_elems * int(itemsize) / (1024**2), 3),
        "grid_tile_bytes": grid_tile_elems * int(itemsize),
        "full_sampled_bytes": sampled_full_elems * int(itemsize),
        "full_sampled_mib": round(
            sampled_full_elems * int(itemsize) / (1024**2), 3
        ),
    }


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------


class LatencyMeter:
    """Đo latency cửa sổ trượt (median/p95/mean) cho từng lần suy luận."""

    def __init__(self, window: int = 120) -> None:
        if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
            raise TypeError(f"window phải là số nguyên dương, nhận {window!r}")
        if int(window) < 1:
            raise ValueError(f"window phải >= 1, nhận {window}")
        self._window = int(window)
        self._samples: deque[float] = deque(maxlen=self._window)
        self._count = 0
        self._last_ms: float | None = None

    def record(self, ms: float) -> float:
        value = float(ms)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"latency không hợp lệ: {ms!r}")
        self._samples.append(value)
        self._count += 1
        self._last_ms = value
        return value

    def reset(self) -> None:
        self._samples.clear()
        self._count = 0
        self._last_ms = None

    @property
    def total_count(self) -> int:
        return self._count

    def stats(self) -> dict[str, Any]:
        if not self._samples:
            return {
                "count": 0,
                "total_count": self._count,
                "mean_ms": 0.0,
                "median_ms": 0.0,
                "p95_ms": 0.0,
                "min_ms": 0.0,
                "max_ms": 0.0,
                "last_ms": 0.0,
            }
        arr = np.asarray(self._samples, dtype=np.float64)
        return {
            "count": int(arr.size),
            "total_count": self._count,
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "min_ms": float(arr.min()),
            "max_ms": float(arr.max()),
            "last_ms": float(self._last_ms if self._last_ms is not None else 0.0),
        }


# ---------------------------------------------------------------------------
# ONNX Runtime engine
# ---------------------------------------------------------------------------


def _ort_type_to_numpy(dtype_str: str | None) -> np.dtype[Any]:
    text = (dtype_str or "").strip()
    if "float16" in text:
        return np.dtype(np.float16)
    if "double" in text:
        return np.dtype(np.float64)
    return np.dtype(np.float32)


def _map_session_inputs(inputs: Sequence[Any]) -> dict[str, Any]:
    if len(inputs) != len(_LOGICAL_ORDER):
        raise ValueError(
            "Model LivePortrait 4D cần đúng 3 input "
            f"(f_s, kp_source, kp_driving), nhận {len(inputs)}: "
            f"{[getattr(item, 'name', str(item)) for item in inputs]}"
        )
    by_lower = {str(getattr(item, "name", "")).lower(): item for item in inputs}
    mapping: dict[str, Any] = {}
    used: set[str] = set()
    for logical in _LOGICAL_ORDER:
        for alias in _INPUT_ALIASES[logical]:
            if alias in by_lower and alias not in used:
                mapping[logical] = by_lower[alias]
                used.add(alias)
                break
    remaining = [item for item in inputs if str(getattr(item, "name", "")).lower() not in used]
    for logical in _LOGICAL_ORDER:
        if logical not in mapping and remaining:
            mapping[logical] = remaining.pop(0)
    if len(mapping) != len(_LOGICAL_ORDER):
        raise ValueError("Không ánh xạ đủ 3 input logic của LivePortrait 4D")
    return mapping


def _create_ort_session(path: Path, providers: Sequence[Any] | None) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if providers is None:
        from imageguard.forensics.ml.ort_runtime import preferred_ort_providers

        provider_list = preferred_ort_providers(env_var="IMAGEGUARD_LP4D_PROVIDER")
    else:
        provider_list = list(providers)
    return ort.InferenceSession(str(path), sess_options=options, providers=provider_list)


class LivePortrait4DOnnxEngine:
    """Runtime W+G LivePortrait 4D-ONNX (thuần NumPy + ONNX Runtime).

    Không import torch. Khi thiếu file model (hoặc session không khởi tạo được)
    engine giữ ``available = False`` kèm ``reason``; ``decode()`` raise
    ``LivePortrait4DUnavailableError`` còn ``decode_with_meta()`` trả
    ``(None, meta)`` hoặc gọi ``fallback`` nếu caller truyền vào.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        providers: Sequence[Any] | None = None,
        chunk_d: int = 4,
        session: Any | None = None,
        allow_missing: bool = True,
        latency_window: int = 120,
    ) -> None:
        self.chunk_d = _validate_chunk_d(chunk_d)
        self._meter = LatencyMeter(latency_window)
        self._session: Any | None = None
        self._input_map: dict[str, Any] = {}
        self._input_dtypes: dict[str, np.dtype[Any]] = {}
        self._output_names: list[str] = []
        self._source_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._active_source_key: str | None = None
        self.available = False
        self.reason = "uninitialized"
        self.reason_detail = ""
        self.injected_session = session is not None
        self.providers: list[str] = []
        self.model_path: Path | None = None

        if session is not None:
            try:
                self._bind_session(session)
                self.providers = self._query_providers(session) or ["injected"]
                self.available = True
                self.reason = "ok"
                self.reason_detail = "injected_session"
            except Exception as exc:
                self.available = False
                self.reason = f"invalid_session:{type(exc).__name__}"
                self.reason_detail = str(exc)
                if not allow_missing:
                    raise LivePortrait4DUnavailableError(
                        f"Session LivePortrait 4D không hợp lệ: {exc}"
                    ) from exc
            return

        path = resolve_liveportrait_4d_onnx_path(model_path)
        self.model_path = path
        try:
            present = path.is_file() and path.stat().st_size > 0
        except OSError:
            present = False
        if not present:
            self.available = False
            self.reason = "missing_liveportrait_4d_onnx"
            self.reason_detail = (
                f"Thiếu {path.name} trong {path.parent} — chạy "
                "scripts/export_liveportrait_4d_onnx.py trên máy có PyTorch "
                "(không tự tải model)."
            )
            if not allow_missing:
                raise LivePortrait4DUnavailableError(self.reason_detail)
            return

        try:
            sess = _create_ort_session(path, providers)
            self._bind_session(sess)
            self.providers = self._query_providers(sess)
            self.available = True
            self.reason = "ok"
            self.reason_detail = f"{path.name} ({path.stat().st_size} bytes)"
        except Exception as exc:
            self.available = False
            self.reason = f"session_init_failed:{type(exc).__name__}"
            self.reason_detail = str(exc)
            if not allow_missing:
                raise LivePortrait4DUnavailableError(
                    f"Không khởi tạo được session LivePortrait 4D: {exc}"
                ) from exc

    # -- session bindings ---------------------------------------------------
    def _bind_session(self, session: Any) -> None:
        if not hasattr(session, "get_inputs") or not hasattr(session, "run"):
            raise TypeError("session phải có get_inputs() và run()")
        inputs = list(session.get_inputs())
        mapping = _map_session_inputs(inputs)
        dtypes: dict[str, np.dtype[Any]] = {}
        for logical in _LOGICAL_ORDER:
            spec = mapping[logical]
            dtypes[logical] = _ort_type_to_numpy(getattr(spec, "type", "tensor(float)"))
        outputs = list(session.get_outputs()) if hasattr(session, "get_outputs") else []
        self._session = session
        self._input_map = mapping
        self._input_dtypes = dtypes
        self._output_names = [
            str(getattr(item, "name", "")) for item in outputs if getattr(item, "name", "")
        ]

    @staticmethod
    def _query_providers(session: Any) -> list[str]:
        getter = getattr(session, "get_providers", None)
        if callable(getter):
            try:
                return [str(p) for p in getter()]
            except Exception:  # noqa: BLE001
                return []
        return []

    # -- validation ---------------------------------------------------------
    @staticmethod
    def _validate_feature(f_s: Any) -> np.ndarray:
        arr = np.asarray(f_s, dtype=np.float32)
        if arr.shape != FEATURE_SHAPE:
            raise ValueError(
                f"f_s phải có shape {FEATURE_SHAPE}, nhận {arr.shape}"
            )
        if not np.isfinite(arr).all():
            raise ValueError("f_s chứa giá trị không hữu hạn")
        return np.ascontiguousarray(arr)

    @staticmethod
    def _validate_keypoints(kp: Any, *, name: str) -> np.ndarray:
        arr = np.asarray(kp, dtype=np.float32)
        if arr.shape != KEYPOINT_SHAPE:
            raise ValueError(f"{name} phải có shape {KEYPOINT_SHAPE}, nhận {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} chứa giá trị không hữu hạn")
        return np.ascontiguousarray(arr)

    # -- source feature cache ----------------------------------------------
    def set_source_cache(
        self, f_s: Any, kp_source: Any, *, key: str = "default"
    ) -> str:
        """Cache ``f_s`` + keypoint nguồn đã copy để decode theo khung 0 ms chuẩn bị."""
        name = str(key)
        if not name:
            raise ValueError("key cache nguồn không được rỗng")
        feat = self._validate_feature(f_s).copy()
        kp = self._validate_keypoints(kp_source, name="kp_source").copy()
        self._source_cache[name] = (feat, kp)
        self._active_source_key = name
        return name

    def get_source_cache(self, key: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        name = self._resolve_source_key(key)
        feat, kp = self._source_cache[name]
        return feat.copy(), kp.copy()

    def clear_source_cache(self, key: str | None = None) -> None:
        if key is None:
            self._source_cache.clear()
            self._active_source_key = None
            return
        name = str(key)
        self._source_cache.pop(name, None)
        if self._active_source_key == name:
            # Fail closed: never silently promote another donor to active.
            self._active_source_key = None

    def cache_source_features(
        self, f_s: Any, kp_source: Any, *, key: str = "default"
    ) -> str:
        """Alias đồng nghĩa ``set_source_cache``."""
        return self.set_source_cache(f_s, kp_source, key=key)

    def _resolve_source_key(self, key: str | None) -> str:
        name = self._active_source_key if key is None else str(key)
        if name is None or name not in self._source_cache:
            raise KeyError(
                "Chưa có f_s/keypoint nguồn trong cache — gọi set_source_cache() trước"
            )
        return name

    # -- inference ----------------------------------------------------------
    def _run(
        self,
        feature: np.ndarray,
        kp_source: np.ndarray,
        kp_driving: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        assert self._session is not None
        feed: dict[str, np.ndarray] = {}
        arrays = {
            "f_s": feature,
            "kp_source": kp_source,
            "kp_driving": kp_driving,
        }
        for logical in _LOGICAL_ORDER:
            name = str(self._input_map[logical].name)
            dtype = self._input_dtypes[logical]
            array = arrays[logical]
            if array.dtype != dtype:
                array = np.ascontiguousarray(array.astype(dtype, copy=False))
            feed[name] = array
        start = time.perf_counter()
        outputs = self._session.run(None, feed)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if not outputs:
            raise RuntimeError("Session LivePortrait 4D trả về 0 output")
        rgb = self._decode_output(
            self._select_output(outputs, self._output_names)
        )
        self._meter.record(max(0.0, elapsed_ms))
        return rgb, elapsed_ms

    @staticmethod
    def _select_output(outputs: Sequence[Any], names: Sequence[str]) -> Any:
        for idx, name in enumerate(names):
            if idx < len(outputs) and name.strip().lower() == "image":
                return outputs[idx]
        for idx, name in enumerate(names):
            if idx < len(outputs) and "image" in name.strip().lower():
                return outputs[idx]
        return outputs[0]

    @staticmethod
    def _decode_output(raw: Any) -> np.ndarray:
        arr = np.asarray(raw)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim != 3:
            raise ValueError(f"Output ảnh phải 3-4 chiều, nhận shape {arr.shape}")
        if arr.shape[2] == 3:
            pass
        elif arr.shape[0] == 3:
            arr = np.transpose(arr, (1, 2, 0))
        else:
            raise ValueError(f"Output ảnh không có 3 kênh màu: {arr.shape}")
        if arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Output ảnh rỗng: {arr.shape}")
        pixels = (np.clip(arr.astype(np.float32), 0.0, 1.0) * 255.0).astype(np.float32)
        return np.ascontiguousarray(pixels)

    def latency_stats(self) -> dict[str, Any]:
        return self._meter.stats()

    def reset_latency(self) -> None:
        self._meter.reset()

    def decode(
        self,
        f_s: Any,
        kp_source: Any,
        kp_driving: Any,
        *,
        chunk_d: int | None = None,
    ) -> np.ndarray:
        """Chạy một khung: trả ảnh RGB ``H×W×3`` float32 0..255 (như torch engine)."""
        image, meta = self.decode_with_meta(
            f_s, kp_source, kp_driving, chunk_d=chunk_d
        )
        if image is None:
            raise LivePortrait4DUnavailableError(self._unavailable_message(meta))
        return image

    def decode_with_meta(
        self,
        f_s: Any = None,
        kp_source: Any = None,
        kp_driving: Any = None,
        *,
        source_key: str | None = None,
        chunk_d: int | None = None,
        fallback: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Như ``decode`` nhưng trả ``(image|None, meta)`` và hỗ trợ fallback.

        Có thể bỏ trống ``f_s``/``kp_source`` để dùng cache nguồn đã lưu. Khi
        model thiếu và có ``fallback``, fallback được gọi với đúng 3 tensor và
        metadata ghi rõ ``used_fallback=True`` + ``fallback_reason``.
        """
        if chunk_d is None:
            tile = self.chunk_d
        else:
            tile = _validate_chunk_d(chunk_d)
            if tile != self.chunk_d:
                raise ValueError(
                    f"chunk_d={tile} khác cấu hình export của đồ thị ({self.chunk_d}); "
                    "depth micro-tiling được cố định trong ONNX, hãy export lại "
                    "với --chunk-d tương ứng"
                )
        meta: dict[str, Any] = {
            "available": False,
            "used_fallback": False,
            "reason": self.reason,
            "detail": self.reason_detail,
            "provider": self.providers[0] if self.providers else "none",
            "chunk_d": tile,
            "inference_ms": None,
            "session": "injected" if self.injected_session else "onnxruntime",
        }

        cache_miss = False
        if f_s is None and kp_source is None:
            try:
                feat, kp_src = self.get_source_cache(source_key)
            except KeyError:
                feat, kp_src = None, None
                cache_miss = True
        else:
            if f_s is None or kp_source is None:
                raise ValueError("Cần cung cấp đủ cả f_s và kp_source (hoặc bỏ trống cả hai để dùng cache)")
            feat = self._validate_feature(f_s)
            kp_src = self._validate_keypoints(kp_source, name="kp_source")
        kp_drv = self._validate_keypoints(kp_driving, name="kp_driving")

        if not self.available:
            if fallback is not None and feat is not None and kp_src is not None:
                meta["used_fallback"] = True
                meta["fallback_reason"] = self.reason
                try:
                    fb = fallback(feat, kp_src, kp_drv)
                    meta["available"] = False
                    meta["fallback_ok"] = True
                    return np.asarray(fb), meta
                except Exception as exc:  # noqa: BLE001 - báo lỗi qua meta
                    meta["fallback_ok"] = False
                    meta["fallback_error"] = f"{type(exc).__name__}: {exc}"
                    return None, meta
            return None, meta

        if cache_miss or feat is None or kp_src is None:
            meta.update(
                {
                    "available": True,
                    "reason": "source_cache_miss",
                    "detail": "Chưa cache f_s/keypoint nguồn — gọi set_source_cache() trước",
                }
            )
            return None, meta
        rgb, elapsed_ms = self._run(feat, kp_src, kp_drv)
        meta.update(
            {
                "available": True,
                "reason": "ok",
                "detail": "",
                "inference_ms": round(float(elapsed_ms), 3),
            }
        )
        return rgb, meta

    def decode_from_cache(
        self,
        kp_driving: Any,
        *,
        source_key: str | None = None,
        fallback: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None,
    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Decode theo khung từ f_s/keypoint nguồn đã cache (0 ms chuẩn bị nguồn)."""
        return self.decode_with_meta(
            None, None, kp_driving, source_key=source_key, fallback=fallback
        )

    def warmup(self, iterations: int = 1) -> float | None:
        """Chạy vài khung zero-input để làm nóng session; trả ms lần cuối."""
        if isinstance(iterations, bool) or int(iterations) < 1:
            raise ValueError(f"iterations phải >= 1, nhận {iterations!r}")
        if not self.available:
            return None
        zeros_f = np.zeros(FEATURE_SHAPE, dtype=np.float32)
        zeros_kp = np.zeros(KEYPOINT_SHAPE, dtype=np.float32)
        last: float | None = None
        for _ in range(int(iterations)):
            _img, meta = self.decode_with_meta(zeros_f, zeros_kp, zeros_kp)
            last = meta.get("inference_ms")
        return float(last) if last is not None else None

    def close(self) -> None:
        """Release the ONNX session and cached source tensors owned by this engine."""
        session = self._session
        self._session = None
        self._input_map = {}
        self._input_dtypes = {}
        self._output_names = []
        self._source_cache.clear()
        self._active_source_key = None
        self.available = False
        self.reason = "closed"
        self.reason_detail = "engine closed"
        close_session = getattr(session, "close", None)
        if callable(close_session):
            try:
                close_session()
            except Exception:  # noqa: BLE001 - best-effort release on close
                return

    def _unavailable_message(self, meta: dict[str, Any] | None = None) -> str:
        info = meta or {}
        reason = info.get("reason", self.reason)
        detail = info.get("detail", self.reason_detail)
        return f"LivePortrait 4D-ONNX khả dụng=False ({reason}): {detail}".strip()


def _feature_array(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.shape != shape:
        raise ValueError(f"{name} phải có shape {shape}, nhận {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chứa giá trị không hữu hạn")
    return np.ascontiguousarray(arr)


def _unpack_source_features(result: Any) -> tuple[Any, Any, dict[str, Any]]:
    if isinstance(result, dict):
        if "f_s" not in result or "kp_source" not in result:
            raise ValueError("feature_adapter.extract_source phải trả f_s và kp_source")
        meta = result.get("meta")
        return result["f_s"], result["kp_source"], dict(meta) if isinstance(meta, dict) else {}
    if isinstance(result, (tuple, list)) and len(result) >= 2:
        meta = result[2] if len(result) >= 3 and isinstance(result[2], dict) else {}
        return result[0], result[1], dict(meta)
    raise TypeError("feature_adapter.extract_source phải trả dict hoặc tuple (f_s, kp_source)")


def _unpack_driving_keypoints(result: Any) -> Any:
    if isinstance(result, dict):
        if "kp_driving" not in result:
            raise ValueError("feature_adapter.extract_driving phải trả kp_driving")
        return result["kp_driving"]
    if isinstance(result, (tuple, list)) and result:
        first = result[0]
        return first["kp_driving"] if isinstance(first, dict) and "kp_driving" in first else first
    return result


def _paste_liveportrait_crop(
    target_bgr: np.ndarray,
    decoded_rgb: Any,
    face_detection: Any | None = None,
) -> np.ndarray:
    """Paste the decoded LivePortrait RGB crop onto the target frame (feathered)."""
    import cv2

    from imageguard.evaluation.neural_swap import ARC128_DST, _align_face
    from imageguard.forensics.ml.face_detect import detect_primary_face_details

    target = np.asarray(target_bgr)
    if target.ndim != 3 or target.shape[2] != 3:
        raise ValueError(
            f"target_bgr phải có shape [H,W,3], nhận {target.shape}"
        )
    if target.shape[0] <= 0 or target.shape[1] <= 0:
        raise ValueError(f"target_bgr rỗng: {target.shape}")
    if face_detection is None:
        face_detection = detect_primary_face_details(target)
    if face_detection is None:
        raise ValueError("Không phát hiện được mặt trên ảnh đích.")
    _bbox, _conf, pts = face_detection
    size = 256
    _aligned, mat = _align_face(
        target, np.asarray(pts, dtype=np.float32), ARC128_DST * 2.0, size
    )
    arr = np.asarray(decoded_rgb, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Output LivePortrait phải có 3-4 chiều, nhận {arr.shape}")
    if arr.shape[2] == 3:
        pass
    elif arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    else:
        raise ValueError(f"Output LivePortrait phải có 3 kênh màu, nhận {arr.shape}")
    if arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Output LivePortrait rỗng: {arr.shape}")
    crop_bgr = np.clip(arr[:, :, ::-1], 0.0, 255.0).astype(np.uint8)
    if crop_bgr.shape[:2] != (size, size):
        crop_bgr = cv2.resize(crop_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(
        mask, (size // 2, size // 2), (int(size * 0.42), int(size * 0.50)),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), size * 0.035)
    # Feather to zero inside crop bounds so the affine paste never leaves a
    # hard seam at the transformed crop edge (the ellipse touched top/bottom).
    edge = max(2.0, size * 0.06)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    border_dist = np.minimum(
        np.minimum(xx, (size - 1) - xx),
        np.minimum(yy, (size - 1) - yy),
    )
    taper = np.clip(border_dist / edge, 0.0, 1.0)
    mask *= taper * taper * (3.0 - 2.0 * taper)
    inv = cv2.invertAffineTransform(mat)
    height, width = target.shape[:2]
    warped = cv2.warpAffine(
        crop_bgr, inv, (width, height), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    warped_mask = np.clip(
        cv2.warpAffine(mask, inv, (width, height), flags=cv2.INTER_LINEAR), 0.0, 1.0
    )
    out = target.astype(np.float32) * (1.0 - warped_mask[:, :, None]) + (
        warped.astype(np.float32) * warped_mask[:, :, None]
    )
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


class LivePortrait4DSwapper:
    """Swap contract adapter for the 4D ONNX runtime (``prepare_source``/``swap``).

    The runtime engine only decodes already-extracted source features and
    driving keypoints. A real deployment also needs the LivePortrait appearance
    and motion feature extractors; those ONNX weights/graphs are not present in
    this repository, so callers must inject a ``feature_adapter`` implementing
    ``extract_source(bgr)`` and ``extract_driving(bgr, detection=None)``.
    Without an adapter the contract fails closed with a clear message instead
    of an ``AttributeError``.
    """

    model = "liveportrait4d"

    def __init__(
        self,
        *,
        engine: Any | None = None,
        feature_adapter: Any | None = None,
        allow_missing: bool = True,
        fallback_info: dict[str, Any] | None = None,
        **engine_kwargs: Any,
    ) -> None:
        self.fallback_info = fallback_info
        self._feature_adapter = feature_adapter
        self._closed = False
        if engine is not None:
            self._engine = engine
        else:
            self._engine = LivePortrait4DOnnxEngine(
                allow_missing=allow_missing, **engine_kwargs
            )

    @property
    def available(self) -> bool:
        return (
            not self._closed
            and bool(getattr(self._engine, "available", False))
            and self._feature_adapter is not None
        )

    @property
    def unavailable_reason(self) -> str:
        if self._closed:
            return "LivePortrait 4D-ONNX đã đóng (closed)"
        if self._feature_adapter is None:
            return (
                "LivePortrait 4D-ONNX chưa có feature_adapter trích "
                "f_s/kp_source/kp_driving cho preset full_3d_avatar "
                "(repo chỉ có runtime giải mã; thiếu mạng appearance/motion ONNX)"
            )
        return str(
            getattr(self._engine, "reason_detail", "")
            or getattr(self._engine, "reason", "liveportrait_4d_unavailable")
        )

    def _require_available(self) -> None:
        if self._closed:
            raise LivePortrait4DUnavailableError(self.unavailable_reason)
        if self._feature_adapter is None:
            raise LivePortrait4DUnavailableError(self.unavailable_reason)
        if not bool(getattr(self._engine, "available", False)):
            raise LivePortrait4DUnavailableError(self.unavailable_reason)

    def prepare_source(
        self, source_bgr: np.ndarray, *, key: str = "default", **kwargs: Any
    ) -> dict[str, Any]:
        del kwargs
        self._require_available()
        extract = getattr(self._feature_adapter, "extract_source", None)
        if not callable(extract):
            raise TypeError("feature_adapter phải có extract_source(bgr)")
        f_s, kp_source, meta = _unpack_source_features(extract(source_bgr))
        f_arr = _feature_array(f_s, FEATURE_SHAPE, "f_s")
        kp_arr = _feature_array(kp_source, KEYPOINT_SHAPE, "kp_source")
        source_key = str(key)
        self._engine.set_source_cache(f_arr, kp_arr, key=source_key)
        return {
            "key": source_key,
            "f_s": f_arr,
            "kp_source": kp_arr,
            "source_meta": meta,
        }

    def swap(
        self,
        target_bgr: np.ndarray,
        source: dict[str, Any],
        *,
        boost: int = 1,
        face_detection: Any | None = None,
        yaw_deg: float = 0.0,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del kwargs
        self._require_available()
        extract = getattr(self._feature_adapter, "extract_driving", None)
        if not callable(extract):
            raise TypeError("feature_adapter phải có extract_driving(bgr, detection=None)")
        try:
            driving = extract(target_bgr, detection=face_detection)
        except TypeError:
            driving = extract(target_bgr)
        kp_driving = _unpack_driving_keypoints(driving)
        kp_arr = _feature_array(kp_driving, KEYPOINT_SHAPE, "kp_driving")
        source_key = str((source or {}).get("key", "default"))
        rgb, meta = self._engine.decode_from_cache(kp_arr, source_key=source_key)
        if rgb is None:
            reason = str(meta.get("reason", "")) if isinstance(meta, dict) else ""
            detail = str(meta.get("detail", "")) if isinstance(meta, dict) else ""
            if reason and reason != "ok":
                raise LivePortrait4DUnavailableError(
                    f"LivePortrait 4D-ONNX decode '{source_key}' "
                    f"khả dụng=False ({reason}): {detail}".strip()
                )
            raise LivePortrait4DUnavailableError(self.unavailable_reason)
        out = _paste_liveportrait_crop(target_bgr, rgb, face_detection)
        return out, {
            "engine": "liveportrait4d",
            "engine_effective": "liveportrait4d",
            "swapped": True,
            "boost": int(boost),
            "alignment_method": "liveportrait_4d",
            "yaw_deg": round(float(yaw_deg), 2),
            "liveportrait": dict(meta),
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._engine, "close", None)
        if callable(close):
            close()


def unload_sessions(keep: set[str] | None = None) -> list[str]:
    """Lifecycle hook for ``neural_swap.unload_swap_sessions``.

    This module does not retain module-owned engine instances: every
    :class:`LivePortrait4DOnnxEngine` is owned by its caller (the neutralizer
    cache in ``expression_sync`` and the auxiliary bundle in ``donor_bank``
    already return their own release markers). Call :meth:`close` on an engine
    when the caller drops it; keeping this hook callable keeps the global
    unload contract complete without invalidating in-flight borrows.
    """
    del keep
    return []


__all__ = [
    "DEFAULT_ONNX_NAME",
    "FALLBACK_ONNX_NAME",
    "FEATURE_SHAPE",
    "KEYPOINT_SHAPE",
    "LIVEPORTRAIT_DIR_ENV",
    "LIVEPORTRAIT_ONNX_ENV",
    "LatencyMeter",
    "LivePortrait4DOnnxEngine",
    "LivePortrait4DSwapper",
    "LivePortrait4DUnavailableError",
    "decompose_depth_grid",
    "estimate_factorization_tile",
    "grid_sample_4d_bilinear_np",
    "grid_sample_5d_factorized_np",
    "grid_sample_5d_trilinear_np",
    "liveportrait_4d_available",
    "liveportrait_4d_status",
    "liveportrait_dir",
    "resolve_liveportrait_4d_onnx_path",
    "sha256_file",
    "unload_sessions",
    "verify_5d_4d_factorization",
]
