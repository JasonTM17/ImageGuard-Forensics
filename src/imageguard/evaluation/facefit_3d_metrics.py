"""Qt-free 3D realtime face-fit metrics (Phase 1 evaluation harness).

Pure NumPy/OpenCV primitives covering six evaluation axes:
1. Jacobian folding audit on dense warp maps (``det J <= 0``).
2. Anatomical-zone NME normalized by inter-ocular distance (IOD).
3. Organ sync metrics (independent L/R EAR, MAR, correlation, gaze vector).
4. Frankenstein cutout ratio inside the face oval excluding real occluders.
5. Yaw-binned ArcFace cosine (``cos_src``, ``cos_tgt``, ``cos_src - cos_tgt``).
6. End-to-end frame-sync telemetry aggregation (stale texture, latency, jitter).

The module imports no Qt, loads no model weights, and reads/writes no files.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import cv2
import numpy as np

JACOBIAN_VISIBILITY_THRESHOLD = 0.05
ALPHA_CUTOUT_THRESHOLD = 0.85
EYE_CLOSED_RATIO = 0.10

# Canonical 80-point ImageGuard face-fit layout: iBUG 68 (0..67), forehead arch
# (68..75), and four extra eyelid midpoints (76..79) that raise the eye contour
# from 12 iBUG points to 16 points (2 x 8).
ZONE_ORDER: tuple[str, ...] = (
    "jawline_17",
    "forehead_arch",
    "brows_10",
    "eyes_16",
    "nose_bridge_tip",
    "lips_outer_inner",
)
ZONE_INDICES: dict[str, tuple[int, ...]] = {
    "jawline_17": tuple(range(17)),
    "forehead_arch": tuple(range(68, 76)),
    "brows_10": tuple(range(17, 27)),
    "eyes_16": tuple(range(36, 48)) + (76, 77, 78, 79),
    "nose_bridge_tip": tuple(range(27, 36)),
    "lips_outer_inner": tuple(range(48, 68)),
}
CANONICAL_LANDMARK_COUNT = 80

# (label, low_deg, high_deg, low_inclusive, high_inclusive); applied to |yaw|.
YAW_BIN_SPECS: tuple[tuple[str, float, float, bool, bool], ...] = (
    ("[0,15]", 0.0, 15.0, True, True),
    ("(15,30]", 15.0, 30.0, False, True),
    ("(30,50]", 30.0, 50.0, False, True),
)
YAW_BIN_LABELS: tuple[str, ...] = tuple(spec[0] for spec in YAW_BIN_SPECS)


# ---------------------------------------------------------------------------
# 1. Jacobian folding audit
# ---------------------------------------------------------------------------


def _validate_map_pair(
    map_x: np.ndarray, map_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    mx = np.asarray(map_x, dtype=np.float64)
    my = np.asarray(map_y, dtype=np.float64)
    if mx.ndim != 2 or my.ndim != 2:
        raise ValueError("map_x and map_y must both be 2-D arrays.")
    if mx.shape != my.shape:
        raise ValueError(f"map_x/map_y shape mismatch: {mx.shape} vs {my.shape}.")
    if mx.shape[0] < 2 or mx.shape[1] < 2:
        raise ValueError("map_x/map_y must be at least 2x2 to compute a Jacobian.")
    return mx, my


def jacobian_determinant(map_x: np.ndarray, map_y: np.ndarray) -> np.ndarray:
    """Return the discrete Jacobian determinant ``det J`` of a warp map.

    ``map_x``/``map_y`` are the sampled coordinate fields ``u(x, y), v(x, y)``
    of either a forward or inverse warp map (shape ``(H, W)``). Derivatives use
    NumPy's finite differences (central interior, one-sided at borders), so an
    affine transform yields its exact constant determinant at every pixel.

    ``det J = du/dx * dv/dy - dv/dx * du/dy``.
    """
    mx, my = _validate_map_pair(map_x, map_y)
    du_dx = np.gradient(mx, axis=1)
    du_dy = np.gradient(mx, axis=0)
    dv_dx = np.gradient(my, axis=1)
    dv_dy = np.gradient(my, axis=0)
    return du_dx * dv_dy - dv_dx * du_dy


def jacobian_fold_mask(
    map_x: np.ndarray,
    map_y: np.ndarray,
    visibility_mask: np.ndarray | None = None,
    *,
    visibility_threshold: float = JACOBIAN_VISIBILITY_THRESHOLD,
) -> np.ndarray:
    """Boolean mask of visible pixels with ``det J <= 0`` (folded samples).

    A pixel is audited when it is finite and its visibility weight is strictly
    greater than ``visibility_threshold`` (default ``0.05``, matching the
    effective-mask rule in the Phase 1 plan). Non-finite determinant values are
    excluded from the fold mask and reported separately by
    :func:`jacobian_fold_audit`.
    """
    mx, my = _validate_map_pair(map_x, map_y)
    if visibility_mask is None:
        visible = np.ones(mx.shape, dtype=bool)
    else:
        mask = np.asarray(visibility_mask)
        if mask.shape != mx.shape:
            raise ValueError(
                f"visibility_mask shape mismatch: {mask.shape} vs {mx.shape}."
            )
        with np.errstate(invalid="ignore"):
            mask_f = mask.astype(np.float64)
            visible = np.isfinite(mask_f) & (mask_f > float(visibility_threshold))
    det = jacobian_determinant(mx, my)
    finite = np.isfinite(det)
    return visible & finite & (det <= 0.0)


def jacobian_fold_count(
    map_x: np.ndarray,
    map_y: np.ndarray,
    visibility_mask: np.ndarray | None = None,
    *,
    visibility_threshold: float = JACOBIAN_VISIBILITY_THRESHOLD,
) -> int:
    """Count visible sampled pixels whose exact discrete ``det J <= 0``."""
    fold = jacobian_fold_mask(
        map_x,
        map_y,
        visibility_mask,
        visibility_threshold=visibility_threshold,
    )
    return int(np.count_nonzero(fold))


def jacobian_fold_audit(
    map_x: np.ndarray,
    map_y: np.ndarray,
    visibility_mask: np.ndarray | None = None,
    *,
    visibility_threshold: float = JACOBIAN_VISIBILITY_THRESHOLD,
) -> dict[str, Any]:
    """Return fold count/fraction plus determinant bounds over visible pixels."""
    mx, my = _validate_map_pair(map_x, map_y)
    if visibility_mask is None:
        visible = np.ones(mx.shape, dtype=bool)
    else:
        mask = np.asarray(visibility_mask)
        if mask.shape != mx.shape:
            raise ValueError(
                f"visibility_mask shape mismatch: {mask.shape} vs {mx.shape}."
            )
        with np.errstate(invalid="ignore"):
            mask_f = mask.astype(np.float64)
            visible = np.isfinite(mask_f) & (mask_f > float(visibility_threshold))
    det = jacobian_determinant(mx, my)
    finite = np.isfinite(det)
    audited = visible & finite
    nonfinite = visible & ~finite
    folded = audited & (det <= 0.0)
    visible_pixels = int(np.count_nonzero(audited))
    folded_pixels = int(np.count_nonzero(folded))
    if visible_pixels:
        vals = det[audited]
        min_det = float(np.min(vals))
        max_det = float(np.max(vals))
    else:
        min_det = None
        max_det = None
    return {
        "folded_pixels": folded_pixels,
        "visible_pixels": visible_pixels,
        "folded_fraction": (
            float(folded_pixels / visible_pixels) if visible_pixels else 0.0
        ),
        "min_det_j": min_det,
        "max_det_j": max_det,
        "nonfinite_pixels": int(np.count_nonzero(nonfinite)),
        "visibility_threshold": float(visibility_threshold),
        "grid_shape": [int(mx.shape[0]), int(mx.shape[1])],
    }


# ---------------------------------------------------------------------------
# 2. Anatomical-zone NME
# ---------------------------------------------------------------------------


def _landmark_array(name: str, points: np.ndarray) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"{name} must have shape (N, 2); got {arr.shape}.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one landmark.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite coordinates.")
    return arr


def anatomical_zone_nme(
    pts_target: np.ndarray,
    pts_output: np.ndarray,
    iod: float,
    *,
    zone_indices: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Per-zone landmark NME normalized by inter-ocular distance (IOD).

    Default layout is the canonical 80-point layout in :data:`ZONE_INDICES`
    (iBUG 68 + 8 forehead arch points + 4 eyelid midpoints). ``zone_indices``
    can override the index sets for another dense landmark schema.
    """
    target = _landmark_array("pts_target", pts_target)
    output = _landmark_array("pts_output", pts_output)
    if target.shape != output.shape:
        raise ValueError(
            f"pts_target/pts_output shape mismatch: {target.shape} vs {output.shape}."
        )
    iod_f = float(iod)
    if not np.isfinite(iod_f) or iod_f <= 0.0:
        raise ValueError(f"iod must be finite and > 0; got {iod!r}.")

    mapping: Mapping[str, Sequence[int]]
    if zone_indices is None:
        if target.shape[0] < CANONICAL_LANDMARK_COUNT:
            raise ValueError(
                "Default canonical layout needs at least "
                f"{CANONICAL_LANDMARK_COUNT} landmarks; got {target.shape[0]}."
            )
        mapping = ZONE_INDICES
    else:
        mapping = zone_indices
        missing = [name for name in ZONE_ORDER if name not in mapping]
        if missing:
            raise ValueError(f"zone_indices is missing required zones: {missing}.")

    dist = np.linalg.norm(output - target, axis=1)
    zones: dict[str, dict[str, Any]] = {}
    all_idx: list[int] = []
    for name in ZONE_ORDER:
        idx = [int(i) for i in mapping[name]]
        if not idx:
            raise ValueError(f"zone {name!r} has no landmark indices.")
        if min(idx) < 0 or max(idx) >= target.shape[0]:
            raise ValueError(
                f"zone {name!r} indices out of range for {target.shape[0]} landmarks."
            )
        if len(set(idx)) != len(idx):
            raise ValueError(f"zone {name!r} contains duplicate indices.")
        zone_dist = dist[idx]
        zones[name] = {
            "nme": float(np.mean(zone_dist) / iod_f),
            "mean_px": float(np.mean(zone_dist)),
            "p95_px": float(np.percentile(zone_dist, 95)),
            "max_px": float(np.max(zone_dist)),
            "count": len(idx),
        }
        all_idx.extend(idx)

    union = np.array(all_idx, dtype=np.int64)
    all_dist = dist[union]
    return {
        "iod": iod_f,
        "zone_order": list(ZONE_ORDER),
        "zones": zones,
        "overall_nme": float(np.mean(all_dist) / iod_f),
        "overall_mean_px": float(np.mean(all_dist)),
        "overall_p95_px": float(np.percentile(all_dist, 95)),
        "overall_max_px": float(np.max(all_dist)),
    }


# ---------------------------------------------------------------------------
# 3. Organ sync metrics (EAR L/R, MAR, temporal correlation, gaze)
# ---------------------------------------------------------------------------


def _coerce_ear(value: np.ndarray | Sequence[np.ndarray], name: str) -> np.ndarray:
    """Coerce EAR input to shape (F, 2) with columns ``[left, right]``."""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        left = np.asarray(value[0], dtype=np.float64)
        right = np.asarray(value[1], dtype=np.float64)
        if left.ndim == 1 and right.ndim == 1 and left.shape == right.shape:
            arr = np.column_stack([left, right])
        else:
            raise ValueError(
                f"{name} tuple/list form must be two equal-length 1-D arrays."
            )
    else:
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim == 1:
            arr = np.column_stack([arr, arr])
        elif arr.ndim == 2 and arr.shape[1] == 2:
            pass
        else:
            raise ValueError(
                f"{name} must have shape (F, 2), (F,), or be a pair of 1-D arrays; "
                f"got {arr.shape}."
            )
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one frame.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _coerce_series(value: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must contain at least one frame.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _safe_pearson(target: np.ndarray, output: np.ndarray) -> float:
    """Pearson correlation with deterministic constant/short-series handling."""
    if target.size < 2:
        return 0.0
    a = target - float(np.mean(target))
    b = output - float(np.mean(output))
    va = float(np.dot(a, a))
    vb = float(np.dot(b, b))
    eps = 1e-12
    if va <= eps or vb <= eps:
        if va <= eps and vb <= eps:
            return (
                1.0
                if bool(np.allclose(target, output, rtol=0.0, atol=1e-9))
                else 0.0
            )
        return 0.0
    corr = float(np.dot(a, b) / np.sqrt(va * vb))
    return float(np.clip(corr, -1.0, 1.0))


def _parse_gaze_pair(
    gaze: Any, frames: int
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(gaze, Mapping):
        if "target" not in gaze or "output" not in gaze:
            raise ValueError("gaze mapping must provide 'target' and 'output'.")
        raw_t, raw_o = gaze["target"], gaze["output"]
    elif isinstance(gaze, (tuple, list)) and len(gaze) == 2:
        raw_t, raw_o = gaze
    else:
        raise ValueError(
            "gaze must be a (target, output) pair or a mapping with those keys."
        )
    gt = np.asarray(raw_t, dtype=np.float64)
    go = np.asarray(raw_o, dtype=np.float64)
    if gt.ndim != 2 or go.ndim != 2:
        raise ValueError("gaze target/output must be 2-D arrays of shape (F, D).")
    if gt.shape != go.shape:
        raise ValueError(f"gaze shape mismatch: {gt.shape} vs {go.shape}.")
    if gt.shape[0] != frames:
        raise ValueError(
            f"gaze frame count {gt.shape[0]} does not match organ frame count {frames}."
        )
    if gt.shape[1] < 2 or gt.shape[1] > 3:
        raise ValueError("gaze vectors must have 2 or 3 components per frame.")
    if not np.isfinite(gt).all() or not np.isfinite(go).all():
        raise ValueError("gaze contains non-finite values.")
    return gt, go


def organ_sync_metrics(
    ear_target: np.ndarray | Sequence[np.ndarray],
    ear_output: np.ndarray | Sequence[np.ndarray],
    mar_target: np.ndarray | Sequence[float],
    mar_output: np.ndarray | Sequence[float],
    gaze: Any,
    *,
    ear_closed_threshold: float = EYE_CLOSED_RATIO,
) -> dict[str, Any]:
    """Measure dynamic expression fidelity across a frame sequence.

    Parameters
    ----------
    ear_target, ear_output:
        Eye Aspect Ratio sequences with shape ``(F, 2)`` (columns ``[left,
        right]``), shape ``(F,)`` (shared series), or a pair of 1-D arrays.
        Left and right eyes are evaluated independently so one-eye winks are
        not averaged away.
    mar_target, mar_output:
        Mouth Aspect Ratio sequences of shape ``(F,)``.
    gaze:
        ``(target, output)`` pair (or mapping with those keys) of gaze/iris
        direction vectors, shape ``(F, 2)`` or ``(F, 3)``.
    ear_closed_threshold:
        EAR below which an eye counts as closed for blink agreement.
    """
    et = _coerce_ear(ear_target, "ear_target")
    eo = _coerce_ear(ear_output, "ear_output")
    frames = et.shape[0]
    if eo.shape[0] != frames:
        raise ValueError(
            f"ear_output frame count {eo.shape[0]} != ear_target {frames}."
        )
    mt = _coerce_series(mar_target, "mar_target")
    mo = _coerce_series(mar_output, "mar_output")
    if mt.size != frames or mo.size != frames:
        raise ValueError(
            f"MAR lengths ({mt.size}, {mo.size}) must match EAR frames {frames}."
        )
    gt, go = _parse_gaze_pair(gaze, frames)

    closed_thr = float(ear_closed_threshold)

    def _eye_metrics(col: int) -> dict[str, float]:
        t = et[:, col]
        o = eo[:, col]
        diff = np.abs(o - t)
        mae = float(np.mean(diff))
        denom = max(float(np.mean(np.abs(t))), 1e-6)
        closed_t = t < closed_thr
        closed_o = o < closed_thr
        return {
            "mae": mae,
            "rmse": float(np.sqrt(np.mean((o - t) ** 2))),
            "relative_error_pct": float(mae / denom * 100.0),
            "corr": _safe_pearson(t, o),
            "blink_agreement": float(np.mean(closed_t == closed_o)),
        }

    left = _eye_metrics(0)
    right = _eye_metrics(1)
    left_closed_t = et[:, 0] < closed_thr
    right_closed_t = et[:, 1] < closed_thr
    left_closed_o = eo[:, 0] < closed_thr
    right_closed_o = eo[:, 1] < closed_thr
    wink_mask = left_closed_t ^ right_closed_t
    wink_frames = int(np.count_nonzero(wink_mask))
    if wink_frames:
        both_ok = (left_closed_t == left_closed_o) & (
            right_closed_t == right_closed_o
        )
        wink_agreement: float | None = float(np.mean(both_ok[wink_mask]))
    else:
        wink_agreement = None

    mar_diff = np.abs(mo - mt)
    mar_mae = float(np.mean(mar_diff))
    mar_denom = max(float(np.mean(np.abs(mt))), 1e-6)
    closed_mar = mt < 0.04
    open_mar = mt >= 0.08

    def _subset_rel(mask: np.ndarray) -> float | None:
        if not bool(np.any(mask)):
            return None
        den = max(float(np.mean(np.abs(mt[mask]))), 1e-6)
        return float(np.mean(mar_diff[mask]) / den * 100.0)

    norm_t = np.linalg.norm(gt, axis=1)
    norm_o = np.linalg.norm(go, axis=1)
    dots = np.sum(gt * go, axis=1)
    if gt.shape[1] == 2:
        cross_norm = np.abs(gt[:, 0] * go[:, 1] - gt[:, 1] * go[:, 0])
    else:
        cross_norm = np.linalg.norm(np.cross(gt, go), axis=1)
    angles = np.degrees(np.arctan2(cross_norm, dots))
    both_zero = (norm_t <= 1e-12) & (norm_o <= 1e-12)
    one_zero = (norm_t <= 1e-12) ^ (norm_o <= 1e-12)
    angles = np.where(both_zero, 0.0, np.where(one_zero, 90.0, angles))

    return {
        "frames": int(frames),
        "ear_left_mae": left["mae"],
        "ear_left_rmse": left["rmse"],
        "ear_left_relative_error_pct": left["relative_error_pct"],
        "ear_left_corr": left["corr"],
        "ear_left_blink_agreement": left["blink_agreement"],
        "ear_right_mae": right["mae"],
        "ear_right_rmse": right["rmse"],
        "ear_right_relative_error_pct": right["relative_error_pct"],
        "ear_right_corr": right["corr"],
        "ear_right_blink_agreement": right["blink_agreement"],
        "ear_wink_frames": wink_frames,
        "ear_wink_agreement": wink_agreement,
        "mar_mae": mar_mae,
        "mar_rmse": float(np.sqrt(np.mean((mo - mt) ** 2))),
        "mar_relative_error_pct": float(mar_mae / mar_denom * 100.0),
        "mar_corr": _safe_pearson(mt, mo),
        "mar_closed_frames": int(np.count_nonzero(closed_mar)),
        "mar_open_frames": int(np.count_nonzero(open_mar)),
        "mar_closed_relative_error_pct": _subset_rel(closed_mar),
        "mar_open_relative_error_pct": _subset_rel(open_mar),
        "gaze_error_deg": float(np.mean(angles)),
        "gaze_p95_error_deg": float(np.percentile(angles, 95)),
        "gaze_max_error_deg": float(np.max(angles)),
        "gaze_vector_l2": float(np.mean(np.linalg.norm(go - gt, axis=1))),
        "gaze_components": int(gt.shape[1]),
    }


# ---------------------------------------------------------------------------
# 4. Frankenstein cutout audit
# ---------------------------------------------------------------------------


def _oval_mask(face_oval: np.ndarray | Sequence[Sequence[float]], shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(face_oval)
    if arr.shape == shape:
        vals = arr.astype(np.float64)
        if not np.isfinite(vals).all():
            raise ValueError("face_oval mask contains non-finite values.")
        return vals > 0.0
    if arr.ndim == 2 and arr.shape[1] == 2:
        pts = arr.astype(np.float64)
        if pts.shape[0] < 3:
            raise ValueError("face_oval polygon needs at least 3 points.")
        if not np.isfinite(pts).all():
            raise ValueError("face_oval polygon contains non-finite points.")
        canvas = np.zeros(shape, dtype=np.uint8)
        poly = np.rint(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.fillPoly(canvas, [poly], 1)
        return canvas.astype(bool)
    raise ValueError(
        "face_oval must be a 2-D mask matching alpha_mask or an (N, 2) polygon."
    )


def _combine_occlusion(
    occlusion_mask: Any, shape: tuple[int, int]
) -> np.ndarray:
    if occlusion_mask is None:
        return np.zeros(shape, dtype=bool)
    if isinstance(occlusion_mask, Mapping):
        items = list(occlusion_mask.values())
    elif isinstance(occlusion_mask, (list, tuple)):
        items = list(occlusion_mask)
    else:
        items = [occlusion_mask]
    combined = np.zeros(shape, dtype=bool)
    for item in items:
        arr = np.asarray(item)
        if arr.shape != shape:
            raise ValueError(
                f"occlusion_mask shape mismatch: {arr.shape} vs {shape}."
            )
        vals = arr.astype(np.float64)
        if not np.isfinite(vals).all():
            raise ValueError("occlusion_mask contains non-finite values.")
        combined |= vals > 0.0
    return combined


def frankenstein_cutout_audit(
    alpha_mask: np.ndarray,
    face_oval: np.ndarray | Sequence[Sequence[float]],
    occlusion_mask: Any = None,
    *,
    alpha_threshold: float = ALPHA_CUTOUT_THRESHOLD,
) -> dict[str, Any]:
    """Fraction of eligible face-oval pixels with ``alpha < alpha_threshold``.

    ``alpha_mask`` holds composite alpha in ``[0, 1]`` (uint8 ``0..255`` is
    normalized automatically). ``face_oval`` may be a boolean/2-D mask or an
    ``(N, 2)`` polygon rasterized with OpenCV. ``occlusion_mask`` (a mask, a
    sequence of masks, or a mapping of named masks such as eyewear/hand) marks
    real foreground occluders excluded from both numerator and denominator.
    """
    raw = np.asarray(alpha_mask)
    if raw.ndim != 2:
        raise ValueError("alpha_mask must be 2-D.")
    if raw.size == 0:
        raise ValueError("alpha_mask must not be empty.")
    if raw.dtype == np.uint8:
        alpha = raw.astype(np.float64) / 255.0
    elif raw.dtype == np.bool_:
        alpha = raw.astype(np.float64)
    else:
        if not np.issubdtype(raw.dtype, np.number):
            raise ValueError("alpha_mask must be numeric.")
        alpha = raw.astype(np.float64)
        if not np.isfinite(alpha).all():
            raise ValueError("alpha_mask contains non-finite values.")
        if alpha.min() < -1e-6 or alpha.max() > 1.0 + 1e-6:
            raise ValueError("alpha_mask values must lie in [0, 1].")
        alpha = np.clip(alpha, 0.0, 1.0)
    thr = float(alpha_threshold)
    if not np.isfinite(thr) or thr < 0.0 or thr > 1.0:
        raise ValueError("alpha_threshold must lie in [0, 1].")

    shape = (int(alpha.shape[0]), int(alpha.shape[1]))
    oval = _oval_mask(face_oval, shape)
    occ = _combine_occlusion(occlusion_mask, shape)
    eligible = oval & ~occ
    cutout = eligible & (alpha < thr)
    eligible_pixels = int(np.count_nonzero(eligible))
    cutout_pixels = int(np.count_nonzero(cutout))
    return {
        "cutout_ratio": (
            float(cutout_pixels / eligible_pixels) if eligible_pixels else 0.0
        ),
        "cutout_pixels": cutout_pixels,
        "eligible_pixels": eligible_pixels,
        "oval_pixels": int(np.count_nonzero(oval)),
        "occluded_oval_pixels": int(np.count_nonzero(oval & occ)),
        "occlusion_pixels": int(np.count_nonzero(occ)),
        "alpha_threshold": thr,
        "image_shape": [shape[0], shape[1]],
    }


# ---------------------------------------------------------------------------
# 5. Yaw-binned ArcFace cosine
# ---------------------------------------------------------------------------


def _unit_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, mat / safe, 0.0)


def _validate_embedding_matrix(
    raw: np.ndarray, name: str
) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D embedding matrix.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _cosine_values(
    output_emb: np.ndarray, reference_emb: np.ndarray
) -> np.ndarray:
    dots = np.sum(_unit_rows(output_emb) * _unit_rows(reference_emb), axis=1)
    return np.clip(dots, -1.0, 1.0)


def _yaw_bin_stats(
    indices: np.ndarray,
    cos_src: np.ndarray,
    cos_tgt: np.ndarray | None,
    cos_delta: np.ndarray | None,
) -> dict[str, Any]:
    count = int(indices.size)
    out: dict[str, Any] = {
        "count": count,
        "cos_src_mean": None,
        "cos_src_median": None,
        "cos_src_p10": None,
        "cos_src_min": None,
        "cos_src_max": None,
        "cos_tgt_mean": None,
        "cos_tgt_median": None,
        "cos_delta_mean": None,
        "cos_delta_median": None,
    }
    if count == 0:
        return out
    src = cos_src[indices]
    out["cos_src_mean"] = float(np.mean(src))
    out["cos_src_median"] = float(np.median(src))
    out["cos_src_p10"] = float(np.percentile(src, 10))
    out["cos_src_min"] = float(np.min(src))
    out["cos_src_max"] = float(np.max(src))
    if cos_tgt is not None and cos_delta is not None:
        tgt = cos_tgt[indices]
        delta = cos_delta[indices]
        out["cos_tgt_mean"] = float(np.mean(tgt))
        out["cos_tgt_median"] = float(np.median(tgt))
        out["cos_delta_mean"] = float(np.mean(delta))
        out["cos_delta_median"] = float(np.median(delta))
    return out


def yaw_binned_arcface_cosine(
    frames: Sequence[Any] | np.ndarray,
    donor_embedding: np.ndarray,
    yaws: Sequence[float] | np.ndarray,
    embed_fn: Callable[[Any], np.ndarray] | None = None,
    *,
    target_embeddings: np.ndarray | Sequence[Sequence[float]] | None = None,
    target_embed_fn: Callable[[Any], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Bin source-identity cosine by ``|yaw|`` into the three plan bands.

    Bins are ``[0,15]``, ``(15,30]`` and ``(30,50]`` degrees (inclusive
    boundaries as written); frames with ``|yaw| > 50`` are counted as
    out-of-range and excluded from bin statistics. ``embed_fn(frame)`` is the
    injected embedder (e.g. an ArcFace adapter); when omitted, ``frames`` must
    be a 2-D array of precomputed embeddings. Target embeddings are optional
    via ``target_embeddings`` or ``target_embed_fn`` and add ``cos_tgt`` and
    ``cos_src - cos_tgt`` statistics.
    """
    if not hasattr(frames, "__len__"):
        raise ValueError("frames must be a sized sequence.")
    n_frames = len(frames)
    if n_frames == 0:
        raise ValueError("frames must contain at least one frame.")
    yaw_arr = np.asarray(yaws, dtype=np.float64)
    if yaw_arr.ndim != 1 or yaw_arr.size != n_frames:
        raise ValueError(
            f"yaws must be 1-D with length {n_frames}; got shape {yaw_arr.shape}."
        )
    if not np.isfinite(yaw_arr).all():
        raise ValueError("yaws contains non-finite values.")

    if embed_fn is None:
        try:
            raw_out = np.asarray(frames, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "embed_fn is required unless frames is a 2-D embedding array."
            ) from exc
        if raw_out.ndim != 2:
            raise ValueError(
                "embed_fn is required unless frames is a 2-D embedding array."
            )
        out_emb = _validate_embedding_matrix(raw_out, "frames")
    else:
        if not callable(embed_fn):
            raise ValueError("embed_fn must be callable.")
        rows: list[np.ndarray] = []
        for idx in range(n_frames):
            vec = np.asarray(embed_fn(frames[idx]), dtype=np.float64)
            if vec.ndim != 1 or vec.size == 0:
                raise ValueError(
                    f"embed_fn returned shape {vec.shape} at frame {idx}; "
                    "expected a non-empty 1-D vector."
                )
            if not np.isfinite(vec).all():
                raise ValueError(f"embed_fn returned non-finite values at frame {idx}.")
            rows.append(vec)
        if len({row.size for row in rows}) != 1:
            raise ValueError("embed_fn returned inconsistent embedding dimensions.")
        out_emb = _validate_embedding_matrix(np.vstack(rows), "output embeddings")

    dim = out_emb.shape[1]
    donor = np.asarray(donor_embedding, dtype=np.float64)
    if donor.ndim != 1 or donor.size != dim:
        raise ValueError(
            f"donor_embedding must be 1-D of length {dim}; got shape {donor.shape}."
        )
    if not np.isfinite(donor).all():
        raise ValueError("donor_embedding contains non-finite values.")
    donor_unit = donor / (
        np.linalg.norm(donor) if np.linalg.norm(donor) > 1e-12 else 1.0
    )
    if np.linalg.norm(donor) <= 1e-12:
        donor_unit = np.zeros_like(donor)

    cos_src = np.clip(_unit_rows(out_emb) @ donor_unit, -1.0, 1.0)

    cos_tgt: np.ndarray | None = None
    cos_delta: np.ndarray | None = None
    if target_embeddings is not None and target_embed_fn is not None:
        raise ValueError(
            "Pass either target_embeddings or target_embed_fn, not both."
        )
    if target_embeddings is not None:
        tgt_raw = np.asarray(target_embeddings, dtype=np.float64)
        if tgt_raw.ndim != 2 or tgt_raw.shape != (n_frames, dim):
            raise ValueError(
                "target_embeddings must have shape "
                f"({n_frames}, {dim}); got {tgt_raw.shape}."
            )
        if not np.isfinite(tgt_raw).all():
            raise ValueError("target_embeddings contains non-finite values.")
        tgt_emb = tgt_raw
        cos_tgt = _cosine_values(out_emb, tgt_emb)
        cos_delta = cos_src - cos_tgt
    elif target_embed_fn is not None:
        if not callable(target_embed_fn):
            raise ValueError("target_embed_fn must be callable.")
        tgt_rows: list[np.ndarray] = []
        for idx in range(n_frames):
            vec = np.asarray(target_embed_fn(frames[idx]), dtype=np.float64)
            if vec.ndim != 1 or vec.size != dim:
                raise ValueError(
                    f"target_embed_fn returned shape {vec.shape} at frame {idx}; "
                    f"expected ({dim},)."
                )
            if not np.isfinite(vec).all():
                raise ValueError(
                    f"target_embed_fn returned non-finite values at frame {idx}."
                )
            tgt_rows.append(vec)
        tgt_emb = np.vstack(tgt_rows)
        cos_tgt = _cosine_values(out_emb, tgt_emb)
        cos_delta = cos_src - cos_tgt

    abs_yaw = np.abs(yaw_arr)
    bins: dict[str, dict[str, Any]] = {}
    in_range = np.zeros(n_frames, dtype=bool)
    for label, low, high, low_inc, high_inc in YAW_BIN_SPECS:
        if low_inc:
            lo_ok = abs_yaw >= low
        else:
            lo_ok = abs_yaw > low
        if high_inc:
            hi_ok = abs_yaw <= high
        else:
            hi_ok = abs_yaw < high
        sel = np.flatnonzero(lo_ok & hi_ok)
        in_range |= lo_ok & hi_ok
        entry = _yaw_bin_stats(sel, cos_src, cos_tgt, cos_delta)
        entry["label"] = label
        entry["low_deg"] = float(low)
        entry["high_deg"] = float(high)
        entry["low_inclusive"] = bool(low_inc)
        entry["high_inclusive"] = bool(high_inc)
        bins[label] = entry

    overall = _yaw_bin_stats(
        np.flatnonzero(in_range), cos_src, cos_tgt, cos_delta
    )
    overall["out_of_range_frames"] = int(np.count_nonzero(~in_range))
    return {
        "bin_labels": list(YAW_BIN_LABELS),
        "bin_edges_deg": [0.0, 15.0, 30.0, 50.0],
        "bins": bins,
        "overall": overall,
        "frames_total": int(n_frames),
        "out_of_range_frames": int(np.count_nonzero(~in_range)),
        "has_target": bool(cos_tgt is not None),
        "embedding_dim": int(dim),
    }


# ---------------------------------------------------------------------------
# 6. Frame-sync telemetry aggregation & temporal flicker
# ---------------------------------------------------------------------------


def jitter_hf(points_seq: np.ndarray) -> float:
    """High-frequency landmark jitter (px): std of the temporal 2nd difference.

    Matches ``imageguard.evaluation.realtime_swap.jitter_hf``: for
    ``points_seq`` shape ``(F, N, 2)`` with ``F >= 3``, computes
    ``d2[t] = x[t+1] - 2*x[t] + x[t-1]`` (cancels constant velocity and
    acceleration) then returns the mean over points/axes of ``std(d2)``.
    """
    arr = np.asarray(points_seq, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] < 3 or arr.shape[-1] != 2:
        raise ValueError(
            "points_seq must have shape (F, N, 2) with F >= 3; "
            f"got {arr.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("points_seq contains non-finite values.")
    d2 = arr[2:] - 2.0 * arr[1:-1] + arr[:-2]
    return float(np.mean(np.std(d2, axis=0)))


def temporal_flicker_hf(points_seq: np.ndarray) -> float:
    """Alias for :func:`jitter_hf` used in telemetry reports."""
    return jitter_hf(points_seq)


def _coerce_float_series(
    values: Any, name: str, expected: int | None = None
) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D; got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must contain at least one frame.")
    if expected is not None and arr.size != expected:
        raise ValueError(
            f"{name} length {arr.size} does not match expected {expected}."
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _coerce_index_series(
    values: Any, name: str, expected: int
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.size != expected:
        raise ValueError(
            f"{name} must be 1-D with length {expected}; got shape {arr.shape}."
        )
    try:
        as_float = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric.") from exc
    if not np.isfinite(as_float).all():
        raise ValueError(f"{name} contains non-finite values.")
    if not np.allclose(as_float, np.rint(as_float), rtol=0.0, atol=1e-9):
        raise ValueError(f"{name} must contain integer frame indices.")
    out = np.rint(as_float).astype(np.int64)
    if bool(np.any(out < 0)):
        raise ValueError(f"{name} must contain non-negative frame indices.")
    return out


def frame_sync_telemetry(
    present_ms: Sequence[float] | np.ndarray,
    capture_ms: Sequence[float] | np.ndarray,
    texture_frame_index: Sequence[int] | np.ndarray | None = None,
    *,
    frame_index: Sequence[int] | np.ndarray | None = None,
    texture_age_ms: Sequence[float] | np.ndarray | None = None,
    texture_capture_ms: Sequence[float] | np.ndarray | None = None,
    vram_mib: float | Sequence[float] | np.ndarray | None = None,
    landmarks_seq: np.ndarray | None = None,
    frame_period_ms: float | None = None,
) -> dict[str, Any]:
    """Aggregate end-to-end frame-sync telemetry for presented frames.

    Parameters
    ----------
    present_ms, capture_ms:
        Per-presented-frame timestamps (ms) of presentation and of capture of
        that same camera frame.
    texture_frame_index:
        Camera frame index whose texture was pasted at each presentation.
        Defaults to ``frame_index`` (same-frame texture, ``seq_gap = 0``).
    frame_index:
        Camera frame index of each presented frame; defaults to ``0..F-1``.
    texture_age_ms:
        Direct texture ages ``present - texture_capture`` if already measured.
    texture_capture_ms:
        Capture timestamp of the pasted texture if not resolvable through
        ``capture_ms`` by ``texture_frame_index``.
    vram_mib:
        Scalar or per-frame VRAM usage (MiB); ``vram_peak_mib`` is its max.
    landmarks_seq:
        Optional landmark sequence ``(F, N, 2)`` for ``temporal_flicker_hf``
        (same formula as ``jitter_hf``).
    frame_period_ms:
        Fallback frame period (ms) when a texture frame index predates the
        supplied capture window.
    """
    present = _coerce_float_series(present_ms, "present_ms")
    frames = int(present.size)
    capture = _coerce_float_series(capture_ms, "capture_ms", expected=frames)
    idx = (
        np.arange(frames, dtype=np.int64)
        if frame_index is None
        else _coerce_index_series(frame_index, "frame_index", frames)
    )
    tex_idx = (
        idx.copy()
        if texture_frame_index is None
        else _coerce_index_series(
            texture_frame_index, "texture_frame_index", frames
        )
    )
    period = None
    if frame_period_ms is not None:
        period_f = float(frame_period_ms)
        if not np.isfinite(period_f) or period_f <= 0.0:
            raise ValueError("frame_period_ms must be finite and > 0.")
        period = period_f

    seq_gap = idx - tex_idx
    capture_to_present = present - capture

    if texture_age_ms is not None:
        age = _coerce_float_series(
            texture_age_ms, "texture_age_ms", expected=frames
        )
    elif texture_capture_ms is not None:
        tex_capture = _coerce_float_series(
            texture_capture_ms, "texture_capture_ms", expected=frames
        )
        age = present - tex_capture
    else:
        capture_by_index = {
            int(frame_idx): float(ts)
            for frame_idx, ts in zip(idx.tolist(), capture.tolist())
        }
        ages = np.empty(frames, dtype=np.float64)
        for pos in range(frames):
            target_idx = int(tex_idx[pos])
            if target_idx in capture_by_index:
                ages[pos] = float(present[pos] - capture_by_index[target_idx])
            elif period is not None:
                ages[pos] = float(seq_gap[pos] * period)
            else:
                raise ValueError(
                    "Cannot resolve capture time for texture_frame_index "
                    f"{target_idx} at presented frame {pos}; pass "
                    "texture_capture_ms, texture_age_ms, or frame_period_ms."
                )
        age = ages

    unique_textures = int(np.unique(tex_idx).size)
    if frames >= 2:
        span_ms = float(present[-1] - present[0])
        step_ms = float(np.median(np.diff(present)))
        if span_ms > 0.0 and step_ms > 0.0:
            # Observation window spans first presentation through one final
            # frame period after the last presentation.
            observation_s = (span_ms + step_ms) / 1000.0
        else:
            observation_s = 0.0
    else:
        observation_s = 0.0
    fps_unique = (
        float(unique_textures / observation_s) if observation_s > 0.0 else 0.0
    )
    fps_presented = (
        float(frames / observation_s) if observation_s > 0.0 else 0.0
    )

    if vram_mib is None:
        vram_peak: float | None = None
    else:
        vram_arr = np.asarray(vram_mib, dtype=np.float64)
        if vram_arr.size == 0 or not np.isfinite(vram_arr).all():
            raise ValueError("vram_mib must be finite and non-empty.")
        if bool(np.any(vram_arr < 0.0)):
            raise ValueError("vram_mib must be non-negative.")
        vram_peak = float(np.max(vram_arr))

    if landmarks_seq is None:
        flicker: float | None = None
    else:
        lm = np.asarray(landmarks_seq, dtype=np.float64)
        if lm.ndim != 3 or lm.shape[0] != frames or lm.shape[-1] != 2:
            raise ValueError(
                "landmarks_seq must have shape (frames, N, 2) matching "
                f"present_ms ({frames} frames); got {lm.shape}."
            )
        flicker = jitter_hf(lm)

    return {
        "frames": frames,
        "fps_unique_pasted": fps_unique,
        "fps_presented": fps_presented,
        "unique_textures": unique_textures,
        "capture_to_present_p50_ms": float(np.percentile(capture_to_present, 50)),
        "capture_to_present_p95_ms": float(np.percentile(capture_to_present, 95)),
        "capture_to_present_max_ms": float(np.max(capture_to_present)),
        "texture_age_p50_ms": float(np.percentile(age, 50)),
        "texture_age_p95_ms": float(np.percentile(age, 95)),
        "texture_age_max_ms": float(np.max(age)),
        "seq_gap_p50": float(np.percentile(seq_gap, 50)),
        "seq_gap_p95": float(np.percentile(seq_gap, 95)),
        "seq_gap_mean": float(np.mean(seq_gap)),
        "seq_gap_max": int(np.max(seq_gap)),
        "vram_peak_mib": vram_peak,
        "temporal_flicker_hf": flicker,
        "jitter_hf": flicker,
    }
