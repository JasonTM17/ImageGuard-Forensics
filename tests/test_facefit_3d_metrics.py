"""Deterministic synthetic tests for the Qt-free 3D face-fit metrics."""

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from imageguard.evaluation.facefit_3d_metrics import (
    CANONICAL_LANDMARK_COUNT,
    ZONE_INDICES,
    ZONE_ORDER,
    anatomical_zone_nme,
    frame_sync_telemetry,
    frankenstein_cutout_audit,
    jacobian_determinant,
    jacobian_fold_audit,
    jacobian_fold_count,
    jacobian_fold_mask,
    jitter_hf,
    organ_sync_metrics,
    temporal_flicker_hf,
    yaw_binned_arcface_cosine,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _canonical_landmarks(cx: float = 160.0, cy: float = 170.0, iod: float = 64.0) -> np.ndarray:
    """Build a deterministic canonical 80-point layout with the given IOD."""
    pts = np.zeros((CANONICAL_LANDMARK_COUNT, 2), dtype=np.float64)
    u = iod / 64.0
    half = iod / 2.0
    eye_y = cy - 0.28 * iod

    # 0..16 jawline_17 (U-shaped arc from left temple to chin to right temple).
    s = np.linspace(-1.0, 1.0, 17)
    pts[0:17, 0] = cx + (68.0 * u) * s
    pts[0:17, 1] = (cy + 92.0 * u) - (102.0 * u) * (s * s)

    # 17..26 brows_10 (5 points per brow above each eye).
    brow_dx = np.array([-20.5, -10.0, 0.0, 10.0, 20.5]) * u
    brow_dy = np.array([2.0, -2.0, -3.0, -2.0, 1.0]) * u
    pts[17:22, 0] = (cx - half) + brow_dx
    pts[17:22, 1] = (eye_y - 22.0 * u) + brow_dy
    pts[22:27, 0] = (cx + half) + brow_dx
    pts[22:27, 1] = (eye_y - 22.0 * u) + brow_dy

    # 27..35 nose_bridge_tip (9 points).
    nose_offsets = (
        (0.0, -22.0), (0.0, -14.0), (0.0, -5.0), (-2.0, 4.0), (0.0, 14.0),
        (-10.0, 11.0), (-12.0, 4.0), (10.0, 11.0), (12.0, 4.0),
    )
    pts[27:36] = np.array(nose_offsets, dtype=np.float64) * u + (cx, cy)

    # 36..47 iBUG eye contours (6 points per eye) + 76..79 lid midpoints.
    eye_offsets = np.array(
        [(-14.0, 0.0), (-7.0, -5.0), (0.0, -6.0), (7.0, -5.0), (14.0, 0.0), (0.0, 4.0)],
        dtype=np.float64,
    ) * u
    pts[36:42] = eye_offsets + (cx - half, eye_y)
    pts[42:48] = eye_offsets + (cx + half, eye_y)
    pts[76] = (cx - half, eye_y - 7.5 * u)
    pts[77] = (cx - half, eye_y + 5.5 * u)
    pts[78] = (cx + half, eye_y - 7.5 * u)
    pts[79] = (cx + half, eye_y + 5.5 * u)

    # 48..59 outer lips (12) + 60..67 inner lips (8).
    mouth_cy = cy + 42.0 * u
    th_out = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    pts[48:60, 0] = cx + 28.0 * u * np.cos(th_out)
    pts[48:60, 1] = mouth_cy + 12.0 * u * np.sin(th_out)
    th_in = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    pts[60:68, 0] = cx + 20.0 * u * np.cos(th_in)
    pts[60:68, 1] = mouth_cy + 5.5 * u * np.sin(th_in)

    # 68..75 forehead arch.
    fs = np.linspace(-1.0, 1.0, 8)
    pts[68:76, 0] = cx + (58.0 * u) * fs
    pts[68:76, 1] = (cy - 78.0 * u) - (14.0 * u) * (1.0 - fs * fs)
    return pts


def _apply_zone_offsets(base: np.ndarray, zone_px: dict[str, float]) -> np.ndarray:
    """Offset every point of each zone by an exact per-point pixel magnitude."""
    out = base.copy()
    for zone, px in zone_px.items():
        idx = np.asarray(ZONE_INDICES[zone], dtype=np.int64)
        angles = np.arange(idx.size, dtype=np.float64) * 2.399963229728653 + 0.37
        out[idx, 0] += px * np.cos(angles)
        out[idx, 1] += px * np.sin(angles)
    return out


def _constant_ear(frames: int, value: float = 0.30) -> np.ndarray:
    return np.full((frames, 2), value, dtype=np.float64)


def _assert_jsonable(result: dict) -> None:
    json.dumps(result, allow_nan=False)


# ---------------------------------------------------------------------------
# 1. Jacobian folding audit
# ---------------------------------------------------------------------------


def test_jacobian_identity_and_forward_inverse_affine_are_exact() -> None:
    h, w = 7, 9
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    det = jacobian_determinant(xx, yy)
    assert det.shape == (h, w)
    assert np.allclose(det, 1.0, rtol=0.0, atol=1e-12)
    assert jacobian_fold_count(xx, yy) == 0
    audit = jacobian_fold_audit(xx, yy)
    assert audit["visible_pixels"] == h * w
    assert audit["folded_pixels"] == 0
    assert audit["folded_fraction"] == 0.0
    assert audit["min_det_j"] == pytest.approx(1.0)
    assert audit["max_det_j"] == pytest.approx(1.0)
    assert audit["nonfinite_pixels"] == 0
    assert audit["grid_shape"] == [h, w]

    mat = np.array([[2.0, 0.1], [-0.2, 0.5]])
    expected_det = float(2.0 * 0.5 - 0.1 * (-0.2))  # 1.02
    tx, ty = 5.0, -3.0
    fwd_x = mat[0, 0] * xx + mat[0, 1] * yy + tx
    fwd_y = mat[1, 0] * xx + mat[1, 1] * yy + ty
    assert np.allclose(jacobian_determinant(fwd_x, fwd_y), expected_det)
    assert jacobian_fold_count(fwd_x, fwd_y) == 0

    inv = np.linalg.inv(mat)
    inv_x = inv[0, 0] * (xx - tx) + inv[0, 1] * (yy - ty)
    inv_y = inv[1, 0] * (xx - tx) + inv[1, 1] * (yy - ty)
    inv_audit = jacobian_fold_audit(inv_x, inv_y)
    assert inv_audit["folded_pixels"] == 0
    assert inv_audit["min_det_j"] == pytest.approx(1.0 / expected_det)
    assert inv_audit["max_det_j"] == pytest.approx(1.0 / expected_det)


def test_jacobian_mirror_and_degenerate_maps_count_det_le_zero() -> None:
    h, w = 5, 6
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mirror_x = (w - 1) - xx
    assert np.allclose(jacobian_determinant(mirror_x, yy), -1.0)
    audit = jacobian_fold_audit(mirror_x, yy)
    assert audit["folded_pixels"] == h * w
    assert audit["folded_fraction"] == 1.0
    assert audit["min_det_j"] == pytest.approx(-1.0)
    assert audit["max_det_j"] == pytest.approx(-1.0)
    assert bool(jacobian_fold_mask(mirror_x, yy).all())

    flat_x = np.full((h, w), 3.0)
    flat_y = np.full((h, w), 4.0)
    assert jacobian_fold_count(flat_x, flat_y) == h * w
    assert np.all(jacobian_determinant(flat_x, flat_y) == 0.0)


def test_jacobian_fold_count_matches_explicit_determinant_and_mask() -> None:
    h, w = 4, 12
    profile = np.array([0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    map_x = np.tile(profile, (h, 1))
    map_y = np.tile(np.arange(h, dtype=np.float64)[:, None], (1, w))
    det = jacobian_determinant(map_x, map_y)
    gradient = np.gradient(profile)
    assert np.allclose(det, np.tile(gradient, (h, 1)))

    mask = np.zeros((h, w), dtype=np.float64)
    mask[1:3, 2:9] = 0.9
    expected_mask = (mask > 0.05) & (det <= 0.0)
    assert np.array_equal(jacobian_fold_mask(map_x, map_y, mask), expected_mask)
    assert jacobian_fold_count(map_x, map_y, mask) == int(np.count_nonzero(expected_mask))
    assert 0 < jacobian_fold_count(map_x, map_y, mask) < int(np.count_nonzero(mask))
    audit = jacobian_fold_audit(map_x, map_y, mask)
    assert audit["folded_pixels"] == int(np.count_nonzero(expected_mask))
    assert audit["visible_pixels"] == int(np.count_nonzero(mask))
    assert audit["folded_fraction"] == pytest.approx(
        audit["folded_pixels"] / audit["visible_pixels"]
    )
    assert audit["min_det_j"] == pytest.approx(float(det[mask > 0.05].min()))
    assert audit["max_det_j"] == pytest.approx(float(det[mask > 0.05].max()))


def test_jacobian_visibility_threshold_nonfinite_and_empty_regions() -> None:
    h, w = 6, 6
    zero_x = np.zeros((h, w))
    zero_y = np.zeros((h, w))

    mask = np.zeros((h, w))
    mask[0, 0] = 0.05  # strictly greater than 0.05 is required -> excluded
    mask[0, 1] = 0.0500001
    assert jacobian_fold_count(zero_x, zero_y, mask) == 1
    assert jacobian_fold_audit(zero_x, zero_y, mask)["visible_pixels"] == 1
    assert jacobian_fold_count(zero_x, zero_y, mask, visibility_threshold=0.04) == 2

    bool_mask = np.zeros((h, w), dtype=bool)
    bool_mask[2:4, 2:5] = True
    assert jacobian_fold_count(zero_x, zero_y, bool_mask) == 6
    assert jacobian_fold_count(zero_x, zero_y, np.zeros((h, w))) == 0
    empty_audit = jacobian_fold_audit(zero_x, zero_y, np.zeros((h, w)))
    assert empty_audit["visible_pixels"] == 0
    assert empty_audit["folded_fraction"] == 0.0
    assert empty_audit["min_det_j"] is None
    assert empty_audit["max_det_j"] is None

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    bad_x = xx.copy()
    bad_x[2, 3] = np.nan
    audit = jacobian_fold_audit(bad_x, yy)
    assert audit["nonfinite_pixels"] > 0
    assert audit["folded_pixels"] == 0  # finite pixels have det J == 1 > 0
    assert audit["visible_pixels"] + audit["nonfinite_pixels"] == h * w
    assert audit["min_det_j"] == pytest.approx(1.0)
    bad_mask = np.ones((h, w))
    bad_mask[1, 1] = np.nan
    nan_mask_audit = jacobian_fold_audit(xx, yy, bad_mask)
    assert nan_mask_audit["visible_pixels"] == h * w - 1
    assert not bool(jacobian_fold_mask(xx, yy, bad_mask)[1, 1])


def test_jacobian_validation_errors() -> None:
    a = np.zeros((3, 3))
    with pytest.raises(ValueError):
        jacobian_determinant(np.zeros(3), a)
    with pytest.raises(ValueError):
        jacobian_determinant(np.zeros((3, 4)), a)
    with pytest.raises(ValueError):
        jacobian_determinant(np.zeros((1, 4)), np.zeros((1, 4)))
    with pytest.raises(ValueError):
        jacobian_fold_count(a, a, np.zeros((2, 2)))
    with pytest.raises(ValueError):
        jacobian_fold_audit(a, a, np.zeros((4, 3)))


# ---------------------------------------------------------------------------
# 2. Anatomical-zone NME
# ---------------------------------------------------------------------------


def test_anatomical_zone_nme_perfect_and_zone_coverage() -> None:
    base = _canonical_landmarks()
    assert base.shape == (80, 2)
    res = anatomical_zone_nme(base, base.copy(), iod=64.0)
    assert res["iod"] == 64.0
    assert res["zone_order"] == list(ZONE_ORDER)
    assert set(res["zones"]) == set(ZONE_ORDER)
    expected_counts = {
        "jawline_17": 17,
        "forehead_arch": 8,
        "brows_10": 10,
        "eyes_16": 16,
        "nose_bridge_tip": 9,
        "lips_outer_inner": 20,
    }
    for zone, count in expected_counts.items():
        assert res["zones"][zone]["count"] == count
        assert res["zones"][zone]["nme"] == 0.0
        assert res["zones"][zone]["mean_px"] == 0.0
        assert res["zones"][zone]["p95_px"] == 0.0
        assert res["zones"][zone]["max_px"] == 0.0
    assert res["overall_nme"] == 0.0
    assert res["overall_p95_px"] == 0.0
    assert res["overall_max_px"] == 0.0
    _assert_jsonable(res)


def test_anatomical_zone_nme_constant_zone_offsets_and_iod_scaling() -> None:
    base = _canonical_landmarks()
    zone_px = {
        "jawline_17": 9.4,
        "forehead_arch": 7.9,
        "brows_10": 4.5,
        "eyes_16": 2.67,
        "nose_bridge_tip": 3.2,
        "lips_outer_inner": 3.0,
    }
    iod = 64.0
    output = _apply_zone_offsets(base, zone_px)
    res = anatomical_zone_nme(base, output, iod)
    for zone, px in zone_px.items():
        entry = res["zones"][zone]
        assert entry["nme"] == pytest.approx(px / iod, rel=0, abs=1e-12)
        assert entry["mean_px"] == pytest.approx(px, rel=0, abs=1e-12)
        assert entry["p95_px"] == pytest.approx(px, rel=0, abs=1e-12)
        assert entry["max_px"] == pytest.approx(px, rel=0, abs=1e-12)
    total = sum(zone_px[z] * len(ZONE_INDICES[z]) for z in ZONE_ORDER)
    mean_px = total / CANONICAL_LANDMARK_COUNT
    assert res["overall_mean_px"] == pytest.approx(mean_px, rel=0, abs=1e-12)
    assert res["overall_nme"] == pytest.approx(mean_px / iod, rel=0, abs=1e-12)
    assert res["overall_p95_px"] == pytest.approx(max(zone_px.values()), rel=0, abs=1e-12)
    assert res["overall_max_px"] == pytest.approx(9.4, rel=0, abs=1e-12)

    res_double = anatomical_zone_nme(base, output, 2.0 * iod)
    assert res_double["zones"]["jawline_17"]["mean_px"] == pytest.approx(9.4)
    assert res_double["zones"]["jawline_17"]["nme"] == pytest.approx(9.4 / (2.0 * iod))
    assert res_double["overall_nme"] == pytest.approx(res["overall_nme"] / 2.0)


def test_anatomical_zone_nme_custom_layout_and_errors() -> None:
    base = _canonical_landmarks()
    custom = {zone: (0, 1) for zone in ZONE_ORDER}
    shifted = base.copy()
    shifted[0] += (3.0, 4.0)
    shifted[1] += (0.0, 6.0)
    res = anatomical_zone_nme(base[:4], shifted[:4], iod=10.0, zone_indices=custom)
    for zone in ZONE_ORDER:
        assert res["zones"][zone]["count"] == 2
        assert res["zones"][zone]["nme"] == pytest.approx((5.0 + 6.0) / 2.0 / 10.0)

    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base, iod=0.0)
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base, iod=-64.0)
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base, iod=float("nan"))
    with pytest.raises(ValueError):
        anatomical_zone_nme(base[:68], base[:68], iod=64.0)
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base[:-1], iod=64.0)
    with pytest.raises(ValueError):
        anatomical_zone_nme(base[:, :1], base[:, :1], iod=64.0)
    bad = base.copy()
    bad[3, 0] = np.nan
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, bad, iod=64.0)
    incomplete = {k: v for k, v in ZONE_INDICES.items() if k != "brows_10"}
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base, iod=64.0, zone_indices=incomplete)
    bad_idx = dict(ZONE_INDICES)
    bad_idx["brows_10"] = (200,)
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base, iod=64.0, zone_indices=bad_idx)
    dup_idx = dict(ZONE_INDICES)
    dup_idx["brows_10"] = (1, 1)
    with pytest.raises(ValueError):
        anatomical_zone_nme(base, base, iod=64.0, zone_indices=dup_idx)


# ---------------------------------------------------------------------------
# 3. Organ sync metrics
# ---------------------------------------------------------------------------


def _perfect_organ_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = 16
    t = np.arange(frames, dtype=np.float64)
    ear = np.column_stack(
        [0.25 + 0.08 * np.sin(t * 0.5), 0.25 + 0.08 * np.cos(t * 0.4)]
    )
    ear[4:7, 0] = 0.05  # left wink
    ear[9:11, 1] = 0.06  # right wink
    mar = np.linspace(0.02, 0.30, frames)
    mar[::3] = 0.03
    gaze = np.column_stack([np.sin(t * 0.4), np.cos(t * 0.3)])
    return ear, ear.copy(), mar, mar.copy(), gaze


def test_organ_sync_perfect_sequence() -> None:
    ear_t, ear_o, mar_t, mar_o, gaze_t = _perfect_organ_inputs()
    res = organ_sync_metrics(ear_t, ear_o, mar_t, mar_o, (gaze_t, gaze_t.copy()))
    assert res["frames"] == 16
    for key in (
        "ear_left_mae",
        "ear_right_mae",
        "ear_left_rmse",
        "ear_right_rmse",
        "ear_left_relative_error_pct",
        "ear_right_relative_error_pct",
        "mar_mae",
        "mar_rmse",
        "mar_relative_error_pct",
        "gaze_error_deg",
        "gaze_p95_error_deg",
        "gaze_max_error_deg",
        "gaze_vector_l2",
    ):
        assert res[key] == pytest.approx(0.0, abs=1e-12), key
    assert res["ear_left_corr"] == pytest.approx(1.0)
    assert res["ear_right_corr"] == pytest.approx(1.0)
    assert res["mar_corr"] == pytest.approx(1.0)
    assert res["ear_left_blink_agreement"] == pytest.approx(1.0)
    assert res["ear_right_blink_agreement"] == pytest.approx(1.0)
    assert res["ear_wink_frames"] == 5
    assert res["ear_wink_agreement"] == pytest.approx(1.0)
    assert res["mar_closed_frames"] >= 1
    assert res["mar_open_frames"] >= 1
    assert res["gaze_components"] == 2
    _assert_jsonable(res)


def test_organ_sync_independent_ear_left_right_wink() -> None:
    frames = 20
    ear_t = _constant_ear(frames)
    ear_t[5:8, 0] = 0.05  # left closed only
    ear_t[12:15, 1] = 0.05  # right closed only
    ear_o = ear_t.copy()
    ear_o[5:8, 0] = 0.30  # output misses left wink, reproduces right wink
    mar_t = np.full(frames, 0.05)
    gaze = np.ones((frames, 2))
    res = organ_sync_metrics(ear_t, ear_o, mar_t, mar_t.copy(), (gaze, gaze.copy()))
    assert res["ear_left_mae"] == pytest.approx(3 * 0.25 / frames)
    assert res["ear_right_mae"] == pytest.approx(0.0)
    assert res["ear_left_blink_agreement"] == pytest.approx(17 / 20)
    assert res["ear_right_blink_agreement"] == pytest.approx(1.0)
    assert res["ear_wink_frames"] == 6
    assert res["ear_wink_agreement"] == pytest.approx(0.5)
    mean_abs_left = (17 * 0.30 + 3 * 0.05) / frames
    assert res["ear_left_relative_error_pct"] == pytest.approx(
        (3 * 0.25 / frames) / mean_abs_left * 100.0
    )
    assert res["ear_right_corr"] == pytest.approx(1.0)
    assert res["ear_left_corr"] < 1.0


def test_organ_sync_mar_manual_relative_error_and_temporal_correlation() -> None:
    ear = _constant_ear(2)
    mar_t = np.array([0.10, 0.20])
    mar_o = np.array([0.12, 0.22])
    gaze = np.array([[1.0, 0.0], [1.0, 0.0]])
    res = organ_sync_metrics(ear, ear.copy(), mar_t, mar_o, (gaze, gaze.copy()))
    assert res["mar_mae"] == pytest.approx(0.02)
    assert res["mar_rmse"] == pytest.approx(0.02)
    assert res["mar_relative_error_pct"] == pytest.approx(0.02 / 0.15 * 100.0)
    assert res["mar_corr"] == pytest.approx(1.0)

    frames = 10
    ear10 = _constant_ear(frames)
    seq = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1])
    shifted = np.concatenate([[seq[0]], seq[:-1]])
    res_lag = organ_sync_metrics(
        ear10, ear10.copy(), seq, shifted, (np.ones((frames, 2)), np.ones((frames, 2)))
    )
    expected_corr = float(np.corrcoef(seq, shifted)[0, 1])
    assert res_lag["mar_corr"] == pytest.approx(expected_corr)
    assert 0.5 < res_lag["mar_corr"] < 1.0
    assert res_lag["mar_mae"] > 0.0


def test_organ_sync_correlation_constant_and_single_frame_edges() -> None:
    ear = _constant_ear(4)
    mar_const = np.full(4, 0.10)
    gaze = np.ones((4, 2))
    same = organ_sync_metrics(ear, ear.copy(), mar_const, mar_const.copy(), (gaze, gaze.copy()))
    assert same["mar_corr"] == pytest.approx(1.0)
    diff_const = np.full(4, 0.20)
    res = organ_sync_metrics(ear, ear.copy(), mar_const, diff_const, (gaze, gaze.copy()))
    assert res["mar_corr"] == 0.0
    varying = np.array([0.10, 0.20, 0.15, 0.05])
    res = organ_sync_metrics(ear, ear.copy(), mar_const, varying, (gaze, gaze.copy()))
    assert res["mar_corr"] == 0.0

    ear1 = _constant_ear(1)
    one = np.array([0.1])
    gaze1 = np.array([[1.0, 0.0]])
    res_one = organ_sync_metrics(ear1, ear1.copy(), one, one.copy(), (gaze1, gaze1.copy()))
    assert res_one["frames"] == 1
    assert res_one["mar_corr"] == 0.0
    assert res_one["ear_left_corr"] == 0.0
    assert res_one["ear_left_mae"] == 0.0


def test_organ_sync_gaze_angular_and_zero_vector_edges() -> None:
    ear = _constant_ear(2)
    mar = np.full(2, 0.05)
    gt = np.array([[1.0, 0.0], [0.0, 1.0]])
    go = np.array([[0.0, 1.0], [0.0, 1.0]])
    res = organ_sync_metrics(ear, ear.copy(), mar, mar.copy(), (gt, go))
    assert res["gaze_error_deg"] == pytest.approx(45.0)
    assert res["gaze_p95_error_deg"] == pytest.approx(float(np.percentile([90.0, 0.0], 95)))
    assert res["gaze_max_error_deg"] == pytest.approx(90.0)
    assert res["gaze_vector_l2"] == pytest.approx(math.sqrt(2.0) / 2.0)

    gt_zero = np.array([[0.0, 0.0], [1.0, 0.0]])
    go_zero = np.array([[0.0, 0.0], [0.0, 1.0]])
    res_zero = organ_sync_metrics(ear, ear.copy(), mar, mar.copy(), (gt_zero, go_zero))
    assert res_zero["gaze_error_deg"] == pytest.approx(45.0)
    assert res_zero["gaze_max_error_deg"] == pytest.approx(90.0)

    gt3 = np.array([[0.0, 0.0, 1.0]])
    go3 = np.array([[1.0, 0.0, 0.0]])
    ear1 = _constant_ear(1)
    res3 = organ_sync_metrics(
        ear1, ear1.copy(), np.array([0.05]), np.array([0.05]), {"target": gt3, "output": go3}
    )
    assert res3["gaze_components"] == 3
    assert res3["gaze_error_deg"] == pytest.approx(90.0)


def test_organ_sync_input_forms_and_errors() -> None:
    frames = 6
    left = np.linspace(0.20, 0.30, frames)
    right = np.linspace(0.30, 0.20, frames)
    mar = np.linspace(0.02, 0.12, frames)
    gaze = np.ones((frames, 2))
    pair_t = np.column_stack([left, right])
    pair_o = np.column_stack([right, left])
    res_cols = organ_sync_metrics(pair_t, pair_o, mar, mar, (gaze, gaze.copy()))
    res_tuple = organ_sync_metrics(
        (left, right), (right, left), mar, mar, (gaze, gaze.copy())
    )
    for key in (
        "ear_left_mae",
        "ear_right_mae",
        "ear_left_corr",
        "ear_right_corr",
        "mar_corr",
        "gaze_error_deg",
    ):
        assert res_cols[key] == pytest.approx(res_tuple[key])
    shared = np.full(frames, 0.25)
    res_1d = organ_sync_metrics(shared, shared.copy(), mar, mar, (gaze, gaze.copy()))
    assert res_1d["ear_left_mae"] == 0.0
    assert res_1d["ear_right_mae"] == 0.0
    assert res_1d["ear_left_corr"] == pytest.approx(1.0)

    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o[:-1], mar, mar, (gaze, gaze.copy()))
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar[:-1], mar, (gaze, gaze.copy()))
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar, mar[:-1], (gaze, gaze.copy()))
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar, mar, (gaze[:-1], gaze))
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar, mar, (gaze, gaze[:, :1]))
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar, mar, {"target": gaze})
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar, mar, np.ones((frames, 2)))
    bad = pair_t.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        organ_sync_metrics(bad, pair_o, mar, mar, (gaze, gaze.copy()))
    bad_mar = mar.copy()
    bad_mar[1] = np.inf
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, bad_mar, mar, (gaze, gaze.copy()))
    bad_gaze = gaze.copy()
    bad_gaze[0, 0] = np.nan
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar, mar, (bad_gaze, gaze))
    with pytest.raises(ValueError):
        organ_sync_metrics(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0), (gaze, gaze))
    with pytest.raises(ValueError):
        organ_sync_metrics(
            (np.zeros(3), np.zeros(4)), pair_o, mar, mar, (gaze, gaze.copy())
        )
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, np.zeros((frames, 3)), mar, mar, (gaze, gaze.copy()))
    with pytest.raises(ValueError):
        organ_sync_metrics(pair_t, pair_o, mar[:, None], mar, (gaze, gaze.copy()))


# ---------------------------------------------------------------------------
# 4. Frankenstein cutout audit
# ---------------------------------------------------------------------------


def test_frankenstein_cutout_audit_exact_pixel_ratio_and_strict_alpha() -> None:
    h, w = 20, 20
    oval = np.zeros((h, w), dtype=bool)
    oval[4:16, 4:16] = True  # 12 x 12 = 144 pixels
    alpha = np.ones((h, w), dtype=np.float64)
    alpha[5:11, 5:9] = 0.50  # 6 x 4 = 24 cut-out pixels inside oval
    occ = np.zeros((h, w), dtype=bool)
    occ[9:12, 5:9] = True  # 3 x 4 = 12 occluded pixels inside oval (8 in cut-out)
    alpha[4, 4] = 0.85  # boundary: strict alpha < 0.85 excludes this pixel
    res = frankenstein_cutout_audit(alpha, oval, occ)
    assert res["oval_pixels"] == 144
    assert res["occluded_oval_pixels"] == 12
    assert res["occlusion_pixels"] == 12
    assert res["eligible_pixels"] == 132
    assert res["cutout_pixels"] == 16
    assert res["cutout_ratio"] == pytest.approx(16 / 132)
    assert res["alpha_threshold"] == 0.85
    assert res["image_shape"] == [h, w]
    _assert_jsonable(res)

    alpha2 = alpha.copy()
    alpha2[4, 5] = 0.849999  # just below the strict threshold -> counted
    res2 = frankenstein_cutout_audit(alpha2, oval, occ)
    assert res2["cutout_pixels"] == 17
    assert res2["cutout_ratio"] == pytest.approx(17 / 132)

    res_thr = frankenstein_cutout_audit(alpha, oval, occ, alpha_threshold=0.5)
    assert res_thr["cutout_pixels"] == 0  # alpha == 0.5 is not < 0.5


def test_frankenstein_cutout_audit_uint8_alpha_and_occlusion_forms() -> None:
    oval = np.ones((8, 8), dtype=bool)
    for value, expected in ((0, 1.0), (216, 1.0), (217, 0.0), (255, 0.0)):
        alpha = np.full((8, 8), value, dtype=np.uint8)
        res = frankenstein_cutout_audit(alpha, oval)
        assert res["cutout_ratio"] == pytest.approx(expected), value

    alpha_zero = np.zeros((10, 10), dtype=np.float64)
    oval_m = np.ones((10, 10), dtype=bool)
    occ_a = np.zeros((10, 10), dtype=bool)
    occ_a[:2, :] = True
    occ_b = np.zeros((10, 10), dtype=bool)
    occ_b[:, :3] = True
    expected_mask = occ_a | occ_b
    direct = frankenstein_cutout_audit(alpha_zero, oval_m, expected_mask)
    mapping = frankenstein_cutout_audit(alpha_zero, oval_m, {"eyewear": occ_a, "hand": occ_b})
    listed = frankenstein_cutout_audit(alpha_zero, oval_m, [occ_a, occ_b])
    for variant in (mapping, listed):
        assert variant["eligible_pixels"] == direct["eligible_pixels"]
        assert variant["occluded_oval_pixels"] == direct["occluded_oval_pixels"]
        assert variant["cutout_ratio"] == pytest.approx(direct["cutout_ratio"])
    assert direct["cutout_ratio"] == pytest.approx(1.0)


def test_frankenstein_cutout_audit_polygon_mask_equivalence_and_empty_eligible() -> None:
    h, w = 64, 64
    poly = np.array([[10, 10], [30, 10], [30, 30], [10, 30]], dtype=np.float64)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [poly.astype(np.int32).reshape(-1, 1, 2)], 1)
    alpha = np.zeros((h, w), dtype=np.float64)
    by_poly = frankenstein_cutout_audit(alpha, poly)
    by_mask = frankenstein_cutout_audit(alpha, mask.astype(bool))
    assert by_poly["oval_pixels"] == by_mask["oval_pixels"] == int(mask.sum())
    assert by_poly["oval_pixels"] > 0
    assert by_poly["eligible_pixels"] == by_poly["oval_pixels"]
    assert by_poly["cutout_ratio"] == pytest.approx(1.0)
    assert by_poly["cutout_ratio"] == pytest.approx(by_mask["cutout_ratio"])

    half_occ = np.zeros((h, w), dtype=np.uint8)
    cv2.rectangle(half_occ, (10, 10), (19, 30), 1, thickness=-1)
    with_occ = frankenstein_cutout_audit(alpha, poly, half_occ)
    assert 0 < with_occ["eligible_pixels"] < by_poly["eligible_pixels"]
    assert with_occ["cutout_ratio"] == pytest.approx(1.0)

    empty = frankenstein_cutout_audit(alpha, np.zeros((h, w), dtype=bool))
    assert empty["eligible_pixels"] == 0
    assert empty["cutout_ratio"] == 0.0
    fully_occluded = frankenstein_cutout_audit(
        alpha, np.ones((h, w), dtype=bool), np.ones((h, w), dtype=bool)
    )
    assert fully_occluded["eligible_pixels"] == 0
    assert fully_occluded["cutout_ratio"] == 0.0
    bool_alpha = frankenstein_cutout_audit(np.zeros((8, 8), dtype=bool), np.ones((8, 8), dtype=bool))
    assert bool_alpha["cutout_ratio"] == pytest.approx(1.0)


def test_frankenstein_cutout_audit_errors() -> None:
    oval = np.ones((8, 8), dtype=bool)
    alpha = np.ones((8, 8), dtype=np.float64)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(np.ones(8), oval)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(np.ones((0, 0)), np.ones((0, 0), dtype=bool))
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(np.ones((8, 8, 3)), oval)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha * 1.2, oval)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha * -0.1, oval)
    bad = alpha.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(bad, oval)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, oval, alpha_threshold=1.01)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, oval, alpha_threshold=-0.01)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, oval, alpha_threshold=float("nan"))
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, np.ones((7, 8), dtype=bool))
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, np.array([[1.0, 2.0], [3.0, 4.0]]))
    bad_poly = np.array([[0.0, 0.0], [1.0, 1.0], [np.nan, 2.0]])
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, bad_poly)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, oval, np.ones((7, 8), dtype=bool))
    bad_occ = np.zeros((8, 8))
    bad_occ[1, 1] = np.nan
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, oval, bad_occ)
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(alpha, oval, {"hand": np.ones((7, 8), dtype=bool)})
    with pytest.raises(ValueError):
        frankenstein_cutout_audit(np.full((8, 8), "x"), oval)


# ---------------------------------------------------------------------------
# 5. Yaw-binned ArcFace cosine
# ---------------------------------------------------------------------------


def test_yaw_binned_arcface_bin_boundaries_and_injected_embedder() -> None:
    donor = np.array([1.0, 0.0, 0.0])
    yaws = [
        -15.0, 0.0, 15.0,  # [0,15]
        -30.0, -15.001, 16.0, 30.0,  # (15,30]
        -50.0, -30.001, 31.0, 50.0,  # (30,50]
        -50.001, 51.0, 90.0,  # out of range
    ]
    calls: list[int] = []

    def embed(frame: np.ndarray) -> np.ndarray:
        calls.append(1)
        return np.asarray(frame, dtype=np.float64)

    frames = [np.array([1.0, 0.0, 0.0]) for _ in yaws]
    res = yaw_binned_arcface_cosine(frames, donor, yaws, embed_fn=embed)
    assert len(calls) == 14
    assert res["frames_total"] == 14
    assert res["bin_labels"] == ["[0,15]", "(15,30]", "(30,50]"]
    assert res["bin_edges_deg"] == [0.0, 15.0, 30.0, 50.0]
    assert res["out_of_range_frames"] == 3
    assert res["overall"]["count"] == 11
    assert res["has_target"] is False
    assert [res["bins"][label]["count"] for label in res["bin_labels"]] == [3, 4, 4]
    first = res["bins"]["[0,15]"]
    assert first["label"] == "[0,15]"
    assert first["low_deg"] == 0.0
    assert first["high_deg"] == 15.0
    assert first["low_inclusive"] is True
    assert first["high_inclusive"] is True
    second = res["bins"]["(15,30]"]
    assert second["low_inclusive"] is False
    assert second["high_inclusive"] is True
    assert first["cos_src_median"] == pytest.approx(1.0)
    assert first["cos_tgt_median"] is None
    assert first["cos_delta_median"] is None
    _assert_jsonable(res)

    empty = yaw_binned_arcface_cosine([np.array([1.0, 0.0, 0.0])], donor, [90.0])
    assert empty["out_of_range_frames"] == 1
    assert empty["overall"]["count"] == 0
    assert empty["overall"]["cos_src_median"] is None
    assert empty["bins"]["[0,15]"]["cos_src_mean"] is None


def test_yaw_binned_arcface_cosine_math_with_target_embeddings() -> None:
    donor = np.array([1.0, 0.0, 0.0])
    target = np.array([0.0, 1.0, 0.0])
    frames = [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    ]
    yaws = [0.0, 15.0, -10.0]
    res = yaw_binned_arcface_cosine(
        frames,
        donor,
        yaws,
        embed_fn=lambda f: np.asarray(f, dtype=np.float64),
        target_embeddings=np.tile(target, (3, 1)),
    )
    s = math.sqrt(0.5)
    src = np.array([1.0, s, 0.0])
    tgt = np.array([0.0, s, 1.0])
    delta = src - tgt
    entry = res["bins"]["[0,15]"]
    assert res["has_target"] is True
    assert entry["cos_src_mean"] == pytest.approx(float(np.mean(src)))
    assert entry["cos_src_median"] == pytest.approx(float(np.median(src)))
    assert entry["cos_src_p10"] == pytest.approx(float(np.percentile(src, 10)))
    assert entry["cos_src_min"] == pytest.approx(0.0)
    assert entry["cos_src_max"] == pytest.approx(1.0)
    assert entry["cos_tgt_mean"] == pytest.approx(float(np.mean(tgt)))
    assert entry["cos_tgt_median"] == pytest.approx(float(np.median(tgt)))
    assert entry["cos_delta_mean"] == pytest.approx(float(np.mean(delta)))
    assert entry["cos_delta_median"] == pytest.approx(0.0)
    assert res["overall"]["count"] == 3
    assert res["overall"]["cos_src_median"] == pytest.approx(s)

    target_calls: list[int] = []

    def target_fn(frame: np.ndarray) -> np.ndarray:
        target_calls.append(1)
        return np.array([0.0, 1.0, 0.0])

    via_fn = yaw_binned_arcface_cosine(
        frames,
        donor,
        yaws,
        embed_fn=lambda f: np.asarray(f, dtype=np.float64),
        target_embed_fn=target_fn,
    )
    assert len(target_calls) == 3
    assert via_fn["bins"]["[0,15]"]["cos_tgt_median"] == pytest.approx(
        entry["cos_tgt_median"]
    )
    assert via_fn["bins"]["[0,15]"]["cos_delta_median"] == pytest.approx(
        entry["cos_delta_median"]
    )
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            frames,
            donor,
            yaws,
            embed_fn=lambda f: f,
            target_embeddings=np.tile(target, (3, 1)),
            target_embed_fn=target_fn,
        )


def test_yaw_binned_arcface_precomputed_and_zero_embeddings() -> None:
    donor = np.array([1.0, 0.0, 0.0])
    frames = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    res = yaw_binned_arcface_cosine(frames, donor, [0.0, 20.0, 45.0])
    assert res["bins"]["[0,15]"]["cos_src_median"] == pytest.approx(1.0)
    assert res["bins"]["(15,30]"]["cos_src_median"] == pytest.approx(0.0)
    assert res["bins"]["(30,50]"]["cos_src_median"] == pytest.approx(0.0)  # zero vec
    zero_donor = yaw_binned_arcface_cosine(frames, np.zeros(3), [0.0, 20.0, 45.0])
    assert zero_donor["overall"]["cos_src_mean"] == pytest.approx(0.0)


def test_yaw_binned_arcface_validation_errors() -> None:
    donor = np.array([1.0, 0.0, 0.0])
    frame = np.array([1.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([], donor, [])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], donor, [0.0, 1.0])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], donor, [[0.0]])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], donor, [float("nan")])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(np.zeros((2, 4, 4, 3)), donor, [0.0, 1.0])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], donor, [0.0], embed_fn=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], donor, [0.0], embed_fn=lambda f: 1.0)
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            [frame, frame], donor, [0.0, 1.0], embed_fn=lambda f: np.array([1.0])
        )
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            [frame], donor, [0.0], embed_fn=lambda f: np.array([np.nan, 0.0, 0.0])
        )
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], np.array([1.0, 0.0]), [0.0])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], np.ones((2, 3)), [0.0])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine([frame], np.array([1.0, np.nan, 0.0]), [0.0])
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            [frame], donor, [0.0], target_embeddings=np.zeros((2, 3))
        )
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            [frame], donor, [0.0], target_embeddings=np.array([[np.nan, 1.0, 0.0]])
        )
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            [frame], donor, [0.0], target_embed_fn=lambda f: np.array([1.0, 0.0])
        )
    with pytest.raises(ValueError):
        yaw_binned_arcface_cosine(
            [frame], donor, [0.0], target_embed_fn=123  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 6. Frame-sync telemetry and temporal flicker
# ---------------------------------------------------------------------------


def test_jitter_hf_matches_formula_and_cancels_smooth_motion() -> None:
    frames = 8
    t = np.arange(frames, dtype=np.float64)
    linear = t[:, None, None] * np.array([4.0, -2.0]) + np.array([10.0, 20.0])
    linear = np.broadcast_to(linear, (frames, 6, 2)).copy()
    assert abs(jitter_hf(linear)) < 1e-9
    assert abs(temporal_flicker_hf(linear)) < 1e-9

    rng = np.random.default_rng(1234)
    noisy = rng.normal(size=(10, 4, 2))
    d2 = noisy[2:] - 2.0 * noisy[1:-1] + noisy[:-2]
    expected = float(np.mean(np.std(d2, axis=0)))
    assert jitter_hf(noisy) == pytest.approx(expected, rel=0, abs=1e-12)
    assert temporal_flicker_hf(noisy) == pytest.approx(expected, rel=0, abs=1e-12)

    with pytest.raises(ValueError):
        jitter_hf(np.zeros((2, 4, 2)))
    with pytest.raises(ValueError):
        jitter_hf(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        jitter_hf(np.zeros((4, 4, 3)))
    bad = noisy.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        jitter_hf(bad)


def test_frame_sync_telemetry_perfect_trace() -> None:
    frames = 31
    period = 1000.0 / 30.0
    present = 1000.0 + np.arange(frames, dtype=np.float64) * period
    capture = present - 5.0
    res = frame_sync_telemetry(present, capture)
    assert res["frames"] == frames
    assert res["seq_gap_p50"] == 0.0
    assert res["seq_gap_p95"] == 0.0
    assert res["seq_gap_max"] == 0
    assert res["seq_gap_mean"] == 0.0
    assert res["capture_to_present_p95_ms"] == pytest.approx(5.0)
    assert res["texture_age_p95_ms"] == pytest.approx(5.0)
    assert res["unique_textures"] == frames
    assert res["fps_unique_pasted"] == pytest.approx(30.0)
    assert res["fps_presented"] == pytest.approx(30.0)
    assert res["vram_peak_mib"] is None
    assert res["temporal_flicker_hf"] is None
    assert res["jitter_hf"] is None
    _assert_jsonable(res)


def test_frame_sync_telemetry_stale_texture_baseline() -> None:
    frames = 5
    present = 1000.0 + np.arange(frames, dtype=np.float64) * 33.0
    capture = present - 10.0
    tex_idx = np.zeros(frames, dtype=np.int64)
    res = frame_sync_telemetry(present, capture, tex_idx)
    assert res["seq_gap_p50"] == pytest.approx(2.0)
    assert res["seq_gap_p95"] == pytest.approx(3.8)
    assert res["seq_gap_max"] == 4
    assert res["seq_gap_mean"] == pytest.approx(2.0)
    assert res["capture_to_present_p95_ms"] == pytest.approx(10.0)
    expected_ages = np.array([10.0, 43.0, 76.0, 109.0, 142.0])
    assert res["texture_age_p95_ms"] == pytest.approx(float(np.percentile(expected_ages, 95)))
    assert res["texture_age_max_ms"] == pytest.approx(142.0)
    assert res["unique_textures"] == 1
    observation_s = (132.0 + 33.0) / 1000.0
    assert res["fps_unique_pasted"] == pytest.approx(1.0 / observation_s)
    assert res["fps_presented"] == pytest.approx(frames / observation_s)


def test_frame_sync_telemetry_explicit_age_override_and_fallback() -> None:
    present = np.array([1000.0, 1033.0, 1066.0])
    capture = np.array([950.0, 983.0, 1016.0])
    tex_capture = np.array([900.0, 900.0, 1000.0])
    explicit_age = np.array([100.0, 133.0, 66.0])
    res_age = frame_sync_telemetry(
        present,
        capture,
        texture_capture_ms=tex_capture,
        texture_age_ms=explicit_age,
    )
    assert res_age["texture_age_p50_ms"] == pytest.approx(100.0)
    assert res_age["texture_age_max_ms"] == pytest.approx(133.0)
    assert res_age["capture_to_present_p95_ms"] == pytest.approx(50.0)

    res_cap = frame_sync_telemetry(present, capture, texture_capture_ms=tex_capture)
    expected = present - tex_capture
    assert res_cap["texture_age_max_ms"] == pytest.approx(float(expected.max()))
    assert res_cap["capture_to_present_p95_ms"] == pytest.approx(50.0)

    noncontig = frame_sync_telemetry(
        present,
        capture,
        texture_frame_index=[9, 10, 11],
        frame_index=[10, 11, 12],
        frame_period_ms=33.0,
    )
    assert noncontig["seq_gap_max"] == 1
    assert noncontig["seq_gap_p95"] == pytest.approx(1.0)
    # pos 0 falls back to gap * period; pos 1/2 resolve via capture_by_index.
    assert noncontig["texture_age_max_ms"] == pytest.approx(83.0)
    assert noncontig["texture_age_p50_ms"] == pytest.approx(83.0)
    assert noncontig["unique_textures"] == 3

    with pytest.raises(ValueError):
        frame_sync_telemetry(
            present,
            capture,
            texture_frame_index=[9, 10, 11],
            frame_index=[10, 11, 12],
        )


def test_frame_sync_telemetry_vram_landmarks_and_errors() -> None:
    frames = 12
    period = 1000.0 / 30.0
    present = np.arange(frames, dtype=np.float64) * period
    capture = present - 4.0
    r1 = frame_sync_telemetry(present, capture, vram_mib=1800.5)
    assert r1["vram_peak_mib"] == pytest.approx(1800.5)
    r2 = frame_sync_telemetry(present, capture, vram_mib=[1200.0, 2050.5, 1500.0])
    assert r2["vram_peak_mib"] == pytest.approx(2050.5)

    rng = np.random.default_rng(99)
    landmarks = rng.normal(size=(frames, 5, 2))
    r3 = frame_sync_telemetry(present, capture, landmarks_seq=landmarks)
    assert r3["temporal_flicker_hf"] == pytest.approx(jitter_hf(landmarks))
    assert r3["jitter_hf"] == pytest.approx(r3["temporal_flicker_hf"])

    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture[:-1])
    with pytest.raises(ValueError):
        frame_sync_telemetry(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, texture_frame_index=[0, 1])
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, frame_index=np.arange(frames + 1))
    non_int = np.arange(frames, dtype=np.float64)
    non_int[2] = 2.5
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, frame_index=non_int)
    negative = np.arange(frames, dtype=np.int64)
    negative[0] = -1
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, texture_frame_index=negative)
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, frame_period_ms=0.0)
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, frame_period_ms=-1.0)
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, vram_mib=-1.0)
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, vram_mib=float("nan"))
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, vram_mib=[])
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, landmarks_seq=landmarks[:-1])
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, landmarks_seq=landmarks[:, :, :1])
    bad_present = present.copy()
    bad_present[1] = np.nan
    with pytest.raises(ValueError):
        frame_sync_telemetry(bad_present, capture)
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, capture, texture_age_ms=[1.0])
    with pytest.raises(ValueError):
        frame_sync_telemetry(present, np.zeros(2), frame_index=[0, 1])
