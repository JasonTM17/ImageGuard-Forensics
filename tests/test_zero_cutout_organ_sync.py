"""Tests for zero-cutout eyelid/gaze/mouth organ sync (Phase 5).

All fixtures are deterministic synthetic arrays: no model downloads, camera,
OBS, LivePortrait weights or PyTorch are required.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.evaluation import expression_sync as mod
from imageguard.evaluation.face_mesh import (
    EYE_CONTOURS,
    INNER_LIP_CONTOUR,
    OUTER_LIP_CONTOUR,
)


def _synth_pts68(
    *, mouth_open: float = 0.02, eye_open_l: float = 0.28, eye_open_r: float = 0.28
) -> np.ndarray:
    pts = np.zeros((68, 2), dtype=np.float32)
    for i in range(17):
        ang = np.pi * (0.1 + 0.8 * i / 16.0)
        pts[i] = [128.0 - 75.0 * np.cos(ang), 120.0 + 95.0 * np.sin(ang)]
    for i in range(5):
        pts[17 + i] = [72.0 + i * 9.0, 82.0 - 3.0 * np.sin(i * np.pi / 4.0)]
        pts[22 + i] = [148.0 + i * 9.0, 82.0 - 3.0 * np.sin(i * np.pi / 4.0)]
    for i in range(4):
        pts[27 + i] = [128.0, 96.0 + i * 11.0]
    for i in range(5):
        pts[31 + i] = [112.0 + i * 8.0, 142.0]
    ew = 28.0

    def _eye(base: int, cx0: float, eye_open: float) -> None:
        eh = ew * eye_open * 0.5
        pts[base] = [cx0, 104.0]
        pts[base + 3] = [cx0 + ew, 104.0]
        pts[base + 1] = [cx0 + 9.0, 104.0 - eh]
        pts[base + 2] = [cx0 + 19.0, 104.0 - eh]
        pts[base + 4] = [cx0 + 19.0, 104.0 + eh]
        pts[base + 5] = [cx0 + 9.0, 104.0 + eh]

    _eye(36, 80.0, eye_open_l)
    _eye(42, 148.0, eye_open_r)
    mw = 52.0
    mh_out = max(6.0, mw * (mouth_open * 0.65 + 0.14))
    for k in range(12):
        ang = 2.0 * np.pi * k / 12.0 - np.pi
        pts[48 + k] = [
            128.0 + (mw * 0.5) * np.cos(ang),
            178.0 + mh_out * np.sin(ang),
        ]
    iw = 40.0
    ih = iw * mouth_open * 0.5
    pts[60] = [128.0 - iw * 0.5, 178.0]
    pts[64] = [128.0 + iw * 0.5, 178.0]
    pts[61] = [128.0 - 9.0, 178.0 - ih]
    pts[62] = [128.0, 178.0 - ih]
    pts[63] = [128.0 + 9.0, 178.0 - ih]
    pts[65] = [128.0 + 9.0, 178.0 + ih]
    pts[66] = [128.0, 178.0 + ih]
    pts[67] = [128.0 - 9.0, 178.0 + ih]
    return pts


def _lip_contour20(cx: float, cy: float, width: float, height: float) -> np.ndarray:
    out = np.zeros((20, 2), dtype=np.float32)
    out[0] = [cx - width * 0.5, cy]
    out[10] = [cx + width * 0.5, cy]
    for k in range(1, 10):
        t = k / 10.0
        out[k] = [
            cx - width * 0.5 + t * width,
            cy + 0.5 * height * math.sin(math.pi * t),
        ]
    for k in range(11, 20):
        t = (20 - k) / 10.0
        out[k] = [
            cx - width * 0.5 + t * width,
            cy - 0.5 * height * math.sin(math.pi * t),
        ]
    return out


def _eye_contour16(cx: float, cy: float, width: float, height: float) -> np.ndarray:
    out = np.zeros((16, 2), dtype=np.float32)
    out[0] = [cx - width * 0.5, cy]
    out[8] = [cx + width * 0.5, cy]
    for k in range(1, 8):
        t = k / 8.0
        out[k] = [
            cx - width * 0.5 + t * width,
            cy + 0.5 * height * math.sin(math.pi * t),
        ]
    for k in range(9, 16):
        t = (16 - k) / 8.0
        out[k] = [
            cx - width * 0.5 + t * width,
            cy - 0.5 * height * math.sin(math.pi * t),
        ]
    return out


def _synth_pts478(mouth_open: float = 0.02, eye_open: float = 0.28) -> np.ndarray:
    pts = np.zeros((478, 2), dtype=np.float32)
    outer_w = 52.0
    outer_h = max(6.0, outer_w * (mouth_open * 0.65 + 0.14))
    pts[np.asarray(OUTER_LIP_CONTOUR, dtype=np.int64)] = _lip_contour20(
        128.0, 178.0, outer_w, outer_h
    )
    pts[np.asarray(INNER_LIP_CONTOUR, dtype=np.int64)] = _lip_contour20(
        128.0, 178.0, 40.0, max(1.0, 40.0 * mouth_open)
    )
    pts[4] = [128.0, 142.0]
    # Fill synthetic 16-point eye contours + iris centres for landmark-based tests.
    ew = 28.0
    eh = ew * eye_open
    pts[np.asarray(EYE_CONTOURS[0], dtype=np.int64)] = _eye_contour16(94.0, 104.0, ew, eh)
    pts[np.asarray(EYE_CONTOURS[1], dtype=np.int64)] = _eye_contour16(162.0, 104.0, ew, eh)
    pts[468] = [94.0, 104.0]
    pts[473] = [162.0, 104.0]
    return pts


def _synth_pts106(mouth_open: float = 0.02, eye_open: float = 0.28) -> np.ndarray:
    pts = np.zeros((106, 2), dtype=np.float32)
    src = _synth_pts68(mouth_open=mouth_open, eye_open_l=eye_open, eye_open_r=eye_open)
    pts[52:64] = src[48:60]
    pts[64:72] = src[60:68]
    pts[86] = [128.0, 142.0]
    return pts


def _synth_face(pts68: np.ndarray, *, teeth: bool = True, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    face = rng.integers(120, 185, (256, 256, 3), dtype=np.uint8)
    # Skin-like base.
    face[:] = np.clip(
        face.astype(np.int16) + np.array([55, 35, 10], dtype=np.int16), 0, 255
    ).astype(np.uint8)
    for base, cx0 in ((36, 80.0), (42, 148.0)):
        eye = pts68[base : base + 6]
        _x, _y, w, h = cv2.boundingRect(eye)
        center = (round(cx0 + 14.0), round(104.0))
        axes = (max(4, round(w * 0.44)), max(1, round(h * 0.42)))
        cv2.ellipse(face, center, axes, 0.0, 0.0, 360.0, (236, 236, 238), -1)
        cv2.circle(face, center, max(1, round(min(axes) * 0.72)), (60, 48, 32), -1)
        cv2.circle(face, center, max(1, round(min(axes) * 0.34)), (18, 16, 16), -1)
    outer = np.rint(pts68[48:60]).astype(np.int32)
    inner = np.rint(pts68[60:68]).astype(np.int32)
    cv2.fillPoly(face, [outer], (118, 108, 188))
    cv2.fillPoly(face, [inner], (38, 30, 42))
    if teeth:
        x, y, w, h = cv2.boundingRect(inner)
        if h >= 3:
            cv2.rectangle(face, (x + 4, y + 1), (x + w - 4, y + max(2, h // 2)), (244, 244, 240), -1)
    return face


def _eye_roi(center: tuple[int, int], half_w: int = 16, half_h: int = 10) -> np.ndarray:
    cx, cy = center
    return np.s_[cy - half_h : cy + half_h + 1, cx - half_w : cx + half_w + 1]


def _iris_centroid(face: np.ndarray, center: tuple[int, int]) -> tuple[float, float]:
    roi = face[_eye_roi(center)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = gray < 95
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0
    return float(xs.mean()), float(ys.mean())


def _assert_jacobian_positive(meta: dict, floor: float = 0.15) -> None:
    for side in ("left", "right"):
        off = meta["offsets"][side]
        if off is None:
            continue
        dx = off["dx"]
        dy = off["dy"]
        src_x = np.arange(dx.shape[1], dtype=np.float32)[None, :] + dx
        src_y = np.arange(dy.shape[0], dtype=np.float32)[:, None] + dy
        dsx_dx = np.gradient(src_x, axis=1)
        dsx_dy = np.gradient(src_x, axis=0)
        dsy_dx = np.gradient(src_y, axis=1)
        dsy_dy = np.gradient(src_y, axis=0)
        det = dsx_dx * dsy_dy - dsx_dy * dsy_dx
        assert np.isfinite(det).all()
        assert float(det.min()) > floor, f"{side} inverse Jacobian folded: {det.min()}"


# ---------------------------------------------------------------------------
# Eyelid / gaze
# ---------------------------------------------------------------------------


def test_sync_eyelid_wink_left_only_changes_left_eye() -> None:
    pts = _synth_pts68(mouth_open=0.02, eye_open_l=0.28, eye_open_r=0.28)
    face = _synth_face(pts)
    out, meta = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        target_ear=(0.03, 0.28),
    )
    assert meta["applied"] is True
    assert meta["mode"] == "zero_cutout_organ_3d"
    assert meta["eyes"]["left"]["applied"] is True
    assert meta["eyes"]["left"]["lid_applied"] is True
    assert 0.15 < meta["eyes"]["left"]["lid_scale"] < 0.25
    assert meta["eyes"]["right"]["applied"] is False
    assert meta["eyes"]["right"]["reason"] == "no_change"
    assert meta["offsets"]["left"] is not None
    assert meta["offsets"]["right"] is None
    # Left eye pixels changed, right eye pixels bit-identical.
    left = face[_eye_roi((94, 104))]
    out_left = out[_eye_roi((94, 104))]
    right = face[_eye_roi((162, 104))]
    out_right = out[_eye_roi((162, 104))]
    assert float(np.mean(np.abs(out_left.astype(np.float32) - left.astype(np.float32)))) > 3.0
    np.testing.assert_array_equal(out_right, right)
    # Mask is confined to the left eye region.
    mask = meta["mask"]
    assert float(mask[:, 120:].max()) == 0.0
    assert 0.0 < float(mask[80:128, 60:128].max()) <= 1.0
    _assert_jacobian_positive(meta)


def test_sync_eyelid_dual_blink_closes_both_eyes_without_folds() -> None:
    pts = _synth_pts68(mouth_open=0.02, eye_open_l=0.30, eye_open_r=0.30)
    face = _synth_face(pts)
    out, meta = mod.sync_eyelid_and_gaze_3d(face, landmarks=pts, target_ear=(0.04, 0.04))
    assert meta["applied"] is True
    for side, center in (("left", (94, 104)), ("right", (162, 104))):
        info = meta["eyes"][side]
        assert info["applied"] is True
        assert info["lid_applied"] is True
        assert info["lid_scale"] < 0.25
        roi = _eye_roi(center)
        diff = np.abs(out[roi].astype(np.float32) - face[roi].astype(np.float32))
        assert float(diff.mean()) > 3.0
        assert meta["offsets"][side] is not None
    assert meta["min_jacobian"] is not None
    assert meta["min_jacobian"] > 0.15
    _assert_jacobian_positive(meta)


def test_sync_gaze_horizontal_and_vertical_shift_iris() -> None:
    pts = _synth_pts68(mouth_open=0.02, eye_open_l=0.28, eye_open_r=0.28)
    face = _synth_face(pts)
    cx_l, cy_l = _iris_centroid(face, (94, 104))
    cx_r, cy_r = _iris_centroid(face, (162, 104))

    out_h, meta_h = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        gaze_delta=((2.0, 0.0), (-2.0, 0.0)),
    )
    assert meta_h["applied"] is True
    assert meta_h["eyes"]["left"]["gaze_applied"][0] == pytest.approx(2.0, abs=0.05)
    assert meta_h["eyes"]["right"]["gaze_applied"][0] == pytest.approx(-2.0, abs=0.05)
    hx_l, _ = _iris_centroid(out_h, (94, 104))
    hx_r, _ = _iris_centroid(out_h, (162, 104))
    assert hx_l - cx_l > 0.8
    assert hx_r - cx_r < -0.8
    _assert_jacobian_positive(meta_h)

    out_v, meta_v = mod.sync_eyelid_and_gaze_3d(face, landmarks=pts, gaze_delta=(0.0, 2.0))
    assert meta_v["applied"] is True
    assert meta_v["eyes"]["left"]["gaze_applied"][1] == pytest.approx(2.0, abs=0.05)
    assert meta_v["eyes"]["right"]["gaze_applied"][1] == pytest.approx(2.0, abs=0.05)
    _, hy_l = _iris_centroid(out_v, (94, 104))
    _, hy_r = _iris_centroid(out_v, (162, 104))
    assert hy_l - cy_l > 0.8
    assert hy_r - cy_r > 0.8
    _assert_jacobian_positive(meta_v)


def test_opening_lids_limits_gaze_also_on_outer_skin() -> None:
    eye = np.array([[10, 50], [30, 40], [50, 40], [70, 50], [50, 60], [30, 60]], np.float32)
    _, meta = mod.sync_eyelid_and_gaze_3d(
        np.zeros((120, 180, 3), np.uint8), eye_contours=np.stack([eye, eye + [90, 0]]),
        target_ear=(0.6, 0.6), iris_centers=((40, 56.7), (130, 56.7)),
        gaze_delta=(0.0, 8.0), jacobian_floor=0.16,
    )
    left = meta["eyes"]["left"]
    assert left["lid_scale"] == pytest.approx(1.8)
    outer_slope = (30.6 - 18) / (30.6 - 10)
    # At one gaze radius / sqrt(3), the radial derivative reaches its minimum.
    determinant = outer_slope * (1 - 8 / (3 * np.sqrt(3)) * left["gaze_applied"][1] / 11)
    assert determinant >= 0.16
    assert left["forward_determinant_lower_bound"] <= determinant + 1e-4
    _assert_jacobian_positive(meta)


def test_sync_gaze_confidence_gating_lowpass_and_clamping() -> None:
    pts = _synth_pts68(mouth_open=0.02, eye_open_l=0.28, eye_open_r=0.28)
    face = _synth_face(pts)

    low, meta_low = mod.sync_eyelid_and_gaze_3d(
        face, landmarks=pts, gaze_delta=(3.0, 0.0), iris_confidence=0.30
    )
    assert meta_low["applied"] is False
    assert meta_low["eyes"]["left"]["gaze_gated"] is True
    assert meta_low["eyes"]["left"]["gaze_applied"] == [0.0, 0.0]
    np.testing.assert_array_equal(low, face)

    state: dict[str, object] = {}
    _, meta_first = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        gaze_delta=(2.0, 0.0),
        iris_confidence=0.90,
        gaze_state=state,
        gaze_lowpass=0.5,
    )
    np.testing.assert_allclose(meta_first["gaze_filtered"][0], [2.0, 0.0], atol=1e-4)
    _, meta_second = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        gaze_delta=(-2.0, 0.0),
        iris_confidence=0.90,
        gaze_state=state,
        gaze_lowpass=0.5,
    )
    np.testing.assert_allclose(meta_second["gaze_filtered"][0], [0.0, 0.0], atol=1e-4)
    # Low confidence now holds the filtered state instead of jumping randomly.
    _, meta_hold = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        gaze_delta=(2.0, 0.0),
        iris_confidence=0.20,
        gaze_state=state,
        gaze_lowpass=0.5,
    )
    np.testing.assert_allclose(meta_hold["gaze_filtered"][0], [0.0, 0.0], atol=1e-4)
    assert meta_hold["eyes"]["left"]["gaze_gated"] is True

    _out_clamped, meta_clamped = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        target_ear=(0.02, 0.02),
        gaze_delta=(50.0, 0.0),
        iris_confidence=0.99,
        jacobian_floor=0.16,
    )
    assert meta_clamped["applied"] is True
    assert meta_clamped["eyes"]["left"]["gaze_clamped"] is True
    assert abs(meta_clamped["eyes"]["left"]["gaze_applied"][0]) < 50.0
    assert meta_clamped["min_jacobian"] > 0.15
    _assert_jacobian_positive(meta_clamped)


def test_sync_eyelid_and_gaze_landmarks_478_and_joint_transform() -> None:
    pts = _synth_pts478(mouth_open=0.02, eye_open=0.28)
    face = _synth_face(_synth_pts68(mouth_open=0.02, eye_open_l=0.28, eye_open_r=0.28))
    _out, meta = mod.sync_eyelid_and_gaze_3d(
        face,
        landmarks=pts,
        target_ear=(0.18, 0.28),
        gaze_delta=(1.5, 1.0),
    )
    assert meta["applied"] is True
    assert meta["eyes"]["left"]["applied"] is True
    assert meta["eyes"]["right"]["applied"] is True
    assert meta["min_jacobian"] > 0.15
    _assert_jacobian_positive(meta)
    # 478 iris landmarks (468/473) are used as default centres.
    assert meta["eyes"]["left"]["gaze_applied"][0] == pytest.approx(1.5, abs=0.05)
    assert meta["eyes"]["left"]["gaze_applied"][1] == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------------------
# Mouth sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("opened", "target"), [(0.38, 0.015), (0.07, 0.31), (0.26, 0.26)])
def test_live_expression_without_maps_preserves_pixels_and_mesh(opened, target):
    source = _synth_pts478(mouth_open=opened, eye_open=0.28)
    destination = _synth_pts478(mouth_open=target, eye_open=0.12)
    face = _synth_face(_synth_pts68(mouth_open=opened), teeth=True)

    def apply(include_maps):
        eyes, em = mod.sync_eyelid_and_gaze_3d(
            face, landmarks=source, target_landmarks=destination,
            gaze_delta=(1.25, -0.8), include_maps=include_maps,
        )
        assert em["applied"]
        lips, mm = mod.sync_mouth_expression_gated(
            eyes, face, None, target_landmarks=destination, swapped_landmarks=em["output_landmarks"],
            zero_cutout_mode=True, include_maps=include_maps,
        )
        return eyes, em, lips, mm

    full = apply(True)
    live = apply(False)
    for index in (0, 2):
        np.testing.assert_array_equal(live[index], full[index])
        actual, expected = live[index + 1], full[index + 1]
        for key in ("applied", "reason", "min_jacobian", "mar_after"):
            assert actual.get(key) == expected.get(key)
        np.testing.assert_array_equal(actual.get("output_landmarks"), expected.get("output_landmarks"))
        for key in ("mask", "inner_cavity_mask", "coverage_mask", "offsets"):
            assert actual.get(key) is None
    assert full[1]["mask"].shape == face.shape[:2]
    assert live[3]["applied"] == (opened != target)


def test_mouth_direct_478_and_106_open_close_without_2dfan4(monkeypatch) -> None:
    monkeypatch.setattr(
        mod,
        "_landmarks_68_in_crop",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("2dfan4 must not run")),
    )
    pts_open = _synth_pts68(mouth_open=0.28, eye_open_l=0.28, eye_open_r=0.28)
    face = _synth_face(pts_open, teeth=True)
    target = np.full_like(face, 95)
    closed_pts68 = _synth_pts68(mouth_open=0.06, eye_open_l=0.28, eye_open_r=0.28)

    for layout_builder in (_synth_pts478, _synth_pts106):
        src_lm = layout_builder(mouth_open=0.28)
        tgt_lm = layout_builder(mouth_open=0.06)
        out, meta = mod.sync_mouth_expression_gated(
            face,
            target,
            None,
            target_landmarks=tgt_lm,
            swapped_landmarks=src_lm,
            zero_cutout_mode=True,
            warp_alpha=1.0,
        )
        assert meta["applied"] is True
        assert meta["reason"] == "mar_gated_mouth_monotone"
        assert meta["zero_cutout_mode"] is True
        assert meta["cutout_ratio"] == 0.0
        assert meta["mar_swapped"] == pytest.approx(0.28, abs=0.02)
        assert meta["mar_target"] == pytest.approx(0.06, abs=0.02)
        assert meta["mar_after"] < meta["mar_swapped"] - 0.12
        assert meta["mar_after"] == pytest.approx(0.06, abs=0.02)
        # Upper face/eyes remain bit-identical; mouth area changes.
        np.testing.assert_array_equal(out[:120, :], face[:120, :])
        mouth_diff = np.abs(out[155:205, 90:170].astype(np.float32) - face[155:205, 90:170].astype(np.float32))
        assert float(mouth_diff.mean()) > 3.0
        assert meta["inner_cavity_mask"] is not None
        assert (meta["inner_contour_dst"] == meta["inner_contour_dst"]).all()

    # Opening a closed mouth (0.06 -> 0.06? no: closed source to open target).
    src_closed = _synth_pts478(mouth_open=0.08)
    tgt_open = _synth_pts478(mouth_open=0.20)
    face_closed = _synth_face(closed_pts68, teeth=False)
    out_open, meta_open = mod.sync_mouth_expression_gated(
        face_closed,
        target,
        None,
        target_landmarks=tgt_open,
        swapped_landmarks=src_closed,
        zero_cutout_mode=True,
        warp_alpha=1.0,
    )
    assert meta_open["applied"] is True
    assert meta_open["mar_after"] > meta_open["mar_swapped"] + 0.08
    assert meta_open["mar_after"] == pytest.approx(0.20, abs=0.025)
    np.testing.assert_array_equal(out_open[:120, :], face_closed[:120, :])


def test_open_mouth_cavity_preserves_neutral_teeth_but_still_shades_tissue() -> None:
    src = _synth_pts478(mouth_open=0.32)
    dst = _synth_pts478(mouth_open=0.43)
    face = np.full((256, 256, 3), (68, 65, 102), np.uint8)
    face[171:178, 112:144] = (133, 140, 151)
    options = {"target_landmarks": dst, "swapped_landmarks": src, "zero_cutout_mode": True}
    plain, _ = mod.sync_mouth_expression_gated(face, face, None, cavity_shading=False, **options)
    shaded, info = mod.sync_mouth_expression_gated(face, face, None, **options)
    inside = info["inner_cavity_mask"] > 0.85
    teeth = inside & (plain[..., 0] >= 130)
    tissue = inside & (plain[..., 0] < 75)
    assert teeth.sum() >= 10 and tissue.sum() >= 10
    loss = plain.astype(np.float32) - shaded
    assert 0 < loss[teeth].mean() < 10
    assert loss[tissue].mean() > 10


def test_mouth_inner_cavity_shading_strictly_inside_eroded_inner_contour() -> None:
    src_open = _synth_pts478(mouth_open=0.20)
    tgt_open = _synth_pts478(mouth_open=0.32)
    face = _synth_face(_synth_pts68(mouth_open=0.20), teeth=True)
    target = np.full_like(face, 90)

    out_shaded, meta_shaded = mod.sync_mouth_expression_gated(
        face,
        target,
        None,
        target_landmarks=tgt_open,
        swapped_landmarks=src_open,
        zero_cutout_mode=True,
        cavity_shading=True,
        inner_cavity_erode_px=2.0,
        warp_alpha=1.0,
    )
    out_plain, meta_plain = mod.sync_mouth_expression_gated(
        face,
        target,
        None,
        target_landmarks=tgt_open,
        swapped_landmarks=src_open,
        zero_cutout_mode=True,
        cavity_shading=False,
        warp_alpha=1.0,
    )
    assert meta_shaded["applied"] is True and meta_plain["applied"] is True
    assert meta_shaded["inner_cavity_applied"] is True
    assert meta_plain["inner_cavity_applied"] is False
    cavity_mask = meta_shaded["inner_cavity_mask"]
    assert cavity_mask is not None
    assert float(cavity_mask.max()) > 0.0
    contour = meta_shaded["inner_contour_dst"]

    # Recompute strict eroded interior independently.
    h, w = face.shape[:2]
    poly = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly, [np.rint(contour).astype(np.int32)], 255)
    dist = cv2.distanceTransform(poly, cv2.DIST_L2, 3)
    outside_support = (poly == 0) | (dist <= 2.0 + 1e-4)
    assert float(cavity_mask[outside_support].max()) == 0.0
    assert np.all(cavity_mask >= 0.0) and np.all(cavity_mask <= 1.0)

    # Shading delta vs plain warp exists only inside the cavity mask.
    delta = np.abs(out_shaded.astype(np.int16) - out_plain.astype(np.int16)).max(axis=2)
    assert int(delta.max()) > 0
    assert int(delta[cavity_mask <= 0.0].max()) == 0
    # Outer lip / donor lips (between inner and outer contour) untouched by shading.
    outer_poly = np.zeros((h, w), dtype=np.uint8)
    outer_pts = _lip_contour20(128.0, 178.0, 52.0, max(6.0, 52.0 * (0.32 * 0.65 + 0.14)))
    cv2.fillPoly(outer_poly, [np.rint(outer_pts).astype(np.int32)], 255)
    outer_ring = (outer_poly > 0) & (poly == 0)
    assert int(delta[outer_ring].max()) == 0
    # Cavity shading darkens bright teeth inside the open cavity.
    inside = cavity_mask > 0.5
    mean_plain = float(out_plain[inside].astype(np.float32).mean())
    mean_shaded = float(out_shaded[inside].astype(np.float32).mean())
    assert mean_shaded < mean_plain - 1.0
    # Monotone warp field: inverse Jacobian positive, no fold.
    off = meta_shaded["offsets"]
    src_x = np.arange(off["dx"].shape[1], dtype=np.float32)[None, :] + off["dx"]
    src_y = np.arange(off["dy"].shape[0], dtype=np.float32)[:, None] + off["dy"]
    det = np.gradient(src_x, axis=1) * np.gradient(src_y, axis=0) - np.gradient(
        src_x, axis=0
    ) * np.gradient(src_y, axis=1)
    assert float(det.min()) > 0.0


def test_closing_lips_cannot_resample_nose_eyes_or_chin_into_mouth() -> None:
    # Coloured landmarks far from the lips must not reappear as a second
    # mouth, even if the target aperture is nearly zero.
    face = np.full((256, 256, 3), 128, np.uint8)
    face[98:108] = (255, 0, 0)
    face[138:146] = (0, 0, 255)
    face[214:222] = (0, 255, 0)
    out, meta = mod.sync_mouth_expression_gated(
        face, face, None, target_landmarks=_synth_pts478(0.01),
        swapped_landmarks=_synth_pts478(0.34), zero_cutout_mode=True,
        warp_alpha=1.0, cavity_shading=False,
    )
    assert meta["applied"]
    np.testing.assert_array_equal(out, face)
    off = meta["offsets"]
    assert np.abs(off["dy"]).max() < 9
    assert np.abs(off["dy"][[0, -1]]).max() < 0.01


def test_closing_eyelids_cannot_pull_glasses_rim_through_the_iris() -> None:
    face = np.full((256, 256, 3), 128, np.uint8)
    face[84:90] = (0, 0, 0)
    face[118:122] = (0, 0, 0)
    out, meta = mod.sync_eyelid_and_gaze_3d(
        face, landmarks=_synth_pts478(eye_open=0.32), target_ear=(0.01, 0.01),
    )
    assert meta["applied"]
    np.testing.assert_array_equal(out, face)
    _assert_jacobian_positive(meta)
    assert np.abs(meta["offsets"]["left"]["dy"]).max() < 5


def test_mouth_closed_target_suppresses_donor_smile_teeth_leakage() -> None:
    src_smile = _synth_pts478(mouth_open=0.28)
    tgt_closed = _synth_pts478(mouth_open=0.02)
    pts_smile = _synth_pts68(mouth_open=0.28)
    face = _synth_face(pts_smile, teeth=True)
    # Ensure there really is a bright teeth streak before sync.
    inner_src = _lip_contour20(128.0, 178.0, 40.0, 40.0 * 0.28)
    x, y, w, h = cv2.boundingRect(inner_src)
    bright_before = int(np.count_nonzero(face[y : y + h, x : x + w].min(axis=2) > 225))
    assert bright_before > 20

    out, meta = mod.sync_mouth_expression_gated(
        face,
        np.full_like(face, 90),
        None,
        target_landmarks=tgt_closed,
        swapped_landmarks=src_smile,
        zero_cutout_mode=True,
        cavity_shading=True,
        warp_alpha=0.90,
    )
    assert meta["applied"] is True
    assert meta["zero_cutout_mode"] is True
    assert meta["cutout_ratio"] == 0.0
    assert meta["inner_cavity_applied"] is True
    assert meta["mar_after"] <= 0.04
    cavity_mask = meta["inner_cavity_mask"]
    assert cavity_mask is not None and float(cavity_mask.max()) > 0.0
    bright_after = int(
        np.count_nonzero((out.min(axis=2) > 225) & (cavity_mask > 0.0))
    )
    assert bright_after == 0
    # No white teeth streak leaks anywhere in the mouth area after closure.
    mouth_region = out[155:200, 90:170]
    assert int(np.count_nonzero(mouth_region.min(axis=2) > 225)) == 0
    # Shading support is strictly inside the (warped) inner lip contour.
    poly = np.zeros(face.shape[:2], dtype=np.uint8)
    cv2.fillPoly(poly, [np.rint(meta["inner_contour_dst"]).astype(np.int32)], 255)
    assert float(cavity_mask[poly == 0].max()) == 0.0


def test_mouth_legacy_68_api_compatibility() -> None:
    rng = np.random.default_rng(101)
    face = rng.integers(40, 200, (256, 256, 3), dtype=np.uint8)
    cv2.rectangle(face, (112, 171), (144, 185), (245, 245, 245), -1)
    target = np.full((256, 256, 3), 90, dtype=np.uint8)
    pts_t = _synth_pts68(mouth_open=0.04)
    pts_s = _synth_pts68(mouth_open=0.07)  # diff = 0.03 <= legacy 0.08
    out, meta = mod.sync_mouth_expression_gated(
        face, target, pts_t, mar_thresh=0.08, pts68_swapped_crop=pts_s
    )
    assert meta["applied"] is False
    assert meta["reason"] == "below_mar_gate"
    assert meta["mode"] == "legacy_68_tps"
    assert meta["zero_cutout_mode"] is False
    np.testing.assert_array_equal(out, face)

    # Omitting mar_thresh keeps the legacy 0.08 gate for 68-point callers.
    out_default, meta_default = mod.sync_mouth_expression_gated(
        face, target, pts_t, pts68_swapped_crop=pts_s
    )
    assert meta_default["applied"] is False
    assert meta_default["reason"] == "below_mar_gate"
    np.testing.assert_array_equal(out_default, face)

    # Legacy applied path still returns TPS metadata and preserves upper face.
    pts_open = _synth_pts68(mouth_open=0.28)
    out_legacy, meta_legacy = mod.sync_mouth_expression_gated(
        face, target, pts_t, mar_thresh=0.08, pts68_swapped_crop=pts_open
    )
    assert meta_legacy["applied"] is True
    assert meta_legacy["reason"] == "mar_gated_mouth_tps"
    assert meta_legacy["mode"] == "legacy_68_tps"
    assert meta_legacy["cutout_ratio"] == 0.0
    np.testing.assert_array_equal(out_legacy[:120, :], face[:120, :])

    # Configurable lower threshold (0.025) catches smaller syllable motion.
    pts_mid = _synth_pts68(mouth_open=0.07)  # diff 0.03 > 0.025
    _out_tight, meta_tight = mod.sync_mouth_expression_gated(
        face,
        target,
        pts_t,
        mar_thresh=mod.DEFAULT_MAR_GATE_TIGHT,
        pts68_swapped_crop=pts_mid,
    )
    assert mod.DEFAULT_MAR_GATE_TIGHT == pytest.approx(0.025)
    assert meta_tight["applied"] is True
    assert meta_tight["reason"] == "mar_gated_mouth_tps"


# ---------------------------------------------------------------------------
# Donor smile neutralization
# ---------------------------------------------------------------------------


def test_neutralize_donor_smile_fallback_never_imports_torch(monkeypatch) -> None:
    img = _synth_face(_synth_pts68(mouth_open=0.25), teeth=True, seed=11)
    pts_open = _synth_pts68(mouth_open=0.25)
    monkeypatch.setattr(
        mod,
        "detect_primary_face_details",
        lambda _bgr: ((40, 40, 176, 176), 0.98, pts_open[[36, 45, 30, 48, 54]]),
    )
    monkeypatch.setattr(mod, "refine_landmarks_68", lambda _b, _r, p5: (p5, pts_open))
    monkeypatch.setattr(mod, "liveportrait_neutralizer_available", lambda: False)
    out, meta = mod.neutralize_donor_mouth_liveportrait(img)
    assert meta["neutralized"] is False
    assert meta["reason"] == "liveportrait_unavailable"
    assert meta["donor_mar_before"] > 0.10
    np.testing.assert_array_equal(out, img)
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules


def test_neutralize_donor_smile_ort_backend_mouth_only_leakage_check(monkeypatch) -> None:
    pts_open = _synth_pts68(mouth_open=0.25)
    pts_closed = _synth_pts68(mouth_open=0.02)
    donor = _synth_face(pts_open, teeth=True, seed=17)
    # Add a distinct forehead/eye pattern that must survive untouched.
    cv2.rectangle(donor, (40, 40), (216, 88), (20, 200, 40), -1)
    eye_before = donor[90:120, 60:190].copy()
    forehead_before = donor[0:120, :].copy()

    class _FakeSession:
        def __init__(self, fn):
            self._fn = fn

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, _outputs, _feed):
            return self._fn()

    lmk_out = np.zeros((1, 203, 2), dtype=np.float32)
    lmk_out[0, 90] = [100.0, 100.0]
    lmk_out[0, 102] = [100.0, 112.0]
    lmk_out[0, 48] = [90.0, 105.0]
    lmk_out[0, 66] = [130.0, 105.0]
    fake_lp = {
        "backend": "ort_4d_onnx",
        "lmk": _FakeSession(lambda: [np.zeros((1, 1)), np.zeros((1, 1)), lmk_out]),
        "mot": _FakeSession(
            lambda: [
                np.zeros((1,), dtype=np.float32),
                np.zeros((1,), dtype=np.float32),
                np.zeros((1,), dtype=np.float32),
                np.zeros((1, 3), dtype=np.float32),
                np.zeros((1, 21, 3), dtype=np.float32),
                np.ones((1,), dtype=np.float32),
                np.zeros((1, 21, 3), dtype=np.float32),
            ]
        ),
        "app": _FakeSession(lambda: [np.zeros((1, 32, 16, 64, 64), dtype=np.float32)]),
        "lip": _FakeSession(lambda: [np.zeros((1, 63), dtype=np.float32)]),
        "wd": SimpleNamespace(
            decode=lambda _f_s, _x_s, _x_d: np.full(
                (512, 512, 3), (0.0, 255.0, 0.0), dtype=np.float32
            )
        ),
    }

    calls = {"refine": 0}

    def fake_refine(_bgr, _bbox, p5):
        calls["refine"] += 1
        pts = pts_open if calls["refine"] == 1 else pts_closed
        return p5, pts

    monkeypatch.setattr(
        mod,
        "detect_primary_face_details",
        lambda _bgr: ((40, 40, 176, 176), 0.98, pts_open[[36, 45, 30, 48, 54]]),
    )
    monkeypatch.setattr(mod, "refine_landmarks_68", fake_refine)
    monkeypatch.setattr(mod, "liveportrait_neutralizer_available", lambda: True)
    monkeypatch.setattr(mod, "_load_lp_neutralizer", lambda: fake_lp)

    out, meta = mod.neutralize_donor_mouth_liveportrait(donor)
    assert meta["neutralized"] is True
    assert meta["neutralizer_backend"] == "ort_4d_onnx"
    assert meta["reason"] == "liveportrait_lip_retarget"
    assert meta["donor_mar_before"] == pytest.approx(0.25, abs=0.02)
    assert meta["donor_mar_after"] == pytest.approx(0.02, abs=0.02)
    # Mouth-only composite: forehead, eyes and surrounding face stay bit-identical.
    np.testing.assert_array_equal(out[:120, :], forehead_before)
    np.testing.assert_array_equal(out[90:120, 60:190], eye_before)
    # Mouth centre received the neutralized LivePortrait render (green in BGR).
    center = out[178, 128]
    assert int(center[1]) > int(center[0]) + 40
    assert int(center[1]) > int(center[2]) + 40


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("roll", [-23.0, 0.0, 23.0])
def test_target_gaze_tracks_each_eye_in_its_own_frame(side, roll):
    mesh = _synth_pts478()
    target = mesh.copy()
    iris = (468, 473)[side]
    target[iris] += (1.4, -0.6)
    transform = cv2.getRotationMatrix2D((128, 104), roll, 1.25)
    target = cv2.transform(target[None], transform)[0]
    frame = np.full((256, 256, 3), 170, np.uint8)
    cv2.circle(frame, tuple(mesh[iris].astype(int)), 3, (35, 50, 65), -1)
    original = mesh.copy()
    out, meta = mod.sync_eyelid_and_gaze_3d(
        frame, landmarks=mesh, target_landmarks=target, track_target_gaze=True, include_maps=False,
    )
    assert meta["applied"] and meta["min_jacobian"] > 0.15
    assert meta["gaze_count"] == 1
    assert not np.array_equal(frame, out)
    np.testing.assert_allclose(meta["output_landmarks"][iris] - mesh[iris], (1.4, -0.6), atol=0.05)
    other = (468, 473)[1 - side]
    np.testing.assert_array_equal(meta["output_landmarks"][other], mesh[other])
    np.testing.assert_array_equal(mesh, original)


@pytest.mark.parametrize("case", ["closed", "inverted", "outside", "invalid", "missing", "low", "aligned"])
def test_target_gaze_drops_stale_shift_per_eye(case):
    mesh = _synth_pts478()
    target = mesh.copy()
    target[[468, 473], 0] += 1.5
    left = list(EYE_CONTOURS[0])
    if case == "closed":
        target[left, 1] = 104 + 0.2 * (target[left, 1] - 104)
    elif case == "inverted":
        target[left, 1] = 208 - target[left, 1]
    elif case == "outside":
        target[468, 0] += 24
    elif case == "invalid":
        target[468, 1] = np.nan
    elif case == "missing":
        target = target[:468]
    elif case == "aligned":
        target[468] = mesh[468]
    state = {"gaze": np.float32([[2, 1], [1.5, 0]])}
    _, meta = mod.sync_eyelid_and_gaze_3d(
        np.full((256, 256, 3), 135, np.uint8), landmarks=mesh,
        target_landmarks=target, track_target_gaze=True, gaze_state=state,
        iris_confidence=(0.3 if case == "low" else 1.0, 1.0),
    )
    assert meta["eyes"]["left"]["gaze_applied"] == [0, 0]
    np.testing.assert_array_equal(state["gaze"][0], [0, 0])
    assert meta["gaze_count"] == (0 if case == "missing" else 1)
    if case != "missing":
        assert meta["eyes"]["right"]["gaze_applied"] == pytest.approx([1.5, 0], abs=0.05)


def test_target_gaze_preserves_explicit_delta_and_does_not_chase_lid_height():
    mesh = _synth_pts478()
    target = _synth_pts478(eye_open=0.35)
    mesh[468, 1] += 1.0
    target[468, 1] += 1.25
    frame = np.full((256, 256, 3), 128, np.uint8)
    _, meta = mod.sync_eyelid_and_gaze_3d(
        frame, landmarks=mesh, target_landmarks=target, track_target_gaze=True,
    )
    assert meta["gaze_count"] == 0
    assert meta["eyes"]["left"]["lid_applied"]
    _, meta = mod.sync_eyelid_and_gaze_3d(
        frame, landmarks=mesh, target_landmarks=target, track_target_gaze=True, gaze_delta=(1.0, 0),
    )
    np.testing.assert_allclose(meta["gaze_filtered"], [[1.0, 0], [1.0, 0]])


def test_target_gaze_clears_on_invalid_source_contour():
    source = _synth_pts478()
    target = source.copy()
    state = {"gaze": np.float32([[2, 1], [1, 2]])}
    source[33] = np.nan
    _, meta = mod.sync_eyelid_and_gaze_3d(
        np.zeros((256, 256, 3), np.uint8), landmarks=source,
        target_landmarks=target, track_target_gaze=True, gaze_state=state,
    )
    assert not meta["applied"] and "gaze" not in state


def test_live_gaze_leaves_small_residuals_for_current_frame():
    source = _synth_pts478()
    target = _synth_pts478(eye_open=0.29)
    target[468, 0] += 4.0
    target[473, 0] += 1.5
    frame = np.random.default_rng(12).integers(0, 255, (256, 256, 3), np.uint8)
    out, info = mod.sync_eyelid_and_gaze_3d(
        frame, landmarks=source, target_landmarks=target,
        track_target_gaze=True, live_eye_crop=True,
    )
    assert info["gaze_count"] == 1
    assert info["eyes"]["left"]["gaze_applied"] == pytest.approx([1.9, 0.0], abs=0.001)
    assert not info["eyes"]["right"]["applied"]
    np.testing.assert_array_equal(out[:, 128:], frame[:, 128:])


@pytest.mark.parametrize("opening,expected", [(0.28, 0.18), (0.12, 0.12)])
def test_live_gaze_preserves_reusable_texture_during_blink(opening, expected):
    source = _synth_pts478(eye_open=opening)
    target = _synth_pts478(eye_open=0.01)
    frame = np.full((256, 256, 3), 120, np.uint8)
    for live in (False, True):
        _, info = mod.sync_eyelid_and_gaze_3d(
            frame, landmarks=source, target_landmarks=target,
            track_target_gaze=True, live_eye_crop=live,
        )
        assert info["gaze_count"] == 0
        for eye in info["eyes"].values():
            assert eye["lid_scale"] == pytest.approx(expected / opening if live else 0.18, abs=0.001)


def _liveportrait_fixture(tmp_path, monkeypatch):
    lp_dir = tmp_path.resolve() / "models" / "liveportrait"
    lp_dir.mkdir(parents=True)
    monkeypatch.setenv("IMAGEGUARD_LIVEPORTRAIT_DIR", str(lp_dir))
    monkeypatch.setenv("IMAGEGUARD_LP_4D_ONNX", str(lp_dir / "decoder.onnx"))
    monkeypatch.setenv("IMAGEGUARD_LP4D_PROVIDER", "cpu")
    monkeypatch.setattr(mod, "_LP_NEUTRALIZER_CACHE", None)
    return lp_dir


def test_liveportrait_availability_uses_ort_4d_without_torch(tmp_path, monkeypatch) -> None:
    lp_dir = _liveportrait_fixture(tmp_path, monkeypatch)
    for name in (*mod._LP_BASE_ONNX_FILES, "decoder.onnx"):
        with (lp_dir / name).open("xb") as f:
            f.write(b"x")
    assert mod.liveportrait_neutralizer_available() is True
    if importlib.util.find_spec("torch") is None:
        assert "torch" not in sys.modules

    monkeypatch.setenv("IMAGEGUARD_LP_4D_ONNX", str(lp_dir / "missing.onnx"))
    assert mod.liveportrait_neutralizer_available() is False


def test_liveportrait_never_uses_legacy_weights(tmp_path, monkeypatch) -> None:
    lp_dir = _liveportrait_fixture(tmp_path, monkeypatch)
    for name in (*mod._LP_BASE_ONNX_FILES, "warping_module.pth", "spade_generator.pth"):
        with (lp_dir / name).open("xb") as f:
            f.write(b"x")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)))
    assert mod.liveportrait_neutralizer_available() is False


def test_liveportrait_real_ort_graphs_no_torch_or_stale_decoder(tmp_path, monkeypatch) -> None:
    """Exercise session creation, shape contracts, model changes and failure on CPU."""
    import builtins

    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    lp_dir = _liveportrait_fixture(tmp_path, monkeypatch)

    def graph(name, inputs, shapes):
        def tensor(key, shape):
            return helper.make_tensor_value_info(key, TensorProto.FLOAT, shape)

        nodes, outputs = [], []
        for i, shape in enumerate(shapes):
            value = helper.make_tensor(f"shape{i}", TensorProto.INT64, [len(shape)], shape)
            nodes.append(helper.make_node("Constant", [], [f"dims{i}"], value=value))
            nodes.append(helper.make_node("ConstantOfShape", [f"dims{i}"], [f"out{i}"]))
            outputs.append(tensor(f"out{i}", shape))
        spec = helper.make_graph(nodes, name, [tensor(k, v) for k, v in inputs.items()], outputs)
        model = helper.make_model(spec, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
        onnx.checker.check_model(model)
        with (lp_dir / name).open("xb") as f:
            f.write(model.SerializeToString())

    feat, kp = [1, 32, 16, 64, 64], [1, 21, 3]
    rgb = {"image": [1, 3, 256, 256]}
    graph("appearance_feature_extractor.onnx", rgb, [feat])
    graph("motion_extractor.onnx", rgb, [[1], [1], [1], [1, 3], kp, [1], kp])
    graph("landmark.onnx", {"image": [1, 3, 224, 224]}, [[1], [1], [1, 203, 2]])
    graph("stitching_lip.onnx", {"input": [1, 65]}, [[1, 63]])
    graph("decoder.onnx", {"f_s": feat, "x_s": kp, "x_d": kp}, [[1, 3, 512, 512]])
    pts = _synth_pts68(mouth_open=0.25)
    donor = np.full((256, 256, 3), 180, np.uint8)
    anchors = pts[[36, 45, 30, 48, 54]]
    monkeypatch.setattr(mod, "detect_primary_face_details", lambda _: ((40, 30, 180, 190), 1.0, anchors))
    monkeypatch.setattr(mod, "refine_landmarks_68", lambda *a: (anchors, pts))
    imports = []
    original = builtins.__import__

    def watch(name, *args, **kwargs):
        if name.split(".")[0] == "torch" or name == "imageguard.forensics.ml.liveportrait.engine":
            imports.append(name)
            raise ImportError(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", watch)
    out, meta = mod.neutralize_donor_mouth_liveportrait(donor)
    assert meta["neutralized"] and meta["neutralizer_backend"] == "ort_4d_onnx"
    sessions = mod._load_lp_neutralizer()
    assert mod._load_lp_neutralizer() is sessions
    assert sessions["wd"].providers == ["CPUExecutionProvider"]
    for key in ("app", "mot", "lip", "lmk"):
        assert sessions[key].get_providers() == ["CPUExecutionProvider"]
    np.testing.assert_array_equal(out[:120], donor[:120])
    assert out[178, 128, 0] < 40
    # Changing the model must not reuse the working cached decoder.
    invalid = lp_dir / "invalid.onnx"
    with invalid.open("xb") as f:
        f.write(b"invalid")
    monkeypatch.setenv("IMAGEGUARD_LP_4D_ONNX", str(invalid))
    out, meta = mod.neutralize_donor_mouth_liveportrait(donor)
    assert not meta["neutralized"]
    np.testing.assert_array_equal(out, donor)
    assert not imports
