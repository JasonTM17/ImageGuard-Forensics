"""Output and decision-flag regressions for compositor performance work."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from imageguard.evaluation import tracker_compositor as tc
from imageguard.evaluation.face_mesh import (
    CHEEK_CONTOURS,
    EYE_CONTOURS,
    EYE_DETAIL_POINTS,
    IRIS_CENTERS,
    MESH_CONTROL_POINTS,
    mesh_anchors,
)
from imageguard.evaluation.face_renderer_3d import BlendWorkspace
from imageguard.evaluation.sh_relighting import SphericalHarmonicsRelighter


def _face_mesh() -> np.ndarray:
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(MESH_CONTROL_POINTS)] = (
        (75, 90), (105, 90), (90, 83), (90, 97),
        (151, 90), (181, 90), (166, 83), (166, 97),
        (128, 124), (128, 100), (111, 127), (145, 127),
        (106, 164), (150, 164), (128, 158), (128, 170),
        (128, 162), (128, 166), (108, 164), (148, 164),
        (118, 158), (138, 158), (118, 169), (138, 169),
        (128, 50), (65, 70), (191, 70), (60, 125),
        (196, 125), (73, 183), (183, 183), (128, 215),
    )
    angle = np.linspace(np.pi, -np.pi, 16, endpoint=False)
    for index, (center, aperture) in enumerate(((90, 7.0), (166, 7.0))):
        mesh[list(EYE_CONTOURS[index])] = np.column_stack(
            (center + 15 * np.cos(angle), 90 + aperture * np.sin(angle)),
        )
        mesh[list(EYE_DETAIL_POINTS[index][-3:])] = (
            (center - 8, 70), (center, 68), (center + 8, 70),
        )
        mesh[IRIS_CENTERS[index]] = (center, 90)
    return mesh


def _detail_reference(
    gray: np.ndarray,
    weights_h: np.ndarray,
    kernel: int,
    sigma: float,
    limit: float,
) -> np.ndarray | None:
    if not cv2.countNonZero(weights_h):
        return None
    weights = cv2.resize(weights_h, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    detail = cv2.GaussianBlur(gray, (kernel, kernel), sigma)
    detail = gray - detail
    detail = detail * weights
    detail = np.clip(detail, -limit, limit)
    return detail if float(np.max(np.abs(detail))) >= 0.5 else None


def _upscale_reference(
    face: np.ndarray,
    camera: np.ndarray,
    mask: np.ndarray,
    upscale: float,
    *,
    enable_deconv: bool = True,
    enable_grain: bool = True,
) -> tuple[np.ndarray, tuple[bool, bool]]:
    rh, rw = face.shape[:2]
    half = (rw // 2, rh // 2)
    sharpen = enable_deconv and np.isfinite(upscale) and upscale > 1.08
    grain = enable_grain and camera.shape == face.shape
    if not (sharpen or grain):
        return face.copy(), (False, False)
    mask_h = cv2.resize(mask, half, interpolation=cv2.INTER_AREA)
    face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY).astype(np.float32)
    total = None
    if sharpen:
        sigma = min(1.85, max(0.95, 0.58 * upscale))
        gain = min(0.65, (upscale - 1.05) * 0.48)
        up_w_h = np.clip((mask_h - 0.20) * (1.0 / 0.55), 0.0, 1.0) * gain
        total = _detail_reference(face_gray, up_w_h, 0, sigma, 10.0)
    did_deconv = total is not None
    did_grain = False
    if grain:
        cam_gray = cv2.cvtColor(camera, cv2.COLOR_BGR2GRAY).astype(np.float32)
        face_h = cv2.resize(face_gray, half, interpolation=cv2.INTER_AREA)
        cam_h = cv2.resize(cam_gray, half, interpolation=cv2.INTER_AREA)
        edge_h = cv2.morphologyEx(cam_h, cv2.MORPH_GRADIENT, None)
        edge_h = np.maximum(edge_h, cv2.morphologyEx(face_h, cv2.MORPH_GRADIENT, None))
        flat_h = np.clip((10.0 - edge_h) * (1.0 / 7.0), 0.0, 1.0)
        int_h = np.clip((mask_h - 0.65) * (1.0 / 0.30), 0.0, 1.0)
        int_h = int_h * flat_h * 0.30
        g_term = _detail_reference(cam_gray, int_h, 3, 0.75, 4.0)
        if g_term is not None:
            did_grain = True
            if total is None:
                total = g_term
            else:
                total = total + g_term
                if float(np.max(np.abs(total))) < 0.5:
                    return face.copy(), (False, False)
                total = np.clip(total, -12.0, 12.0)
    if total is None:
        return face.copy(), (False, False)
    total = np.rint(total)
    offset = np.clip(face.astype(np.float32) + total[:, :, None], 0.0, 255.0)
    return np.rint(offset).astype(np.uint8), (did_deconv, did_grain)


@pytest.mark.parametrize(
    ("enable_deconv", "enable_grain"),
    ((True, True), (True, False), (False, True), (False, False)),
)
def test_upscale_micrograin_matches_reference_for_effect_toggles(
    enable_deconv, enable_grain,
) -> None:
    rng = np.random.default_rng(123)
    h, w = 96, 104
    camera = rng.integers(95, 125, (h, w, 3), dtype=np.uint8)
    face = rng.integers(105, 145, (h, w, 3), dtype=np.uint8)
    face[:, :12] = 255
    face[:, 12:24] = 0
    mask = np.ones((h, w), np.float32)
    mask[:10] = 0.0
    mask[10:22] = 0.72
    mask[:, :6] = 0.1

    workspace = BlendWorkspace()
    actual = face.copy()
    flags = tc._apply_live_upscale_and_micrograin(
        actual, camera, mask, 2.3,
        enable_deconv=enable_deconv, enable_grain=enable_grain, workspace=workspace,
    )
    expected, expected_flags = _upscale_reference(
        face, camera, mask, 2.3,
        enable_deconv=enable_deconv, enable_grain=enable_grain,
    )
    assert flags == expected_flags
    np.testing.assert_array_equal(actual, expected)


def test_upscale_micrograin_strided_views_match_contiguous_reference() -> None:
    rng = np.random.default_rng(82)
    h, w = 85, 77
    camera = rng.integers(95, 113, (h, w, 3), dtype=np.uint8)
    mask = rng.random((h, w), dtype=np.float32)
    src = rng.integers(0, 256, (h, w * 2, 3), dtype=np.uint8)
    storage = src.copy()
    expected, expected_flags = _upscale_reference(
        src[:, ::2].copy(), camera, mask, 1.9,
    )

    for use_workspace in (False, True):
        workspace = BlendWorkspace() if use_workspace else None
        storage = src.copy()
        flags = tc._apply_live_upscale_and_micrograin(
            storage[:, ::2], camera, mask, 1.9, workspace=workspace,
        )
        assert flags == expected_flags
        np.testing.assert_array_equal(storage[:, ::2], expected)
        np.testing.assert_array_equal(storage[:, 1::2], src[:, 1::2])

    # Non-contiguous camera and mask inputs (padded views) match contiguous copies.
    camera_padded = rng.integers(95, 113, (h, w + 11, 3), dtype=np.uint8)
    mask_padded = rng.random((h, w + 9), dtype=np.float32)
    camera_view = camera_padded[:, :w]
    mask_view = mask_padded[:, 2:w + 2]
    face = rng.integers(100, 120, (h, w, 3), dtype=np.uint8)
    expected2, flags2 = _upscale_reference(
        face.copy(), camera_view.copy(), mask_view.copy(), 2.3,
    )
    actual = face.copy()
    actual_flags = tc._apply_live_upscale_and_micrograin(
        actual, camera_view, mask_view, 2.3, workspace=BlendWorkspace(),
    )
    assert actual_flags == flags2
    np.testing.assert_array_equal(actual, expected2)


def test_upscale_micrograin_skips_gray_and_blur_when_weights_are_zero(monkeypatch) -> None:
    face = np.full((64, 64, 3), 131, np.uint8)
    camera = np.full_like(face, 108)
    mask = np.full((64, 64), 0.1, np.float32)

    def unexpected(*_args, **_kwargs):
        pytest.fail("zero-weight masks must skip grayscale, blur, and morphology")

    monkeypatch.setattr(tc.cv2, "cvtColor", unexpected)
    monkeypatch.setattr(tc.cv2, "GaussianBlur", unexpected)
    monkeypatch.setattr(tc.cv2, "morphologyEx", unexpected)
    workspace = BlendWorkspace()
    assert tc._apply_live_upscale_and_micrograin(
        face, camera, mask, 2.0, workspace=workspace,
    ) == (False, False)
    np.testing.assert_array_equal(face, 131)


def _sh_comp() -> tc.FaceTrackerCompositor:
    comp = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    comp._sh_relighter = SphericalHarmonicsRelighter(
        ratio_min=0.78, ratio_max=1.26, min_samples=64, max_samples=160, ema_alpha=0.35,
    )
    comp._sh_ratio_small = None
    comp._blend_workspace = BlendWorkspace()
    comp._blend_workspace.borrow(1, 1)
    return comp


def _sh_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(41)
    h, w = 96, 104
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    camera = np.clip(
        np.dstack((
            95 + 0.35 * xx + 0.10 * yy,
            110 + 0.28 * yy,
            125 + 0.20 * xx - 0.12 * yy,
        )),
        35, 235,
    ).astype(np.uint8)
    face = np.clip(
        np.dstack((
            118 + 0.18 * xx,
            132 + 12 * np.sin(yy / 5.0),
            150 - 0.15 * yy,
        )),
        40, 235,
    ).astype(np.uint8)
    mask = np.zeros((h, w), np.float32)
    cv2.ellipse(mask, (w // 2, h // 2), (w // 3, h // 3), 0, 0, 360, 1.0, -1)
    mesh = rng.uniform((8.0, 6.0), (w - 8.0, h - 6.0), (478, 2)).astype(np.float32)
    depth = (
        0.11 * mesh[:, 0]
        - 0.08 * mesh[:, 1]
        + 2.0 * np.sin(mesh[:, 0] / 13.0)
        + 0.5 * np.cos(mesh[:, 1] / 9.0)
        + rng.normal(0.0, 0.4, 478)
    ).astype(np.float32)
    return face, camera, mask, mesh, depth


def test_sh_normals_cache_matches_recompute_and_accepts_strided_inputs(monkeypatch) -> None:
    face, camera, mask, mesh, depth = _sh_inputs()
    calls: list[int] = []
    original = tc._sh_normals_from_points

    # The public reconstruction path and the validated cache path agree bit-for-bit.
    pts = np.asarray(mesh[:468], dtype=np.float32)
    dep = np.asarray(depth[:468], dtype=np.float32).reshape(-1)
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(dep)
    np.testing.assert_array_equal(
        tc._reconstruct_sh_normals_grid(mesh, depth, 0, 0, face.shape[1], face.shape[0], grid=24),
        original(pts, dep, valid, 0, 0, face.shape[1], face.shape[0], 24),
    )

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tc, "_sh_normals_from_points", counted)

    cached_comp = _sh_comp()
    fresh_comp = _sh_comp()
    face_cached = face.copy()
    assert tc._apply_3d_sh_relighting(
        cached_comp, face_cached, camera, mask, mesh, depth, 0, 0,
    )
    assert len(calls) == 1
    face_fresh = face.copy()
    assert tc._apply_3d_sh_relighting(
        fresh_comp, face_fresh, camera, mask, mesh, depth, 0, 0,
    )
    assert len(calls) == 2
    np.testing.assert_array_equal(face_cached, face_fresh)

    # Force an odd recompute on identical geometry: one comp hits cache, one recomputes.
    for comp in (cached_comp, fresh_comp):
        comp._sh_step = 0
        comp._sh_ratio_small = None
    fresh_comp._sh_normals_cache = None
    before = len(calls)
    f_cached = face.copy()
    f_fresh = face.copy()
    assert tc._apply_3d_sh_relighting(
        cached_comp, f_cached, camera, mask, mesh, depth, 0, 0,
    )
    assert len(calls) == before
    assert tc._apply_3d_sh_relighting(
        fresh_comp, f_fresh, camera, mask, mesh, depth, 0, 0,
    )
    assert len(calls) == before + 1
    np.testing.assert_array_equal(f_cached, f_fresh)

    # A changed mesh invalidates both caches and reproduces the same output.
    moved = mesh.copy()
    moved[150, 0] += 6.0
    for comp in (cached_comp, fresh_comp):
        comp._sh_step = 0
        comp._sh_ratio_small = None
    fresh_comp._sh_normals_cache = None
    before = len(calls)
    m_cached = face.copy()
    m_fresh = face.copy()
    assert tc._apply_3d_sh_relighting(
        cached_comp, m_cached, camera, mask, moved, depth, 0, 0,
    )
    assert len(calls) == before + 1
    assert tc._apply_3d_sh_relighting(
        fresh_comp, m_fresh, camera, mask, moved, depth, 0, 0,
    )
    assert len(calls) == before + 2
    np.testing.assert_array_equal(m_cached, m_fresh)

    # Non-contiguous mesh/depth views behave exactly like contiguous copies.
    mesh_view = np.repeat(mesh, 2, axis=0)[::2]
    depth_view = np.repeat(depth, 2)[::2]
    assert not mesh_view.flags.c_contiguous
    assert not depth_view.flags.c_contiguous
    comp_view = _sh_comp()
    comp_contig = _sh_comp()
    out_view = face.copy()
    out_contig = face.copy()
    assert tc._apply_3d_sh_relighting(
        comp_view, out_view, camera, mask, mesh_view, depth_view, 0, 0,
    )
    assert tc._apply_3d_sh_relighting(
        comp_contig, out_contig, camera, mask, mesh, depth, 0, 0,
    )
    np.testing.assert_array_equal(out_view, out_contig)

    cached_comp.reset()
    assert cached_comp._sh_normals_cache is None


def _forehead_mesh(offset: float = 0.0) -> np.ndarray:
    mesh = np.zeros((478, 2), np.float32)
    indices = list(tc.BROW_CONTOURS[0] + tc.BROW_CONTOURS[1])
    mesh[indices, 0] = np.linspace(60, 220, len(indices))
    mesh[indices, 1] = 180.0 + offset
    return mesh


def test_forehead_transition_cache_is_exact_and_geometry_aware(monkeypatch) -> None:
    tc._forehead_transition.cache_clear()
    polyfit_calls: list[int] = []
    original = tc.np.polyfit

    def counted(*args, **kwargs):
        polyfit_calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tc.np, "polyfit", counted)
    mesh = _forehead_mesh()
    alpha = np.ones((300, 280), np.float32)

    assert tc._keep_camera_forehead(alpha, mesh, 0, 0, 100.0)
    assert len(polyfit_calls) == 1
    first = alpha.copy()

    # Identical geometry reuses the fitted transition without calling polyfit.
    alpha.fill(1.0)
    assert tc._keep_camera_forehead(alpha, mesh, 0, 0, 100.0)
    assert len(polyfit_calls) == 1
    np.testing.assert_array_equal(alpha, first)

    # Different geometry recomputes and matches an uncached evaluation bit-for-bit.
    moved = _forehead_mesh(offset=5.0)
    alpha.fill(1.0)
    assert tc._keep_camera_forehead(alpha, moved, 0, 0, 100.0)
    assert len(polyfit_calls) == 2
    moved_output = alpha.copy()
    tc._forehead_transition.cache_clear()
    alpha.fill(1.0)
    assert tc._keep_camera_forehead(alpha, moved, 0, 0, 100.0)
    assert len(polyfit_calls) == 3
    np.testing.assert_array_equal(alpha, moved_output)

    # ROI origin is part of the cache key.
    alpha.fill(1.0)
    assert tc._keep_camera_forehead(alpha, moved, 10, 0, 100.0)
    assert len(polyfit_calls) == 4
    tc._forehead_transition.cache_clear()

    # Invalid brow input still fails closed without touching alpha.
    bad = _forehead_mesh()
    bad[list(tc.BROW_CONTOURS[0]), 0] = np.nan
    untouched = alpha.copy()
    assert not tc._keep_camera_forehead(alpha, bad, 0, 0, 100.0)
    np.testing.assert_array_equal(alpha, untouched)


def test_add_cheek_detail_reuses_constant_kernel_and_matches_reference(monkeypatch) -> None:
    mesh = np.zeros((478, 2), np.float32)
    mesh[list(CHEEK_CONTOURS[0])] = [
        (10, 51), (21, 28), (58, 20), (95, 35), (94, 68), (62, 85), (16, 74),
    ]
    gray = np.tile(
        np.rint(124 + 10 * np.sin(np.arange(116) * np.pi / 3)), (106, 1),
    ).astype(np.uint8)
    camera = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    alpha = np.zeros(gray.shape, np.float32)
    alpha[40:55, 37:56] = 0.75
    face = np.full_like(camera, (1, 120, 254))
    expected = face.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # Reference (original math, no production helper calls).
    contour = mesh[list(CHEEK_CONTOURS[0])].astype(np.float32)
    contour -= (0, 0)
    x, y, w, h = cv2.boundingRect(contour)
    x0, y0 = max(0, x - 5), max(0, y - 5)
    x1, y1 = min(116, x + w + 5), min(106, y + h + 5)
    area = np.s_[y0:y1, x0:x1]
    region = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(region, [np.round(contour - (x0, y0)).astype(np.int32)], 255)
    skin = cv2.bitwise_and(region, cv2.compare(alpha[area], 0.75, cv2.CMP_GE))
    core = cv2.erode(skin, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    cx, cy, cw, ch = cv2.boundingRect(core)
    x0, y0 = x0 + cx, y0 + cy
    sample = camera[y0 - 5:y0 + ch + 5, x0 - 5:x0 + cw + 5]
    inner = np.s_[5:-5, 5:-5]
    luma = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    fine = cv2.GaussianBlur(luma, (5, 5), 0.65)
    coarse = cv2.GaussianBlur(luma, (11, 11), 2.0)
    detail = cv2.subtract(fine[inner], coarse[inner], dtype=cv2.CV_32F)
    gain = np.clip((10.0 - np.abs(detail)) / 5.0, 0.0, 1.0)
    grain = cv2.blur(cv2.absdiff(luma, fine).astype(np.float32), (7, 7))
    gain *= np.clip((3.0 - grain[inner]) / 1.8, 0.12, 1.0)
    core = core[cy:cy + ch, cx:cx + cw]
    feather = cv2.GaussianBlur(core, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT) / 255.0
    feather[core == 0] = 0.0
    delta = np.rint(detail * gain * feather * 0.9).astype(np.int16)
    core_region = np.s_[y0:y0 + ch, x0:x0 + cw]
    expected[core_region] = np.clip(
        expected[core_region].astype(np.int16) + delta[..., None], 0, 255,
    )

    def unexpected(*_args, **_kwargs):
        pytest.fail("cheek erosion must reuse the module structuring element")

    monkeypatch.setattr(tc.cv2, "getStructuringElement", unexpected)
    tc._add_cheek_detail(face, camera, alpha, mesh, 0, 0)
    np.testing.assert_array_equal(face, expected)


def _composite_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    base = np.clip(95.0 + 0.20 * (xx - 256.0) + 0.08 * (yy - 256.0), 40, 220)
    camera = np.clip(
        np.rint(np.dstack([base] * 3) + rng.normal(0, 2, (512, 512, 3))), 0, 255,
    ).astype(np.uint8)
    crop = rng.integers(90, 180, (256, 256, 3), dtype=np.uint8)
    for y in range(40, 220, 8):
        cv2.line(crop, (40, y), (216, y), (190, 190, 190), 1)
    mesh = _face_mesh()
    depth = np.linspace(-20.0, 20.0, len(mesh), dtype=np.float32)
    return camera, crop, mesh, depth, np.array(
        [[0.75, 0.0, 0.0], [0.0, 0.75, 0.0]], np.float32,
    )


def test_v2_composite_flags_and_output_locked_for_effect_toggles(monkeypatch) -> None:
    camera, crop, mesh, depth, crop_mat = _composite_scene()

    def render(enabled: bool) -> tuple[np.ndarray, dict[str, object]]:
        state_flag = "1" if enabled else "0"
        monkeypatch.setenv("IMAGEGUARD_LIVE_SH_RELIGHT", state_flag)
        monkeypatch.setenv("IMAGEGUARD_LIVE_UPSCALE_SHARPEN", state_flag)
        monkeypatch.setenv("IMAGEGUARD_LIVE_MICROGRAIN", state_flag)
        comp = tc.FaceTrackerCompositor(
            fade_seconds=0.0, coherent_3d_mode=True, live_relight=True,
        )
        comp.update(
            camera, mesh_anchors(mesh), face_crop=crop, crop_mat=crop_mat,
            crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
            mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth, generated_mesh=mesh,
        )
        out, state = comp.composite(
            camera, mesh_anchors(mesh), mesh_landmarks=mesh, mesh_current=True,
            mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth,
        )
        assert state == "pasted"
        return out, dict(comp.last_decision)

    out_on, decision_on = render(True)
    out_on_again, decision_on_again = render(True)
    out_off, decision_off = render(False)

    np.testing.assert_array_equal(out_on, out_on_again)
    assert decision_on == decision_on_again
    assert decision_on["sh_relight"] is True
    assert decision_on["upscale_sharpen"] is True
    assert decision_on["sensor_micrograin"] is True
    assert "sh_relight" not in decision_off
    assert "upscale_sharpen" not in decision_off
    assert "sensor_micrograin" not in decision_off
    assert decision_on["coherent_3d_mode"] is True
    assert decision_off["coherent_3d_mode"] is True
    assert decision_on["reason"] == decision_off["reason"] == "pasted"
    assert not np.array_equal(out_on, out_off)
    np.testing.assert_array_equal(out_on[-20:, -20:], camera[-20:, -20:])
    np.testing.assert_array_equal(out_off[-20:, -20:], camera[-20:, -20:])
