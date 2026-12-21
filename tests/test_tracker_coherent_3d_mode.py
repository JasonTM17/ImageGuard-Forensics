"""Phase 5/6 v2 coherent-3D compositor gate tests."""

from __future__ import annotations

import numpy as np
import pytest

from imageguard.evaluation import tracker_compositor as tc
from imageguard.evaluation.face_mesh import (
    EYE_CONTOURS,
    EYE_DETAIL_POINTS,
    IRIS_CENTERS,
    MESH_CONTROL_POINTS,
    mesh_anchors,
)


def _assert_ordered_grid(grid):
    dx = np.diff(grid, axis=1)
    dy = np.diff(grid, axis=0)
    for u in (dx[1:], dx[:-1]):
        for v in (dy[:, 1:], dy[:, :-1]):
            assert np.all(u[..., 0] * v[..., 1] > u[..., 1] * v[..., 0])


@pytest.mark.parametrize("shape,bad", [((8, 13), np.nan), ((1, 9), np.inf), ((7, 1), -np.inf)])
def test_ordered_offsets_invalid_vertical_motion_keeps_rigid_pose(shape, bad):
    field = np.full((*shape, 2), 0.5, np.float32)
    field[-1, -1, 1] = bad
    np.testing.assert_array_equal(tc._ordered_offsets(field), np.zeros_like(field))


@pytest.mark.parametrize("strength,keep", [(0.4249, True), (0.4251, False)])
@pytest.mark.parametrize("row,col", [(0, 0), (0, -1), (-1, 0), (-1, -1)])
def test_ordered_offsets_respect_corner_margin(strength, keep, row, col):
    field = np.zeros((9, 11, 2), np.float32)
    # One diagonal displacement gives det = 1 - 2*strength at just this corner.
    field[row, col] = (strength if col == 0 else -strength, strength if row == 0 else -strength)
    before = field.copy()
    fixed = tc._ordered_offsets(field)
    np.testing.assert_array_equal(field, before)
    assert (fixed is field) == keep
    y, x = np.indices(field.shape[:2], dtype=np.float32)
    _assert_ordered_grid(fixed + np.stack((x, y), axis=-1))


def test_ordered_offsets_overflow_cannot_certify_corners():
    # Finite coordinates, but the two float32 products give inf - inf.
    field = np.float32([[[0, 0], [4e19, 2e19]], [[2e19, 4e19], [6e19, 6e19]]])
    fixed = tc._ordered_offsets(field)
    assert fixed is not field
    assert np.isfinite(fixed).all()


@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_ordered_offsets_reject_nonfinite_repair(monkeypatch, local, dtype):
    field = np.zeros((16, 16, 2), dtype=dtype)
    field[3, 4, 0] = 2
    calls = []

    def overflow(grid, *_):
        calls.append(1)
        broken = np.zeros_like(grid)
        broken[4, 7, 0] = np.nan
        return broken

    if local:
        monkeypatch.setattr(tc, "_smooth_motion_cells", overflow)
    else:
        monkeypatch.setattr(tc.cv2, "GaussianBlur", overflow)
    result = tc._ordered_offsets(field, local_motion=local)
    np.testing.assert_array_equal(result, np.zeros_like(field))
    assert calls == [1]


def test_ordered_offsets_keep_large_ordered_shear_without_blur():
    field = np.zeros((17, 13, 2), np.float32)
    field[:, :, 0] = np.arange(17, dtype=np.float32)[:, None]
    assert tc._ordered_offsets(field) is field


@pytest.mark.parametrize("local", [False, True])
def test_ordered_offsets_skip_cross_planes_for_safe_shear(monkeypatch, local):
    y, x = np.indices((31, 39), dtype=np.float32)
    field = np.stack((0.3 * y, -0.4 * x), axis=-1)[:, 1:-1]
    before = field.copy()
    subtract = tc.cv2.subtract
    planes = []

    def record(left, right, **kwargs):
        planes.append(left.shape)
        return subtract(left, right, **kwargs)

    monkeypatch.setattr(tc.cv2, "subtract", record)
    assert tc._ordered_offsets(field, local_motion=local, tracked=local) is field
    np.testing.assert_array_equal(field, before)
    assert sorted(planes) == [(30, 37), (31, 36)]


@pytest.mark.parametrize("sign", [-1, 1])
def test_ordered_offsets_cross_shear_repairs_last_corner_only(sign):
    field = np.zeros((63, 81, 2), np.float32)
    # Diagonal derivatives are unchanged. The two cross terms alone cause
    # a reversal in the final cell, or excessive expansion in tracked mode.
    field[-1, :, 0] = 1.25
    field[:, -1, 1] = sign * 1.25
    before = field.copy()
    result = tc._ordered_offsets(field, local_motion=True, tracked=True)
    assert result is not field
    np.testing.assert_array_equal(field, before)
    np.testing.assert_array_equal(result[:20, :20], before[:20, :20])
    y, x = np.indices(field.shape[:2], dtype=np.float32)
    _assert_ordered_grid(result + np.stack((x, y), axis=-1))


@pytest.mark.parametrize("fold", [False, True])
def test_sample_grid_scratch_preserves_inversions_and_owns_no_result(monkeypatch, fold):
    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

    workspace = BlendWorkspace()
    h, w = 87, 119
    storage = workspace.borrow(h, w)
    storage.fill(np.nan)
    affine = tc.cv2.getRotationMatrix2D((40, 33), -28, 1.4)
    grid = tc.cv2.merge(tc._affine_crop_maps(affine, (w + 8, h), (8, 19)))[:, 4:-4]
    if fold:
        grid[41:45, 48:51, 0] += 5.5
    origin = (12, 19)
    before = grid.copy()
    expected = tc._ordered_sample_grid(grid, affine, origin)
    assert (expected is grid) != fold
    subtract = tc.cv2.subtract
    reused = []

    def check(*args, **kwargs):
        result = subtract(*args, **kwargs)
        if np.shares_memory(storage, result):
            reused.append(result.shape)
        return result

    monkeypatch.setattr(tc.cv2, "subtract", check)
    result = tc._ordered_sample_grid(grid, affine, origin, workspace=workspace)
    assert reused[:4] == [(h, w - 1)] * 2 + [(h - 1, w)] * 2
    storage.fill(np.nan)
    np.testing.assert_array_equal(grid, before)
    np.testing.assert_array_equal(result, expected)
    _assert_ordered_grid(result)


def test_motion_scratch_only_holds_transient_interleaved_warp(monkeypatch):
    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

    comp = tc.FaceTrackerCompositor(full_face=True, coherent_3d_mode=True, fade_seconds=0)
    camera = np.full((256, 256, 3), 110, np.uint8)
    mesh = _mesh()
    comp.update(
        camera, mesh_anchors(mesh), face_crop=camera, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
        motion_ref=tc.live_motion_reference(camera),
    )
    inverse = np.zeros((tc.LIVE_MOTION_SIZE, tc.LIVE_MOTION_SIZE, 2), np.float32)
    inverse[35:62, 57:65] = (0.21, -0.17)
    monkeypatch.setattr(comp, "_mesh_motion", lambda *_: inverse)
    mat = tc.cv2.getRotationMatrix2D((122, 137), -15, 1.2).astype(np.float32)
    size = (323, 287)
    args = camera, comp._patched, mat, mat, size, mesh, True
    expected = comp._live_motion_maps(*args)
    comp._blend_workspace = BlendWorkspace()
    storage = comp._blend_workspace.borrow(*size[::-1])
    storage.fill(np.nan)
    maps = comp._live_motion_maps(*args)
    assert np.count_nonzero(np.isfinite(storage)) == 2 * size[0] * size[1]
    storage.fill(np.nan)
    for actual, reference in zip(maps, expected, strict=True):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("angle", [34.0, -54.0, 72.0, -123.0, 164.0])
def test_grid_ordered_edges_avoid_full_determinant_planes(monkeypatch, angle):
    affine = tc.cv2.getRotationMatrix2D((31, 29), angle, 1.25)
    grid = tc.cv2.merge(tc._affine_crop_maps(affine, (73, 62), (7, 19)))
    grid[20:40, 29:48] += (0.07, -0.08)
    _assert_ordered_grid(grid)
    monkeypatch.setattr(
        tc.cv2, "multiply", lambda *_a, **_kw: pytest.fail("redundant determinant array"),
    )
    assert tc._ordered_sample_grid(grid, affine, (7, 19)) is grid


@pytest.mark.parametrize("sign", [-1, 1])
def test_grid_nearly_parallel_edges_still_check_the_rounded_products(sign):
    # The real determinant is positive, but both float32 products round to 1.
    # A bound computed at double precision must not certify this cell.
    step = np.float32(2**-15)
    u = np.float32([1, sign * (1 - step)])
    v = np.float32([sign * (1 + step), 1])
    grid = np.float32([[[0, 0], u], [v, u + v]])
    assert float(u[0]) * v[1].item() > float(u[1]) * v[0].item()
    assert u[0] * v[1] == u[1] * v[0]
    affine = np.eye(2, 3, dtype=np.float32)
    repaired = tc._ordered_sample_grid(grid, affine, (0, 0))
    assert repaired is not grid
    _assert_ordered_grid(repaired)


@pytest.mark.parametrize("corner", [(0, 0), (0, 68), (52, 0), (52, 68), (29, 30)])
def test_grid_repairs_only_affected_rows_and_preserves_border(monkeypatch, corner):
    affine = tc.cv2.getRotationMatrix2D((38, 30), -21.0, 1.12)
    origin = (5, 23)
    rigid = tc.cv2.merge(tc._affine_crop_maps(affine, (69, 53), origin))
    grid = rigid + np.random.default_rng(23).normal(0, 0.012, rigid.shape).astype(np.float32)
    y, x = corner
    grid[y, x] = grid[y, 1 if x == 0 else x - 1]
    before = grid.copy()
    calls = []
    blur = tc.cv2.GaussianBlur

    def measured(field, *args, **kwargs):
        calls.append(field.shape)
        return blur(field, *args, **kwargs)

    monkeypatch.setattr(tc.cv2, "GaussianBlur", measured)
    fixed = tc._ordered_sample_grid(grid, affine, origin)
    _assert_ordered_grid(fixed)
    np.testing.assert_array_equal(before, grid)
    unaffected = np.abs(np.arange(len(grid)) - y) > 5
    np.testing.assert_array_equal(fixed[unaffected], grid[unaffected])
    assert calls and all(h <= 12 and w == 69 for h, w, _ in calls)


@pytest.mark.parametrize("defect", ["steep", "flipped", "cross", "nan", "inf", "touching"])
def test_grid_fallback_checks_all_edges_and_seams(defect):
    affine = tc.cv2.getRotationMatrix2D((13, 9), 61.0 if defect == "steep" else 0, 1.0)
    rigid = tc.cv2.merge(tc._affine_crop_maps(affine, (29, 21), (0, 0)))
    grid = rigid.copy()
    if defect == "flipped":
        grid = grid[:, ::-1].copy()
    elif defect == "cross":
        grid[3, 5] += (0.57, 0.57)
        grid[-3, -4] -= (0.56, 0.56)
    elif defect in ("nan", "inf"):
        grid[-1, -1, 1] = float(defect)
    elif defect == "touching":
        grid[9:12, 8:16, 0] -= 3.5
    fixed = tc._ordered_sample_grid(grid, affine, (0, 0))
    _assert_ordered_grid(fixed)
    if defect in ("nan", "inf", "steep"):
        np.testing.assert_array_equal(fixed, rigid)


def test_grid_double_repairs_fold_without_mixing_depths():
    affine = np.eye(2, 3, dtype=np.float64)
    grid = tc.cv2.merge(tc._affine_crop_maps(affine, (29, 21), (0, 0))).astype(np.float64)
    grid[8, 13] = grid[8, 12]
    fixed = tc._ordered_sample_grid(grid, affine, (0, 0))
    assert fixed.dtype == grid.dtype
    _assert_ordered_grid(fixed)
    np.testing.assert_array_equal(fixed[-1], grid[-1])


@pytest.mark.parametrize("height", [1, 2])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_grid_sheared_infinite_edge_falls_back_to_finite_camera_pose(height, dtype):
    affine = np.float32([[1, 0, 0], [0, 1, 0]])
    grid = dtype([[[0, 0], [1, 0]], [[-1, 1], [0, np.inf]]])[-height:]
    # When both rows are present, the corner determinants are 1 or +inf.
    fixed = tc._ordered_sample_grid(grid, affine, (0, 0))
    assert np.isfinite(fixed).all()
    assert fixed.dtype == grid.dtype
    np.testing.assert_array_equal(fixed, tc.cv2.merge(tc._affine_crop_maps(affine, (2, height), (0, 0))))


def _mesh() -> np.ndarray:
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
            (center + 15 * np.cos(angle), 90 + aperture * np.sin(angle))
        )
        mesh[list(EYE_DETAIL_POINTS[index][-3:])] = (
            (center - 8, 70), (center, 68), (center + 8, 70),
        )
        mesh[IRIS_CENTERS[index]] = (center, 90)
    return mesh


def _motion_sampler(monkeypatch, current, coherent, *, flow_fallback=False):
    comp = tc.FaceTrackerCompositor(full_face=True, coherent_3d_mode=coherent, fade_seconds=0)
    camera = np.full((256, 256, 3), 110, np.uint8)
    mesh = _mesh()
    rigid = np.eye(2, 3, dtype=np.float32)
    comp.update(
        camera, mesh_anchors(mesh), face_crop=camera, crop_mat=rigid,
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
        motion_ref=tc.live_motion_reference(camera),
    )
    n = tc.LIVE_MOTION_SIZE
    offsets = np.zeros((n, n, 2), np.float32)
    if flow_fallback:
        monkeypatch.setattr(comp, "_mesh_motion", lambda *_: None)
    method = "_mesh_motion" if current and not flow_fallback else "_flow_motion"
    monkeypatch.setattr(comp, method, lambda *_: offsets)

    def sample():
        maps = comp._live_motion_maps(
            camera, comp._patched, rigid, rigid, (256, 256), mesh, current,
        )
        assert maps is not None
        return tc.cv2.merge(maps)

    return offsets, sample


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("current", [True, False])
@pytest.mark.parametrize("direction", [-1, 1])
def test_rapid_motion_full_face_preserves_sampling_order(monkeypatch, current, direction, coherent):
    # A turned cheek becomes visible along a depth boundary. A sharp jump in
    # the residual can reverse adjacent samples even with a valid rigid pose.
    offsets, sample = _motion_sampler(monkeypatch, current, coherent)
    rigid = np.eye(2, 3, dtype=np.float32)
    identity = sample()
    np.testing.assert_array_equal(identity, tc.cv2.merge(tc._affine_crop_maps(rigid, (256, 256), (0, 0))))
    offsets[40:88, 42:86, 0] = direction * 9
    before = offsets.copy()
    moved = sample()
    _assert_ordered_grid(moved)
    np.testing.assert_array_equal(offsets, before)
    assert (moved[128, 128, 0] - identity[128, 128, 0]) * direction > 1
    np.testing.assert_array_equal(moved[:20], identity[:20])
    offsets.fill(0)
    np.testing.assert_array_equal(sample(), identity)


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
def test_rapid_motion_limits_local_compression_and_expansion_without_moving_far_eye(
    monkeypatch, direction, coherent,
):
    field, sample = _motion_sampler(monkeypatch, True, coherent)
    field[43:47, 82:86, 1] = 0.25
    before = sample()
    field[:, 27:43, 0] = direction * np.linspace(4.0, 0.25, 16)
    after = sample()
    _assert_ordered_grid(after)
    assert np.max(np.diff(after[100, :, 0])) < 3.0
    assert before[90, 166, 1] > 90
    np.testing.assert_array_equal(after[:, 150:], before[:, 150:])


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("jump", [-0.8, 1.6])
@pytest.mark.parametrize("direction", [-1, 1])
def test_late_motion_area_tapers_only_unconfirmed_motion(monkeypatch, jump, direction, coherent):
    grids = []
    for current, fallback in ((True, False), (False, False), (True, True)):
        offsets, sample = _motion_sampler(monkeypatch, current, coherent, flow_fallback=fallback)
        # One sharp step in an otherwise gradual motion field can flatten a
        # moving eye even if the samples never reverse. Mirror for both turns.
        ramp = np.zeros(offsets.shape[1], np.float32)
        ramp[30:40] = np.linspace(jump, jump / 10, 10)
        offsets[..., 0] = ramp if direction == 1 else -ramp[::-1]
        offsets[45:50, 61:65, 1] = 0.2
        grids.append(sample())
    exact, tracked, fallback_flow = grids
    # A fresh observation can still fail to fit. In that case both paths
    # estimate motion from optical flow and need identical safeguards.
    np.testing.assert_array_equal(fallback_flow, tracked)
    dx = np.diff(exact[128, :, 0])
    assert (dx.min() if jump < 0 else dx.max()) == pytest.approx(1 + jump, abs=1e-4)
    tracked_dx = np.diff(tracked[128, :, 0])
    assert tracked_dx.min() > 0.28
    assert tracked_dx.max() < 2.3
    assert exact[96, 126, 1] > 96
    np.testing.assert_array_equal(tracked[:, 110:146], exact[:, 110:146])


@pytest.mark.parametrize("current", [False, True])
@pytest.mark.parametrize("fit", [False, True])
def test_rapid_motion_v1_checks_rotated_grid_at_rgb_lookup(monkeypatch, current, fit):
    comp = tc.FaceTrackerCompositor(full_face=True, coherent_3d_mode=False, fade_seconds=0)
    camera = np.full((256, 256, 3), 110, np.uint8)
    mesh = _mesh()
    rigid = tc.cv2.getRotationMatrix2D((128.5, 128.5), -45, 1).astype(np.float32)
    rigid[:, 2] -= 0.5
    moved = tc.cv2.transform(mesh[None], rigid)[0]
    comp.update(
        camera, mesh_anchors(mesh), face_crop=np.full_like(camera, 180),
        crop_mat=np.eye(2, 3, dtype=np.float32), crop_mask=np.ones((256, 256), np.float32),
        mesh_landmarks=mesh, motion_ref=tc.live_motion_reference(camera),
        crop_fit_offsets=np.zeros((256, 256, 2), np.float32) if fit else None,
    )
    n = tc.LIVE_MOTION_SIZE
    offsets = np.zeros((n, n, 2), np.float32)
    # Pure shear has unit determinant on the coarse grid. At a rotated
    # peak, two neighbouring image samples both fall away from the ridge.
    offsets[n // 2, :, 0] = 2
    monkeypatch.setattr(comp, "_mesh_motion" if current else "_flow_motion", lambda *_: offsets)
    monkeypatch.setattr(tc, "umeyama_similarity", lambda *_: rigid.copy())
    grids = []
    remap = tc.cv2.remap

    def capture(image, mx, my, *args, **kwargs):
        if image is comp._patched.face_rgb:
            grids.append(mx.copy() if my is None else tc.cv2.merge((mx, my)))
        return remap(image, mx, my, *args, **kwargs)

    monkeypatch.setattr(tc.cv2, "remap", capture)
    _, state = comp.composite(camera, mesh_anchors(moved), mesh_landmarks=moved, mesh_current=current)
    assert state == "pasted" and len(grids) == 1
    _assert_ordered_grid(grids[0])


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("stage", ["motion", "fit"])
def test_rapid_motion_uniform_offsets_stay_uniform_across_crop_edge(monkeypatch, coherent, stage):
    comp = tc.FaceTrackerCompositor(
        full_face=True, coherent_3d_mode=coherent, fade_seconds=0, max_jump=2,
    )
    camera = np.full((384, 384, 3), 110, np.uint8)
    crop = np.full((256, 256, 3), 180, np.uint8)
    mesh = _mesh()
    moved = mesh + 64
    rigid = np.float32([[1, 0, 64], [0, 1, 64]])
    motion = np.zeros((tc.LIVE_MOTION_SIZE, tc.LIVE_MOTION_SIZE, 2), np.float32)
    fit = np.zeros((256, 256, 2), np.float32)
    if stage == "motion":
        motion[:] = (4, -2)
    else:
        fit[:] = (8, -4)
    comp.update(
        camera, mesh_anchors(mesh), face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
        motion_ref=tc.live_motion_reference(crop), crop_fit_offsets=fit,
    )
    monkeypatch.setattr(comp, "_flow_motion", lambda *_: motion)
    monkeypatch.setattr(tc, "umeyama_similarity", lambda *_: rigid.copy())
    inspected = []
    ordered = tc._ordered_sample_grid

    def check(grid, matrix, origin, **kwargs):
        # Include the feather outside the square crop. Zero-padding a
        # displacement here would produce a false seam and move the nose.
        assert origin[0] < 64 and origin[1] < 64
        expected = tc.cv2.merge(tc._affine_crop_maps(matrix, grid.shape[1::-1], origin))
        np.testing.assert_allclose(grid, expected + np.float32([8, -4]), atol=1e-4)
        inspected.append(True)
        return ordered(grid, matrix, origin, **kwargs)

    monkeypatch.setattr(tc, "_ordered_sample_grid", check)
    out, state = comp.composite(camera, mesh_anchors(moved), mesh_landmarks=moved, mesh_current=False)
    assert state == "pasted" and inspected
    np.testing.assert_array_equal(out[:32], camera[:32])
    np.testing.assert_array_equal(out[:, -32:], camera[:, -32:])


def test_coherent_3d_mode_defaults_follow_env_and_explicit_flag(monkeypatch) -> None:
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v1")
    assert tc.FaceTrackerCompositor().coherent_3d_mode is False
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    assert tc.FaceTrackerCompositor().coherent_3d_mode is True
    assert tc.FaceTrackerCompositor(coherent_3d_mode=False).coherent_3d_mode is False


@pytest.mark.parametrize("pipeline", ["v1", "v2"])
@pytest.mark.parametrize("eye_setting", [None, "0", "1"])
def test_studio_clear_glass_eye_switch_invalidates_old_texture(
    qtbot, monkeypatch, tmp_path, pipeline, eye_setting,
):
    from PySide6.QtCore import QSettings

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets import camera_utils
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", pipeline)
    prefs = QSettings(str(tmp_path / "studio-test.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(camera_utils, "_settings", lambda: prefs)
    prefs.setValue("live/swap_eyes", 1)
    if eye_setting is None:
        monkeypatch.delenv("IMAGEGUARD_LIVE_SWAP_EYES", raising=False)
    else:
        monkeypatch.setenv("IMAGEGUARD_LIVE_SWAP_EYES", eye_setting)
    monkeypatch.setenv("IMAGEGUARD_LIVE_RECHECK_LENSES", "1")
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
    qtbot.addWidget(dlg)
    pts = np.float32([[80, 74], [160, 74], [120, 92], [95, 120], [145, 120]])
    mesh = np.zeros((478, 2), np.float32)
    mesh[[33, 133, 362, 263]] = [[66, 74], [94, 74], [146, 74], [174, 74]]
    frame = np.full((164, 240, 3), 170, np.uint8)
    for x in (80, 160):
        tc.cv2.rectangle(frame, (x - 34, 45), (x + 34, 107), (32, 32, 32), 4)
        tc.cv2.ellipse(frame, (x, 74), (13, 5), 0, 0, 360, (40, 40, 40), -1)
    tc.cv2.line(frame, (114, 68), (126, 68), (24, 24, 24), 5)
    crop = np.full_like(frame, (25, 90, 180))
    try:
        initial = eye_setting != "0"
        assert dlg.chk_swap_eyes.isChecked() == initial
        assert int(prefs.value("live/swap_eyes")) == 1
        for enabled in (initial, not initial, initial):
            if enabled != dlg.chk_swap_eyes.isChecked():
                prior = dlg._live_swap_gen
                dlg.chk_swap_eyes.setChecked(enabled)
                assert dlg._live_comp is None and dlg._live_swap_gen > prior
            comp = dlg._live_compositor()
            assert not dlg.chk_virtual_cam.isChecked()
            assert comp.eyewear.rim_only == enabled
            assert comp.eyewear.keep_lenses == enabled
            assert comp.eyewear.protect_rims == enabled
            assert comp.eyewear.recheck_lenses
            comp._live_relight = False
            comp.update(crop, pts, face_crop=crop, crop_mat=np.eye(2, 3),
                        crop_mask=np.ones(frame.shape[:2], np.float32))
            for current in (True, False):
                result, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=current)
                assert state == "pasted"
                if enabled:
                    assert comp.last_decision["camera_rim"]
                else:
                    assert not comp.last_decision.get("camera_rim")
                for x in (80, 160):
                    np.testing.assert_array_equal(result[74, x], crop[74, x])
                np.testing.assert_array_equal(result[68, 120], (frame if enabled else crop)[68, 120])
            covered = frame.copy()
            tc.cv2.rectangle(covered, (44, 70), (116, 160), (126, 99, 78), -1)
            result, _ = comp.composite(covered, pts)
            np.testing.assert_array_equal(result[90, 80], (covered if enabled else crop)[90, 80])
    finally:
        dlg.close()


def test_studio_remembers_clear_glass_choice_without_changing_camera(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    from imageguard.core.config import load_thresholds
    from imageguard.services.analysis_service import AnalysisService
    from imageguard.ui.widgets import camera_utils
    from imageguard.ui.widgets.live_demo_dialog import LiveDemoStudioDialog

    prefs = QSettings(str(tmp_path / "studio-choices.ini"), QSettings.Format.IniFormat)
    monkeypatch.setattr(camera_utils, "_settings", lambda: prefs)
    monkeypatch.delenv("IMAGEGUARD_LIVE_SWAP_EYES", raising=False)
    monkeypatch.setattr(LiveDemoStudioDialog, "_kick_mesh_prewarm", lambda _self: None)
    camera_utils.save_preferred_camera(0)
    for wanted in (False, True, False):
        dlg = LiveDemoStudioDialog(AnalysisService(load_thresholds()), out_dir=tmp_path)
        qtbot.addWidget(dlg)
        try:
            assert dlg.chk_swap_eyes.isChecked() == wanted
            assert dlg._live_compositor().eyewear.rim_only == wanted
            assert not dlg.chk_virtual_cam.isChecked()
            dlg.chk_swap_eyes.click()
            assert camera_utils.load_preferred_camera(3) == 0
        finally:
            dlg.close()


@pytest.mark.parametrize("missing_at", [0.05, 0.10, 0.15])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("recovered,expected", [(12, 12), (36, 48), (0, -6)])
def test_velocity_after_a_prediction_uses_only_measured_motion(
    monkeypatch, direction, recovered, expected, missing_at,
):
    """A missed frame cannot make the stopped head bounce back on the next miss."""
    clock = [10.0]
    monkeypatch.setattr(tc.time, "perf_counter", lambda: clock[0])
    tracker = tc.FaceTrackerCompositor(coherent_3d_mode=True, fade_seconds=0, max_jump=1.15, hold_grace=2)
    mesh = _mesh()
    points = mesh_anchors(mesh)
    camera = np.full((256, 256, 3), 60, np.uint8)
    crop = np.full_like(camera, 160)
    tracker.update(
        camera, points, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones(camera.shape[:2], np.float32), mesh_landmarks=mesh, generated_mesh=mesh,
    )

    def render(dt, shift):
        clock[0] += dt
        moved = mesh + np.float32((direction * shift, 0)) if shift is not None else None
        _, state = tracker.composite(
            camera, mesh_anchors(moved) if moved is not None else None,
            mesh_landmarks=moved, mesh_current=moved is not None,
        )
        return state

    assert render(0.0, 0) == render(0.1, 12) == render(missing_at, None) == "pasted"
    predicted = 12 + missing_at * 120
    np.testing.assert_allclose(tracker._last_pts, points + (direction * predicted, 0), atol=1e-4)
    assert render(0.2 - missing_at, recovered) == render(0.1, None) == "pasted"
    np.testing.assert_allclose(tracker._last_pts, points + (direction * expected, 0), atol=1e-4)
    assert render(0.1, None) == "pasted"
    assert render(0.1, None) == "none"


@pytest.mark.parametrize("gap,expected", [(0.1, 27), (0.55, 18)])
def test_velocity_does_not_catch_up_held_frames_in_one_step(monkeypatch, gap, expected):
    clock = [10.0]
    monkeypatch.setattr(tc.time, "perf_counter", lambda: clock[0])
    tracker = tc.FaceTrackerCompositor(
        coherent_3d_mode=True, fade_seconds=0, max_jump=1.15, max_missed_frames=2, hold_grace=6,
        smooth=True,
    )
    mesh = _mesh()
    points = mesh_anchors(mesh)
    camera = np.full((256, 448, 3), 60, np.uint8)
    tracker.update(
        camera, points, face_crop=camera[:, :256], crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh, generated_mesh=mesh,
    )

    def render(dt, shift):
        clock[0] += dt
        moved = mesh + np.float32((shift, 0)) if shift is not None else None
        _, state = tracker.composite(
            camera, mesh_anchors(moved) if moved is not None else None,
            mesh_landmarks=moved, mesh_current=moved is not None,
        )
        assert state == "pasted"
        return tracker._last_pts.copy()

    render(0, 0)
    render(0.1, 9)
    stopped = render(0.1, 18)
    np.testing.assert_array_equal(render(0.1, None), stopped)
    np.testing.assert_array_equal(render(0.1, None), stopped)
    np.testing.assert_allclose(render(gap, None), points + (expected, 0), atol=1e-4)
    np.testing.assert_array_equal(render(0.05, 18), stopped)
    for _ in range(3):
        np.testing.assert_allclose(render(0.1, None), stopped, atol=1e-4)


@pytest.mark.parametrize("missed,grace", [(0, 2), (2, 6)])
@pytest.mark.parametrize("reseed", [False, True])
def test_velocity_does_not_cross_lost_track(monkeypatch, missed, grace, reseed):
    clock = [10.0]
    monkeypatch.setattr(tc.time, "perf_counter", lambda: clock[0])
    tracker = tc.FaceTrackerCompositor(
        coherent_3d_mode=True, fade_seconds=0, max_jump=1.15, max_missed_frames=missed, hold_grace=grace,
    )
    points = mesh_anchors(_mesh())
    camera = np.full((256, 448, 3), 60, np.uint8)
    tracker.update(camera, points)
    assert tracker.composite(camera, points)[1] == "pasted"
    clock[0] += 0.05
    assert tracker.composite(camera, points + (9, 0))[1] == "pasted"
    for _ in range(missed + grace):
        clock[0] += 1 / 30
        assert tracker.composite(camera, None)[1] == "pasted"
    clock[0] += 1 / 30
    assert tracker.composite(camera, None)[1] == "none"
    stopped = points + (36, 0)
    if reseed:
        clock[0] += 0.02
        tracker.update(camera, stopped)
    clock[0] += 0.03
    assert tracker.composite(camera, stopped)[1] == "pasted"
    for _ in range(missed + 1):
        clock[0] += 0.1
        assert tracker.composite(camera, None)[1] == "pasted"
        np.testing.assert_allclose(tracker._last_pts, stopped, atol=1e-4)


@pytest.mark.parametrize("interruption", ["long_gap", "jump"])
def test_velocity_must_restart_after_tracking_break(monkeypatch, interruption):
    clock = [10.0]
    monkeypatch.setattr(tc.time, "perf_counter", lambda: clock[0])
    tracker = tc.FaceTrackerCompositor(coherent_3d_mode=True, fade_seconds=0, max_jump=1.15, hold_grace=2)
    points = mesh_anchors(_mesh())
    camera = np.full((256, 448, 3), 60, np.uint8)
    tracker.update(camera, points)
    assert tracker.composite(camera, points)[1] == "pasted"
    clock[0] += 0.1
    last = points + np.float32((12, 0))
    assert tracker.composite(camera, last)[1] == "pasted"
    if interruption == "jump":
        clock[0] += 0.1
        assert tracker.composite(camera, last + (150, 0))[1] == "held"
        assert tracker.composite(camera, None)[1] == "held"
    else:
        clock[0] += 0.6
    clock[0] += 0.1
    assert tracker.composite(camera, last)[1] == "pasted"
    clock[0] += 0.1
    assert tracker.composite(camera, None)[1] == "pasted"
    np.testing.assert_allclose(tracker._last_pts, last, atol=1e-4)


@pytest.mark.parametrize("coherent", [False, True])
def test_large_jump_with_fresh_mesh_does_not_paste_at_predicted_position_in_v2(coherent) -> None:
    source = _mesh()
    camera = np.full((256, 448, 3), 80, np.uint8)
    comp = tc.FaceTrackerCompositor(
        fade_seconds=0.0, max_jump=1.15, hold_grace=6, coherent_3d_mode=coherent,
    )
    comp.update(
        camera, mesh_anchors(source), face_crop=np.full((256, 256, 3), 150, np.uint8),
        crop_mat=np.eye(2, 3, dtype=np.float32), crop_mask=np.ones((256, 256), np.float32),
        mesh_landmarks=source, generated_mesh=source,
    )

    def render(dx):
        mesh = source + np.float32((dx, 0))
        return comp.composite(camera, mesh_anchors(mesh), mesh_landmarks=mesh, mesh_current=True)

    assert render(0)[1] == "pasted"
    before = comp._last_pts.copy()
    out, state = render(140)
    if not coherent:
        assert state == "pasted" and comp.last_decision["extrapolated"]
        return
    assert state == "held" and comp.last_decision["reason"] == "jump_too_far"
    assert out is camera
    assert comp.composite(camera, None)[1] == "held"
    np.testing.assert_array_equal(comp._last_pts, before)
    assert render(12)[1] == "pasted"
    assert not comp.last_decision["extrapolated"]
    np.testing.assert_allclose(comp._last_pts, before + np.float32((12, 0)))


def _mesh_with_oval():
    # Populate every contour point before translating the mesh. Otherwise
    # the unused (0, 0) entries become coincident vertices inside the frame.
    mesh = _mesh()
    angles = np.linspace(0, 2 * np.pi, len(tc.FACE_OVAL_CONTOUR), endpoint=False)
    mesh[list(tc.FACE_OVAL_CONTOUR)] = np.column_stack(
        (128 + 88 * np.sin(angles), 128 - 105 * np.cos(angles))
    )
    return mesh


def test_idle_worker_overlaps_current_oval_and_matches_serial_pixels(monkeypatch):
    import threading

    mesh = _mesh_with_oval()
    target = mesh * 2
    rng = np.random.default_rng(41)
    camera = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    face = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    monkeypatch.delenv("IMAGEGUARD_LIVE_RECHECK_LENSES", raising=False)
    monkeypatch.setenv("IMAGEGUARD_LIVE_KEEP_LENSES", "1")
    calls = []
    dilate = tc.cv2.dilate
    owner = threading.get_ident()

    def observe(image, kernel, *args, **kwargs):
        if image.ndim == 2 and min(image.shape) > 160:
            calls.append(threading.get_ident())
        return dilate(image, kernel, *args, **kwargs)

    monkeypatch.setattr(tc.cv2, "dilate", observe)

    def render(parallel):
        comp = tc.FaceTrackerCompositor(
            coherent_3d_mode=True, fade_seconds=0, parallel_lenses=parallel,
        )
        try:
            comp.update(
                camera, mesh_anchors(target), face_crop=face,
                crop_mat=np.float32([[0.5, 0, 0], [0, 0.5, 0]]),
                crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=target,
                generated_mesh=mesh, crop_fit_offsets=np.zeros((256, 256, 2), np.float32),
            )
            out, state = comp.composite(
                camera, mesh_anchors(target), mesh_landmarks=target, mesh_current=True,
            )
            assert state == "pasted"
            return out
        finally:
            comp.reset()

    expected = render(False)
    assert calls and set(calls) == {owner}
    calls.clear()
    np.testing.assert_array_equal(render(True), expected)
    assert any(tid != owner for tid in calls)


def test_idle_worker_cubic_odd_height_reflection_and_busy_fallback(monkeypatch):
    import threading

    rng = np.random.default_rng(731)
    face = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    grid = rng.uniform(-5, 261, (327, 285, 2)).astype(np.float32)
    reference = tc.cv2.remap(
        face, grid, None, tc.cv2.INTER_CUBIC, borderMode=tc.cv2.BORDER_REFLECT_101,
    )
    native = tc.cv2.remap
    calls = []

    def observe(src, coords, *args, **kwargs):
        calls.append((len(coords), threading.get_ident()))
        return native(src, coords, *args, **kwargs)

    monkeypatch.setattr(tc.cv2, "remap", observe)
    worker = tc.LensWorker()
    release = threading.Event()
    try:
        np.testing.assert_array_equal(tc._sample_fitted_face(face, grid, worker), reference)
        assert sorted(h for h, _ in calls) == [163, 164]
        assert len({tid for _, tid in calls}) == 2
        calls.clear()

        def pending():
            release.wait(3)

        job = worker.submit_if_idle(pending)
        assert job is not None
        np.testing.assert_array_equal(tc._sample_fitted_face(face, grid, worker), reference)
        assert not job.done() and calls == [(327, threading.get_ident())]
    finally:
        release.set()
        worker.close()


def test_coherent_3d_mode_skips_frankenstein_cutout_helpers_and_uses_fast_blend(
    monkeypatch,
) -> None:
    mesh = _mesh()
    image = np.full((256, 256, 3), 60, np.uint8)
    image[80:180, 70:190] = 150
    camera = np.full((256, 256, 3), 80, np.uint8)
    camera[80:180, 70:190] = 110

    def forbidden(*_a, **_k):
        raise AssertionError("Frankenstein cutout helper must not run in v2 coherent mode")

    monkeypatch.setattr(tc, "_preserve_revealed_cheeks", forbidden)
    monkeypatch.setattr(tc, "_keep_visible_mouth", forbidden)
    monkeypatch.setattr(tc, "_keep_visible_eyes", forbidden)

    blend_calls = []
    from imageguard.evaluation import face_renderer_3d as fr

    def fake_blend(donor, cam, mask, *, out=None, workspace=None):
        assert isinstance(workspace, fr.BlendWorkspace)
        blend_calls.append((donor.shape, cam.shape, mask.shape))
        ref = donor if out is None else out
        np.copyto(ref, donor)
        return ref

    monkeypatch.setattr(fr, "fast_two_band_blend_roi", fake_blend)

    comp = tc.FaceTrackerCompositor(
        fade_seconds=0.0,
        model_eyes=True,
        coherent_3d_mode=True,
    )
    anchors = mesh_anchors(mesh)
    comp.update(
        camera,
        anchors,
        face_crop=image,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones(image.shape[:2], np.float32),
        mesh_landmarks=mesh,
        generated_mesh=mesh,
        mesh_view=(0.0, 0.0, 1.0),
        mesh_depth=np.zeros(478, np.float32),
    )
    out, state = comp.composite(
        camera,
        anchors,
        mesh_landmarks=mesh,
        mesh_current=True,
        mesh_view=(0.0, 0.0, 1.0),
        mesh_depth=np.zeros(478, np.float32),
    )
    assert state == "pasted"
    assert out.shape == camera.shape
    assert comp.last_decision.get("coherent_3d_mode") is True
    assert comp.last_decision.get("frankenstein_cutout_ratio") == 0.0
    assert blend_calls, "v2 coherent mode must use fast_two_band_blend_roi"
    assert int(out[130, 130, 0]) > 140


def test_studio_recovers_soft_eye_detail_without_bleeding_onto_skin_or_occlusions():
    import cv2

    mesh = _mesh()
    face = np.full((256, 256, 3), (118, 141, 158), np.uint8)
    for x in (90, 166):
        cv2.circle(face, (x, 90), 5, (36, 59, 76), -1)
    cv2.line(face, (50, 200), (170, 200), (20, 20, 20), 3)
    face = cv2.GaussianBlur(face, (9, 9), 1.45)
    baseline = face.copy()
    alpha = np.ones(face.shape[:2], np.float32)
    alpha[:, 127:] = 0
    tc._restore_feature_detail(face, alpha, mesh, 0, 0, 76.0)
    np.testing.assert_array_equal(face[:, 127:], baseline[:, 127:])
    np.testing.assert_array_equal(face[185:], baseline[185:])
    assert cv2.norm(face, baseline, cv2.NORM_INF) <= 12
    def sharpness(img):
        return cv2.Sobel(img[84:97, 80:101, 1], cv2.CV_32F, 1, 0).std()
    assert sharpness(face) > sharpness(baseline) * 1.1


@pytest.mark.parametrize("coherent", [False, True])
@pytest.mark.parametrize("dx", [-9, 9])
def test_tracked_detail_keeps_focus_without_claiming_a_fresh_mesh(coherent, dx):
    import cv2

    mesh = _mesh()
    # Translation must move a complete oval. Unset vertices at (0, 0)
    # otherwise become valid border points and clip the left eye and mouth.
    oval = np.linspace(0, 2 * np.pi, len(tc.FACE_OVAL_CONTOUR), endpoint=False)
    mesh[list(tc.FACE_OVAL_CONTOUR)] = np.column_stack((128 + 76 * np.sin(oval), 126 - 94 * np.cos(oval)))
    angle = np.linspace(np.pi, -np.pi, 20, endpoint=False)
    for indices, width, height in ((tc.OUTER_LIP_CONTOUR, 26, 11), (tc.INNER_LIP_CONTOUR, 20, 1)):
        mesh[list(indices)] = np.column_stack((128 + width * np.cos(angle), 164 + height * np.sin(angle)))
    face = np.full((256, 256, 3), 155, np.uint8)
    for x in (90, 166):
        cv2.circle(face, (x, 90), 5, (66, 66, 66), -1)
    cv2.line(face, (109, 164), (147, 164), (70, 70, 70), 3)
    face = cv2.GaussianBlur(face, (9, 9), 1.45)
    camera = np.full_like(face, 110)
    comp = tc.FaceTrackerCompositor(
        full_face=True, coherent_3d_mode=coherent, fade_seconds=0, smooth=False,
    )
    comp.update(
        camera, mesh_anchors(mesh), face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh, generated_mesh=mesh,
        crop_fit_offsets=np.zeros((256, 256, 2), np.float32), motion_ref=tc.live_motion_reference(camera),
    )
    moved = mesh + np.float32((dx, 0))
    anchors = mesh_anchors(moved)
    fresh, state = comp.composite(camera, anchors, mesh_landmarks=moved, mesh_current=True)
    assert state == "pasted"
    assert min(comp.last_decision["eye_alpha"]) > 0.95
    tracked, state = comp.composite(camera, anchors, mesh_landmarks=moved, mesh_current=False)
    assert state == "pasted"
    assert not comp.last_decision["mesh_current"] and not comp.last_decision.get("fit_3d")
    assert "eye_alpha" not in comp.last_decision

    def contrast(img, x, y):
        roi = img[y - 7:y + 8, x + dx - 11:x + dx + 12, 0].astype(np.float32)
        return (cv2.GaussianBlur(roi, (3, 3), 0.55) - cv2.GaussianBlur(roi, (0, 0), 1.6)).std()

    for x, y in ((90, 90), (166, 90), (128, 164)):
        assert contrast(fresh, x, y) > 1
        assert 0.93 <= contrast(tracked, x, y) / contrast(fresh, x, y) <= 1.03
    assert comp.last_decision.get("tracked_detail")
    wrong = moved.copy()
    wrong[61, 0] += 24
    comp.composite(camera, anchors, mesh_landmarks=wrong, mesh_current=False)
    assert not comp.last_decision.get("tracked_detail")
    comp.composite(camera, None, mesh_landmarks=moved, mesh_current=False)
    assert not comp.last_decision.get("tracked_detail")
    # All five landmarks agree, but the actual sample grid misses the face.
    offsets = np.zeros((256, 256, 2), np.float32)
    # An interior displacement remains smooth even with fixed crop edges.
    offsets[..., 0] = 18 * np.sin(np.linspace(0, np.pi, 256))
    comp.update(
        camera, mesh_anchors(mesh), face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh, generated_mesh=mesh,
        crop_fit_offsets=offsets, motion_ref=tc.live_motion_reference(camera),
    )
    displaced, state = comp.composite(camera, anchors, mesh_landmarks=moved, mesh_current=False)
    assert state == "pasted" and comp.last_decision.get("motion_correction")
    assert displaced[90, 90 + dx, 0] > 140
    assert not comp.last_decision.get("tracked_detail")


@pytest.mark.parametrize("far", [0, 1])
def test_tracked_detail_tapers_on_foreshortened_eye_and_lips(far):
    mesh = _mesh()
    angle = np.linspace(np.pi, -np.pi, 20, endpoint=False)
    mesh[list(tc.OUTER_LIP_CONTOUR)] = np.column_stack((128 + 23 * np.cos(angle), 164 + 9 * np.sin(angle)))
    before = np.full((256, 256, 3), 110, np.uint8)
    before[::4] = 165
    alpha = np.ones((256, 256), np.float32)
    far_x, near_x = (90, 166) if far == 0 else (166, 90)
    changes = []
    for ratio in (1.0, 0.65, 0.5):
        turned = mesh.copy()
        eye = list(EYE_CONTOURS[far])
        turned[eye, 0] = far_x + (mesh[eye, 0] - far_x) * ratio
        face = before.copy()
        tc._restore_feature_detail(face, alpha, turned, 0, 0, 76.0, tracked=True)
        delta = np.abs(face.astype(int) - before)
        changes.append([delta[90, far_x, 0], delta[90, near_x, 0], delta[164, 128, 0]])
    frontal, oblique, profile = changes
    assert frontal[0] > oblique[0] > profile[0] == 0
    assert frontal[1] == oblique[1] == profile[1] > 0
    assert frontal[2] > oblique[2] > profile[2] == 0


def test_tracked_detail_skips_teeth_skin_and_occlusions():
    mesh = _mesh()
    angle = np.linspace(np.pi, -np.pi, 20, endpoint=False)
    for indices, width, height in ((tc.OUTER_LIP_CONTOUR, 36, 21), (tc.INNER_LIP_CONTOUR, 29, 15)):
        mesh[list(indices)] = np.column_stack((128 + width * np.cos(angle), 164 + height * np.sin(angle)))
    face = np.full((256, 256, 3), 110, np.uint8)
    face[::4] = 165
    alpha = np.ones((256, 256), np.float32)
    alpha[:, 145:] = 0
    before = face.copy()
    tc._restore_feature_detail(face, alpha, mesh, 0, 0, 76.0, tracked=True)
    assert np.any(face[87:93, 82:99] != before[87:93, 82:99])
    np.testing.assert_array_equal(face[:, 145:], before[:, 145:])
    np.testing.assert_array_equal(face[156:172, 116:140], before[156:172, 116:140])
    np.testing.assert_array_equal(face[110:135], before[110:135])


def test_open_mouth_detail_reduces_glare_without_whitening_tongue_or_darkening_gaps():
    mesh = _mesh()
    angle = np.linspace(np.pi, -np.pi, 20, endpoint=False)
    for indices, width, height in ((tc.OUTER_LIP_CONTOUR, 36, 21), (tc.INNER_LIP_CONTOUR, 29, 15)):
        mesh[list(indices)] = np.column_stack((128 + width * np.cos(angle), 164 + height * np.sin(angle)))
    face = np.full((256, 256, 3), (69, 66, 99), np.uint8)
    face[155:163, 109:148] = (121, 128, 139)
    face[157:160, 119:122] = (236, 238, 239)
    face[156:163, 126:128] = (48, 45, 59)
    alpha = np.ones(face.shape[:2], np.float32)
    alpha[:, 138:] = 0
    before = face.copy()
    tc._restore_feature_detail(face, alpha, mesh, 0, 0, 76.0)
    change = face.astype(np.int16) - before
    assert 2 <= change[159, 132].mean() <= 12
    assert -12 <= change[158, 120].mean() <= -2
    assert abs(change[159, 126].mean()) <= 1
    np.testing.assert_array_equal(face[166:171, 119:135], before[166:171, 119:135])
    np.testing.assert_array_equal(face[:, 138:], before[:, 138:])
    np.testing.assert_array_equal(face[157:162, 116:136, 2].astype(int) - face[157:162, 116:136, 0],
                                  before[157:162, 116:136, 2].astype(int) - before[157:162, 116:136, 0])


def test_clear_lens_exposure_softens_bright_eyes_without_copying_camera_pixels():
    face = np.full((256, 256, 3), (165, 145, 138), np.uint8)
    camera = np.full_like(face, 68)
    camera[90, 90] = 235
    face[90, 88] = 245
    baseline = face.copy()
    mask = np.ones(face.shape[:2], np.float32)
    mask[:, 130:] = 0
    tc._balance_lens_exposure(face, camera, mask, _mesh(), 0, 0)
    assert 95 < int(face[90, 90, 1]) < 135
    assert face[90, 90, 1] == face[90, 91, 1]
    assert int(face[90, 88, 1]) == 245
    np.testing.assert_array_equal(face[:, 130:], baseline[:, 130:])
    np.testing.assert_array_equal(face[120:], baseline[120:])
    balanced = baseline.copy()
    tc._balance_lens_exposure(balanced, baseline, mask, _mesh(), 0, 0)
    np.testing.assert_array_equal(balanced, baseline)


def test_v1_keeps_legacy_blend_path(monkeypatch) -> None:
    mesh = _mesh()
    image = np.full((256, 256, 3), 60, np.uint8)
    camera = np.full((256, 256, 3), 80, np.uint8)
    from imageguard.evaluation import face_renderer_3d as fr

    monkeypatch.setattr(
        fr,
        "fast_two_band_blend_roi",
        lambda *_a, **_k: pytest.fail("v1 must keep cv2.blendLinear"),
    )
    comp = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=False)
    anchors = mesh_anchors(mesh)
    comp.update(
        camera,
        anchors,
        face_crop=image,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones(image.shape[:2], np.float32),
    )
    _out, state = comp.composite(camera, anchors)
    assert state == "pasted"
    assert "coherent_3d_mode" not in comp.last_decision


def test_v2_defaults_to_native_closeup_resolution(monkeypatch) -> None:
    monkeypatch.delenv("IMAGEGUARD_LIVE_CLOSEUP_RENDER", raising=False)
    assert tc.live_closeup_render_enabled(coherent_3d_mode=False) is True
    assert tc.live_closeup_render_enabled(coherent_3d_mode=True) is False
    comp_v1 = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=False)
    comp_v2 = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    assert comp_v1._closeup_render is True
    assert comp_v2._closeup_render is False


@pytest.mark.parametrize("stride", [None, 1, 2, -1])
def test_lighting_pixels_match_reference_without_full_float_rounding(monkeypatch, stride):
    from types import SimpleNamespace

    rng = np.random.default_rng(27)
    storage = rng.integers(0, 256, (71, 150, 3), np.uint8)
    untouched = storage.copy()
    if stride is None:
        face = storage.copy()
    else:
        face = storage[:, 2:-2:stride] if stride > 0 else storage[:, -3:1:-1]
    assert face.flags.c_contiguous == (stride is None)
    camera = np.full_like(face, 140)
    mask = rng.uniform(0.4, 1.3, face.shape[:2]).astype(np.float32)
    mask[:, :4] = 0.0
    mask.flags.writeable = False
    ratio = rng.uniform(0.78, 1.26, (24, 24, 3)).astype(np.float32)
    ratio[:, :8] = (1.25, 0.875, 1.125)
    ratio.flags.writeable = False
    lighting = SimpleNamespace(
        update_donor=lambda *_: True, update_target=lambda *_: True, has_lighting=True,
        light_ratio=lambda *_: ratio, min_luma=30.0, max_luma=245.0,
    )
    coarse = tc.cv2.resize(ratio, face.shape[1::-1], interpolation=tc.cv2.INTER_LINEAR)
    gain = 1.0 + (coarse - 1.0) * (np.clip(mask, 0.0, 1.0) * 0.65)[:, :, None]
    expected = np.clip(np.rint(face.astype(np.float32) * gain), 0.0, 255.0).astype(np.uint8)
    rounding = np.rint
    rounded = []

    def measure(values, *args, **kw):
        rounded.append(values.shape)
        return rounding(values, *args, **kw)

    monkeypatch.setattr(tc.np, "rint", measure)
    assert tc._apply_3d_sh_relighting(
        SimpleNamespace(_sh_relighter=lighting, _sh_ratio_small=None), face, camera, mask, _mesh(),
        np.linspace(-10, 10, 478, dtype=np.float32), 0, 0,
    )
    np.testing.assert_array_equal(face, expected)
    np.testing.assert_array_equal(storage[:, :2], untouched[:, :2])
    np.testing.assert_array_equal(storage[:, -2:], untouched[:, -2:])
    assert face.shape not in rounded


def test_lighting_reuses_blend_workspace_without_borrowing_mask_or_ratio(monkeypatch):
    from types import SimpleNamespace

    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

    workspace = BlendWorkspace()
    shape = (167, 159)
    scratch = workspace.borrow(*shape)
    assert scratch is not None
    scratch.fill(np.nan)
    rng = np.random.default_rng(175)
    face = rng.integers(0, 256, (*shape, 3), np.uint8)
    camera = np.full_like(face, 128)
    mask = rng.uniform(0.4, 1.2, (167, 173)).astype(np.float32)[:, 7:-7]
    mask[:, :8] = 0.0
    mask.setflags(write=False)
    ratio = rng.uniform(0.78, 1.26, (24, 24, 3)).astype(np.float32)
    ratio.setflags(write=False)
    lighting = SimpleNamespace(
        update_donor=lambda *_: True, update_target=lambda *_: True, has_lighting=True,
        light_ratio=lambda *_: ratio,
    )
    comp = SimpleNamespace(_sh_relighter=lighting, _sh_ratio_small=None, _blend_workspace=workspace)
    coarse = tc.cv2.resize(ratio, shape[::-1], interpolation=tc.cv2.INTER_LINEAR)
    gain = 1.0 + (coarse - 1.0) * (np.clip(mask, 0.0, 1.0) * 0.65)[:, :, None]
    resize, merge = tc.cv2.resize, tc.cv2.merge
    borrowed = []

    def record(func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            if result.shape == face.shape:
                borrowed.append(np.shares_memory(scratch, result))
            return result
        return wrapper

    monkeypatch.setattr(tc.cv2, "resize", record(resize))
    monkeypatch.setattr(tc.cv2, "merge", record(merge))
    for _ in range(2):
        expected = np.clip(np.rint(face * gain), 0, 255).astype(np.uint8)
        assert tc._apply_3d_sh_relighting(
            comp, face, camera, mask, _mesh(), np.linspace(-10, 10, 478, dtype=np.float32), 0, 0,
        )
        scratch.fill(np.nan)  # The blend is free to reuse every channel immediately.
        assert comp._sh_ratio_small is ratio
        np.testing.assert_array_equal(face, expected)
    assert borrowed == [True, True, True, True]


def test_grain_pixels_use_byte_edges_and_keep_sensor_detail(monkeypatch):
    rng = np.random.default_rng(51)
    cam = rng.integers(116, 125, (87, 95, 3), np.uint8)
    cam[:, 43:46] = 200
    face = rng.integers(118, 123, cam.shape, np.uint8)
    mask = rng.uniform(0.5, 1.2, cam.shape[:2]).astype(np.float32)
    mask.flags.writeable = False
    gray = tc.cv2.cvtColor(cam, tc.cv2.COLOR_BGR2GRAY).astype(np.float32)
    source = tc.cv2.cvtColor(face, tc.cv2.COLOR_BGR2GRAY).astype(np.float32)
    grain = gray - tc.cv2.GaussianBlur(gray, (3, 3), 0.75)
    morph = tc.cv2.morphologyEx
    edges = np.maximum(*(morph(g, tc.cv2.MORPH_GRADIENT, None) for g in (gray, source)))
    flat = np.clip((10.0 - edges) / 7.0, 0.0, 1.0)
    interior = np.clip((mask - 0.65) / 0.30, 0.0, 1.0)
    delta = np.rint(np.clip(grain * 0.30 * flat * interior, -4.0, 4.0))
    expected = np.clip(face + delta[:, :, None], 0, 255).astype(np.uint8)
    assert np.any(expected != face)
    depths = []

    def measure(image, *a, **kw):
        depths.append(image.dtype)
        return morph(image, *a, **kw)

    monkeypatch.setattr(tc.cv2, "morphologyEx", measure)
    assert tc._apply_live_sensor_micrograin(face, cam, mask)
    np.testing.assert_array_equal(face, expected)
    assert depths == [np.uint8, np.uint8]


@pytest.mark.parametrize("gap", ["dark", "covered", "no_depth"])
@pytest.mark.parametrize("valid_frames", [1, 2])
def test_lighting_gap_cannot_reapply_last_success_every_other_frame(gap, valid_frames):
    comp = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    mesh = _mesh()
    depth = np.linspace(-18, 18, len(mesh), dtype=np.float32)
    mask = np.ones((256, 256), np.float32)
    lit = np.full((256, 256, 3), 90, np.uint8)
    dark = np.zeros_like(lit)

    def apply(camera, coverage, z):
        face = np.full_like(camera, 135)
        applied = tc._apply_3d_sh_relighting(comp, face, camera, coverage, mesh, z, 0, 0)
        return applied, face

    for _ in range(valid_frames):
        assert apply(lit, mask, depth)[0]
    assert comp._sh_ratio_small is not None
    coverage = np.zeros_like(mask) if gap == "covered" else mask
    z = np.full_like(depth, np.nan) if gap == "no_depth" else depth
    camera = dark if gap == "dark" else lit
    for _ in range(3):
        applied, face = apply(camera, coverage, z)
        assert not applied and np.all(face == 135)
        assert comp._sh_ratio_small is None
    assert apply(lit, mask, depth)[0]


def test_lighting_gap_discards_cached_ratio_when_compositor_loses_mesh():
    comp = tc.FaceTrackerCompositor(
        fade_seconds=0.0, coherent_3d_mode=True, live_relight=True,
    )
    mesh = _mesh()
    anchors = mesh_anchors(mesh)
    depth = np.linspace(-18, 18, len(mesh), dtype=np.float32)
    camera = np.full((256, 256, 3), 90, np.uint8)
    comp.update(
        camera, anchors, face_crop=np.full_like(camera, 135),
        crop_mat=np.eye(2, 3, dtype=np.float32), crop_mask=np.ones((256, 256), np.float32),
        mesh_landmarks=mesh, mesh_depth=depth, mesh_view=(0.0, 0.0, 1.0), generated_mesh=mesh,
    )
    comp.composite(
        camera, anchors, mesh_landmarks=mesh, mesh_depth=depth,
        mesh_current=True, mesh_view=(0.0, 0.0, 1.0),
    )
    assert comp.last_decision.get("sh_relight") and comp._sh_ratio_small is not None
    comp.composite(camera, anchors, mesh_current=False)
    assert not comp.last_decision.get("sh_relight")
    assert comp._sh_ratio_small is None


def test_v2_applies_sh_relighting_and_sensor_micrograin() -> None:
    mesh = _mesh()
    depth = np.linspace(-18.0, 18.0, len(mesh), dtype=np.float32)
    _yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    rng = np.random.default_rng(123)
    # Camera has directional side lighting + subtle sensor grain.
    cam_base = np.clip(95.0 + 0.28 * (xx - 128.0), 40.0, 220.0)
    cam_grain = rng.normal(0.0, 3.0, size=(256, 256)).astype(np.float32)
    camera = np.clip(
        np.rint(np.dstack([cam_base + cam_grain, cam_base + cam_grain, cam_base + cam_grain])),
        0,
        255,
    ).astype(np.uint8)
    # Swapped crop is flatly lit with zero grain.
    flat_face = np.full((256, 256, 3), 135, dtype=np.uint8)
    comp = tc.FaceTrackerCompositor(
        fade_seconds=0.0, coherent_3d_mode=True, live_relight=True
    )
    anchors = mesh_anchors(mesh)
    comp.update(
        camera,
        anchors,
        face_crop=flat_face,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32),
        mesh_landmarks=mesh,
        mesh_view=(0.0, 0.0, 1.0),
        mesh_depth=depth,
        generated_mesh=mesh,
    )
    out, state = comp.composite(
        camera,
        anchors,
        mesh_landmarks=mesh,
        mesh_current=True,
        mesh_view=(0.0, 0.0, 1.0),
        mesh_depth=depth,
    )
    assert state == "pasted"
    assert comp.last_decision.get("sh_relight") is True
    assert comp.last_decision.get("sensor_micrograin") is True
    assert out.shape == camera.shape and out.dtype == np.uint8
    # Relighting should push the right cheek brighter than the left cheek.
    assert float(out[120:145, 160:185].mean()) > float(out[120:145, 70:95].mean()) + 2.0


@pytest.mark.parametrize(
    ("scale", "sharpen", "grain", "camera_width"),
    [(2.0, False, False, 64), (1.08, True, False, 64), (np.nan, True, True, 63)],
)
def test_v2_inactive_upscale_and_micrograin_skip_image_work(
    monkeypatch, scale, sharpen, grain, camera_width,
) -> None:
    face = np.full((64, 64, 3), 131, np.uint8)
    camera = np.full((64, camera_width, 3), 108, np.uint8)
    mask = np.ones((64, 64), np.float32)

    def unexpected(*args, **kwargs):
        pytest.fail("inactive detail effects must skip grayscale and resampling")

    monkeypatch.setattr(tc.cv2, "cvtColor", unexpected)
    monkeypatch.setattr(tc.cv2, "resize", unexpected)
    assert tc._apply_live_upscale_and_micrograin(
        face, camera, mask, scale, enable_deconv=sharpen, enable_grain=grain,
    ) == (False, False)
    assert np.all(face == 131)


@pytest.mark.parametrize("shape", [(105, 94), (112, 127), (106, 98)])
@pytest.mark.parametrize("sharpen,grain", [(True, False), (False, True), (True, True)])
def test_detail_workspace_keeps_effects_separate(monkeypatch, shape, sharpen, grain):
    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

    h, w = shape
    rng = np.random.default_rng(123)
    workspace = BlendWorkspace()
    storage = workspace.borrow(h, w)
    storage.fill(np.nan)
    # Padded camera input and smooth skin with fine noise activate the
    # grain path. Strong edges also exercise the deconvolution cap.
    camera = rng.integers(119, 132, (h, w + 11, 3), dtype=np.uint8)[:, :w]
    face = rng.integers(118, 128, (h, w, 3), dtype=np.uint8)
    face[:, :10] = 255
    face[:, 10:20] = 0
    mask = np.ones((h, w + 9), np.float32)[:, 2:w + 2]
    mask[:12] = 0
    mask[12:20] = 0.72
    camera.setflags(write=False)
    mask.setflags(write=False)
    kwargs = {"enable_deconv": sharpen, "enable_grain": grain}
    expected = face.copy()
    flags = tc._apply_live_upscale_and_micrograin(expected, camera, mask, 2.3, **kwargs)
    assert flags == (sharpen, grain)

    borrowed = []
    blur = tc.cv2.GaussianBlur

    def observe(*args, **kw):
        result = blur(*args, **kw)
        borrowed.append(result)
        return result

    monkeypatch.setattr(tc.cv2, "GaussianBlur", observe)
    actual = tc._apply_live_upscale_and_micrograin(
        face, camera, mask, 2.3, workspace=workspace, **kwargs,
    )
    assert len(borrowed) == int(sharpen) + int(grain)
    assert all(np.shares_memory(storage, buf) for buf in borrowed)
    if sharpen and grain:
        assert not np.shares_memory(*borrowed)
    storage.fill(np.nan)
    assert actual == flags
    np.testing.assert_array_equal(face, expected)


def test_detail_workspace_fallback_over_cap_and_strided_output():
    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

    rng = np.random.default_rng(82)
    workspace = BlendWorkspace()
    for h, w in ((67, 89), (730, 720), (93, 97)):
        camera = rng.integers(95, 113, (h, w, 3), dtype=np.uint8)
        mask = rng.random((h, w), dtype=np.float32)
        src = rng.integers(0, 256, (h, w * 2, 3), dtype=np.uint8)
        dst = src.copy()
        flags = tc._apply_live_upscale_and_micrograin(src[:, ::2], camera, mask, 1.9)
        result = tc._apply_live_upscale_and_micrograin(
            dst[:, ::2], camera, mask, 1.9, workspace=workspace,
        )
        assert flags == result
        np.testing.assert_array_equal(dst, src)


def test_v2_upscale_and_micrograin_skip_blur_outside_face(monkeypatch) -> None:
    face = np.random.default_rng(73).integers(0, 256, size=(85, 77, 3), dtype=np.uint8)
    camera = face.copy()
    mask = np.zeros(face.shape[:2], np.float32)
    mask.setflags(write=False)
    camera.setflags(write=False)

    def unexpected(*args, **kwargs):
        pytest.fail("empty detail weights must skip full-resolution blur")

    monkeypatch.setattr(tc.cv2, "GaussianBlur", unexpected)
    assert tc._apply_live_upscale_and_micrograin(face, camera, mask, 2.0) == (False, False)
    np.testing.assert_array_equal(face, camera)


def test_v2_upscale_sharpen_boosts_2x_warped_closeup_sharpness(monkeypatch) -> None:
    import cv2

    mesh = (_mesh() * 2.0).astype(np.float32)
    depth = np.linspace(-20.0, 20.0, len(mesh), dtype=np.float32)
    crop = np.full((256, 256, 3), 120, dtype=np.uint8)
    for y in range(48, 220, 8):
        cv2.line(crop, (50, y), (206, y), (165, 165, 165), 1)
    camera = np.full((512, 512, 3), 110, dtype=np.uint8)
    # crop_mat maps frame (512x512) -> crop (256x256), so 0.5 means crop->frame is 2.0x upscale!
    mat_frame_to_crop = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32)
    anchors = mesh_anchors(mesh)

    def _run(enabled: str):
        monkeypatch.setenv("IMAGEGUARD_LIVE_UPSCALE_SHARPEN", enabled)
        monkeypatch.setenv("IMAGEGUARD_LIVE_SH_RELIGHT", "0")
        monkeypatch.setenv("IMAGEGUARD_LIVE_MICROGRAIN", "0")
        comp = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True, live_relight=True)
        comp.update(
            camera,
            anchors,
            face_crop=crop,
            crop_mat=mat_frame_to_crop,
            crop_mask=np.ones((256, 256), np.float32),
            mesh_landmarks=mesh,
            mesh_view=(0.0, 0.0, 1.0),
            mesh_depth=depth,
            generated_mesh=_mesh(),
        )
        out, state = comp.composite(
            camera,
            anchors,
            mesh_landmarks=mesh,
            mesh_current=True,
            mesh_view=(0.0, 0.0, 1.0),
            mesh_depth=depth,
        )
        assert state == "pasted"
        roi = out[140:380, 140:380]
        lap = float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        return lap, comp.last_decision

    lap_off, dec_off = _run("0")
    lap_on, dec_on = _run("1")
    assert dec_off.get("upscale_sharpen") is None
    assert dec_on.get("upscale_sharpen") is True
    assert lap_on > lap_off * 1.45


def test_closeup_upscale_sharpen_runs_at_native_resolution(monkeypatch) -> None:
    """Close-up render_scale=0.75 must expand to native 1.0x before upscale_sharpen."""
    import cv2

    scale = 2.2
    source = _mesh_with_oval()
    depth = np.linspace(-20.0, 20.0, len(source), dtype=np.float32)
    crop = np.full((256, 256, 3), 120, dtype=np.uint8)
    for y in range(48, 220, 6):
        cv2.line(crop, (50, y), (206, y), (175, 175, 175), 1)
    camera = np.full((720, 1280, 3), 100, dtype=np.uint8)
    offset = np.float32([640.0 - 128.0 * scale, 360.0 - 128.0 * scale])
    mesh = source * scale + offset
    mat_frame_to_crop = np.float32(
        [[1.0 / scale, 0.0, -(640.0 - 128.0 * scale) / scale],
         [0.0, 1.0 / scale, -(360.0 - 128.0 * scale) / scale]]
    )
    anchors = mesh_anchors(mesh)
    seen_upscales: list[float] = []
    orig_apply = tc._apply_live_upscale_and_micrograin

    def spy_apply(warped_roi, camera_roi, eff_mask, upscale, **kw):
        seen_upscales.append(float(upscale))
        return orig_apply(warped_roi, camera_roi, eff_mask, upscale, **kw)

    monkeypatch.setattr(tc, "_apply_live_upscale_and_micrograin", spy_apply)
    monkeypatch.setenv("IMAGEGUARD_LIVE_CLOSEUP_RENDER", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_SH_RELIGHT", "0")
    monkeypatch.setenv("IMAGEGUARD_LIVE_MICROGRAIN", "0")

    def _run(enabled: str):
        monkeypatch.setenv("IMAGEGUARD_LIVE_UPSCALE_SHARPEN", enabled)
        comp = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True, live_relight=True)
        comp.update(
            camera, anchors, face_crop=crop, crop_mat=mat_frame_to_crop,
            crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
            mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth, generated_mesh=source,
        )
        out, state = comp.composite(
            camera, anchors, mesh_landmarks=mesh, mesh_current=True,
            mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth,
        )
        assert state == "pasted"
        roi = out[260:460, 540:740]
        return float(cv2.Laplacian(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), dict(comp.last_decision)

    lap_off, dec_off = _run("0")
    seen_upscales.clear()
    lap_on, dec_on = _run("1")
    assert dec_on["render_scale"] == 0.75
    assert seen_upscales and seen_upscales[0] == pytest.approx(scale, rel=0.05)
    assert dec_off.get("upscale_sharpen") is None
    assert dec_on.get("upscale_sharpen") is True
    assert lap_off > 0, "The sampled region must contain the projected line pattern"
    assert lap_on > lap_off * 1.25


@pytest.mark.parametrize(("coherent", "mesh_current"), [(True, False), (False, True)])
def test_upscale_sharpen_stays_active_without_fresh_3d_mesh(monkeypatch, coherent, mesh_current) -> None:
    import cv2

    mesh = (_mesh() * 2.0).astype(np.float32)
    depth = np.linspace(-20.0, 20.0, len(mesh), dtype=np.float32)
    crop = np.full((256, 256, 3), 120, dtype=np.uint8)
    for y in range(48, 220, 8):
        cv2.line(crop, (50, y), (206, y), (165, 165, 165), 1)
    camera = np.full((512, 512, 3), 110, dtype=np.uint8)
    mat_frame_to_crop = np.array([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0]], dtype=np.float32)
    anchors = mesh_anchors(mesh)
    monkeypatch.setenv("IMAGEGUARD_LIVE_UPSCALE_SHARPEN", "1")
    monkeypatch.setenv("IMAGEGUARD_LIVE_SH_RELIGHT", "0")
    monkeypatch.setenv("IMAGEGUARD_LIVE_MICROGRAIN", "1")
    comp = tc.FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=coherent, live_relight=True)
    comp.update(
        camera, anchors, face_crop=crop, crop_mat=mat_frame_to_crop,
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
        mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth, generated_mesh=_mesh(),
    )
    _, state = comp.composite(
        camera, anchors, mesh_landmarks=mesh if mesh_current else None,
        mesh_current=mesh_current, mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth,
    )
    assert state == "pasted"
    assert comp.last_decision.get("upscale_sharpen") is True
    if not coherent:
        assert comp.last_decision.get("sensor_micrograin") is None
