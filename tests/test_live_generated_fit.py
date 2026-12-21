import cv2
import numpy as np
import pytest

from imageguard.evaluation import face_surface
from imageguard.evaluation.face_mesh import (
    BROW_CONTOURS,
    CHEEK_CONTOURS,
    EYE_CONTOURS,
    EYE_DETAIL_POINTS,
    INNER_LIP_CONTOUR,
    IRIS_CENTERS,
    MESH_CONTROL_POINTS,
    OUTER_LIP_CONTOUR,
    _view_from_face_transform,
    generated_face_offsets,
    generated_face_offsets_status,
    mesh_anchors,
)
from imageguard.evaluation.tracker_compositor import (
    _PROFILE_CHEEKS,
    FaceTrackerCompositor,
    _affine_crop_maps,
    _feather_mask,
    live_motion_reference,
)


def test_aligned_generated_mesh_gets_zero_fit_offsets_for_live_v2() -> None:
    from imageguard.evaluation import realtime_swap
    from tests.test_zero_cutout_organ_sync import _synth_pts478

    mesh = _synth_pts478()
    offsets, reason = generated_face_offsets_status((256, 256), mesh, mesh)
    assert offsets is None and reason == "aligned"
    assert generated_face_offsets((256, 256), mesh, mesh) is None
    fitted = realtime_swap._fit_crop_offsets((256, 256), mesh, mesh)
    assert fitted is not None and fitted.shape == (256, 256, 2)
    assert fitted.dtype == np.float32 and not np.any(fitted)

    rejected, reason = generated_face_offsets_status((256, 256), mesh + (40, 0), mesh)
    assert rejected is None and reason != "aligned"
    assert realtime_swap._fit_crop_offsets((256, 256), mesh + (40, 0), mesh) is None


def test_surface_raster_clipped_non_square_box_and_front_depth():
    # At x=0, the leftmost two columns of this 8 by 4 triangle are off screen.
    outer = np.float32([[-2, 3, 4], [-2, 7, 8], [6, 3, 12]])
    near = np.float32([[1, 3, 1], [1, 4, 2], [3, 3, 3]])
    # Include a back face, an empty box and a degenerate triangle.
    triangles = np.stack((outer, near, near[::-1], outer - [20, 0, 0], near[[0, 1, 1]])).astype(np.float32)
    pixels, faces, weights, depth = face_surface._raster(triangles)
    y, x = np.indices(depth.shape)
    visible = (y >= 3) & (x + 2 * (y - 3) <= 6)
    front = (y >= 3) & (x >= 1) & (x + 2 * (y - 3) <= 3)
    expected = np.where(visible, x + y + 3, np.inf)
    expected[front] = (x + y - 3)[front]
    np.testing.assert_array_equal(depth, expected)
    np.testing.assert_array_equal(np.sort(pixels), np.flatnonzero(visible))
    np.testing.assert_array_equal(faces, front.ravel()[pixels])
    projected = np.einsum("ijk,ij->ik", triangles[faces], weights)
    np.testing.assert_array_equal(projected[:, :2], np.column_stack((x.ravel()[pixels], y.ravel()[pixels])))
    np.testing.assert_array_equal(projected[:, 2], expected.ravel()[pixels])


def test_surface_neighbors_follow_topology_not_pixel_proximity():
    # Three faces share an edge, one touches only its endpoint. -1
    # denotes a reference pixel with no visible triangle.
    triangles = np.array([[7, 3, 2], [4, 3, 7], [3, 5, 7], [7, 6, 8]], dtype=np.intp)
    neighbors = face_surface._surface_neighbors(triangles.tobytes())
    assert not neighbors.flags.writeable
    assert neighbors is face_surface._surface_neighbors(triangles.copy().tobytes())
    for i, face in enumerate(triangles):
        assert not neighbors[i, -1]
        for j, other in enumerate(triangles):
            assert neighbors[i, j] == (len(set(face) & set(other)) >= 2)
    triangles[3, 1] = 3
    assert face_surface._surface_neighbors(triangles.tobytes())[0, 3]
    assert not neighbors[0, 3]


def test_surface_raster_keeps_ties_without_repeating_box_origins(monkeypatch):
    face = np.float32([[1, 1, 1], [1, 6, 1], [5, 1, 1]])
    triangles = np.stack((face, face[::-1], face + 100, face))
    repeat = np.repeat
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return repeat(*args, **kwargs)

    monkeypatch.setattr(np, "repeat", count)
    pixels, owners, weights, depth = face_surface._raster(triangles)
    expected = np.flatnonzero(np.isfinite(depth))
    assert expected.size > 0
    np.testing.assert_array_equal(pixels, np.tile(expected, 2))
    np.testing.assert_array_equal(owners, [0] * len(expected) + [3] * len(expected))
    np.testing.assert_array_equal(weights[:len(expected)], weights[len(expected):])
    assert len(calls) <= 1


@pytest.mark.parametrize("move", [-4.0, 4.0])
@pytest.mark.parametrize("separation", [1.0, 4.0])
def test_surface_remap_uses_only_texels_visible_in_both_observations(
    monkeypatch, move: float, separation: float,
) -> None:
    monkeypatch.setattr(face_surface, "_triangles", lambda: np.arange(6).reshape(2, 3))
    face = np.float32([[20, 20, -1], [20, 60, -1], [60, 20, -1]])
    hidden = face + np.float32((0, 0, separation))
    source = np.vstack((face, hidden))
    current = source.copy()
    current[:, 0] += move
    reference = face_surface.FaceSurfaceReference.from_points(source, 80)
    assert reference is not None
    fallback = np.zeros((80, 80, 2), np.float32)

    offsets = reference.correct_motion(fallback, current, strength=1.0)

    assert offsets is not None
    np.testing.assert_allclose(offsets[35, 30], (-move, 0.0), atol=0.01)
    current[3:, 0] -= move
    current[3:, 1] += 8.0
    offsets = reference.correct_motion(fallback, current, strength=1.0)
    assert offsets is not None
    # A newly visible triangle keeps the fallback where it was behind the source texture.
    np.testing.assert_array_equal(offsets[59, 27], (0.0, 0.0))
    np.testing.assert_array_equal(offsets[10, 10], (0.0, 0.0))
    unchanged = reference.correct_motion(fallback, source, strength=1.0)
    np.testing.assert_allclose(unchanged, fallback, atol=0.01)


def test_generated_mouth_fit_repositions_lip_without_moving_eyes() -> None:
    image = np.full((256, 256, 3), 60, dtype=np.uint8)
    cv2.circle(image, (128, 174), 4, (0, 0, 250), -1)
    cv2.circle(image, (90, 90), 4, (0, 250, 0), -1)
    target = np.zeros((478, 2), dtype=np.float32)
    ids = list(MESH_CONTROL_POINTS)
    target[ids] = (
        (75, 90), (105, 90), (90, 86), (90, 95),
        (151, 90), (181, 90), (166, 86), (166, 95),
        (128, 124), (128, 100), (111, 127), (145, 127),
        (106, 164), (150, 164), (128, 158), (128, 170),
        (128, 162), (128, 166), (108, 164), (148, 164),
        (118, 158), (138, 158), (118, 169), (138, 169),
        (128, 50), (65, 70), (191, 70), (60, 125),
        (196, 125), (73, 183), (183, 183), (128, 215),
    )
    source = target.copy()
    source[ids[12:24], 1] += 10
    source[397, 0] -= 40  # A profile can move one side of the visible outline.

    fit_offsets = generated_face_offsets(image.shape[:2], source, target)
    assert fit_offsets is not None
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    frame = np.full_like(image, 80)
    anchors = mesh_anchors(target)
    comp.update(
        frame,
        anchors,
        face_crop=image,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones(image.shape[:2], np.float32),
        crop_fit_offsets=fit_offsets,
    )
    fitted, state = comp.composite(frame, anchors)

    assert state == "pasted"
    assert int(fitted[165, 128, 2]) > 220
    assert int(fitted[174, 128, 2]) < 90
    assert int(fitted[90, 90, 1]) > 220
    assert generated_face_offsets(image.shape[:2], target + (40, 0), target) is None
    assert generated_face_offsets(image.shape[:2], target, target) is None


def _expression_mesh(left_aperture: float = 7.0) -> np.ndarray:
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
    for index, (center, aperture) in enumerate(((90, left_aperture), (166, 7.0))):
        mesh[list(EYE_CONTOURS[index])] = np.column_stack(
            (center + 15 * np.cos(angle), 90 + aperture * np.sin(angle))
        )
        mesh[list(EYE_DETAIL_POINTS[index][-3:])] = (
            (center - 8, 70), (center, 68), (center + 8, 70),
        )
        mesh[IRIS_CENTERS[index]] = (center, 90)
    return mesh


@pytest.mark.parametrize("stage", ["generated", "motion"])
@pytest.mark.parametrize(("before", "after"), [(7.0, 0.5), (0.5, 7.0)])
def test_lid_pair_keeps_orientation_and_follows_a_wink(stage, before, after):
    from types import SimpleNamespace

    from imageguard.evaluation.tracker_compositor import LIVE_MOTION_SIZE

    source, target = _expression_mesh(before), _expression_mesh(after)
    target[list(EYE_CONTOURS[0]), 1] += 3
    originals = source.copy(), target.copy()
    if stage == "generated":
        field = generated_face_offsets((256, 256), source, target)
    else:
        scale = LIVE_MOTION_SIZE / 256
        bias = (scale - 1) / 2
        matrix = np.float32([[scale, 0, bias], [0, scale, bias]])
        patch = SimpleNamespace(mesh_crop=source, face_rgb=np.zeros((256, 256, 3), np.uint8))
        field = FaceTrackerCompositor._mesh_motion(patch, target, matrix, True)
    assert field is not None
    scale = len(field) / 256
    eye = field[round(78 * scale):round(108 * scale), round(74 * scale):round(106 * scale)]
    # The old warp could move a pupil by more than 14 pixels for a 3-pixel shift.
    assert np.max(np.abs(eye)) < 6 * scale
    assert -4.5 < float(field[round(93 * scale), round(90 * scale), 1]) / scale < -1.5
    assert np.linalg.norm(field[round(90 * scale), round(166 * scale)]) < scale
    dx, dy = np.diff(eye, axis=1), np.diff(eye, axis=0)
    for a in (dx[1:], dx[:-1]):
        for b in (dy[:, 1:], dy[:, :-1]):
            assert np.all((a[..., 0] + 1) * (b[..., 1] + 1) > a[..., 1] * b[..., 0])
    np.testing.assert_array_equal(source, originals[0])
    np.testing.assert_array_equal(target, originals[1])


@pytest.mark.parametrize(("side", "nodes"), [(128, 22), (256, 43)])
def test_v2_tps_reuses_only_cubic_weights(monkeypatch, side, nodes):
    from imageguard.evaluation import neural_swap as ns

    monkeypatch.setattr(ns, "TPS_GRID", ns.TpsGridConfig(shared_axes=True))
    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", "v2")
    original = cv2.warpAffine
    calls = []

    def track(image, matrix, size, **kwargs):
        calls.append(size)
        return original(image, matrix, size, **kwargs)

    monkeypatch.setattr(cv2, "warpAffine", track)
    rng = np.random.default_rng(3621)
    transform = np.eye(2, 3, dtype=np.float32) * ((nodes - 1) / (side - 1))
    retained = []
    for _ in range(6):
        # Different strided X/Y fields must use the same weights but no old data.
        field = rng.uniform(-0.055 * side, 0.055 * side, (nodes, nodes, 2)).astype(np.float32)
        offsets = field[..., 0], field[..., 1]
        ref = original(
            field, transform, (side, side), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        got = ns._expand_tps_offsets(offsets, (side, side), cv2.INTER_CUBIC)
        assert got.dtype == np.float32 and got.flags.c_contiguous
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(got[::side - 1, ::side - 1], field[::nodes - 1, ::nodes - 1])
        assert all(not np.shares_memory(prior, got) for prior in retained)
        retained.append(got)
    assert (side, side) not in calls and len(calls) <= 1


@pytest.mark.parametrize(("pipeline", "shared", "side", "nodes", "mode", "invalid"), [
    ("v1", True, 256, 43, cv2.INTER_CUBIC, False),
    ("v2", False, 256, 43, cv2.INTER_CUBIC, False),
    ("v2", True, 128, 33, cv2.INTER_LINEAR, False),
    ("v2", True, 256, 42, cv2.INTER_CUBIC, False),
    ("v2", True, 256, 43, cv2.INTER_CUBIC, True),
])
def test_live_tps_reference_fallback(monkeypatch, pipeline, shared, side, nodes, mode, invalid):
    from imageguard.evaluation import neural_swap as ns

    monkeypatch.setenv("IMAGEGUARD_LIVE_3D_PIPELINE", pipeline)
    monkeypatch.setattr(ns, "TPS_GRID", ns.TpsGridConfig(shared_axes=shared))
    field = np.random.default_rng(41).standard_normal((nodes, nodes, 2)).astype(np.float32)
    if invalid:
        field[5, 9, 0] = np.nan
    transform = np.eye(2, 3, dtype=np.float32) * ((nodes - 1) / (side - 1))
    expected = cv2.warpAffine(
        field, transform, (side, side), flags=mode | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    actual = ns._expand_tps_offsets(cv2.split(field), (side, side), mode)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("stage", ["generated", "motion"])
def test_live_tps_nodes_keep_their_pixel_coordinates(monkeypatch, stage):
    from types import SimpleNamespace

    from imageguard.evaluation import neural_swap, tracker_compositor

    def ramp(shape, *args, grid_step, **kwargs):
        # The solver evaluates the displacement at both endpoints, inclusive.
        h, w = shape
        x = np.linspace(0, w - 1, w // grid_step + 1, dtype=np.float32)
        y = np.linspace(0, h - 1, h // grid_step + 1, dtype=np.float32)
        return np.meshgrid(x * 0.05, y * -0.04)

    source, target = _expression_mesh(), _expression_mesh()
    target[1, 0] += 3
    if stage == "generated":
        monkeypatch.setattr(neural_swap, "_tps_crop_offsets", ramp)
        field = generated_face_offsets((221, 256), source, target)
    else:
        monkeypatch.setattr(tracker_compositor, "_tps_crop_offsets", ramp)
        scale = tracker_compositor.LIVE_MOTION_SIZE / 256
        bias = (scale - 1) / 2
        matrix = np.float32([[scale, 0, bias], [0, scale, bias]])
        patch = SimpleNamespace(mesh_crop=source, face_rgb=np.zeros((256, 256, 3), np.uint8))
        field = FaceTrackerCompositor._mesh_motion(patch, target, matrix, True)
    assert field is not None
    h, w = field.shape[:2]
    # Skip the cubic filter's one-sided support near borders, check both axes.
    x, y = np.meshgrid(np.arange(10, w - 10), np.arange(10, h - 10))
    expected = np.stack((x * 0.05, y * -0.04), axis=2)
    np.testing.assert_allclose(field[10:-10, 10:-10], expected, atol=0.021)
    np.testing.assert_allclose(field[0, 0], 0, atol=1e-6)
    np.testing.assert_allclose(field[-1, -1], [(w - 1) * 0.05, (h - 1) * -0.04], atol=1e-6)


@pytest.mark.parametrize("stage", ["generated", "motion"])
def test_rejected_lid_pair_does_not_pull_the_valid_landmark(monkeypatch, stage):
    from types import SimpleNamespace

    from imageguard.evaluation import neural_swap, tracker_compositor

    source = _expression_mesh(0.5)
    target = source.copy()
    target[160, 1] -= 50
    target[1, 1] += 2  # Keep a valid independent reason to fit the spline.
    observed = []

    def record(shape, src, dst, **kwargs):
        observed.append((src, dst))

    scale = 1.0
    if stage == "generated":
        monkeypatch.setattr(neural_swap, "_tps_crop_offsets", record)
        generated_face_offsets((256, 256), source, target)
    else:
        monkeypatch.setattr(tracker_compositor, "_tps_crop_offsets", record)
        scale = tracker_compositor.LIVE_MOTION_SIZE / 256
        bias = (scale - 1) / 2
        matrix = np.float32([[scale, 0, bias], [0, scale, bias]])
        patch = SimpleNamespace(mesh_crop=source, face_rgb=np.zeros((256, 256, 3), np.uint8))
        FaceTrackerCompositor._mesh_motion(patch, target, matrix, True)
    assert len(observed) == 1
    src, dst = observed[0]
    partner = (target[144] + 0.5) * scale - 0.5
    hit = np.linalg.norm(dst - partner, axis=1) < 0.001
    assert hit.sum() == 1
    np.testing.assert_allclose(src[hit], dst[hit], atol=0.001)


def test_v2_preserves_orientation_during_simultaneous_blink_and_lip_closure():
    from imageguard.evaluation.facefit_3d_metrics import jacobian_fold_count

    source, target = _expression_mesh(), _expression_mesh(0.5)
    source[[13, 14, 0, 17], 1] = (153, 175, 148, 180)
    target[[13, 14, 0, 17], 1] = (163.5, 164.5, 160, 168)
    field = generated_face_offsets((256, 256), source, target)
    assert field is not None
    before = field.copy()
    camera = np.full((256, 256, 3), 90, np.uint8)
    comp = FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    mat = np.eye(2, 3, dtype=np.float32)
    comp.update(
        camera, mesh_anchors(source), face_crop=camera, crop_mat=mat,
        crop_mask=np.ones((256, 256), np.float32), motion_ref=live_motion_reference(camera),
        crop_fit_offsets=field, mesh_landmarks=source, generated_mesh=source,
    )
    y, x = np.indices(camera.shape[:2], np.float32)
    placed = comp._patched.fit_offsets
    assert placed is not None and np.max(np.abs(placed)) > 1
    assert jacobian_fold_count(x + placed[..., 0], y + placed[..., 1]) == 0
    np.testing.assert_array_equal(field, before)
    motion = comp._live_motion_maps(camera, comp._patched, mat, mat, (256, 256), target, True)
    assert motion is not None
    assert jacobian_fold_count(*motion, (x > 25) & (x < 230) & (y > 25) & (y < 230)) == 0


def test_subpixel_mesh_noise_skips_spline_but_blink_does_not(monkeypatch):
    from types import SimpleNamespace

    from imageguard.evaluation import tracker_compositor as tc

    mesh = _expression_mesh()
    patch = SimpleNamespace(mesh_crop=mesh, face_rgb=np.zeros((256, 256, 3), np.uint8))
    to_grid = np.float32([[0.5, 0, -0.25], [0, 0.5, -0.25]])
    calls = []
    solve = tc._tps_crop_offsets

    def record(*args, **kwargs):
        calls.append(True)
        return solve(*args, **kwargs)

    monkeypatch.setattr(tc, "_tps_crop_offsets", record)
    jitter = mesh + np.float32([0.17, -0.22])
    offsets = FaceTrackerCompositor._mesh_motion(patch, jitter, to_grid, True)
    assert offsets is not None and not np.any(offsets)
    assert not calls
    blink = _expression_mesh(left_aperture=1.0)
    moved = FaceTrackerCompositor._mesh_motion(patch, blink, to_grid, True)
    assert calls and moved is not None and np.any(moved)


def test_generated_fit_tracks_iris_and_brow_even_if_five_anchors_are_unchanged() -> None:
    source = _expression_mesh()
    target = source.copy()
    target[IRIS_CENTERS[0], 0] += 6
    brows = list(EYE_DETAIL_POINTS[0][-3:])
    target[brows, 1] -= 8

    offsets = generated_face_offsets((256, 256), source, target)
    assert offsets is not None
    selected = [IRIS_CENTERS[0], brows[1], 1, 14]
    desired = target[selected]
    mapped = desired + cv2.remap(
        offsets, desired[:, :1].copy(), desired[:, 1:].copy(), cv2.INTER_LINEAR,
    )[:, 0]

    np.testing.assert_allclose(mapped, source[selected], atol=2.0)


def test_live_motion_moves_generated_iris_and_brow_on_same_texture() -> None:
    source = _expression_mesh()
    target = source.copy()
    target[IRIS_CENTERS[0], 0] += 2
    target[list(EYE_DETAIL_POINTS[0][-3:]), 1] -= 8
    rgb = np.full((256, 256, 3), 80, np.uint8)
    generated = rgb.copy()
    cv2.circle(generated, (90, 90), 3, (0, 240, 0), -1)
    cv2.line(generated, (81, 68), (99, 68), (0, 0, 240), 3)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(source)
    comp.update(
        rgb, anchors, face_crop=generated, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), motion_ref=live_motion_reference(rgb),
        mesh_landmarks=source, generated_mesh=source,
    )

    fitted, state = comp.composite(rgb, anchors, mesh_landmarks=target, mesh_current=True)

    assert state == "pasted"
    _, iris_x = np.where(fitted[:, :, 1] > 165)
    assert abs(float(np.mean(iris_x)) - 92.0) < 1.65
    assert 20 <= len(iris_x) <= 38
    assert fitted[60, 90, 2] > 180
    assert fitted[68, 90, 2] < 130


def test_large_gaze_change_keeps_the_single_current_iris() -> None:
    previous = _expression_mesh()
    current = previous.copy()
    current[IRIS_CENTERS[0], 0] += 6
    rgb = np.full((256, 256, 3), 80, np.uint8)
    crop = np.full_like(rgb, 145)
    cv2.circle(rgb, (96, 90), 2, (240, 0, 0), -1)
    cv2.circle(crop, (90, 90), 2, (0, 240, 0), -1)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(previous)
    comp.update(
        rgb, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), generated_mesh=previous,
    )

    fitted, state = comp.composite(rgb, anchors, mesh_landmarks=current, mesh_current=True)

    assert state == "pasted"
    np.testing.assert_array_equal(fitted[90, 96], rgb[90, 96])
    np.testing.assert_array_equal(fitted[90, 90], rgb[90, 90])
    np.testing.assert_array_equal(fitted[90, 166], crop[90, 166])


@pytest.mark.parametrize("movement", ["blink", "gaze", "gaze_edge", "brow"])
def test_live_eye_detail_does_not_flash_across_a_small_movement(movement: str) -> None:
    generated = _expression_mesh(4.0 if movement == "blink" else 7.0)
    if movement == "brow":
        angle = np.arange(len(BROW_CONTOURS[0])) * np.pi / 5
        generated[list(BROW_CONTOURS[0])] = np.column_stack(
            (90 + 12 * np.cos(angle), 68 + 3 * np.sin(angle))
        )
    camera = np.full((256, 256, 3), 70, np.uint8)
    crop = np.full_like(camera, 145)
    cv2.circle(crop, (90, 90), 3, (0, 255, 0), -1)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(generated)
    comp.update(
        camera, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32),
        motion_ref=None if movement == "brow" else live_motion_reference(camera),
        mesh_landmarks=generated, generated_mesh=generated,
    )

    outputs = []
    for direction in (-1, 1):
        observed = generated.copy()
        if movement == "blink":
            observed[list(EYE_CONTOURS[0])] = _expression_mesh(
                15 * (0.100 + direction * 0.001)
            )[list(EYE_CONTOURS[0])]
        elif movement == "gaze":
            observed[IRIS_CENTERS[0], 0] += 2.70 + direction * 0.03
        elif movement == "gaze_edge":
            observed[IRIS_CENTERS[0], 0] = 105.00 + direction * 0.02
        else:
            observed[list(BROW_CONTOURS[0]), 1] -= 9.60 + direction * 0.03
        fitted, state = comp.composite(camera, anchors, mesh_landmarks=observed, mesh_current=True)
        assert state == "pasted"
        outputs.append(fitted)

    eye = np.s_[87:94, 83:105, 1]
    brow = np.s_[65:71, 84:98, 1]
    region = brow if movement == "brow" else eye
    assert abs(float(outputs[0][region].mean()) - float(outputs[1][region].mean())) <= 6.0
    np.testing.assert_array_equal(outputs[0][85:95, 156:176], outputs[1][85:95, 156:176])


def test_large_brow_mismatch_preserves_one_brow_without_overwriting_eye() -> None:
    mesh = _expression_mesh()
    contour = list(BROW_CONTOURS[0])
    theta = np.arange(len(contour)) * np.pi / 5
    mesh[contour] = np.column_stack((90 + 12 * np.cos(theta), 68 + 3 * np.sin(theta)))
    generated = mesh.copy()
    generated[contour, 1] += 7.0
    camera = np.full((256, 256, 3), 60, np.uint8)
    crop = np.full_like(camera, 125)
    cv2.line(camera, (83, 68), (97, 68), (0, 0, 220), 2)
    cv2.line(crop, (83, 75), (97, 75), (0, 220, 0), 2)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(mesh)
    comp.update(
        camera, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), generated_mesh=generated,
    )

    fitted, state = comp.composite(camera, anchors, mesh_landmarks=mesh, mesh_current=True)

    assert state == "pasted"
    np.testing.assert_array_equal(fitted[68, 90], camera[68, 90])
    np.testing.assert_array_equal(fitted[75, 90], camera[75, 90])
    np.testing.assert_array_equal(fitted[90, 90], crop[90, 90])


def test_live_brow_is_stable_across_generated_texture_refreshes() -> None:
    mesh = _expression_mesh()
    theta = np.arange(len(BROW_CONTOURS[0])) * np.pi / 5
    mesh[list(BROW_CONTOURS[0])] = np.column_stack(
        (90 + 12 * np.cos(theta), 68 + 3 * np.sin(theta))
    )
    camera = np.full((256, 256, 3), 65, np.uint8)
    cv2.line(camera, (82, 68), (98, 68), (25, 35, 42), 2, cv2.LINE_AA)
    current_brow = np.s_[67:70, 84:97]
    addresses = mesh_anchors(mesh)
    compositor = FaceTrackerCompositor(fade_seconds=0.0)

    for glow in (80, 230):
        texture = np.full_like(camera, 135)
        cv2.line(texture, (82, 68), (98, 68), (20, glow, 195), 3)
        compositor.update(
            camera, addresses, face_crop=texture, crop_mat=np.eye(2, 3, dtype=np.float32),
            crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh, generated_mesh=mesh,
        )
        result, state = compositor.composite(camera, addresses, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        np.testing.assert_array_equal(result[current_brow], camera[current_brow])
        np.testing.assert_array_equal(result[90, 90], texture[90, 90])
        np.testing.assert_array_equal(result[110, 85], texture[110, 85])


@pytest.mark.parametrize(("coherent", "frame_sync"), [(False, False), (True, False), (True, True)])
def test_full_face_brow_jitter_preserves_lift_and_resets(monkeypatch, coherent, frame_sync) -> None:
    from types import SimpleNamespace

    from imageguard.evaluation import tracker_compositor

    now = 1.0
    monkeypatch.setattr(tracker_compositor, "time", SimpleNamespace(perf_counter=lambda: now))
    comp = FaceTrackerCompositor(
        fade_seconds=0.0, smooth=True, full_face=True, coherent_3d_mode=coherent,
    )
    camera = np.full((256, 256, 3), 160, np.uint8)
    view = (0.0, 0.0, 1.0) if coherent else None
    depth = np.zeros(478, np.float32) if coherent else None

    def render(offset=0, lift=0, current=True, hidden=False, reuse=False, slide=0):
        nonlocal now
        now += 1 / 30
        mesh = _expression_mesh()
        texture = camera.copy()
        for side, x in enumerate((90, 166)):
            y = 68 if side else 68 - lift
            cols = np.arange(x - 20, x + 21, 10)
            mesh[list(BROW_CONTOURS[side])] = np.column_stack((
                np.r_[cols, cols[::-1]], np.repeat([y + 3, y - 3], 5),
            ))
            row = y if side else y + offset
            texture[row - 1:row + 2, x - 16:x + 17] = 30
            texture[80:82, x - 18:x + 19] = 55
        generated = mesh.copy()
        # Zero entries in this sparse fixture stand for missing vertices.
        mesh[mesh[:, 0] != 0, 0] += slide
        crop_mat = np.eye(2, 3, dtype=np.float32)
        crop_mat[0, 2] = -slide
        anchors = mesh_anchors(mesh)
        mask = np.ones(camera.shape[:2], np.float32)
        if hidden:
            mask[58:78, 62:118] = 0
        if not reuse:
            comp.update(
                camera, anchors, face_crop=texture, crop_mat=crop_mat,
                crop_mask=mask, mesh_landmarks=mesh, mesh_view=view, mesh_depth=depth,
                crop_fit_offsets=np.zeros((*camera.shape[:2], 2), np.float32), generated_mesh=generated,
            )
        out, state = comp.composite(
            camera, anchors, mesh_landmarks=mesh, mesh_current=current,
            mesh_view=view, mesh_depth=depth, frame_sync=frame_sync and not reuse,
        )
        assert state == "pasted"
        assert bool(comp.last_decision.get("frame_sync_direct")) == (frame_sync and current and not reuse)
        return out

    def stroke(out):
        ink = np.maximum(155.0 - out[55:77, 82:99, 1], 0).mean(axis=1)
        assert ink.max() > 100  # A real generated stroke remains visible.
        return np.average(np.arange(55, 77), weights=ink)

    first = render()
    # A 10 Hz generator can serve three 30 Hz camera frames. The same
    # texture must not walk towards a slipped stroke on each new pose.
    render(1)
    render(reuse=True)
    held = render(reuse=True)
    assert abs(stroke(held) - stroke(first)) < 0.25
    np.testing.assert_array_equal(held[77:98], first[77:98])
    np.testing.assert_array_equal(held[56:75, 145:187], first[56:75, 145:187])
    for offset in (1, -1, 1, -1):
        out = render(offset)
        assert abs(stroke(out) - stroke(first)) < 0.45
        np.testing.assert_array_equal(out[77:98], first[77:98])
        np.testing.assert_array_equal(out[56:75, 145:187], first[56:75, 145:187])
    assert stroke(render(lift=6)) == pytest.approx(62, abs=0.4)
    render(current=False)
    assert stroke(render(1)) == pytest.approx(69, abs=0.1)
    now += 0.6
    assert stroke(render()) == pytest.approx(68, abs=0.1)
    comp.reset()
    assert stroke(render(-1)) == pytest.approx(67, abs=0.1)
    render(hidden=True)
    assert stroke(render()) == pytest.approx(68, abs=0.1)
    # A real lift must release the residual even with a simultaneous texture slip.
    assert stroke(render(offset=1, lift=6)) == pytest.approx(63, abs=0.1)

    # A single quiet observation after a turn is not a stationary sequence.
    # Keep the normal moving response for the turn and the first repeat.
    comp.reset()
    render(slide=8)
    turned = stroke(render(offset=1))
    repeated = stroke(render(reuse=True))
    assert 68.09 < turned < 68.22
    assert 68.22 < repeated < 68.34


def test_brow_overlapping_the_eyelid_does_not_cover_the_eye() -> None:
    mesh = _expression_mesh()
    angles = np.arange(len(BROW_CONTOURS[0])) * np.pi / 5
    mesh[list(BROW_CONTOURS[0])] = np.column_stack(
        (90 + 12 * np.cos(angles), 85 + 4 * np.sin(angles))
    )
    camera = np.full((256, 256, 3), 70, np.uint8)
    crop = np.full_like(camera, 145)
    anchors = mesh_anchors(mesh)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        camera, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), generated_mesh=mesh,
    )
    fitted, state = comp.composite(camera, anchors, mesh_landmarks=mesh, mesh_current=True)
    assert state == "pasted"
    np.testing.assert_array_equal(fitted[86:92, 87:94], crop[86:92, 87:94])


def test_exact_live_pose_follows_movement_across_an_older_texture() -> None:
    source = _expression_mesh()
    camera = np.full((256, 256, 3), 70, np.uint8)
    crop = np.full_like(camera, 145)
    depth = np.zeros(478, dtype=np.float32)
    view = (0.0, 0.0, 1.0)
    comp = FaceTrackerCompositor(fade_seconds=0.0, smooth=True, max_jump=0.18, hold_grace=2)
    comp.update(
        camera, mesh_anchors(source), face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=source,
        mesh_view=view, mesh_depth=depth,
    )

    for angle, x in ((0, 0), (5, 7), (10, 15)):
        mat = cv2.getRotationMatrix2D((128, 120), angle, 1.0)
        mat[0, 2] += x
        mesh = cv2.transform(source[None], mat)[0]
        anchors = mesh_anchors(mesh)
        _, state = comp.composite(
            camera, anchors, mesh_landmarks=mesh, mesh_current=True, mesh_view=view, mesh_depth=depth,
        )
        assert state == "pasted"
        assert comp.last_decision["extrapolated"] is False
        np.testing.assert_array_equal(comp._last_pts, anchors)


def test_missing_mesh_does_not_jump_after_cumulative_movement(monkeypatch) -> None:
    from types import SimpleNamespace

    from imageguard.evaluation import tracker_compositor as live

    clock = [5.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    source = _expression_mesh()
    camera = np.full((256, 384, 3), 70, np.uint8)
    texture = np.full((256, 256, 3), 145, np.uint8)
    comp = FaceTrackerCompositor(fade_seconds=0.0, smooth=True, max_jump=1.15, hold_grace=6)
    comp.update(
        camera, mesh_anchors(source), face_crop=texture,
        crop_mat=np.eye(2, 3, dtype=np.float32), crop_mask=np.ones((256, 256), np.float32),
        mesh_landmarks=source,
    )
    for x, exact in ((0, True), (50, True), (100, True), (100, False), (100, True)):
        clock[0] += 0.06
        mesh = source + np.float32((x, 0))
        anchors = mesh_anchors(mesh)
        _, state = comp.composite(
            camera, anchors, mesh_landmarks=mesh if exact else None, mesh_current=exact,
        )
        assert state == "pasted"
        assert comp.last_decision["extrapolated"] is False
        np.testing.assert_allclose(comp._last_pts, anchors, atol=0.01)


@pytest.mark.parametrize("missing", [None, "depth", "generated", "fit", "current", "flow_only", "turned"])
def test_fit_requires_both_meshes_and_current_depth(monkeypatch, missing):
    mesh = _expression_mesh()
    depth = np.linspace(-8, 8, len(mesh), dtype=np.float32)
    view = (0.0, 0.0, 1.0)
    camera = np.full((256, 256, 3), 70, np.uint8)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(mesh)
    comp.update(
        camera, anchors, face_crop=np.full_like(camera, 145),
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), motion_ref=live_motion_reference(camera),
        mesh_landmarks=mesh, mesh_view=view, mesh_depth=depth,
        generated_mesh=None if missing == "generated" else mesh,
        crop_fit_offsets=None if missing == "fit" else np.zeros((256, 256, 2), np.float32),
    )
    if missing == "flow_only":
        monkeypatch.setattr(FaceTrackerCompositor, "_mesh_motion", lambda *_args: None)
        monkeypatch.setattr(FaceTrackerCompositor, "_surface_motion", lambda *_args: None)
    if missing == "turned":
        # A valid sparse 2D fit must not hide a rejected 3D visibility test.
        view = (0.5, 0.0, float(np.sqrt(0.75)))
        monkeypatch.setattr(face_surface.FaceSurfaceReference, "correct_motion", lambda *_args: None)
    _, state = comp.composite(
        camera, anchors, mesh_landmarks=mesh, mesh_current=missing != "current",
        mesh_view=view, mesh_depth=None if missing == "depth" else depth,
    )
    assert state == "pasted"
    if missing == "turned":
        assert comp.last_decision["motion_correction"]
        assert not comp.last_decision.get("surface_motion")
    assert comp.last_decision.get("fit_3d", False) is (missing is None)


@pytest.mark.parametrize("view_change", [0.0, 0.25])
def test_exact_surface_can_rescue_missing_sparse_and_flow_motion(monkeypatch, view_change) -> None:
    mesh = _expression_mesh()
    cheek = (50, 36, 101)
    mesh[list(cheek)] = [(83, 128), (85, 169), (122, 130)]
    target = mesh.copy()
    target[list(CHEEK_CONTOURS[0]), 0] += 10.0
    monkeypatch.setattr(face_surface, "_triangles", lambda: np.array([cheek]))
    monkeypatch.setattr(FaceTrackerCompositor, "_mesh_motion", lambda *_args: None)
    monkeypatch.setattr(FaceTrackerCompositor, "_flow_motion", lambda *_args: None)
    camera = np.full((256, 256, 3), 70, np.uint8)
    crop = np.full_like(camera, 145)
    depth = np.zeros(478, dtype=np.float32)
    anchors = mesh_anchors(mesh)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        camera, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), motion_ref=live_motion_reference(camera),
        mesh_landmarks=mesh, mesh_view=(0.0, 0.0, 1.0), mesh_depth=depth,
    )

    _, state = comp.composite(
        camera, anchors, mesh_landmarks=target, mesh_current=True,
        mesh_view=(view_change, 0.0, float(np.sqrt(1.0 - view_change**2))), mesh_depth=depth,
    )
    assert state == "pasted"
    assert comp.last_decision.get("surface_motion") is True
    assert comp.last_decision["motion_correction"] is True


def test_mouth_motion_does_not_drag_rigid_eye_and_nose_placement() -> None:
    source = _expression_mesh()
    target = source.copy()
    target[[61, 291], 1] += 24.0
    camera = np.full((256, 256, 3), 80, np.uint8)
    crop = camera.copy()
    cv2.circle(crop, (128, 124), 3, (0, 0, 240), -1)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        camera, mesh_anchors(source), face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=source,
    )

    for observed, current in ((target, True), (target, False), (None, False), (target, True)):
        fitted, state = comp.composite(
            camera, mesh_anchors(target), mesh_landmarks=observed, mesh_current=current,
        )
        assert state == "pasted"
        assert fitted[124, 128, 2] > 230
        assert fitted[132, 128, 2] < 100


def test_live_mouth_preserves_teeth_inside_a_small_current_opening() -> None:
    mesh = _expression_mesh()
    angle = np.arange(len(INNER_LIP_CONTOUR)) * np.pi / 10
    mesh[list(INNER_LIP_CONTOUR)] = np.column_stack(
        (128 - 24 * np.cos(angle), 168 + 3 * np.sin(angle))
    )
    camera = np.full((256, 256, 3), 60, np.uint8)
    cv2.line(camera, (123, 167), (133, 167), (220, 225, 230), 2)
    crop = np.full_like(camera, 120)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(mesh)
    comp.update(
        camera, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32),
    )

    fitted, state = comp.composite(camera, anchors, mesh_landmarks=mesh, mesh_current=True)

    assert state == "pasted"
    np.testing.assert_array_equal(fitted[167, 128], camera[167, 128])
    np.testing.assert_array_equal(fitted[161, 128], crop[161, 128])


def test_live_mouth_keeps_the_opening_and_blends_the_surrounding_skin() -> None:
    mesh = _expression_mesh()
    angle = np.arange(len(INNER_LIP_CONTOUR)) * np.pi / 10
    mesh[list(INNER_LIP_CONTOUR)] = np.column_stack(
        (128 - 24 * np.cos(angle), 168 + 7 * np.sin(angle))
    )
    mesh[list(OUTER_LIP_CONTOUR)] = np.column_stack(
        (128 - 28 * np.cos(angle), 168 + 12 * np.sin(angle))
    )
    frame = np.full((256, 256, 3), 70, np.uint8)
    cv2.ellipse(frame, (128, 168), (24, 7), 0, 0, 360, (15, 15, 15), -1)
    cv2.line(frame, (120, 166), (136, 166), (220, 223, 226), 1)
    crop = np.full_like(frame, 185)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(mesh)
    comp.update(
        frame, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32),
    )

    fitted, state = comp.composite(frame, anchors, mesh_landmarks=mesh, mesh_current=True)

    assert state == "pasted"
    np.testing.assert_array_equal(fitted[163:172, 120:137], frame[163:172, 120:137])
    # The texture boundary crosses the surrounding skin over several pixels.
    seam = fitted[149:159, 128, 0].astype(int)
    assert seam[0] == 185 and seam[-1] == 70
    assert 70 < fitted[153, 128, 0] < 185
    assert np.count_nonzero(np.diff(seam)) >= 4
    assert np.abs(np.diff(seam)).max() <= 55


def test_face_view_direction_uses_rotation_and_the_ray_to_the_camera() -> None:
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = ((1.2, 0.0, 1.6), (0.0, 2.0, 0.0), (-1.6, 0.0, 1.2))
    transform[:3, 3] = (0.0, 0.0, -42.0)
    np.testing.assert_allclose(_view_from_face_transform(transform), (-0.8, 0.0, 0.6))
    transform[0, 3] = -56.0
    np.testing.assert_allclose(_view_from_face_transform(transform), (0.0, 0.0, 1.0), atol=1e-6)
    assert _view_from_face_transform(np.zeros((4, 4))) is None
    assert _view_from_face_transform(np.eye(3)) is None
    transform[2, 0] = np.nan
    assert _view_from_face_transform(transform) is None


@pytest.mark.parametrize("side", [0, 1])
def test_profile_texture_keeps_the_cheek_revealed_by_a_new_view(side: int) -> None:
    mesh = _expression_mesh()
    left = np.array(
        ((61, 112), (61, 124), (64, 142), (68, 155), (82, 169), (81, 150),
         (92, 151), (107, 149), (108, 135), (105, 121), (96, 114), (81, 112)),
        dtype=np.float32,
    )
    mesh[list(_PROFILE_CHEEKS[0])] = left
    mesh[list(_PROFILE_CHEEKS[1])] = left * (-1, 1) + (256, 0)
    frame = np.full((256, 256, 3), 65, np.uint8)
    crop = np.full_like(frame, 150)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(mesh)
    profile = (0.82 if side == 0 else -0.82, 0.0, 0.572)
    front = (0.0, 0.0, 1.0)
    comp.update(
        frame, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh, mesh_view=profile,
    )
    stable, _ = comp.composite(
        frame, anchors, mesh_landmarks=mesh, mesh_current=True, mesh_view=profile,
    )
    stale, _ = comp.composite(
        frame, anchors, mesh_landmarks=mesh, mesh_current=False, mesh_view=front,
    )
    np.testing.assert_array_equal(stale, stable)
    assert stable[133, 80, 0] == stable[133, 176, 0] == 150

    changed, state = comp.composite(
        frame, anchors, mesh_landmarks=mesh, mesh_current=True, mesh_view=front,
    )

    assert state == "pasted"
    assert changed[133, (80, 176)[side], 0] == 65
    assert changed[133, (176, 80)[side], 0] == 150
    assert changed[124, 128, 0] == 150
    assert comp.last_decision["revealed_cheek"][side] > 0.9


@pytest.mark.parametrize("current_aperture", [1.0, 7.0])
def test_live_blink_preserves_current_eyelids_without_ungluing_rest_of_face(
    current_aperture: float,
) -> None:
    live = _expression_mesh(current_aperture)
    generated = _expression_mesh(7.0 if current_aperture == 1.0 else 1.0)
    rgb = np.full((256, 256, 3), 70, np.uint8)
    crop = np.full_like(rgb, 145)
    cv2.circle(crop, (90, 90), 3, (0, 255, 0), -1)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(live)
    comp.update(
        rgb, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), generated_mesh=generated,
    )

    fitted, state = comp.composite(rgb, anchors, mesh_landmarks=live, mesh_current=True)
    assert state == "pasted"
    np.testing.assert_array_equal(fitted[90, 90], rgb[90, 90])
    np.testing.assert_array_equal(fitted[121, 90], crop[121, 90])
    np.testing.assert_array_equal(fitted[90, 166], crop[90, 166])

    stale, state = comp.composite(rgb, anchors, mesh_landmarks=live, mesh_current=False)
    assert state == "pasted"
    np.testing.assert_array_equal(stale[90, 90], crop[90, 90])


@pytest.mark.parametrize(("angle", "dtype"), [(0.0, np.float32), (18.0, np.float32), (18.0, np.float64)])
def test_live_blink_detail_follows_camera_rim_without_recoloring_the_face(
    monkeypatch, angle: float, dtype: type,
) -> None:
    first = _expression_mesh(7.0)
    closed = _expression_mesh(1.0)
    camera = np.full((256, 256, 3), 70, dtype=np.uint8)
    crop = np.full_like(camera, 145)
    cv2.line(camera, (80, 78), (100, 78), (20, 40, 62), 3)
    transform = cv2.getRotationMatrix2D((128, 128), angle, 1)
    camera = cv2.warpAffine(camera, transform, (256, 256), borderMode=cv2.BORDER_REFLECT)
    closed = cv2.transform(closed[None], transform)[0].astype(dtype, copy=False)
    positions = cv2.transform(np.float32([[[90, 78], [90, 74]]]), transform)[0]
    (x1, y1), (x2, y2) = np.rint(positions).astype(int)

    previews = []
    for flag in ("0", "1"):
        monkeypatch.setenv("IMAGEGUARD_LIVE_BLINK_DETAIL", flag)
        comp = FaceTrackerCompositor(fade_seconds=0.0, live_relight=True)
        comp.update(
            camera, mesh_anchors(first), face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
            crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=first, generated_mesh=first,
        )
        result, state = comp.composite(camera, mesh_anchors(closed), mesh_landmarks=closed, mesh_current=True)
        assert state == "pasted"
        previews.append(result)

    camera_contrast = int(camera[y1, x1, 0]) - int(camera[y2, x2, 0])
    error = [abs(int(image[y1, x1, 0]) - int(image[y2, x2, 0]) - camera_contrast) for image in previews]
    assert error[1] < error[0]
    np.testing.assert_array_equal(previews[1][130:], previews[0][130:])


@pytest.mark.parametrize("previous_aperture", [9.5, 10.5])
def test_closed_lid_covers_entire_previous_open_iris(previous_aperture: float) -> None:
    live = _expression_mesh(1.0)
    generated = _expression_mesh(previous_aperture)
    rgb = np.full((256, 256, 3), 20, np.uint8)
    crop = np.full_like(rgb, 85)
    cv2.fillPoly(
        crop, [np.rint(generated[list(EYE_CONTOURS[0])]).astype(np.int32)], (220, 245, 250),
    )
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    anchors = mesh_anchors(live)
    comp.update(
        rgb, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((256, 256), np.float32), generated_mesh=generated,
    )

    fitted, state = comp.composite(rgb, anchors, mesh_landmarks=live, mesh_current=True)

    assert state == "pasted"
    old_eye = crop[:, :, 2] == 250
    assert fitted[old_eye].max() < 35
    np.testing.assert_array_equal(fitted[110, 90], crop[110, 90])


def test_legacy_fade_keeps_one_pose_for_both_textures(monkeypatch) -> None:
    from imageguard.evaluation import tracker_compositor as tracker

    now = [10.0]
    monkeypatch.setattr(tracker.time, "perf_counter", lambda: now[0])
    mesh = _expression_mesh()
    opened = mesh.copy()
    opened[[61, 291], 1] += 24
    camera = np.full((256, 256, 3), 80, np.uint8)
    crop = camera.copy()
    cv2.circle(crop, (128, 124), 3, (0, 0, 240), -1)
    comp = FaceTrackerCompositor(fade_seconds=0.4)
    anchors = mesh_anchors(mesh)

    def refresh():
        comp.update(
            camera, anchors, face_crop=crop, crop_mat=np.eye(2, 3, dtype=np.float32),
            crop_mask=np.ones((256, 256), np.float32), mesh_landmarks=mesh,
        )

    refresh()
    points = mesh_anchors(opened)
    baseline, _ = comp.composite(camera, points, mesh_landmarks=opened, mesh_current=True)
    now[0] += 0.2
    refresh()
    now[0] += 0.2
    faded, _ = comp.composite(camera, points, mesh_landmarks=opened, mesh_current=True)
    np.testing.assert_array_equal(faded, baseline)


def test_generated_offsets_compose_with_preview_motion_and_leave_camera_rim(monkeypatch) -> None:
    size = 96
    anchors = np.array(((30, 25), (63, 25), (46, 45), (34, 63), (59, 63)), np.float32)
    face = np.full((size, size, 3), 35, np.uint8)
    face[51:56, 38:42] = (0, 0, 250)
    frame = np.full_like(face, 60)
    frame[16:26, 24:34] = (0, 230, 0)
    crop_rim = np.zeros((size, size), np.float32)
    crop_rim[16:26, 27:37] = 1.0
    offsets = np.zeros((size, size, 2), np.float32)
    offsets[..., 0] = -6.0
    iy, ix = np.indices((size, size), dtype=np.float32)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        frame,
        anchors,
        face_crop=face,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.ones((size, size), np.float32),
        crop_rim=crop_rim,
        motion_ref=np.zeros((128, 128), np.uint8),
        crop_fit_offsets=offsets,
    )
    monkeypatch.setattr(comp, "_live_motion_maps", lambda *_args: (ix + 3, iy))

    out, state = comp.composite(frame, anchors)

    assert state == "pasted"
    np.testing.assert_array_equal(out[53, 43], (0, 0, 250))
    np.testing.assert_array_equal(out[53, 39], (35, 35, 35))
    assert out[20, 28, 1] > 210


@pytest.mark.parametrize(("with_fit", "spike"), [(True, 3.0), (False, 3.0), (True, 1.5)])
def test_v2_checks_final_composed_grid_before_reading_face_pixels(monkeypatch, with_fit, spike) -> None:
    from imageguard.evaluation.facefit_3d_metrics import jacobian_fold_count

    anchors = np.array(((30, 25), (63, 25), (46, 45), (34, 63), (59, 63)), np.float32)
    face = np.full((96, 96, 3), 90, np.uint8)
    camera = np.full_like(face, 50)
    comp = FaceTrackerCompositor(fade_seconds=0.0, coherent_3d_mode=True)
    offsets = np.zeros((96, 96, 2), np.float32)
    offsets[..., 0] = 2
    comp.update(camera, anchors, face_crop=face, crop_mat=np.eye(2, 3, dtype=np.float32),
                crop_mask=np.ones((96, 96), np.float32), motion_ref=np.zeros((128, 128), np.uint8),
                crop_fit_offsets=offsets if with_fit else None)
    y, x = np.indices((96, 96), dtype=np.float32)
    x[43:46, 47] += spike
    monkeypatch.setattr(comp, "_live_motion_maps", lambda *_args: (x, y))
    actual = []
    remap = cv2.remap

    def observe(image, uv, second, method, *args, **kwargs):
        if method == cv2.INTER_CUBIC and image.ndim == 3 and image.shape[2] == 3:
            actual.append(uv.copy() if second is None else cv2.merge((uv, second)))
        return remap(image, uv, second, method, *args, **kwargs)

    monkeypatch.setattr(cv2, "remap", observe)
    _, state = comp.composite(camera, anchors)
    assert state == "pasted" and len(actual) == 1
    uv = actual[0]
    assert jacobian_fold_count(uv[..., 0], uv[..., 1]) == 0
    assert np.min(np.diff(uv[..., 0], axis=1)) > 0
    np.testing.assert_allclose(uv[25, 30], (32 if with_fit else 30, 25), atol=0.01)


def test_fitted_crop_renders_only_visible_alpha_without_clipping_feather(monkeypatch) -> None:
    size = 128
    frame = np.full((144, 200, 3), 140, np.uint8)
    rng = np.random.default_rng(411)
    face = rng.integers(0, 255, (size, size, 3), np.uint8)
    alpha = np.zeros(face.shape[:2], np.float32)
    cv2.ellipse(alpha, (64, 65), (27, 35), 0, 0, 360, 0.85, -1)
    fit_offsets = np.zeros((size, size, 2), np.float32)
    fit_offsets[:, :, 0] = 2.4
    pts = np.array(((36, 45), (75, 45), (55, 60), (46, 80), (66, 80)), np.float32)
    comp = FaceTrackerCompositor(fade_seconds=0.0, max_jump=0.8)
    crop_mat = np.eye(2, 3, dtype=np.float32)
    comp.update(
        frame, pts, face_crop=face, crop_mat=crop_mat,
        crop_mask=alpha, crop_fit_offsets=fit_offsets,
    )
    moved = cv2.transform(
        pts[None], cv2.getRotationMatrix2D((52, 61), 4.3, 1.02)
    )[0] - (17.2, 8.7)
    trimmed, state = comp.composite(frame, moved)
    with monkeypatch.context() as patch:
        patch.setattr(cv2, "compare", lambda a, *_: np.full(a.shape, 255, np.uint8))
        full, full_state = comp.composite(frame, moved)
    assert state == full_state == "pasted"
    np.testing.assert_array_equal(trimmed, full)


@pytest.mark.parametrize("fitted", [False, True])
def test_empty_live_mask_holds_camera_frame(fitted: bool) -> None:
    frame = np.full((128, 128, 3), 140, np.uint8)
    points = np.array(((36, 45), (75, 45), (55, 60), (46, 80), (66, 80)), np.float32)
    compositor = FaceTrackerCompositor(fade_seconds=0.0)
    compositor.update(
        frame, points, face_crop=np.full_like(frame, 60),
        crop_mat=np.eye(2, 3, dtype=np.float32),
        crop_mask=np.zeros(frame.shape[:2], np.float32),
        crop_fit_offsets=np.zeros((128, 128, 2), np.float32) if fitted else None,
    )

    output, state = compositor.composite(frame, points)

    assert state == "held"
    assert compositor.stats["pasted"] == 0
    assert compositor.stats["held_back"] == 1
    np.testing.assert_array_equal(output, frame)


def test_tight_live_mask_keeps_shifted_pixels_and_soft_edge(monkeypatch) -> None:
    size = 256
    rng = np.random.default_rng(91)
    frame = np.full((300, 320, 3), 110, np.uint8)
    face = rng.integers(30, 220, (size, size, 3), np.uint8)
    mask = np.zeros((size, size), np.float32)
    cv2.ellipse(mask, (111, 129), (69, 83), 0, 0, 360, 0.9, -1)
    landmarks = np.array(((84, 86), (172, 86), (128, 120), (104, 162), (153, 162)), np.float32)
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    comp.update(
        frame, landmarks, face_crop=face, crop_mask=mask,
        crop_mat=np.eye(2, 3, dtype=np.float32),
        motion_ref=np.zeros((128, 128), np.uint8),
        mesh_landmarks=np.zeros((478, 2), np.float32),
    )
    sizes = []

    def move(_frame, _patch, _matrix, to_roi, roi_size, *_args):
        sizes.append(roi_size)
        x, y = _affine_crop_maps(to_roi, roi_size, (0, 0))
        return x - 20.0, y + 12.0

    monkeypatch.setattr(comp, "_live_motion_maps", move)
    trimmed, _ = comp.composite(frame, landmarks - (35, 4))
    comp._patched.mask_bounds = None
    full, _ = comp.composite(frame, landmarks - (35, 4))
    assert np.prod(sizes[0]) < np.prod(sizes[1])
    np.testing.assert_array_equal(trimmed, full)


def test_large_alpha_feather_is_close_to_full_resolution_on_soft_edges() -> None:
    mask = np.zeros((431, 457), np.float32)
    cv2.ellipse(mask, (229, 214), (174, 192), 7, 0, 360, 1.0, -1)
    fast = _feather_mask(mask, 7.0, large_mesh_crop=True)
    full = _feather_mask(mask, 7.0, large_mesh_crop=False)
    rgb_error = abs(fast - full) * 255.0
    assert 0.0 < float(rgb_error.max()) <= 3.0
    assert float(np.percentile(rgb_error, 99)) <= 1.5


def test_live_alpha_feather_half_grid_close_at_live_sigma() -> None:
    mask = np.zeros((280, 300), np.float32)
    cv2.ellipse(mask, (150, 140), (110, 120), 7, 0, 360, 1.0, -1)
    fast = _feather_mask(mask, 3.4, large_mesh_crop=True)
    full = _feather_mask(mask, 3.4, large_mesh_crop=False)
    error = abs(fast - full) * 255.0
    assert float(error.max()) <= 5.0
    assert float(np.percentile(error, 99)) <= 4.0
