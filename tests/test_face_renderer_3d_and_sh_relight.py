"""Tests for the dense 3D UV Z-buffer renderer and SH normal relighting."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_renderer_3d import (
    FaceRenderer3D,
    fast_two_band_blend_roi,
    transfer_sensor_micrograin,
)
from imageguard.evaluation.sh_relighting import (
    SphericalHarmonicsRelighter,
    sh_basis,
)


def _occlusion_scene() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two quads: a depth-5 cheek and a depth-1 nose in front of its centre."""
    texture = np.zeros((64, 64, 3), dtype=np.uint8)
    texture[:, :32] = (255, 0, 0)  # blue in BGR
    texture[:, 32:] = (0, 0, 255)  # red in BGR
    target = np.zeros((8, 3), dtype=np.float32)
    target[0] = (10, 10, 5)
    target[1] = (50, 10, 5)
    target[2] = (50, 50, 5)
    target[3] = (10, 50, 5)
    target[4] = (30, 18, 1)
    target[5] = (42, 18, 1)
    target[6] = (42, 42, 1)
    target[7] = (30, 42, 1)
    source = target.copy()
    source[0, :2] = (4, 4)
    source[1, :2] = (28, 4)
    source[2, :2] = (28, 28)
    source[3, :2] = (4, 28)
    source[4, :2] = (36, 8)
    source[5, :2] = (60, 8)
    source[6, :2] = (60, 56)
    source[7, :2] = (36, 56)
    source[:, 2] = 0.0
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    return target, source, triangles, texture


def _grid_mesh(n: int = 8, extent: float = 40.0) -> tuple[np.ndarray, np.ndarray]:
    coords = np.linspace(10.0, 10.0 + extent, n, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(coords, coords)
    vertices = np.zeros((n * n, 3), dtype=np.float32)
    vertices[:, 0] = grid_x.ravel()
    vertices[:, 1] = grid_y.ravel()
    vertices[:, 2] = 5.0
    triangles = []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col
            b = a + 1
            c = a + n
            d = c + 1
            triangles.append((a, b, d))
            triangles.append((a, d, c))
    return vertices, np.asarray(triangles, dtype=np.int64)


def _normal_grid(size: int = 16, extent: float = 1.1) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xs / (size - 1) - 0.5) * extent
    ny = (ys / (size - 1) - 0.5) * extent
    nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.05))
    normals = np.stack((nx, ny, nz), axis=-1).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return normals


def test_rasterizer_z_buffer_occludes_cheek_behind_nose() -> None:
    target, source, triangles, texture = _occlusion_scene()
    renderer = FaceRenderer3D(64, 64)
    result = renderer.render(
        target, triangles, source_vertices=source, source_texture=texture,
    )
    assert result is not None
    assert result.orientation == 1
    assert result.jacobian_fold_count == 0
    assert result.fold_count == 0
    assert result.as_metadata()["detected_fold_count"] == 0
    assert result.rendered_triangle_count == 4
    assert result.mask[30, 36] == 255
    assert result.mask[15, 15] == 255
    assert result.mask[5, 5] == 0
    # The nearer nose (depth 1) wins over the cheek (depth 5) in the overlap.
    center = result.texture[30, 36].astype(np.int32)
    cheek = result.texture[15, 15].astype(np.int32)
    assert center[2] > 200 and center[0] < 50  # red nose sample
    assert cheek[0] > 200 and cheek[2] < 50  # blue cheek sample
    assert result.depth[30, 36] == pytest.approx(1.0, abs=1e-4)
    assert result.depth[15, 15] == pytest.approx(5.0, abs=1e-4)
    assert result.owner[30, 36] in (2, 3)
    assert result.owner[15, 15] in (0, 1)
    assert np.isfinite(result.normals[30, 36]).all()
    assert result.normals[30, 36, 2] == pytest.approx(1.0, abs=1e-4)
    assert np.isfinite(result.uv[result.mask > 0]).all()
    assert result.coverage[30, 36] == pytest.approx(1.0)
    assert result.pixel_count == int(np.count_nonzero(result.mask))
    assert np.isinf(result.depth[result.mask == 0]).all()
    assert result.texture[5, 5].tolist() == [0, 0, 0]


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("channels", [3, 4])
def test_projected_attributes_and_colour_share_depth_winner(dtype, channels):
    target, source, triangles, _ = _occlusion_scene()
    # Force equal-depth overlap, including samples shared by multiple triangles.
    target[4:, 2] = target[0, 2]
    tex = np.random.default_rng(6).integers(1, 256, (64, 64, channels), dtype=np.uint8).astype(dtype)
    if dtype == np.float32:
        tex /= 255
    result = FaceRenderer3D(64, 64).render(target, triangles, source_vertices=source, source_texture=tex)
    assert result is not None
    visible = result.owner >= 0
    assert result.rendered_triangle_count == np.unique(result.owner[visible]).size
    np.testing.assert_array_equal(result.coverage, visible.astype(np.float32))
    np.testing.assert_array_equal(result.mask, visible.astype(np.uint8) * 255)
    assert not result.uv[~visible].any() and not result.texture[~visible].any()
    assert not result.normals[~visible].any() and not result.donor_normals[~visible].any()
    assert np.isinf(result.depth[~visible]).all()
    np.testing.assert_allclose(result.depth[visible], 5, atol=1e-5)
    assert result.texture.dtype == tex.dtype
    np.testing.assert_allclose(result.normals[visible, 2], 1, atol=1e-6)
    np.testing.assert_allclose(result.donor_normals[visible, 2], 1, atol=1e-6)
    y, x = np.nonzero(visible)
    nose = result.owner[visible] >= 2
    expected_u = np.where(nose, 36 + (x - 30) * 2, 4 + (x - 10) * 0.6)
    expected_v = np.where(nose, 8 + (y - 18) * 2, 4 + (y - 10) * 0.6)
    expected_uv = np.column_stack((expected_u, expected_v)).astype(np.float32)
    np.testing.assert_allclose(result.uv[visible], expected_uv, atol=1e-5)
    rgb = cv2.remap(tex, expected_uv.reshape(-1, 1, 2), None, cv2.INTER_LINEAR)
    np.testing.assert_allclose(result.texture[visible], rgb[:, 0], atol=1e-6)


def test_wide_roi_samples_across_remap_limit():
    dst = np.float32([[32759, 0, 2], [32769, 0, 2], [32769, 3, 2], [32759, 3, 2]])
    uv = dst[:, :2] - np.float32([32759, 0])
    tex = np.arange(4 * 11 * 3, dtype=np.uint8).reshape(4, 11, 3)
    result = FaceRenderer3D(32770, 4).render(
        dst, np.array([[0, 1, 2], [0, 2, 3]]), source_uv=uv, source_texture=tex,
    )
    assert result is not None and result.pixel_count == 44
    assert not result.texture[:, :32759].any()
    np.testing.assert_array_equal(result.texture[:, 32759:], tex)
    np.testing.assert_array_equal(result.donor_normals, result.normals)
    assert not np.shares_memory(result.donor_normals, result.normals)


def test_clipped_sampling_spans_two_tiles_and_keeps_holes_empty():
    # The two islands are tiny, but their joint bounding box exceeds
    # OpenCV's map width limit. The second straddles a tile boundary.
    left = np.float32([[2, 1, 0], [10, 1, 0], [10, 4, 0], [2, 4, 0]])
    right = left + np.float32([32762, 0, 0])
    target = np.vstack((left, right))
    faces = np.int32([[0, 1, 2], [0, 2, 3]])
    uv = np.tile(left[:, :2] - np.float32([2, 1]), (2, 1))
    image = np.arange(1, 145, dtype=np.uint8).reshape(4, 9, 4)
    result = FaceRenderer3D(32776, 6).render(
        target, np.vstack((faces, faces + 4)), source_uv=uv, source_texture=image,
    )
    assert result is not None and result.pixel_count == 72
    expected = np.zeros((6, 32776, 4), np.uint8)
    expected[1:5, 2:11] = expected[1:5, 32764:32773] = image
    np.testing.assert_array_equal(result.texture, expected)


def test_transparent_source_border_and_separate_tilted_normals():
    target = np.float32([[2, 3, 0], [12, 3, 5], [12, 13, 5], [2, 13, 0]])
    source = np.float32([[-3, 1, 0], [7, 1, 0], [7, 11, 10], [-3, 11, 10]])
    image = np.full((14, 14, 3), (17, 104, 92), np.uint8)
    result = FaceRenderer3D(16, 16, border_mode=cv2.BORDER_TRANSPARENT).render(
        target, np.int32([[0, 1, 2], [0, 2, 3]]), source_vertices=source, source_texture=image,
    )
    assert result is not None
    assert result.pixel_count == 121
    assert not result.texture[:, :5].any()
    np.testing.assert_array_equal(result.texture[3:14, 5:13], image[1:12, :8])
    np.testing.assert_allclose(result.normals[7, 8], np.array([-1, 0, 2]) / np.sqrt(5), atol=1e-6)
    np.testing.assert_allclose(result.donor_normals[7, 8], np.array([0, -1, 1]) / np.sqrt(2), atol=1e-6)


def test_rasterizer_backface_culling_and_auto_winding() -> None:
    target, source, triangles, texture = _occlusion_scene()
    renderer = FaceRenderer3D(64, 64)
    # Mirror the nose in target projection only: its winding flips and the
    # depth-1 geometry must be culled instead of occluding the cheek.
    flipped = target.copy()
    flipped[4:8, 0] = 72.0 - flipped[4:8, 0]
    result = renderer.render(
        flipped, triangles, source_vertices=source, source_texture=texture,
    )
    assert result is not None
    assert result.backface_triangle_count == 2
    assert result.front_triangle_count == 2
    assert result.jacobian_fold_count == 0
    assert result.depth[30, 36] == pytest.approx(5.0, abs=1e-4)
    assert result.texture[30, 36].astype(np.int32)[0] > 200
    assert result.pixel_count == 41 * 41

    # Reversed winding everywhere (MediaPipe tessellation convention) still
    # renders through auto-orientation.
    reversed_triangles = triangles[:, ::-1].copy()
    reversed_result = renderer.render(
        target, reversed_triangles, source_vertices=source, source_texture=texture,
    )
    assert reversed_result is not None
    assert reversed_result.orientation == -1
    assert reversed_result.front_triangle_count == 4
    assert reversed_result.backface_triangle_count == 0
    assert reversed_result.mask[30, 36] == 255
    assert reversed_result.texture[30, 36].astype(np.int32)[2] > 200


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("kind", ["mirrored", "collapsed"])
def test_rasterizer_rejects_invalid_source_projection_before_depth(explicit, kind):
    target, source, triangles, texture = _occlusion_scene()
    # Keep target triangles in front. The nearer nose must not win the
    # depth test when its source coordinates reverse or collapse.
    broken = source.copy()
    broken[4:, 0] = 96 - broken[4:, 0] if kind == "mirrored" else 48
    result = FaceRenderer3D(64, 64, winding=1).render(
        target, triangles, source_vertices=source if explicit else broken,
        source_uv=broken[:, :2] if explicit else None, source_texture=texture,
    )
    assert result is not None
    assert result.owner[30, 36] in (0, 1)
    assert result.depth[30, 36] == pytest.approx(5, abs=1e-4)
    assert result.texture[30, 36, 0] > 200
    assert result.front_triangle_count == result.rendered_triangle_count == 2
    assert result.detected_fold_count == result.skipped_fold_count == 2
    assert result.repaired_fold_count == result.jacobian_fold_count == 0


def test_reversed_source_projection_cannot_move_unrelated_vertices():
    vertices, triangles = _grid_mesh()
    source = vertices.copy()
    source[36, 0] += 8.5
    result = FaceRenderer3D(64, 64).render(vertices, triangles, source_vertices=source)
    assert result is not None
    v = source[triangles, :2]
    e1, e2 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    wrong = e1[:, 0] * e2[:, 1] <= e1[:, 1] * e2[:, 0]
    assert wrong.any()
    assert not wrong[result.owner[result.mask > 0]].any()
    assert result.skipped_fold_count == int(wrong.sum())
    assert result.repaired_vertex_count == 0


def test_collapsed_source_projection_all_faces_skipped():
    vertices, triangles = _grid_mesh()
    result = FaceRenderer3D(64, 64).render(
        vertices, triangles, source_uv=np.zeros_like(vertices[:, :2]),
    )
    assert result is not None and result.pixel_count == 0
    assert result.skipped_fold_count == result.detected_fold_count == len(triangles)
    assert result.jacobian_fold_count == 0 and (result.owner == -1).all()


@pytest.mark.parametrize("winding", [1, -1])
@pytest.mark.parametrize("fold", [False, True])
def test_projected_area_only_rechecks_moved_neighbourhood(monkeypatch, winding, fold):
    from imageguard.evaluation import face_renderer_3d as fr

    source, triangles = _grid_mesh()
    target = source.copy()
    if winding < 0:
        triangles = triangles[:, ::-1]
    if fold:
        target[36, 0] += 8.5
    signed_area = fr._signed_area
    target_passes = []

    def measure(vertices, faces):
        if vertices.shape[1] == 3:
            target_passes.append(len(faces))
        return signed_area(vertices, faces)

    monkeypatch.setattr(fr, "_signed_area", measure)
    result = FaceRenderer3D(64, 64, winding=winding).render(target, triangles, source_vertices=source)
    assert result is not None and result.pixel_count == 41 * 41
    assert result.front_triangle_count == len(triangles) and result.jacobian_fold_count == 0
    assert bool(result.repaired_fold_count) is fold
    assert target_passes[0] == len(triangles)
    assert all(n < len(triangles) for n in target_passes[1:])


def test_projected_area_counts_rejected_uv_after_shared_vertex_moves():
    source, triangles = _grid_mesh()
    target = source.copy()
    target[36, 0] += 8.5
    # This extra triangle is reversed in UV. Its projected winding changes
    # during repair of the real grid, but it can never own a pixel.
    extra = np.array([[36, 45, 37]])
    with_extra = np.vstack((triangles, extra))
    renderer = FaceRenderer3D(64, 64, winding=1)
    expected = renderer.render(target, triangles, source_vertices=source)
    result = renderer.render(target, with_extra, source_vertices=source)
    assert result is not None and expected is not None and result.repaired_fold_count
    np.testing.assert_array_equal(result.owner, expected.owner)
    np.testing.assert_array_equal(result.uv, expected.uv)
    assert result.skipped_fold_count == 0 and result.backface_triangle_count == 1


def test_implicit_projection_repairs_target_and_keeps_identity_uv():
    vertices, triangles = _grid_mesh()
    vertices[36, 0] += 8.5
    result = FaceRenderer3D(64, 64).render(vertices, triangles)
    assert result is not None and result.repaired_fold_count > 0
    assert result.skipped_fold_count == result.jacobian_fold_count == 0
    y, x = np.nonzero(result.mask)
    assert result.pixel_count == 41 * 41
    np.testing.assert_allclose(result.uv[y, x], np.column_stack((x, y)), atol=1e-5)


@pytest.mark.parametrize("winding", [1, -1])
def test_repair_does_not_trade_a_fold_for_a_valid_neighbour(winding):
    vertices, triangles = _grid_mesh(n=4, extent=30)
    # A receding corner folds one triangle over its neighbour. Pulling
    # the boundary toward the mean used to flip the good triangle too.
    vertices[12, :2] += (15, -15)
    if winding < 0:
        triangles = triangles[:, ::-1]
    renderer = FaceRenderer3D(48, 48, winding=winding)
    before = vertices.copy()
    repaired, meta = renderer._guard_folds(vertices, triangles, winding)
    np.testing.assert_array_equal(vertices, before)
    np.testing.assert_array_equal(repaired, before)
    assert meta["repaired_vertex_count"] == meta["repaired_fold_count"] == 0
    result = renderer.render(vertices, triangles)
    assert result.front_triangle_count == len(triangles) - 1
    assert result.skipped_fold_count == 1
    assert result.backface_triangle_count == 0
    assert result.owner[33, 18] == 12


def test_repair_keeps_silhouette_depth_and_neighbour_area():
    vertices, triangles = _grid_mesh(n=4, extent=30)
    vertices[5, 0] += 15
    vertices[5, 2] = 1.0
    renderer = FaceRenderer3D(48, 48)
    repaired, meta = renderer._guard_folds(vertices, triangles, 1)
    assert meta["repaired_fold_count"] == 2 and meta["skipped_fold_count"] == 0
    boundary = [0, 1, 2, 3, 4, 7, 8, 11, 12, 13, 14, 15]
    np.testing.assert_array_equal(repaired[boundary], vertices[boundary])
    np.testing.assert_array_equal(repaired[:, 2], vertices[:, 2])

    def area(xyz):
        a, b, c = xyz[triangles].transpose(1, 0, 2)
        u, v = b - a, c - a
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    assert np.all(area(repaired) > 0)
    assert np.all(area(repaired) >= 0.5 * area(vertices))
    result = renderer.render(vertices, triangles)
    assert result.pixel_count == 31 * 31


def test_rasterizer_repairs_folded_projection_and_skips_degenerate() -> None:
    vertices, triangles = _grid_mesh()
    renderer = FaceRenderer3D(64, 64)
    valid = renderer.render(
        vertices, triangles, source_vertices=vertices,
        source_texture=np.full((64, 64, 3), 120, np.uint8),
    )
    assert valid is not None
    assert valid.jacobian_fold_count == 0
    assert valid.detected_fold_count == 0
    assert valid.repaired_fold_count == 0
    assert valid.front_triangle_count == len(triangles)
    assert valid.rendered_triangle_count == len(triangles)

    # Push one interior vertex across a neighbouring edge: folds appear.
    folded = vertices.copy()
    center_index = 4 * 8 + 4
    folded[center_index, :2] = (
        vertices[center_index, 0] + 8.5, vertices[center_index, 1] + 0.5,
    )
    xy = folded[:, :2][triangles]
    e1 = xy[:, 1] - xy[:, 0]
    e2 = xy[:, 2] - xy[:, 0]
    signed = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert int((signed <= 0).sum()) >= 1
    repaired = renderer.render(
        folded, triangles, source_vertices=vertices,
        source_texture=np.full((64, 64, 3), 120, np.uint8),
    )
    assert repaired is not None
    assert repaired.detected_fold_count >= 1
    assert repaired.repaired_fold_count >= 1
    assert repaired.repaired_fold_count == repaired.detected_fold_count
    assert repaired.skipped_fold_count == 0
    assert repaired.repaired_vertex_count >= 1
    assert repaired.jacobian_fold_count == 0
    assert repaired.fold_count == 0
    assert repaired.front_triangle_count == len(triangles)
    # The repaired mesh remains a continuous, non-empty surface.
    assert repaired.mask[30, 30] == 255
    assert repaired.mask[10, 10] == 255

    # A collinear degenerate triangle has no valid neighbours and is skipped.
    degenerate = np.array(
        [[10, 10, 0], [20, 20, 0], [30, 30, 0]], dtype=np.float32,
    )
    empty = renderer.render(degenerate, np.array([[0, 1, 2]]))
    assert empty is not None
    assert empty.front_triangle_count == 0
    assert empty.backface_triangle_count == 1
    assert empty.pixel_count == 0
    assert empty.jacobian_fold_count == 0
    invalid = vertices.copy()
    invalid[0, 0] = np.nan
    assert renderer.render(invalid, triangles) is None


@pytest.mark.parametrize("height,width,contrast", [(5, 6, 0.4), (257, 307, 2.0), (128, 128, 1.0)])
def test_bgr_blend_matches_float_reference_in_padded_roi(height, width, contrast) -> None:
    rng = np.random.default_rng(73)
    camera, donor = rng.integers(0, 256, (2, height, width + 8, 3), dtype=np.uint8)
    mask = rng.uniform(-0.2, 1.2, (height, width)).astype(np.float32)
    padded = camera.copy()
    camera, donor, out = (img[:, 4:-4] for img in (camera, donor, padded))
    floating = fast_two_band_blend_roi(
        donor.astype(np.float32), camera.astype(np.float32), mask, high_contrast=contrast,
    )
    expected = np.rint(floating).clip(0, 255).astype(np.uint8)
    actual = fast_two_band_blend_roi(donor, camera, mask, out=out, high_contrast=contrast)
    assert actual is out
    assert cv2.norm(actual, expected, cv2.NORM_INF) <= 1
    np.testing.assert_array_equal(actual[mask <= 0], camera[mask <= 0])
    np.testing.assert_array_equal(actual[mask >= 1], donor[mask >= 1])


def test_live_blend_reuses_bounded_buffers_without_changing_pixels() -> None:
    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

    rng = np.random.default_rng(32)
    workspace = BlendWorkspace()
    original_buffers = None
    for h, w, contrast in [(337, 292, 2.0), (201, 263, 0.4), (316, 289, 1.0), (335, 291, 2.0)]:
        donor, camera = rng.integers(0, 256, (2, h, w + 16, 3), dtype=np.uint8)
        mask = rng.uniform(-0.2, 1.2, (h, w)).astype(np.float32)
        mask[5, 4] = np.nan
        before = mask.copy()
        dst = np.zeros_like(camera)
        roi = dst[:, 8:-8]
        donor, camera = donor[:, 8:-8], camera[:, 8:-8]
        expected = fast_two_band_blend_roi(donor, camera, mask, high_contrast=contrast)
        result = fast_two_band_blend_roi(
            donor, camera, mask, high_contrast=contrast, out=roi, workspace=workspace,
        )
        assert result is roi
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_array_equal(before, mask)
        assert not dst[:, :8].any() and not dst[:, -8:].any()
        buffers = workspace.borrow(h, w)
        assert buffers is not None and not np.shares_memory(result, buffers)
        if original_buffers is None:
            original_buffers = buffers
        else:
            assert np.shares_memory(buffers, original_buffers)
        buffers.fill(np.nan)
    assert workspace.borrow(2160, 3840) is None
    assert np.shares_memory(workspace.borrow(32, 32), original_buffers)


def test_live_blend_reads_valid_float_mask_directly(monkeypatch) -> None:
    rng = np.random.default_rng(127)
    camera, donor = rng.integers(0, 256, (2, 33, 35, 3), dtype=np.uint8)
    mask = rng.random((33, 39), dtype=np.float32)[:, 2:-2]
    mask[:, :5] = (0, 0.25, 0.5, 0.75, 1)
    mask.setflags(write=False)
    original = cv2.pyrDown
    inputs = []

    def record(image, *args, **kwargs):
        if image.ndim == 2:
            inputs.append(image)
        return original(image, *args, **kwargs)

    monkeypatch.setattr(cv2, "pyrDown", record)
    result = fast_two_band_blend_roi(donor, camera, mask)
    assert len(inputs) == 1 and np.shares_memory(inputs[0], mask)
    np.testing.assert_array_equal(result[:, 0], camera[:, 0])
    np.testing.assert_array_equal(result[:, 4], donor[:, 4])
    reference = fast_two_band_blend_roi(donor, camera, mask.astype(np.float64))
    np.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize("size", [6, 33])
def test_live_blend_sanitizes_read_only_masks_without_leaking_across_edges(size) -> None:
    rng = np.random.default_rng(67)
    camera, donor = rng.integers(0, 256, (2, size, size, 3), dtype=np.uint8)
    mask = rng.random((size, size), dtype=np.float32)
    mask[0, :5] = (np.nan, -np.inf, np.inf, -0.1, 1.2)
    mask.setflags(write=False)
    clean = np.nan_to_num(mask).clip(0, 1)
    clean.setflags(write=False)
    actual = fast_two_band_blend_roi(donor, camera, mask, mask_sigma=0)
    expected = fast_two_band_blend_roi(donor, camera, clean, mask_sigma=0)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[0, :2], camera[0, :2])
    np.testing.assert_array_equal(actual[0, 2], donor[0, 2])


def test_fast_two_band_blend_preserves_edges_and_support() -> None:
    height, width = 64, 64
    donor = np.zeros((height, width, 3), dtype=np.uint8)
    donor[:, :40] = 50
    donor[:, 40:] = 200
    camera = np.full((height, width, 3), 125, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.float32)
    mask[:, 8:57] = np.linspace(0.0, 1.0, 49, dtype=np.float32)
    blended = fast_two_band_blend_roi(donor, camera, mask)
    linear = cv2.blendLinear(donor, camera, mask, 1.0 - mask)
    assert blended.dtype == np.uint8
    assert blended.shape == donor.shape
    # Strict support: mask 0 is bit-identical to camera, mask 1 to donor.
    np.testing.assert_array_equal(blended[:, :8], camera[:, :8])
    np.testing.assert_array_equal(blended[:, 57:], camera[:, 57:])
    np.testing.assert_array_equal(blended[:, 56], donor[:, 56])
    # The sharp high-band mask keeps more of the donor step edge than the
    # single-band linear blend at the same feathered transition.
    two_band_gradient = float(
        blended[10, 42, 0].astype(np.int32) - blended[10, 38, 0].astype(np.int32)
    )
    linear_gradient = float(
        linear[10, 42, 0].astype(np.int32) - linear[10, 38, 0].astype(np.int32)
    )
    assert two_band_gradient > linear_gradient * 1.05
    # The low-frequency tone transitions monotonically from camera to donor.
    assert 100 < int(blended[10, 15, 0]) < 125
    assert int(blended[10, 55, 0]) > 170
    assert int(blended[10, 55, 0]) > int(blended[10, 15, 0])

    out = np.zeros_like(donor)
    returned = fast_two_band_blend_roi(donor, camera, mask, out=out)
    assert returned is out
    np.testing.assert_array_equal(out, blended)
    np.testing.assert_array_equal(
        fast_two_band_blend_roi(donor, camera, np.zeros_like(mask)), camera,
    )
    np.testing.assert_array_equal(
        fast_two_band_blend_roi(donor, camera, np.ones_like(mask)), donor,
    )


def test_sensor_micrograin_is_deterministic_and_bounded() -> None:
    rng = np.random.default_rng(7)
    camera = rng.integers(40, 200, (48, 64, 3), dtype=np.uint8)
    donor = np.full((48, 64, 3), 120, dtype=np.uint8)
    mask = np.ones((48, 64), dtype=np.float32)
    first = transfer_sensor_micrograin(donor, camera, mask, strength=0.5)
    second = transfer_sensor_micrograin(donor, camera, mask, strength=0.5)
    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.uint8
    assert first.shape == donor.shape
    assert float(np.abs(first.astype(np.float32) - donor).mean()) > 0.05
    np.testing.assert_array_equal(
        transfer_sensor_micrograin(donor, camera, np.zeros((48, 64), np.float32)),
        donor,
    )
    # Negative grain deltas must clamp at zero, never wrap through abs().
    dark_donor = np.zeros_like(donor)
    dark_grain = transfer_sensor_micrograin(
        dark_donor, camera, mask, strength=20.0, limit=50.0,
    )
    assert int(dark_grain.min()) == 0
    assert float(dark_grain.max()) <= 255.0


def test_sh_basis_exact_order_and_degrees() -> None:
    normals = np.array(
        [[0.0, 0.0, 1.0], [0.6, -0.8, 0.0], [0.3, 0.4, np.sqrt(1.0 - 0.09 - 0.16)]],
        dtype=np.float32,
    )
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    full = sh_basis(normals, degree=2)
    nx, ny, nz = normals.T
    expected = np.column_stack(
        (
            np.ones(len(normals)), nx, ny, nz,
            nx * ny, nx * nz, ny * nz,
            nx * nx - ny * ny, 3.0 * nz * nz - 1.0,
        )
    )
    np.testing.assert_allclose(full, expected, atol=1e-5)
    assert full.shape == (3, 9)
    first = sh_basis(normals, degree=1)
    assert first.shape == (3, 4)
    np.testing.assert_allclose(first, expected[:, :4], atol=1e-5)
    with pytest.raises(ValueError):
        sh_basis(normals, degree=3)
    grid = sh_basis(_normal_grid(4), degree=2)
    assert grid.shape == (4, 4, 9)
    zero = sh_basis(np.zeros((2, 3), dtype=np.float32), degree=2)
    assert np.isfinite(zero).all()


@pytest.mark.parametrize("samples,degree", [(32, 1), (256, 2)])
def test_sh_basis_reused_within_fit_and_same_surface_only(monkeypatch, samples, degree):
    from imageguard.evaluation import sh_relighting as sh

    normals = _normal_grid(16)
    colors = np.repeat((130 + 40 * normals[..., :1]), 3, axis=2).astype(np.uint8)
    mask = np.arange(256).reshape(16, 16) < samples
    relighter = SphericalHarmonicsRelighter()
    calls = []

    def count(n, degree=2):
        calls.append(degree)
        return sh_basis(n, degree)

    monkeypatch.setattr(sh, "sh_basis", count)
    for update in (relighter.update_target, relighter.update_donor):
        calls.clear()
        fit = update(colors, normals, mask)
        assert fit is not None and fit.degree == degree
        assert calls == [degree]

    calls.clear()
    result = relighter.light_ratio(normals, normals)
    assert calls == [degree]
    calls.clear()
    np.testing.assert_array_equal(relighter.light_ratio(normals, normals.copy()), result)
    assert calls == [degree, degree]
    # A view of the same storage can point at the opposite cheek.
    opposite = normals[:, ::-1]
    reference = relighter.light_ratio(normals, opposite.copy())
    assert not np.array_equal(result, reference)
    np.testing.assert_array_equal(relighter.light_ratio(normals, opposite), reference)

    # Reusing a surface between frames must not reuse the previous lighting basis.
    normals[..., 0] *= -1
    calls.clear()
    relighter.light_ratio(normals, normals)
    assert calls == [degree]


def test_sh_basis_mixed_fit_degrees_on_same_surface():
    normals = _normal_grid(16)
    colors = np.full((16, 16, 3), 150, np.uint8)
    relighter = SphericalHarmonicsRelighter()
    relighter.update_target(colors, normals)
    relighter.update_donor(colors, normals, np.arange(256).reshape(16, 16) < 48)
    assert (relighter.target_degree, relighter.donor_degree) == (2, 1)
    reference = relighter.light_ratio(normals, normals.copy())
    np.testing.assert_array_equal(relighter.light_ratio(normals, normals), reference)


def test_sh_directional_ramp_left_right_and_clamp() -> None:
    normals = _normal_grid(16)
    nx = normals[:, :, 0]
    target = np.repeat((120.0 + 50.0 * nx)[:, :, None], 3, axis=2).astype(np.uint8)
    donor = np.repeat((120.0 - 40.0 * nx)[:, :, None], 3, axis=2).astype(np.uint8)
    relighter = SphericalHarmonicsRelighter()
    target_fit = relighter.update_target(target, normals)
    donor_fit = relighter.update_donor(donor, normals)
    assert target_fit is not None and donor_fit is not None
    assert target_fit.degree == 2 and not target_fit.fell_back
    assert donor_fit.degree == 2 and not donor_fit.fell_back
    assert target_fit.coefficients.shape == (9, 3)
    assert target_fit.sample_count == 256
    assert target_fit.condition <= 1.0e3
    ratio = relighter.light_ratio(normals, normals)
    assert ratio.shape == (16, 16, 3)
    assert np.isfinite(ratio).all()
    assert float(ratio.min()) >= 0.62 - 1e-5
    assert float(ratio.max()) <= 1.48 + 1e-5
    left = float(ratio[:, :4, 0].mean())
    right = float(ratio[:, -4:, 0].mean())
    # Target is lit from the right while the donor is lit from the left:
    # the right side receives more light and the left side is attenuated.
    assert left < 0.85
    assert right > 1.20
    assert right / left > 1.45

    swap = np.full((16, 16, 3), 120, dtype=np.uint8)
    relit = relighter.apply(swap, normals, normals)
    assert relit.dtype == np.uint8
    assert relit.shape == swap.shape
    relit_left = float(relit[:, :4, 0].mean())
    relit_right = float(relit[:, -4:, 0].mean())
    assert relit_left < 105.0
    assert relit_right > 140.0
    assert relit_right - relit_left > 50.0

    # Flipping the target light flips the ratio direction.
    opposite = SphericalHarmonicsRelighter()
    opposite.update_target(
        np.repeat((120.0 - 50.0 * nx)[:, :, None], 3, axis=2).astype(np.uint8),
        normals,
    )
    opposite.update_donor(donor, normals)
    flipped = opposite.light_ratio(normals, normals)
    assert float(flipped[:, :4, 0].mean()) > float(flipped[:, -4:, 0].mean())


def test_sh_ema_alpha_fallback_and_finite_guards() -> None:
    normals = _normal_grid(16)
    nx = normals[:, :, 0]
    first_image = np.repeat((110.0 + 35.0 * nx)[:, :, None], 3, axis=2).astype(np.uint8)
    second_image = np.repeat((135.0 - 25.0 * nx)[:, :, None], 3, axis=2).astype(np.uint8)
    relighter = SphericalHarmonicsRelighter()
    first_fit = relighter.update_target(first_image, normals)
    assert first_fit is not None and first_fit.degree == 2
    stored = relighter.target_coefficients
    assert stored is not None
    np.testing.assert_allclose(stored[:9], first_fit.coefficients, atol=1e-5)
    second_fit = relighter.update_target(second_image, normals)
    assert second_fit is not None
    expected = 0.35 * second_fit.coefficients + 0.65 * first_fit.coefficients
    np.testing.assert_allclose(relighter.target_coefficients[:9], expected, atol=1e-5)

    # Fewer than 96 valid skin pixels -> order-1 (4 bands) fallback.
    small_normals = _normal_grid(8)
    small_image = np.full((8, 8, 3), 120, dtype=np.uint8)
    small_fit = relighter.fit(small_image, small_normals)
    assert small_fit is not None
    assert small_fit.sample_count == 64
    assert small_fit.degree == 1
    assert small_fit.fell_back is True
    assert small_fit.reason == "insufficient_samples"
    assert small_fit.coefficients.shape == (4, 3)
    assert np.isfinite(small_fit.coefficients).all()

    # Ill-conditioned design (identical normals) -> order-1 fallback.
    flat_normals = np.zeros((10, 20, 3), dtype=np.float32)
    flat_normals[:, :, 2] = 1.0
    flat_fit = relighter.fit(np.full((10, 20, 3), 120, np.uint8), flat_normals)
    assert flat_fit is not None
    assert flat_fit.degree == 1
    assert flat_fit.fell_back is True
    assert flat_fit.reason == "ill_conditioned"
    assert flat_fit.coefficients.shape == (4, 3)
    assert np.isfinite(flat_fit.coefficients).all()

    # Skin mask restricts the sample set (<96 kept pixels).
    mask = np.zeros((16, 16), dtype=np.float32)
    mask[:, :4] = 1.0
    masked_fit = relighter.fit(first_image, normals, mask)
    assert masked_fit is not None
    assert masked_fit.sample_count == 64
    assert masked_fit.degree == 1

    # Dark, overexposed and non-finite observations never produce a fit or
    # corrupt the stored estimate.
    before = relighter.target_coefficients
    assert relighter.update_target(np.zeros((16, 16, 3), np.uint8), normals) is None
    assert relighter.update_target(np.full((16, 16, 3), 255, np.uint8), normals) is None
    assert relighter.fit(
        np.full((16, 16, 3), np.nan, np.float32), normals,
    ) is None
    np.testing.assert_array_equal(relighter.target_coefficients, before)

    # With no estimates, relighting is an exact identity.
    empty = SphericalHarmonicsRelighter()
    swap = np.full((16, 16, 3), 120, dtype=np.uint8)
    identity = empty.apply(swap, normals, normals)
    np.testing.assert_array_equal(identity, swap)

    # After fitting, extreme swap values/NaN normals still yield bounded,
    # finite, deterministic output.
    relighter.update_donor(second_image, normals)
    for extreme in (np.zeros((16, 16, 3), np.uint8), np.full((16, 16, 3), 255, np.uint8)):
        out = relighter.apply(extreme, normals, normals)
        assert out.dtype == np.uint8
        assert out.shape == extreme.shape
    nan_swap = np.full((16, 16, 3), np.nan, dtype=np.float32)
    nan_out = relighter.apply(nan_swap, normals, normals)
    assert np.isfinite(nan_out).all()
    extreme_normals = np.zeros_like(normals)
    extreme_normals[0, 0] = (np.nan, np.inf, -np.inf)
    ratio = relighter.light_ratio(extreme_normals, normals)
    assert np.isfinite(ratio).all()
    assert float(ratio.min()) >= 0.62 - 1e-5
    assert float(ratio.max()) <= 1.48 + 1e-5
    masked = relighter.apply(swap, normals, normals, np.zeros((16, 16), np.float32))
    np.testing.assert_array_equal(masked, swap)

    # Determinism across fresh instances running the same sequence.
    other = SphericalHarmonicsRelighter()
    other.update_target(first_image, normals)
    other.update_target(second_image, normals)
    other.update_donor(second_image, normals)
    np.testing.assert_allclose(
        relighter.light_ratio(normals, normals),
        other.light_ratio(normals, normals),
        atol=1e-6,
    )


def test_runtime_is_reasonable_generous_budget() -> None:
    # ~900 triangles over a 320x320 ROI.
    grid_n = 22
    xs = np.linspace(30, 290, grid_n, dtype=np.float32)
    ys = np.linspace(10, 310, grid_n, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    target = np.zeros((grid_n * grid_n, 3), dtype=np.float32)
    target[:, 0] = grid_x.ravel()
    target[:, 1] = grid_y.ravel()
    target[:, 2] = 5.0 * np.cos((target[:, 0] - 160.0) / 180.0)
    triangles = []
    for row in range(grid_n - 1):
        for col in range(grid_n - 1):
            a = row * grid_n + col
            b = a + 1
            c = a + grid_n
            d = c + 1
            triangles.extend(((a, b, d), (a, d, c)))
    triangles_arr = np.asarray(triangles, dtype=np.int64)
    source = target.copy()
    source[:, 0] = np.clip((source[:, 0] - 30.0) / 260.0 * 255.0, 0, 255)
    source[:, 1] = np.clip((source[:, 1] - 10.0) / 300.0 * 255.0, 0, 255)
    texture = np.random.default_rng(0).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    renderer = FaceRenderer3D(320, 320)
    for _ in range(3):
        result = renderer.render(
            target, triangles_arr, source_vertices=source, source_texture=texture,
        )
        assert result is not None
    render_times = []
    for _ in range(7):
        start = time.perf_counter()
        result = renderer.render(
            target, triangles_arr, source_vertices=source, source_texture=texture,
        )
        render_times.append(time.perf_counter() - start)
        assert result is not None and result.pixel_count > 50_000
    assert float(np.median(render_times)) < 1.0

    rng = np.random.default_rng(1)
    donor_roi = rng.integers(0, 255, (320, 320, 3), dtype=np.uint8)
    camera_roi = rng.integers(0, 255, (320, 320, 3), dtype=np.uint8)
    mask = np.zeros((320, 320), dtype=np.float32)
    cv2.circle(mask, (160, 160), 100, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 8)
    for _ in range(2):
        fast_two_band_blend_roi(donor_roi, camera_roi, mask)
    blend_times = []
    for _ in range(7):
        start = time.perf_counter()
        fast_two_band_blend_roi(donor_roi, camera_roi, mask)
        blend_times.append(time.perf_counter() - start)
    assert float(np.median(blend_times)) < 0.5

    normals = _normal_grid(16)
    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    relighter = SphericalHarmonicsRelighter()
    fit_times = []
    for _ in range(20):
        start = time.perf_counter()
        fit = relighter.update_target(image, normals)
        fit_times.append(time.perf_counter() - start)
        assert fit is not None
    assert float(np.median(fit_times)) < 0.1
