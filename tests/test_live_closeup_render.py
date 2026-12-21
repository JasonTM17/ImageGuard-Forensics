import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_mesh import FACE_OVAL_CONTOUR
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    _camera_region,
    _expand_face_layer,
)


@pytest.mark.parametrize("h,w", [(720, 1280), (161, 243), (162, 246), (167, 249)])
def test_camera_patch_matches_full_area_grid_at_offsets_and_camera_edges(h, w):
    frame = np.random.default_rng(19).integers(0, 256, (h, w, 3), np.uint8)
    ref = cv2.resize(frame, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    for i in range(6):
        for x, y in ((i, 5 - i), (ref.shape[1] - 70 - i, ref.shape[0] - 41 - i)):
            roi = _camera_region(frame, x, y, 70, 41, 0.75)
            np.testing.assert_array_equal(roi, ref[y:y + 41, x:x + 70])


@pytest.mark.parametrize("scale,setting,expected", [(1.2, None, 1.0), (2.5, None, 0.75), (2.5, "0", 1.0)])
def test_closeup_render_keeps_native_camera_background_and_landmarks(monkeypatch, scale, setting, expected) -> None:
    if setting is None:
        monkeypatch.delenv("IMAGEGUARD_LIVE_CLOSEUP_RENDER", raising=False)
    else:
        monkeypatch.setenv("IMAGEGUARD_LIVE_CLOSEUP_RENDER", setting)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, ::2] = (31, 59, 97)
    face = np.full((256, 256, 3), (123, 169, 201), dtype=np.uint8)
    alpha = np.zeros(face.shape[:2], dtype=np.float32)
    cv2.circle(alpha, (128, 128), 101, 1.0, -1)
    theta = np.linspace(0, 2 * np.pi, len(FACE_OVAL_CONTOUR), endpoint=False)
    mesh = np.full((478, 2), 128, dtype=np.float32)
    mesh[list(FACE_OVAL_CONTOUR)] = np.column_stack((128 + 98 * np.cos(theta), 128 + 113 * np.sin(theta)))
    pts = np.float32([[84, 98], [171, 98], [128, 142], [104, 180], [151, 180]])
    offset = np.float32([640 - 128 * scale, 360 - 128 * scale])
    camera_pts = pts * scale + offset
    camera_mesh = mesh * scale + offset
    frame_to_crop = np.float32([[1 / scale, 0, -offset[0] / scale], [0, 1 / scale, -offset[1] / scale]])
    compositor = FaceTrackerCompositor(fade_seconds=0.0)
    compositor.update(frame, camera_pts, face_crop=face, crop_mat=frame_to_crop, crop_mask=alpha,
                      mesh_landmarks=camera_mesh)

    resized = []
    original = cv2.resize

    def record_resize(src, *args, **kwargs):
        resized.append(src.shape)
        return original(src, *args, **kwargs)

    monkeypatch.setattr(cv2, "resize", record_resize)
    shown, state = compositor.composite(frame, camera_pts, mesh_landmarks=camera_mesh, mesh_current=True)

    assert state == "pasted"
    assert frame.shape not in resized
    assert compositor.last_decision["render_scale"] == expected
    assert shown.shape == frame.shape
    np.testing.assert_array_equal(shown[:, :200], frame[:, :200])
    np.testing.assert_array_equal(shown[:, -200:], frame[:, -200:])
    np.testing.assert_array_equal(shown[360, 640], face[128, 128])
    np.testing.assert_array_equal(compositor._last_pts, camera_pts)


def test_still_head_does_not_toggle_grid_with_small_mask_changes():
    frame = np.zeros((720, 1280, 3), np.uint8)
    face = np.zeros((256, 256, 3), np.uint8)
    face[:, ::3] = 220
    pts = np.float32([[84, 98], [171, 98], [128, 142], [104, 180], [151, 180]])
    scale = 2.2
    offset = np.float32([640, 360]) - 128 * scale
    anchors = pts * scale + offset
    mesh = np.tile(np.float32([640, 360]), (478, 1))
    matrix = np.float32([[1 / scale, 0, -offset[0] / scale], [0, 1 / scale, -offset[1] / scale]])
    comp = FaceTrackerCompositor(fade_seconds=0.0)
    scales, patches = [], []
    for radius in (105, 100, 105, 100, 84):
        alpha = np.zeros((256, 256), np.float32)
        cv2.circle(alpha, (128, 128), radius, 1, -1)
        comp.update(frame, anchors, face_crop=face, crop_mat=matrix, crop_mask=alpha, mesh_landmarks=mesh)
        shown, state = comp.composite(frame, anchors, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        scales.append(comp.last_decision["render_scale"])
        patches.append(shown[330:390, 610:670])
    assert scales == [0.75, 0.75, 0.75, 0.75, 1.0]
    for patch in patches[1:4]:
        np.testing.assert_array_equal(patch, patches[0])


@pytest.mark.parametrize("x,y", [(0, 0), (11, 7), (25, 32), (41, 40)])
def test_closeup_expansion_matches_pixel_centres_without_bicubic_affine(monkeypatch, x, y):
    rng = np.random.default_rng(17)
    face = rng.integers(0, 256, (20, 22, 3), np.uint8)
    alpha = rng.random(face.shape[:2], np.float32)
    original = cv2.warpAffine
    operations = []

    def record_affine(src, *args, **kwargs):
        operations.append(src.ndim)
        return original(src, *args, **kwargs)

    monkeypatch.setattr(cv2, "warpAffine", record_affine)
    shown, _, (rows, cols) = _expand_face_layer(face, alpha, x, y, 0.75, (80, 84), (60, 63))
    mat = np.float32([[0.75, 0, (cols.start + 0.5) * 0.75 - 0.5 - x],
                      [0, 0.75, (rows.start + 0.5) * 0.75 - 0.5 - y]])
    ref = original(face, mat, (cols.stop - cols.start, rows.stop - rows.start),
                   flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    np.testing.assert_allclose(shown, ref, atol=1)
    assert 3 not in operations


def test_forehead_feather_evaluates_only_the_transition_rows(monkeypatch):
    from imageguard.evaluation import tracker_compositor as tc

    mesh = np.zeros((478, 2), np.float32)
    indices = list(tc.BROW_CONTOURS[0] + tc.BROW_CONTOURS[1])
    mesh[indices, 0] = np.linspace(60, 220, len(indices))
    mesh[indices, 1] = 180
    mask = np.ones((300, 280), np.float32)
    lines = []
    arange = np.arange

    def record(*args, **kwargs):
        coords = arange(*args, **kwargs)
        if coords.dtype == np.float32:
            lines.append(coords.size)
        return coords

    monkeypatch.setattr(np, "arange", record)
    assert tc._keep_camera_forehead(mask, mesh, 0, 0, 100.0)
    expected = np.clip((arange(300, dtype=np.float32) - 178) / 10 + 1, 0, 1)
    np.testing.assert_array_equal(mask[:, 90], expected * expected * (3 - 2 * expected))
    assert all(size <= 12 or size == mask.shape[1] for size in lines)


@pytest.mark.parametrize("slope", [-0.25, 0.25])
@pytest.mark.parametrize("top", [80, 140, 175])
def test_forehead_feather_matches_sloped_brows_clipped_by_roi(slope, top):
    from imageguard.evaluation import tracker_compositor as tc

    # Six anchors on a straight line give an analytic curve even when
    # one side is beyond the top or bottom of the camera crop.
    mesh = np.zeros((478, 2), np.float32)
    indices = list(tc.BROW_CONTOURS[0] + tc.BROW_CONTOURS[1])
    anchors = np.resize(np.arange(60, 221, 32), len(indices))
    mesh[indices, 0] = anchors
    mesh[indices, 1] = 180 + slope * (anchors - 140)
    left = 21
    source = np.random.default_rng(29).random((97, 478), dtype=np.float32)
    before = source.copy()
    mask = source[:, ::2]
    cols = np.clip(left + np.arange(mask.shape[1], dtype=np.float32), 60, 220)
    end = 178 + slope * (cols - 140) - top
    rows = np.arange(mask.shape[0], dtype=np.float32)[:, None]
    t = np.clip((rows - end) / 10 + 1, 0, 1)
    expected = before[:, ::2] * (t * t * (3 - 2 * t))

    assert tc._keep_camera_forehead(mask, mesh, left, top, 100.0)
    np.testing.assert_allclose(mask, expected, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(source[:, 1::2], before[:, 1::2])


def test_full_face_motion_limits_dense_maps_to_current_oval(monkeypatch):
    from imageguard.evaluation import tracker_compositor as tc

    frame = np.full((720, 1280, 3), 40, np.uint8)
    patch = np.full((256, 256, 3), 183, np.uint8)
    pts = np.float32([[591, 317], [689, 317], [640, 355], [610, 407], [670, 407]])
    t = np.linspace(0, 2 * np.pi, len(FACE_OVAL_CONTOUR), endpoint=False)
    mesh = np.tile(np.float32([640, 360]), (478, 1))
    mesh[list(FACE_OVAL_CONTOUR)] = np.column_stack((640 + 104 * np.cos(t), 360 + 134 * np.sin(t)))
    sizes = []

    def motion(_frame, _patch, _matrix, to_roi, size, *_args):
        sizes.append(size)
        return tc._affine_crop_maps(to_roi, size, (0, 0))

    def render(full_face):
        comp = FaceTrackerCompositor(fade_seconds=0.0, full_face=full_face)
        comp._closeup_render = False
        monkeypatch.setattr(comp, "_live_motion_maps", motion)
        comp.update(frame, pts, face_crop=patch, crop_mask=np.ones((256, 256), np.float32),
                    crop_mat=np.float32([[0.5, 0, -192], [0, 0.5, -52]]),
                    mesh_landmarks=mesh, motion_ref=np.zeros((128, 128), np.uint8),
                    crop_fit_offsets=np.zeros((256, 256, 2), np.float32))
        out, state = comp.composite(frame, pts, mesh_landmarks=mesh, mesh_current=True)
        assert state == "pasted"
        return out

    optimized = render(True)
    assert sizes[0][0] < 320 and sizes[0][1] < 380
    monkeypatch.setattr(tc, "_visible_oval_bounds", lambda bounds, *_: bounds)
    reference = render(True)
    assert np.prod(sizes[0]) < 0.5 * np.prod(sizes[1])
    np.testing.assert_allclose(optimized, reference, atol=1)


@pytest.mark.parametrize("frame_shape", [(8, 12), (9, 11)])
def test_closeup_face_alpha_extends_to_the_physical_camera_edge(frame_shape) -> None:
    render_shape = tuple(round(n * 0.75) for n in frame_shape)
    alpha = np.ones(render_shape, dtype=np.float32)
    face = np.full((*render_shape, 3), 255, dtype=np.uint8)

    _, actual, _ = _expand_face_layer(face, alpha, 0, 0, 0.75, frame_shape, render_shape)

    np.testing.assert_array_equal(actual, np.ones(frame_shape, dtype=np.float32))


def test_closeup_interior_layer_does_not_leak_into_the_camera_background() -> None:
    alpha = np.ones((6, 9), dtype=np.float32)
    face = np.full((*alpha.shape, 3), 255, dtype=np.uint8)

    _, actual, _ = _expand_face_layer(face, alpha, 3, 4, 0.75, (24, 28), (18, 21))

    assert actual[0].max() == 0.0
    assert actual[:, -1].max() == 0.0
    assert actual[actual.shape[0] // 2, actual.shape[1] // 2] == 1.0
