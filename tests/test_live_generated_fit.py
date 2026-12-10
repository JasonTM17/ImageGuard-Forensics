import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_mesh import (
    MESH_CONTROL_POINTS,
    generated_face_offsets,
    mesh_anchors,
)
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    _affine_crop_maps,
    _feather_mask,
)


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
