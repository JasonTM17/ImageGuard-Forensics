import cv2
import numpy as np
import pytest

from imageguard.evaluation.face_mesh import FACE_OVAL_CONTOUR
from imageguard.evaluation.tracker_compositor import (
    FaceTrackerCompositor,
    _expand_face_layer,
)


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

    shown, state = compositor.composite(frame, camera_pts, mesh_landmarks=camera_mesh, mesh_current=True)

    assert state == "pasted"
    assert compositor.last_decision["render_scale"] == expected
    assert shown.shape == frame.shape
    np.testing.assert_array_equal(shown[:, :200], frame[:, :200])
    np.testing.assert_array_equal(shown[:, -200:], frame[:, -200:])
    np.testing.assert_array_equal(shown[360, 640], face[128, 128])
    np.testing.assert_array_equal(compositor._last_pts, camera_pts)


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
