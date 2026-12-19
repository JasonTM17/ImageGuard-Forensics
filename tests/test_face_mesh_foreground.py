"""Keep full-frame MediaPipe coordinates when resizing a foreground window."""

import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from imageguard.evaluation import face_mesh as fm


def _capture_input(monkeypatch, frame, box):
    """Capture the buffer passed to the public video API without loading a model."""
    seen = []
    engine = SimpleNamespace(
        detect_for_video=lambda image, _ms: seen.append(image) or SimpleNamespace(face_landmarks=[]),
        close=lambda: None,
    )
    vision = SimpleNamespace(
        FaceLandmarker=SimpleNamespace(create_from_options=lambda _opt: engine),
        FaceLandmarkerOptions=lambda **kw: kw,
        RunningMode=SimpleNamespace(VIDEO=1),
    )
    mp = SimpleNamespace(
        tasks=SimpleNamespace(vision=vision, BaseOptions=lambda **kw: kw),
        Image=lambda *, image_format, data: data,
        ImageFormat=SimpleNamespace(SRGB=1),
    )
    monkeypatch.setitem(sys.modules, "mediapipe", mp)
    monkeypatch.setattr(fm, "cached_sha256_file", lambda _: fm.FACE_MESH_SHA256)
    tracker = fm.FaceMeshTracker()
    assert tracker.detect(frame, foreground=box) is None
    tracker.close()
    return seen[0]


def test_foreground_resize_avoids_full_720p_frame(monkeypatch):
    frame = np.random.default_rng(21).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    box = (581, 213, 188, 225)
    original = cv2.resize
    shapes = []

    def observe(image, *args, **kwargs):
        shapes.append(image.shape)
        return original(image, *args, **kwargs)

    monkeypatch.setattr(cv2, "resize", observe)
    monkeypatch.setenv("IMAGEGUARD_LIVE_MESH_WINDOW", "0")
    reference = _capture_input(monkeypatch, frame, box)
    assert shapes.pop() == frame.shape
    monkeypatch.delenv("IMAGEGUARD_LIVE_MESH_WINDOW")
    np.testing.assert_array_equal(_capture_input(monkeypatch, frame, box), reference)
    assert shapes.pop() == frame.shape
    assert not fm.MeshInputConfig().foreground_window
    monkeypatch.setenv("IMAGEGUARD_LIVE_MESH_WINDOW", "1")
    current = _capture_input(monkeypatch, frame, box)
    np.testing.assert_array_equal(current, reference)
    assert current.flags.c_contiguous
    assert len(shapes) == 1
    height, width, _ = shapes[0]
    assert height < 480 and width < 400
    assert height % 8 == width % 8 == 0


@pytest.mark.parametrize("shape,box", [
    ((720, 1280), (0, 0, 65, 77)),
    ((720, 1280), (1261, 689, 45, 99)),
    ((720, 1280), (-120, 522, 44, 97)),
    ((720, 1280), (0, 0, 1280, 720)),
    ((720, 1280), None),
    ((721, 1281), (37, 51, 301, 351)),
    ((255, 255), (0, 16, 143, 197)),
])
def test_foreground_input_matches_full_camera_at_borders(monkeypatch, shape, box):
    frame = np.random.default_rng(37).integers(0, 256, (*shape, 3), dtype=np.uint8)[:, ::-1]
    original = frame.copy()
    monkeypatch.setenv("IMAGEGUARD_LIVE_MESH_WINDOW", "0")
    reference = _capture_input(monkeypatch, frame, box)
    monkeypatch.setenv("IMAGEGUARD_LIVE_MESH_WINDOW", "1")
    result = _capture_input(monkeypatch, frame, box)
    np.testing.assert_array_equal(result, reference)
    np.testing.assert_array_equal(frame, original)
