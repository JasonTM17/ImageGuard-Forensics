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


def test_live_still_mesh_rejects_noise_but_passes_expression_and_turn(monkeypatch):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    _capture_input(monkeypatch, frame, None)
    tracker = fm.FaceMeshTracker(track_view=True)
    rng = np.random.default_rng(391)
    base = rng.uniform((180, 100), (460, 390), (478, 2)).astype(np.float32)
    base[[33, 133, 362, 263]] = ((246, 190), (284, 190), (356, 190), (394, 190))

    def detect(points, ms):
        face = [SimpleNamespace(x=x / 640, y=y / 480, z=0) for x, y in points]
        tracker._engine.detect_for_video = lambda *_: SimpleNamespace(face_landmarks=[face])
        det, mesh = tracker.detect(frame, timestamp_ms=ms)
        np.testing.assert_array_equal(det[2], fm.mesh_anchors(mesh))
        return mesh

    first = detect(base, 0)
    raw = [base + rng.normal(0, 0.32, base.shape).astype(np.float32) for _ in range(32)]
    filtered = [detect(p, i * 50) for i, p in enumerate(raw, 1)]
    noise = np.std(np.diff(raw, axis=0))
    assert np.std(np.diff(filtered, axis=0)) < 0.55 * noise
    np.testing.assert_allclose(first, base, atol=0.0001)
    blink = base.copy()
    blink[[159, 386, 14], 1] += (6, 6, 9)
    blink[468:, 0] += 4
    moving = [159, 386, 14, 468, 473]
    np.testing.assert_allclose(detect(blink, 1650)[moving], blink[moving], atol=0.0001)
    turn = base + (23, -11)
    np.testing.assert_allclose(detect(turn, 1700), turn, atol=0.0001)
    np.testing.assert_allclose(detect(turn + 0.6, 2150), turn + 0.6, atol=0.0001)
    tracker._engine.detect_for_video = lambda *_: SimpleNamespace(face_landmarks=[])
    assert tracker.detect(frame, timestamp_ms=2200) is None
    np.testing.assert_allclose(detect(turn, 2250), turn, atol=0.0001)
    tracker.close()


@pytest.mark.parametrize("elapsed_ms", [16, 33, 67])
@pytest.mark.parametrize("direction", [(1, 0), (-1, 0), (0, 1), (0.6, -0.8)])
def test_steady_mesh_does_not_alternate_speed_on_constant_pan(elapsed_ms, direction):
    base = np.full((478, 2), (210, 180), np.float32)
    base[[33, 263], 0] = (146, 274)
    step = np.float32(direction) * 1.5552
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points = tracker._live_size = None
    sequence = []
    for frame in range(48):
        current = base + step * frame
        filtered = tracker._steady_mesh(current, elapsed_ms, (480, 640))
        sequence.append(filtered[fm.BROW_CONTOURS[0][2]])
        assert np.linalg.norm(current[33] - filtered[33]) < 1.1
    # A constant input must not settle into alternating short and long steps.
    increments = np.diff(sequence[24:], axis=0)
    np.testing.assert_allclose(increments, np.broadcast_to(step, increments.shape), atol=0.05)
    turn = current + (9, -3)
    np.testing.assert_array_equal(tracker._steady_mesh(turn, elapsed_ms, (480, 640)), turn)


@pytest.mark.parametrize("direction", [-1, 1])
def test_steady_mesh_keeps_brows_relative_to_eye_corners_on_pan(direction):
    base = np.full((478, 2), (210, 180), np.float32)
    base[[33, 263], 0] = (146, 274)
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points, tracker._live_size = base, (480, 640)
    current = base.copy()
    current[:, 0] += direction * 1.5
    # A mild head turn moves the far brow slightly less than the near one.
    # Independent release curves used to stretch this small difference.
    for ids, extra in zip(fm.BROW_CONTOURS, (-0.35, 0.35), strict=True):
        current[list(ids), 0] += direction * extra
    filtered = tracker._steady_mesh(current, 33, (480, 640))
    for ids, corner in zip(fm.BROW_CONTOURS, (33, 263), strict=True):
        np.testing.assert_allclose(
            filtered[list(ids)] - filtered[corner], current[list(ids)] - current[corner], atol=0.05
        )


@pytest.mark.parametrize("anchor", [1, 6, 33])
def test_steady_mesh_one_anchor_spike_does_not_release_both_brows(anchor):
    base = np.full((478, 2), (210, 180), np.float32)
    base[[33, 263], 0] = (146, 274)
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points, tracker._live_size = base, (480, 640)
    current = base.copy()
    brows = list(fm.BROW_CONTOURS[0] + fm.BROW_CONTOURS[1])
    current[brows, 1] += 0.5
    current[anchor, 0] += 8
    current[[14, 159, 468], 1] += 6
    filtered = tracker._steady_mesh(current, 33, (480, 640))
    np.testing.assert_allclose(filtered[brows], base[brows], atol=0.1)
    moving = [anchor, 14, 159, 468]
    np.testing.assert_array_equal(filtered[moving], current[moving])
    # Confirmed movement at two rigid anchors releases the whole mesh.
    tracker._live_points = base
    current[263, 0] += 8
    np.testing.assert_array_equal(tracker._steady_mesh(current, 33, (480, 640)), current)


@pytest.mark.parametrize(("roll", "scale"), [(1.25, 1.0), (-1.25, 1.0), (0.0, 1.022), (0.0, 0.978)])
def test_steady_mesh_preserves_face_shape_on_roll_and_zoom(roll, scale):
    center = np.array([210, 180], np.float32)
    base = np.tile(center, (478, 1))
    base[[33, 133, 362, 263, 234, 454], 0] += (-64, -24, 24, 64, -93, 93)
    base[[234, 454], 1] += 30
    brow = fm.BROW_CONTOURS[0][2]
    base[[brow, 61, 291, 152]] += [(-71, -22), (-32, 60), (32, 60), (0, 115)]
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points, tracker._live_size = base, (480, 640)
    # Median translation is close to zero even though both sides are moving.
    matrix = cv2.getRotationMatrix2D((210, 180), roll, scale)
    current = cv2.transform(base[None], matrix)[0]
    filtered = tracker._steady_mesh(current, 33, (480, 640))
    features = [33, 263, brow, 61, 291, 152]
    np.testing.assert_allclose(filtered[features], current[features], atol=0.05)


@pytest.mark.parametrize("idx", [33, 263, 234, 454, [33, 234], [263, 454]])
def test_steady_mesh_one_noisy_side_does_not_release_whole_face(idx):
    base = np.full((478, 2), (210, 180), np.float32)
    base[[33, 263, 234, 454], 0] = (146, 274, 117, 303)
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points, tracker._live_size = base, (480, 640)
    current = base.copy()
    current[idx, 1] += 5.0
    current[14, 1] += 0.5
    filtered = tracker._steady_mesh(current, 33, (480, 640))
    np.testing.assert_allclose(filtered[14], base[14], atol=0.1)
    np.testing.assert_array_equal(filtered[idx], current[idx])


def test_steady_mesh_disagreed_eye_and_cheek_motion_keeps_damping():
    base = np.full((478, 2), (210, 180), np.float32)
    base[[33, 263, 234, 454], 0] = (146, 274, 117, 303)
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points, tracker._live_size = base, (480, 640)
    current = base.copy()
    current[33, 1] += 3
    # Similar vertical component, but the cheek pair mostly moves sideways.
    current[234] += (6, 3)
    current[14, 1] += 0.5
    filtered = tracker._steady_mesh(current, 33, (480, 640))
    np.testing.assert_allclose(filtered[14], base[14], atol=0.1)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("roll", [-28, 0, 28])
def test_closing_lid_reacts_to_coherent_subpixel_motion_only(side, roll):
    # Each lid moves less than the noise radius, but together they close
    # a 24 px eye. A single landmark on the other eye also jitters.
    points = np.full((478, 2), (160, 120), np.float32)
    theta = np.arange(16) * np.pi / 8
    for x, ids in zip((120, 200), fm.EYE_CONTOURS, strict=True):
        points[list(ids)] = np.column_stack((x - 12 * np.cos(theta), 120 + 1.6 * np.sin(theta)))
    now = points.copy()
    closed = np.array(fm.EYE_CONTOURS[side])
    other = np.array(fm.EYE_CONTOURS[1 - side])
    lower, upper = closed[3:6], closed[11:14]
    now[lower, 1] -= 0.6
    now[upper, 1] += 0.6
    now[other[4], 1] -= 0.6
    rotation = cv2.getRotationMatrix2D((160, 120), roll, 1)
    before, current = cv2.transform(np.stack((points, now)), rotation)
    tracker = object.__new__(fm.FaceMeshTracker)
    tracker._live_points, tracker._live_size = before, (240, 320)
    filtered = tracker._steady_mesh(current, 33, (240, 320))

    assert fm.eye_opening(before[closed])[1] > fm.EYE_CLOSED_RATIO
    assert fm.eye_opening(filtered[closed])[1] < fm.EYE_CLOSED_RATIO
    np.testing.assert_allclose(filtered[closed], current[closed], atol=1e-5)
    np.testing.assert_allclose(filtered[other], before[other], atol=0.1)
    np.testing.assert_array_equal(fm.mesh_anchors(filtered), fm.mesh_anchors(current))
    np.testing.assert_array_equal(tracker._live_points, filtered)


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
