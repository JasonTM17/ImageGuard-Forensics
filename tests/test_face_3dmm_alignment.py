"""Tests for metric 3DMM pose extraction, SE(3) filtering and 3D-aware alignment."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from imageguard.evaluation import face_3dmm as f3
from imageguard.evaluation import face_mesh as fm
from imageguard.evaluation.face_3dmm import (
    FaceObservation3D,
    Onnx3DModels,
    SE3OneEuroFilter,
    Unified3DTracker,
    align_face_3d_metric,
    euler_deg_to_rotation,
    extract_pose_from_matrix,
    metric_vertices_from_pose,
    orthonormalize_rotation,
    quaternion_to_rotation,
    resolve_3d_model_paths,
    rotation_to_euler_deg,
    rotation_to_quaternion,
)


def _rotation_difference_deg(a: np.ndarray, b: np.ndarray) -> float:
    rel = a.T @ b
    trace = float(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))
    return float(np.degrees(np.arccos(trace)))


def _canonical_anchors() -> np.ndarray:
    """Five canonical metric anchors: eyes, nose tip, mouth corners (metres)."""
    return np.array(
        (
            (-0.032, 0.010, 0.000),
            (0.032, 0.010, 0.000),
            (0.000, -0.015, 0.020),
            (-0.025, -0.055, 0.005),
            (0.025, -0.055, 0.005),
        ),
        dtype=np.float64,
    )


def _synthetic_anchors(
    pitch: float, yaw: float, roll: float, *,
    translation: tuple[float, float, float] = (0.0, 0.0, -0.5),
    focal: float = 600.0,
    center: tuple[float, float] = (256.0, 256.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    canonical = _canonical_anchors()
    rotation = euler_deg_to_rotation(pitch, yaw, roll)
    trans = np.asarray(translation, dtype=np.float64)
    camera_anchors = canonical @ rotation.T + trans[None, :]
    depth = -camera_anchors[:, 2]
    anchors_2d = np.column_stack(
        (
            center[0] + focal * camera_anchors[:, 0] / depth,
            center[1] - focal * camera_anchors[:, 1] / depth,
        )
    )
    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    return rotation, trans, camera_anchors, anchors_2d, template


@pytest.mark.parametrize(
    "pitch,yaw,roll",
    ((0.0, 0.0, 0.0), (12.0, 30.0, -8.0), (-20.0, -45.0, 15.0), (0.0, 90.0, 0.0)),
)
def test_pose_matrix_roundtrip_recovers_euler_and_so3(
    pitch: float, yaw: float, roll: float,
) -> None:
    rotation = euler_deg_to_rotation(pitch, yaw, roll)
    translation = np.array((1.5, -2.0, -45.0))
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation

    pose = extract_pose_from_matrix(matrix)

    assert pose is not None
    recovered_r, recovered_t, recovered_pitch, recovered_yaw, recovered_roll = pose
    np.testing.assert_allclose(recovered_r, rotation, atol=1e-10)
    np.testing.assert_allclose(recovered_t, translation, atol=1e-12)
    np.testing.assert_allclose(recovered_r.T @ recovered_r, np.eye(3), atol=1e-10)
    assert np.linalg.det(recovered_r) == pytest.approx(1.0, abs=1e-10)
    assert recovered_pitch == pytest.approx(pitch, abs=1e-8)
    assert recovered_yaw == pytest.approx(yaw, abs=1e-8)
    if abs(yaw) < 89.0:
        assert recovered_roll == pytest.approx(roll, abs=1e-8)
    assert rotation_to_euler_deg(rotation) == pytest.approx(
        (pitch, yaw, roll if abs(yaw) < 89.0 else 0.0), abs=1e-8
    )


def test_quaternion_conversion_and_orthonormalization_preserve_so3() -> None:
    rotation = euler_deg_to_rotation(17.0, -33.0, 21.0)
    quat = rotation_to_quaternion(rotation)
    rebuilt = quaternion_to_rotation(quat)
    np.testing.assert_allclose(rebuilt, rotation, atol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(quat), 1.0, atol=1e-12)

    scaled = rotation * 2.7 + 0.01
    fixed = orthonormalize_rotation(scaled)
    np.testing.assert_allclose(fixed.T @ fixed, np.eye(3), atol=1e-10)
    assert np.linalg.det(fixed) == pytest.approx(1.0, abs=1e-10)

    reflection = orthonormalize_rotation(-np.eye(3) + 0.02)
    np.testing.assert_allclose(reflection.T @ reflection, np.eye(3), atol=1e-10)
    assert np.linalg.det(reflection) == pytest.approx(1.0, abs=1e-10)


def test_extract_pose_rejects_malformed_matrices() -> None:
    assert extract_pose_from_matrix(np.zeros((4, 4))) is None
    assert extract_pose_from_matrix(np.eye(3)) is None
    bad = np.eye(4)
    bad[0, 0] = np.nan
    assert extract_pose_from_matrix(bad) is None
    flipped = np.eye(4)
    flipped[0, 0] = -1.0
    assert extract_pose_from_matrix(flipped) is None
    sheared = np.eye(4)
    sheared[3, 0] = 0.5
    assert extract_pose_from_matrix(sheared) is None


def test_metric_vertices_use_pose_plane_and_relative_depth() -> None:
    matrix = np.eye(4)
    matrix[:3, 3] = (0.0, 0.0, -50.0)
    points = np.array(((256.0, 256.0), (320.0, 256.0), (256.0, 320.0)))
    relative_z = np.array((0.0, 0.0, -0.1))
    vertices = metric_vertices_from_pose(points, relative_z, matrix, (512, 512))

    assert vertices is not None
    assert vertices.shape == (3, 3)
    # At the image center, the face plane passes through the matrix translation.
    np.testing.assert_allclose(vertices[0], (0.0, 0.0, -50.0), atol=1e-10)
    # Pixel offsets are scaled by depth / focal (512 px focal at depth 50).
    np.testing.assert_allclose(vertices[1, 0], 64.0 * 50.0 / 512.0, atol=1e-10)
    np.testing.assert_allclose(vertices[1, 2], -50.0, atol=1e-10)
    # A negative relative z moves a vertex toward the camera along the normal.
    np.testing.assert_allclose(vertices[2, 2], -45.0, atol=1e-10)
    # The result is not the legacy `point.z * width` pixel approximation.
    legacy_depth = relative_z * 512.0
    assert not np.allclose(vertices[:, 2], legacy_depth)

    assert metric_vertices_from_pose(points, relative_z, np.zeros((4, 4)), (512, 512)) is None
    assert metric_vertices_from_pose(points, relative_z[:2], matrix, (512, 512)) is None


def test_align_face_3d_metric_scale_is_stable_under_yaw_and_pitch() -> None:
    reference_scale = None
    for pitch, yaw in ((0.0, 0.0), (0.0, 25.0), (0.0, -50.0), (0.0, 50.0), (25.0, 0.0), (-25.0, 0.0)):
        rotation, translation, camera_anchors, anchors_2d, template = _synthetic_anchors(
            pitch, yaw, 0.0
        )
        matrix, meta = align_face_3d_metric(
            anchors_2d,
            rotation=rotation,
            translation=translation,
            anchors_3d=camera_anchors,
            template=template,
            output_size=256,
        )

        assert meta["method"] == "3d_metric"
        assert matrix.shape == (2, 3)
        assert np.isfinite(matrix).all()
        assert meta["yaw_deg"] == pytest.approx(yaw, abs=1e-8)
        assert meta["pitch_deg"] == pytest.approx(pitch, abs=1e-8)
        # Affine scale is unaffected by the cos(yaw)/cos(pitch) foreshortening.
        singular = np.linalg.svd(matrix[:, :2], compute_uv=False)
        assert singular[0] == pytest.approx(singular[1], rel=1e-10)
        if reference_scale is None:
            reference_scale = float(meta["scale"])
        assert float(meta["scale"]) == pytest.approx(reference_scale, rel=1e-9)
        assert singular[0] == pytest.approx(reference_scale, rel=1e-9)
        assert singular[0] * float(meta["crop_to_image_scale"]) == pytest.approx(1.0, rel=1e-9)

        # The observed anchor centroid maps to the template centroid.
        mapped = anchors_2d.mean(axis=0) @ matrix[:, :2].T + matrix[:, 2]
        np.testing.assert_allclose(mapped, template.mean(axis=0), atol=1e-4)

        # Homogeneous affine and the 3x4 projection are consistent.
        homogeneous = np.eye(3)
        homogeneous[:2] = matrix
        np.testing.assert_allclose(meta["matrix_3x3"], homogeneous, atol=1e-6)
        projection = meta["projection_3x4"]
        assert projection.shape == (3, 4)
        canonical_h = np.column_stack((_canonical_anchors(), np.ones(5)))
        projected = canonical_h @ projection.T
        projected_2d = projected[:, :2] / projected[:, 2:3]
        np.testing.assert_allclose(projected_2d, anchors_2d, atol=1e-6)


def test_align_face_3d_metric_accepts_observation_and_has_2d_fallback() -> None:
    rotation, translation, camera_anchors, anchors_2d, template = _synthetic_anchors(
        10.0, -30.0, 5.0
    )
    pose_matrix = np.eye(4)
    pose_matrix[:3, :3] = rotation
    pose_matrix[:3, 3] = translation
    observation = FaceObservation3D.from_matrix(pose_matrix, anchors=camera_anchors)
    assert observation is not None

    matrix, meta = align_face_3d_metric(
        anchors_2d,
        observation,
        template=template,
        output_size=(256, 256),
    )
    assert meta["method"] == "3d_metric"
    assert meta["yaw_deg"] == pytest.approx(-30.0, abs=1e-8)
    assert meta["pitch_deg"] == pytest.approx(10.0, abs=1e-8)
    assert meta["roll_deg"] == pytest.approx(5.0, abs=1e-8)
    assert np.isfinite(matrix).all()

    fallback_matrix, fallback_meta = align_face_3d_metric(
        anchors_2d, template=template, output_size=256
    )
    assert fallback_meta["method"] == "2d_similarity_fallback"
    assert fallback_matrix.shape == (2, 3)
    assert np.isfinite(fallback_matrix).all()


def test_se3_one_euro_filter_preserves_rigidity_and_smooths_pose() -> None:
    filt = SE3OneEuroFilter(
        min_cutoff=1.0,
        beta=0.0,
        d_cutoff=1.0,
        rotation_min_cutoff=1.0,
        rotation_beta=0.0,
        expression_min_cutoff=12.0,
    )
    r0 = np.eye(3)
    t0 = np.zeros(3)
    first = filt.filter(r0, t0, timestamp=0.0)
    np.testing.assert_allclose(first.rotation, r0, atol=1e-12)
    np.testing.assert_allclose(first.translation, t0, atol=1e-12)

    r1 = euler_deg_to_rotation(0.0, 60.0, 0.0)
    t1 = np.array((10.0, 0.0, 0.0))
    second = filt.filter(r1, t1, timestamp=1.0 / 30.0)
    angle = _rotation_difference_deg(r0, second.rotation)
    assert 0.0 < angle < 60.0
    assert 0.0 < float(second.translation[0]) < 10.0
    np.testing.assert_allclose(second.rotation.T @ second.rotation, np.eye(3), atol=1e-10)
    assert np.linalg.det(second.rotation) == pytest.approx(1.0, abs=1e-10)
    unpacked_r, unpacked_t = second
    np.testing.assert_array_equal(unpacked_r, second.rotation)
    np.testing.assert_array_equal(unpacked_t, second.translation)

    for step in range(2, 120):
        result = filt.filter(r1, t1, timestamp=step / 30.0)
        np.testing.assert_allclose(result.rotation.T @ result.rotation, np.eye(3), atol=1e-10)
        assert np.linalg.det(result.rotation) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_allclose(result.rotation, r1, atol=1e-3)
    np.testing.assert_allclose(result.translation, t1, atol=1e-3)

    filt.reset()
    reset_result = filt.filter(r1, t1, timestamp=5.0)
    np.testing.assert_allclose(reset_result.rotation, r1, atol=1e-10)
    np.testing.assert_allclose(reset_result.translation, t1, atol=1e-10)


def test_se3_expression_filter_is_separate_and_high_cutoff() -> None:
    filt = SE3OneEuroFilter(min_cutoff=1.0, beta=0.0, expression_min_cutoff=12.0)
    r0 = np.eye(3)
    t0 = np.zeros(3)
    first = filt.filter(r0, t0, timestamp=0.0, expression=np.array((0.0, 0.0, 0.0, 0.0)))
    assert first.expression is not None
    np.testing.assert_allclose(first.expression, 0.0)

    dt = 1.0 / 30.0
    r1 = euler_deg_to_rotation(0.0, 40.0, 0.0)
    t1 = np.array((4.0, 0.0, 0.0))
    expr1 = np.array((0.3, 0.25, 0.2, 0.1))
    second = filt.filter(r1, t1, timestamp=dt, expression=expr1)
    assert second.expression is not None
    # Expression has a high cutoff so it tracks a blink/mouth change faster
    # than the rigid pose low-pass at the same timestamp.
    assert float(second.expression[0]) > float(second.translation[0] / 4.0)
    assert 0.0 < float(second.expression[0]) < 0.3
    assert float(second.expression[0]) > 0.5 * 0.3

    scalar = filt.filter_expression(0.5, timestamp=dt * 2)
    assert np.asarray(scalar).shape == ()
    assert 0.0 < float(scalar) < 1.0
    row = filt.filter_expression(np.array((0.1, 0.2)), timestamp=dt * 3)
    assert row.shape == (2,)
    assert np.isfinite(row).all()

    # Expression filtering never disturbs the rigid rotation state.
    no_expr = filt.filter_rotation(r1, timestamp=dt * 4)
    np.testing.assert_allclose(no_expr.T @ no_expr, np.eye(3), atol=1e-10)
    assert np.linalg.det(no_expr) == pytest.approx(1.0, abs=1e-10)


def test_filter_observation_returns_filtered_copy_without_mutating_input() -> None:
    filt = SE3OneEuroFilter(min_cutoff=2.0, beta=0.0)
    source = FaceObservation3D.from_pose(
        np.eye(3), np.array((0.0, 0.0, -40.0)), ear_left=0.2, ear_right=0.25, mar=0.05
    )
    filt.filter_observation(source, timestamp=0.0)
    moved = FaceObservation3D.from_pose(
        euler_deg_to_rotation(0.0, 20.0, 0.0),
        np.array((2.0, 0.0, -40.0)),
        ear_left=0.35,
        ear_right=0.40,
        mar=0.25,
    )
    filtered = filt.filter_observation(moved, timestamp=1.0 / 30.0)

    assert filtered is not moved
    np.testing.assert_allclose(moved.rotation, euler_deg_to_rotation(0.0, 20.0, 0.0))
    assert float(moved.ear_left) == pytest.approx(0.35)
    assert _rotation_difference_deg(np.eye(3), filtered.rotation) > 0.0
    assert filtered.pitch == pytest.approx(0.0, abs=1e-8)
    assert filtered.yaw == pytest.approx(rotation_to_euler_deg(filtered.rotation)[1], abs=1e-8)
    assert 0.2 < filtered.ear_left < 0.35
    assert 0.05 < filtered.mar < 0.25


def _face_points(width: int = 640, height: int = 480, count: int = 478):
    rng = np.random.default_rng(7)
    xy = np.column_stack(
        (rng.uniform(200.0, 440.0, count), rng.uniform(120.0, 360.0, count))
    )
    for contour, (cx, cy) in zip(fm.EYE_CONTOURS, ((280.0, 200.0), (360.0, 200.0))):
        n = len(contour)
        for i, idx in enumerate(contour):
            angle = 2.0 * np.pi * i / n
            xy[idx] = (cx + 18.0 * np.cos(angle), cy + 5.0 * np.sin(angle))
    for i, idx in enumerate(fm.INNER_LIP_CONTOUR):
        angle = 2.0 * np.pi * i / len(fm.INNER_LIP_CONTOUR)
        xy[idx] = (320.0 + 25.0 * np.cos(angle), 280.0 + 7.0 * np.sin(angle))
    xy[468] = (275.0, 200.0)
    xy[473] = (355.0, 200.0)
    z = rng.uniform(-0.05, 0.05, count)
    landmarks = [
        SimpleNamespace(
            x=float(xy[i, 0] / width), y=float(xy[i, 1] / height), z=float(z[i])
        )
        for i in range(count)
    ]
    return xy, z, landmarks


def _fake_mediapipe(result):
    class Engine:
        def detect(self, _image):
            return result

        def detect_for_video(self, _image, _ms):
            return result

        def close(self):
            return None

    vision = SimpleNamespace(
        FaceLandmarker=SimpleNamespace(create_from_options=lambda _options: Engine()),
        FaceLandmarkerOptions=lambda **kwargs: kwargs,
        RunningMode=SimpleNamespace(IMAGE="image", VIDEO="video"),
    )
    mp = SimpleNamespace(
        tasks=SimpleNamespace(
            vision=vision,
            BaseOptions=lambda **kwargs: kwargs,
        ),
        Image=lambda **kwargs: object(),
        ImageFormat=SimpleNamespace(SRGB="srgb"),
    )
    return mp


def test_face_mesh_extracts_metric_pose_vertices_and_observation(monkeypatch) -> None:
    width, height = 640, 480
    xy, z, landmarks = _face_points(width, height)
    rotation = euler_deg_to_rotation(10.0, 30.0, -5.0)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = (0.0, 0.0, -50.0)
    result = SimpleNamespace(
        face_landmarks=[landmarks],
        facial_transformation_matrixes=[matrix],
    )
    monkeypatch.setitem(sys.modules, "mediapipe", _fake_mediapipe(result))
    monkeypatch.setattr(fm, "cached_sha256_file", lambda _path: fm.FACE_MESH_SHA256)

    tracker = fm.FaceMeshTracker(still=True, track_view=True)
    try:
        detected = tracker.detect(np.zeros((height, width, 3), dtype=np.uint8))
    finally:
        tracker.close()

    assert detected is not None
    detection, points = detected
    bbox, confidence, anchors = detection
    assert confidence == 1.0
    assert bbox == (200, 120, 240, 240)
    np.testing.assert_allclose(points, xy, atol=1e-3)
    np.testing.assert_allclose(anchors, fm.mesh_anchors(points), atol=1e-5)

    assert tracker.transform_matrix is not None
    np.testing.assert_allclose(tracker.transform_matrix, matrix, atol=1e-6)
    assert tracker.rotation is not None
    np.testing.assert_allclose(tracker.rotation, rotation, atol=1e-5)
    assert tracker.translation is not None
    np.testing.assert_allclose(tracker.translation, (0.0, 0.0, -50.0), atol=1e-5)
    assert tracker.euler_angles is not None
    assert tracker.euler_angles == pytest.approx((10.0, 30.0, -5.0), abs=1e-4)
    assert tracker.pitch == pytest.approx(10.0, abs=1e-4)
    assert tracker.yaw == pytest.approx(30.0, abs=1e-4)
    assert tracker.roll == pytest.approx(-5.0, abs=1e-4)

    # Backward-compatible view/depth fields keep their existing definitions.
    np.testing.assert_allclose(
        tracker.view_direction, fm._view_from_face_transform(matrix.astype(np.float64))
    )
    assert tracker.depth is not None
    np.testing.assert_allclose(tracker.depth, z.astype(np.float32) * width, atol=1e-4)

    # New metric vertices come from the pose matrix, not the pixel z approximation.
    assert tracker.metric_vertices is not None
    assert tracker.metric_vertices.shape == (478, 3)
    assert np.isfinite(tracker.metric_vertices).all()
    assert np.mean(np.abs(tracker.metric_vertices[:, 2] - tracker.depth)) > 1.0
    assert tracker.vertices_3d is tracker.metric_vertices

    observation = tracker.observation_3d
    assert observation is not None
    assert isinstance(observation, FaceObservation3D)
    assert observation.source == "mediapipe_face_mesh"
    np.testing.assert_allclose(observation.rotation, tracker.rotation, atol=1e-10)
    np.testing.assert_allclose(observation.translation, tracker.translation, atol=1e-10)
    assert observation.anchors is not None and observation.anchors.shape == (5, 3)
    assert observation.iris is not None and observation.iris.shape == (2, 2)
    assert observation.gaze is not None and observation.gaze.shape == (2, 2)
    assert observation.ear_left > 0.0 and observation.ear_right > 0.0
    assert observation.mar > 0.0
    assert observation.vertices is tracker.metric_vertices
    assert observation.matrix is not None
    np.testing.assert_allclose(observation.matrix, matrix, atol=1e-6)


def test_face_mesh_missing_or_malformed_matrix_degrades_without_breaking(monkeypatch) -> None:
    width, height = 640, 480
    _xy, _z, landmarks = _face_points(width, height)
    monkeypatch.setattr(fm, "cached_sha256_file", lambda _path: fm.FACE_MESH_SHA256)

    for matrix in (None, np.zeros((4, 4), dtype=np.float32)):
        result = SimpleNamespace(
            face_landmarks=[landmarks],
            facial_transformation_matrixes=None if matrix is None else [matrix],
        )
        monkeypatch.setitem(sys.modules, "mediapipe", _fake_mediapipe(result))
        tracker = fm.FaceMeshTracker(still=True, track_view=True)
        try:
            detected = tracker.detect(np.zeros((height, width, 3), dtype=np.uint8))
        finally:
            tracker.close()
        assert detected is not None
        assert tracker.observation_3d is None
        assert tracker.rotation is None
        assert tracker.metric_vertices is None
        assert tracker.view_direction is None


def test_face_mesh_default_tracker_exposes_observation_only_when_matrix_present(monkeypatch) -> None:
    width, height = 640, 480
    _xy, _z, landmarks = _face_points(width, height)
    matrix = np.eye(4, dtype=np.float32)
    matrix[:3, 3] = (0.0, 0.0, -42.0)
    result = SimpleNamespace(
        face_landmarks=[landmarks],
        facial_transformation_matrixes=[matrix],
    )
    monkeypatch.setitem(sys.modules, "mediapipe", _fake_mediapipe(result))
    monkeypatch.setattr(fm, "cached_sha256_file", lambda _path: fm.FACE_MESH_SHA256)

    tracker = fm.FaceMeshTracker(still=True)
    try:
        detected = tracker.detect(np.zeros((height, width, 3), dtype=np.uint8))
    finally:
        tracker.close()

    assert detected is not None
    # Existing defaults keep view_direction and depth disabled unless track_view=True.
    assert tracker.view_direction is None
    assert tracker.depth is None
    assert tracker.observation_3d is not None
    assert tracker.euler_angles == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_unified_tracker_falls_back_when_local_onnx_weights_are_missing(tmp_path) -> None:
    fake_obs = FaceObservation3D.from_pose(np.eye(3), np.array((0.0, 0.0, -50.0)))
    points = np.zeros((478, 2), dtype=np.float32)
    points[:, 0] = np.linspace(10.0, 110.0, 478)
    points[:, 1] = np.linspace(20.0, 120.0, 478)
    detection = ((25, 30, 90, 90), 0.9, fm.mesh_anchors(points))

    class FakeMediaPipeTracker:
        def __init__(self) -> None:
            self.observation_3d = fake_obs
            self.closed = False

        def detect(self, _frame, *, foreground=None):
            return detection, points

        def close(self):
            self.closed = True

    created: list[FakeMediaPipeTracker] = []

    def factory():
        tracker = FakeMediaPipeTracker()
        created.append(tracker)
        return tracker

    tracker = Unified3DTracker(model_dir=tmp_path, mediapipe_tracker_factory=factory)
    assert tracker.models.available == ()
    assert tracker.models.has_3dmm_stack() is False
    assert tracker.active_backend == "mediapipe_fallback"
    assert tracker.using_fallback is True
    assert tracker.fallback_reason == "onnx_models_missing"
    status = tracker.model_status()
    assert set(status) == {"scrfd", "3ddfa_v2", "1k3d68", "2d106det"}
    assert all(not entry["loaded"] for entry in status.values())

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    observed = tracker.detect_observation(frame)
    assert observed is fake_obs
    assert tracker.fallback_frames == 1
    assert tracker.last_observation is fake_obs
    result = tracker.detect(frame)
    assert result is not None
    np.testing.assert_array_equal(result[1], points)
    assert tracker.fallback_frames == 2
    assert len(created) == 1

    tracker.close()
    assert created[0].closed is True


def test_unified_tracker_onnx_discovery_env_override_and_failure_fallback(
    tmp_path, monkeypatch,
) -> None:
    model_dir = tmp_path / "weights"
    model_dir.mkdir()
    for spec in f3.MODEL_3D_SPECS:
        (model_dir / spec.filename).write_bytes(b"placeholder")

    for spec in f3.MODEL_3D_SPECS:
        monkeypatch.delenv(spec.env_var, raising=False)
    monkeypatch.delenv("IMAGEGUARD_3DMM_MODEL_DIR", raising=False)

    default_paths = resolve_3d_model_paths()
    assert default_paths["scrfd"] == f3.model_root() / "models" / "scrfd_2.5g_bnkps.onnx"

    monkeypatch.setenv("IMAGEGUARD_3DMM_MODEL_DIR", str(model_dir))
    env_paths = resolve_3d_model_paths()
    assert env_paths["3ddfa_v2"] == model_dir / "3ddfa_v2_mb1_120x120.onnx"

    override = tmp_path / "custom_scrfd.onnx"
    override.write_bytes(b"x")
    monkeypatch.setenv("IMAGEGUARD_SCRFD_MODEL", str(override))
    assert resolve_3d_model_paths()["scrfd"] == override
    # Explicit model_dir wins over directory/individual environment overrides.
    assert resolve_3d_model_paths(model_dir)["scrfd"] == model_dir / "scrfd_2.5g_bnkps.onnx"

    loaded: dict[str, object] = {}

    def session_factory(key: str, path):
        loaded[key] = path
        return SimpleNamespace(key=key, path=str(path))

    models = Onnx3DModels.discover(model_dir, session_factory=session_factory)
    assert set(loaded) == {"scrfd", "3ddfa_v2", "1k3d68", "2d106det"}
    assert set(models.available) == set(loaded)
    assert models.has_3dmm_stack() is True
    assert models.missing == ()

    fake_obs = FaceObservation3D.from_pose(np.eye(3), np.array((0.0, 0.0, -50.0)))
    infer_calls: list[np.ndarray] = []

    def good_infer(frame, bundle):
        infer_calls.append(frame)
        assert bundle is models
        return fake_obs

    class FakeFallback:
        observation_3d = FaceObservation3D.from_pose(
            np.eye(3), np.array((0.0, 0.0, -55.0)), source="fallback"
        )

        def detect(self, _frame, *, foreground=None):
            points = np.zeros((478, 2), dtype=np.float32)
            points[:, 0] = np.linspace(5.0, 100.0, 478)
            points[:, 1] = np.linspace(5.0, 100.0, 478)
            return ((10, 10, 90, 90), 0.8, fm.mesh_anchors(points)), points

        def close(self):
            return None

    tracker = Unified3DTracker(
        models=models,
        onnx_infer=good_infer,
        mediapipe_tracker_factory=FakeFallback,
    )
    assert tracker.active_backend == "onnx_3dmm"
    assert tracker.using_fallback is False
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    assert tracker.detect_observation(frame) is fake_obs
    assert len(infer_calls) == 1
    assert tracker.onnx_frames == 1
    tracker.close()

    # A failing ONNX inference must degrade to the MediaPipe fallback path.
    models2 = Onnx3DModels.discover(model_dir, session_factory=session_factory)

    def broken_infer(_frame, _bundle):
        raise RuntimeError("synthetic onnx failure")

    fallback_tracker = Unified3DTracker(
        models=models2,
        onnx_infer=broken_infer,
        mediapipe_tracker_factory=FakeFallback,
    )
    observed = fallback_tracker.detect_observation(frame)
    assert observed is not None
    assert observed.source == "fallback"
    assert fallback_tracker.active_backend == "mediapipe_fallback"
    assert fallback_tracker.fallback_reason == "onnx_infer_failed"
    assert fallback_tracker.fallback_frames == 1
    fallback_tracker.close()


def test_unified_tracker_loaded_onnx_without_infer_adapter_uses_fallback(tmp_path) -> None:
    for spec in f3.MODEL_3D_SPECS:
        (tmp_path / spec.filename).write_bytes(b"placeholder")
    models = Onnx3DModels.discover(
        tmp_path, session_factory=lambda key, path: SimpleNamespace(key=key)
    )
    tracker = Unified3DTracker(models=models, allow_mediapipe_fallback=True)
    assert tracker.models.has_3dmm_stack() is True
    assert tracker.active_backend == "mediapipe_fallback"
    assert tracker.fallback_reason == "onnx_infer_not_configured"
    tracker.close()


# ---------------------------------------------------------------------------
# Synthetic pinhole geometry properties for the 3D-aware alignment
# ---------------------------------------------------------------------------

def _template_plane_anchors(scale: float = 0.001) -> np.ndarray:
    """Coplanar canonical anchors whose 2D layout matches the 256 template."""
    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    centered = template - template.mean(axis=0)
    return np.column_stack(
        (scale * centered[:, 0], -scale * centered[:, 1], np.zeros(5, dtype=np.float64))
    )


def _synthetic_plane(
    pitch: float,
    yaw: float,
    roll: float,
    *,
    focal: float = 1280.0,
    center: tuple[float, float] = (640.0, 360.0),
    depth: float = 0.55,
    offset: tuple[float, float] = (0.05, -0.02),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    canonical = _template_plane_anchors()
    rotation = euler_deg_to_rotation(pitch, yaw, roll)
    translation = np.array((offset[0], offset[1], -depth), dtype=np.float64)
    camera = canonical @ rotation.T + translation[None, :]
    depth_each = -camera[:, 2]
    anchors_2d = np.column_stack(
        (
            center[0] + focal * camera[:, 0] / depth_each,
            center[1] - focal * camera[:, 1] / depth_each,
        )
    )
    return rotation, translation, camera, anchors_2d


@pytest.mark.parametrize(
    "pitch,yaw,roll",
    ((0.0, 0.0, 0.0), (0.0, 0.0, 37.0), (0.0, 0.0, -90.0), (0.0, 0.0, 180.0)),
)
def test_align_face_3d_metric_plane_warp_matches_template(
    pitch: float, yaw: float, roll: float,
) -> None:
    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    rotation, translation, camera, anchors_2d = _synthetic_plane(pitch, yaw, roll)
    matrix, meta = align_face_3d_metric(
        anchors_2d,
        rotation=rotation,
        translation=translation,
        anchors_3d=camera,
        template=template,
        focal_length=1280.0,
        principal_point=(640.0, 360.0),
    )
    assert meta["method"] == "3d_metric"
    warp = np.column_stack((anchors_2d, np.ones(5))) @ meta["matrix_3x3"].T
    np.testing.assert_allclose(warp[:, :2], template, atol=1e-5)
    # The published float32 matrix maps the same pixels to the same place.
    mapped = anchors_2d @ matrix[:, :2].T + matrix[:, 2]
    np.testing.assert_allclose(mapped, template, atol=1e-2)


@pytest.mark.parametrize(
    "pitch,yaw,roll",
    ((12.0, -25.0, 18.0), (-20.0, 30.0, -35.0), (15.0, 45.0, 25.0), (25.0, -45.0, -20.0)),
)
def test_align_face_3d_metric_warped_anchors_stay_near_template(
    pitch: float, yaw: float, roll: float,
) -> None:
    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    rotation, translation, camera, anchors_2d = _synthetic_plane(pitch, yaw, roll)
    _matrix, meta = align_face_3d_metric(
        anchors_2d,
        rotation=rotation,
        translation=translation,
        anchors_3d=camera,
        template=template,
        focal_length=1280.0,
        principal_point=(640.0, 360.0),
    )
    assert meta["method"] == "3d_metric"
    warp = np.column_stack((anchors_2d, np.ones(5))) @ meta["matrix_3x3"].T
    residual = np.linalg.norm(warp[:, :2] - template, axis=1)
    eye_span = float(np.linalg.norm(template[1] - template[0]))
    assert float(residual.max()) < 0.35 * eye_span
    assert float(residual.mean()) < 0.25 * eye_span
    # The observed anchor centroid still maps exactly to the template centroid.
    mapped_centroid = (
        anchors_2d.mean(axis=0) @ meta["matrix_3x3"][:2, :2].T
        + meta["matrix_3x3"][:2, 2]
    )
    np.testing.assert_allclose(mapped_centroid, template.mean(axis=0), atol=1e-4)


@pytest.mark.parametrize(
    "pitch,yaw,roll",
    ((0.0, 0.0, 0.0), (12.0, 35.0, -20.0), (-25.0, -45.0, 30.0), (20.0, 0.0, -40.0)),
)
def test_align_face_3d_metric_warp_pixels_follow_matrix(
    pitch: float, yaw: float, roll: float,
) -> None:
    import cv2

    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    rotation, translation, camera, anchors_2d = _synthetic_plane(pitch, yaw, roll)
    matrix, _meta = align_face_3d_metric(
        anchors_2d,
        rotation=rotation,
        translation=translation,
        anchors_3d=camera,
        template=template,
        output_size=256,
        focal_length=1280.0,
        principal_point=(640.0, 360.0),
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for x, y in anchors_2d:
        xi, yi = round(float(x)), round(float(y))
        frame[yi - 2 : yi + 3, xi - 2 : xi + 3, 0] = 255
    warped = cv2.warpAffine(frame, matrix, (256, 256), flags=cv2.INTER_LINEAR)
    mapped = anchors_2d @ matrix[:, :2].T + matrix[:, 2]
    eye_span = float(np.linalg.norm(template[1] - template[0]))
    for mx, my in mapped:
        x0, x1 = max(0, int(mx) - 4), min(256, int(mx) + 5)
        y0, y1 = max(0, int(my) - 4), min(256, int(my) + 5)
        patch = warped[y0:y1, x0:x1, 0].astype(np.float64)
        assert float(patch.sum()) > 0.0
        ys, xs = np.mgrid[y0:y1, x0:x1]
        centroid = np.array(
            ((patch * xs).sum() / patch.sum(), (patch * ys).sum() / patch.sum())
        )
        np.testing.assert_allclose(centroid, (mx, my), atol=1.5)
    # Every transformed anchor remains close to its template destination.
    assert float(np.linalg.norm(mapped - template, axis=1).max()) < 0.4 * eye_span


@pytest.mark.parametrize(
    "pitch,yaw,roll",
    (
        (0.0, 0.0, 0.0),
        (12.0, 30.0, -8.0),
        (-20.0, -45.0, 15.0),
        (45.0, 0.0, 0.0),
        (-45.0, 45.0, -90.0),
        (0.0, 90.0, 0.0),
        (0.0, -90.0, 0.0),
    ),
)
def test_align_face_3d_metric_projection_and_inverse_roundtrip(
    pitch: float, yaw: float, roll: float,
) -> None:
    rotation, translation, camera, anchors_2d, template = _synthetic_anchors(
        pitch, yaw, roll
    )
    canonical = _canonical_anchors()
    modes = (
        {},
        {"focal_length": 600.0},
        {"principal_point": (256.0, 256.0)},
        {"focal_length": 600.0, "principal_point": (256.0, 256.0)},
    )
    for mode in modes:
        matrix, meta = align_face_3d_metric(
            anchors_2d,
            rotation=rotation,
            translation=translation,
            anchors_3d=camera,
            template=template,
            output_size=256,
            **mode,
        )
        assert meta["method"] == "3d_metric"
        assert meta["focal_length"] == pytest.approx(600.0, rel=1e-6, abs=1e-5)
        assert meta["principal_point"] == pytest.approx((256.0, 256.0), abs=1e-4)
        assert float(meta["reprojection_error_px"]) < 1e-5
        projection = meta["projection_3x4"]
        homogeneous = np.column_stack((canonical, np.ones(5)))
        projected = homogeneous @ projection.T
        assert np.all(projected[:, 2] > 0.0)
        np.testing.assert_allclose(
            projected[:, :2] / projected[:, 2:3], anchors_2d, atol=1e-6
        )
        affine = meta["matrix_3x3"]
        inverse = np.vstack((meta["crop_to_image"], np.zeros((1, 3))))
        inverse[2, 2] = 1.0
        np.testing.assert_allclose(inverse @ affine, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(affine @ inverse, np.eye(3), atol=1e-9)
        image_h = np.column_stack((anchors_2d, np.ones(5)))
        crop_points = image_h @ affine.T
        roundtrip = np.column_stack((crop_points[:, :2], np.ones(5))) @ inverse.T
        np.testing.assert_allclose(roundtrip[:, :2], anchors_2d, atol=1e-7)
        centroid = np.append(anchors_2d.mean(axis=0), 1.0) @ affine.T
        np.testing.assert_allclose(centroid[:2], template.mean(axis=0), atol=1e-5)
        assert matrix.dtype == np.float32 and matrix.shape == (2, 3)
        np.testing.assert_allclose(matrix, affine[:2], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "pitch,yaw,roll",
    (
        (45.0, 45.0, 45.0),
        (-45.0, -45.0, -45.0),
        (90.0, 0.0, 0.0),
        (0.0, 0.0, 90.0),
        (0.0, 0.0, -90.0),
        (0.0, 90.0, 0.0),
    ),
)
def test_align_face_3d_metric_extreme_angles_remain_invertible(
    pitch: float, yaw: float, roll: float,
) -> None:
    rotation, translation, camera, anchors_2d, template = _synthetic_anchors(
        pitch, yaw, roll
    )
    matrix, meta = align_face_3d_metric(
        anchors_2d,
        rotation=rotation,
        translation=translation,
        anchors_3d=camera,
        template=template,
        output_size=256,
    )
    assert meta["method"] == "3d_metric"
    assert np.isfinite(matrix).all() and matrix.shape == (2, 3)
    assert np.isfinite(meta["matrix_3x3"]).all()
    linear = meta["matrix_3x3"][:2, :2]
    assert float(np.linalg.det(linear)) > 0.0
    singular = np.linalg.svd(linear, compute_uv=False)
    assert singular[0] == pytest.approx(singular[1], rel=1e-9)
    inverse = np.vstack((meta["crop_to_image"], [0.0, 0.0, 1.0]))
    np.testing.assert_allclose(
        inverse @ meta["matrix_3x3"], np.eye(3), atol=1e-8
    )
    assert np.isfinite(meta["pitch_deg"])
    assert np.isfinite(meta["yaw_deg"])
    assert np.isfinite(meta["roll_deg"])
    assert meta["yaw_deg"] == pytest.approx(yaw, abs=1e-6)


def test_align_face_3d_metric_degenerate_and_nonfinite_inputs() -> None:
    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    identical = np.full((5, 2), 123.0)
    first, meta = align_face_3d_metric(identical, template=template, output_size=256)
    second, meta_again = align_face_3d_metric(identical, template=template, output_size=256)
    assert meta["method"] == "2d_similarity_fallback"
    assert meta["scale"] == 1.0
    np.testing.assert_array_equal(first, second)
    np.testing.assert_allclose(first, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=0)
    np.testing.assert_array_equal(meta["matrix_3x3"], meta_again["matrix_3x3"])
    assert first.dtype == np.float32

    with pytest.raises(ValueError):
        align_face_3d_metric(np.full((5, 2), np.nan), template=template)
    with pytest.raises(ValueError):
        align_face_3d_metric(np.full((5, 2), np.inf), template=template)
    with pytest.raises(ValueError):
        f3._similarity_2d(np.ones((5, 2)), template)
    with pytest.raises(ValueError):
        f3._similarity_2d(template, np.ones((5, 2)))


def test_align_face_3d_metric_malformed_optional_data_degrades_to_2d() -> None:
    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    rotation, translation, camera, anchors_2d = _synthetic_plane(8.0, -25.0, 10.0)
    canonical = (camera - translation[None, :]) @ rotation
    invalid_extras = (
        {"rotation": np.full((3, 3), np.nan), "translation": translation},
        {"rotation": rotation, "translation": "bad"},
        {"rotation": rotation, "translation": [0.0, 0.0, np.nan]},
        {"rotation": rotation, "translation": translation, "anchors_3d": "bad"},
        {"rotation": rotation, "translation": translation,
         "anchors_3d": np.zeros((5, 4))},
        {"rotation": rotation, "translation": translation,
         "canonical_anchors": np.full((5, 2), np.nan)},
        {"rotation": rotation, "translation": translation,
         "canonical_anchors": np.zeros((5, 4))},
        {"rotation": rotation, "translation": translation, "anchors_3d": camera,
         "focal_length": np.nan},
        {"rotation": rotation, "translation": translation, "anchors_3d": camera,
         "principal_point": "ab"},
    )
    for extra in invalid_extras:
        matrix, meta = align_face_3d_metric(
            anchors_2d, template=template, output_size=256, **extra
        )
        assert meta["method"] == "2d_similarity_fallback"
        assert matrix.shape == (2, 3) and matrix.dtype == np.float32
        assert np.isfinite(matrix).all()

    # A malformed camera anchor array must not hide a usable canonical set.
    matrix, meta = align_face_3d_metric(
        anchors_2d,
        rotation=rotation,
        translation=translation,
        anchors_3d=np.zeros((5, 4)),
        canonical_anchors=canonical,
        template=template,
        output_size=256,
        focal_length=1280.0,
        principal_point=(640.0, 360.0),
    )
    assert meta["method"] == "3d_metric"
    assert np.isfinite(matrix).all()


@pytest.mark.parametrize(
    "translation",
    ((0.2, 0.1, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.5)),
)
def test_align_face_3d_metric_rejects_non_positive_face_depth(
    translation: tuple[float, float, float],
) -> None:
    rotation, _translation, camera, anchors_2d, template = _synthetic_anchors(0.0, 0.0, 0.0)
    matrix, meta = align_face_3d_metric(
        anchors_2d,
        rotation=rotation,
        translation=translation,
        anchors_3d=camera,
        template=template,
        output_size=256,
        focal_length=600.0,
        principal_point=(256.0, 256.0),
    )
    assert meta["method"] == "2d_similarity_fallback"
    assert matrix.shape == (2, 3) and np.isfinite(matrix).all()


def test_similarity_2d_never_emits_reflection_for_mirrored_anchors() -> None:
    rng = np.random.default_rng(11)
    src = rng.normal(size=(5, 2))
    mirrored = src * np.array((1.0, -1.0)) + np.array((10.0, 20.0))
    scale, rotation, translation, _ = f3._similarity_2d(src, mirrored)
    assert np.isfinite(scale) and scale > 0.0
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)
    mapped = scale * (rotation @ src.T).T + translation
    assert np.isfinite(mapped).all()

    template = f3._DEFAULT_ANCHOR_TEMPLATE * 256.0
    pose_rotation, pose_translation, camera, anchors_2d = _synthetic_plane(
        8.0, -25.0, 10.0
    )
    flipped = anchors_2d.copy()
    flipped[:, 0] = 1280.0 - flipped[:, 0]
    matrix, meta = align_face_3d_metric(
        flipped,
        rotation=pose_rotation,
        translation=pose_translation,
        anchors_3d=camera,
        template=template,
        output_size=256,
    )
    assert meta["method"] in {"3d_metric", "2d_similarity_fallback"}
    assert matrix.shape == (2, 3) and np.isfinite(matrix).all()
    assert np.linalg.det(meta["matrix_3x3"][:2, :2]) > 0.0


def test_metric_vertices_from_pose_rejects_nonfinite_and_degenerate_inputs() -> None:
    matrix = np.eye(4)
    matrix[:3, 3] = (0.0, 0.0, -50.0)
    points = np.array(((256.0, 256.0), (320.0, 256.0), (256.0, 320.0)))
    relative_z = np.array((0.0, 0.0, -0.1))
    assert metric_vertices_from_pose(
        np.full((3, 2), np.nan), relative_z, matrix, (512, 512)
    ) is None
    assert metric_vertices_from_pose(
        points, np.array((0.0, np.nan, 0.0)), matrix, (512, 512)
    ) is None
    assert metric_vertices_from_pose(points, relative_z, matrix, (0, 512)) is None
    assert metric_vertices_from_pose(points, relative_z, matrix, (512, 512), focal_length=0.0) is None
    behind = matrix.copy()
    behind[2, 3] = 50.0
    assert metric_vertices_from_pose(points, relative_z, behind, (512, 512)) is None


def test_face_observation_pose_arrays_are_owned_and_consistent() -> None:
    translation = np.array((0.0, 0.0, -0.5))
    observation = FaceObservation3D.from_pose(np.eye(3), translation)
    translation[0] = 99.0
    np.testing.assert_allclose(observation.translation, (0.0, 0.0, -0.5))
    np.testing.assert_allclose(observation.pose_matrix[:3, 3], observation.translation)

    rotation = np.eye(3)
    direct_translation = np.array((1.0, 2.0, -3.0))
    direct = FaceObservation3D(rotation, direct_translation)
    rotation[1, 0] = 0.5
    direct_translation[2] = 9.0
    np.testing.assert_allclose(direct.rotation, np.eye(3))
    np.testing.assert_allclose(direct.translation, (1.0, 2.0, -3.0))


def test_se3_filter_preserves_so3_across_180_and_timestamp_edges() -> None:
    filt = SE3OneEuroFilter(
        min_cutoff=2.0, beta=0.0, rotation_min_cutoff=1.0, rotation_beta=0.0
    )
    start = np.eye(3)
    target = euler_deg_to_rotation(0.0, 180.0, 0.0)
    t_start = np.zeros(3)
    t_target = np.array((4.0, 0.0, 0.0))
    first = filt.filter(start, t_start, timestamp=0.0)
    np.testing.assert_allclose(first.rotation, start, atol=1e-12)
    mid = filt.filter(target, t_target, timestamp=1.0 / 30.0)
    angle_start = _rotation_difference_deg(start, mid.rotation)
    angle_target = _rotation_difference_deg(mid.rotation, target)
    assert 0.0 < angle_start < 180.0
    assert angle_start + angle_target == pytest.approx(180.0, abs=1e-6)
    for timestamp in (1.0 / 30.0, 0.02, 0.01, np.nan, np.inf, -np.inf, 100.0, -5.0):
        result = filt.filter(target, t_target, timestamp=timestamp)
        assert np.isfinite(result.rotation).all()
        assert np.isfinite(result.translation).all()
        np.testing.assert_allclose(result.rotation.T @ result.rotation, np.eye(3), atol=1e-10)
        assert np.linalg.det(result.rotation) == pytest.approx(1.0, abs=1e-10)
    for step in range(60):
        result = filt.filter(target, t_target, timestamp=101.0 + step / 30.0)
    assert _rotation_difference_deg(result.rotation, target) < 1e-3
    np.testing.assert_allclose(result.translation, t_target, atol=1e-3)


def test_se3_filter_rejects_nonfinite_and_outputs_do_not_alias_input() -> None:
    filt = SE3OneEuroFilter()
    rotation = euler_deg_to_rotation(5.0, 10.0, 15.0)
    translation = np.array((1.0, 2.0, -3.0))
    expression = np.array((0.1, 0.2, 0.3))
    rotation_before = rotation.copy()
    translation_before = translation.copy()
    expression_before = expression.copy()
    output = filt.filter(rotation, translation, timestamp=0.0, expression=expression)
    np.testing.assert_array_equal(rotation, rotation_before)
    np.testing.assert_array_equal(translation, translation_before)
    np.testing.assert_array_equal(expression, expression_before)
    output.rotation[:] = 0.0
    output.translation[:] = 0.0
    expression_output = output.expression
    assert expression_output is not None
    expression_output[:] = 0.0
    following = filt.filter(rotation, translation, timestamp=1.0 / 30.0, expression=expression)
    np.testing.assert_allclose(following.rotation, rotation, atol=1e-12)
    np.testing.assert_allclose(following.translation, translation, atol=1e-12)
    assert following.expression is not None
    np.testing.assert_allclose(following.expression, expression, atol=1e-12)

    with pytest.raises(ValueError):
        filt.filter_rotation(np.full((3, 3), np.nan), timestamp=0.1)
    with pytest.raises(ValueError):
        filt.filter_translation(np.array((np.nan, 0.0, 0.0)), timestamp=0.1)
    with pytest.raises(ValueError):
        filt.filter_expression(np.array((np.nan,)), timestamp=0.1)
    with pytest.raises(ValueError):
        f3.slerp_quaternion(np.array((np.nan, 0.0, 0.0, 0.0)), np.array((1.0, 0.0, 0.0, 0.0)), 0.5)
    with pytest.raises(ValueError):
        f3.slerp_quaternion(np.array((1.0, 0.0, 0.0, 0.0)), np.array((np.inf, 0.0, 0.0, 0.0)), 0.5)


def test_filter_observation_output_pose_arrays_do_not_alias_observation() -> None:
    filt = SE3OneEuroFilter()
    first = FaceObservation3D.from_pose(
        np.eye(3), np.array((0.0, 0.0, -50.0)), ear_left=0.2, ear_right=0.25, mar=0.05
    )
    filt.filter_observation(first, timestamp=0.0)
    moved = FaceObservation3D.from_pose(
        euler_deg_to_rotation(5.0, 20.0, -10.0),
        np.array((2.0, 0.0, -40.0)),
        ear_left=0.35,
        ear_right=0.40,
        mar=0.25,
    )
    rotation_before = moved.rotation.copy()
    translation_before = moved.translation.copy()
    matrix_before = moved.matrix.copy()
    filtered = filt.filter_observation(moved, timestamp=1.0 / 30.0)
    np.testing.assert_array_equal(moved.rotation, rotation_before)
    np.testing.assert_array_equal(moved.translation, translation_before)
    np.testing.assert_array_equal(moved.matrix, matrix_before)
    assert not np.shares_memory(filtered.rotation, moved.rotation)
    assert not np.shares_memory(filtered.translation, moved.translation)
    assert not np.shares_memory(filtered.matrix, moved.matrix)
    np.testing.assert_allclose(filtered.pose_matrix[:3, :3], filtered.rotation, atol=1e-12)
    np.testing.assert_allclose(filtered.pose_matrix[:3, 3], filtered.translation, atol=1e-12)
