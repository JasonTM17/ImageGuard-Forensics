"""Geometry, provider and foreground invariants for the optional tracker."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from imageguard.evaluation import insight_tracker as insight
from imageguard.evaluation.face_3dmm import Onnx3DModels, Unified3DTracker
from imageguard.evaluation.live_3d_frame import render_metric_frame
from imageguard.evaluation.live_metric_pose import matched_pose


def _outputs():
    counts = [2 * (384 // stride) * (224 // stride) for stride in (8, 16, 32)]
    heads = [np.zeros((n, d), np.float32) for d in (1, 4, 10) for n in counts]
    index = (7 * 24 + 12) * 2 + 1
    heads[1][index] = 0.92
    heads[4][index] = (4, 5, 4, 5)
    return heads


def _models():
    def session(outputs):
        return SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="data")], run=Mock(return_value=outputs))

    # The 68 landmarks are the tail of the 1103 predicted points.
    dense = np.full((1103, 3), np.nan, np.float32)
    pts = dense[-68:]
    pts[:] = 0
    pts[[36, 39, 42, 45], 0] = (-0.30, -0.10, 0.10, 0.30)
    pts[30], pts[33] = (0, 0.10, -0.18), (0, 0.20, -0.12)
    pts[48], pts[54] = (-0.15, 0.32, 0), (0.15, 0.32, 0)
    fine = np.zeros((106, 2), np.float32)
    fine[[38, 88, 86, 52, 61]] = insight.anchors68(pts)[:, :2]
    return Onnx3DModels({}, {
        "scrfd": session(_outputs()),
        "1k3d68": session([dense.reshape(1, -1)]),
        "2d106det": session([fine.reshape(1, -1)]),
    })


@pytest.mark.parametrize("dimensions", [2, 3])
def test_nose_crop_anchor_tracks_the_centre_of_the_nose_in_both_spaces(dimensions):
    # Distinct bridge and base points, including a lateral shift on a turn.
    points = np.zeros((68, 3), np.float32)
    points[30] = (708, 418, -14)
    points[33] = (712, 454, -8)
    native = points.copy()
    five = insight.anchors68(points[:, :dimensions])
    np.testing.assert_allclose(five[2], [710, 436, -11][:dimensions])
    np.testing.assert_array_equal(points, native)


def test_three_sessions_one_exposure_and_native_anchor_coordinates():
    frame = np.full((448, 768, 3), (15, 53, 194), np.uint8)
    models = _models()
    with Unified3DTracker(models=models, use_insightface=True) as tracker:
        (box, score, anchors), mesh = tracker.detect(frame)
        assert box == (256, 64, 256, 320) and score == pytest.approx(0.92)
        obs = tracker.last_observation
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert obs.landmarks_106.shape == (106, 2) and mesh.shape == (68, 2)
        np.testing.assert_allclose(anchors[:2], [[336, 224], [432, 224]])
        np.testing.assert_allclose(anchors[2:], [[384, 260], [348, 300.8], [420, 300.8]])
        pose = matched_pose(obs, mesh)
        assert pose is not None and pose.gate_yaw == pytest.approx(0.0, abs=1e-6)
        np.testing.assert_allclose(obs.rotation.T @ obs.rotation, np.eye(3), atol=1e-6)
        assert np.linalg.det(obs.rotation) == pytest.approx(1.0)
        assert obs.vertices[30, 2] > obs.vertices[36, 2]
        assert np.all(obs.vertices[:, 2] < 0)
        for key in ("1k3d68", "2d106det"):
            blob = models.sessions[key].run.call_args.args[1]["data"]
            assert blob.shape == (1, 3, 192, 192)
            np.testing.assert_array_equal(blob[0, :, 96, 96], [194, 53, 15])
        assert tracker.detect(frame, foreground=(0, 0, 110, 120)) is None
        assert tracker.last_observation is None
        assert models.sessions["1k3d68"].run.call_count == 1
    assert models.sessions == {}


@pytest.mark.parametrize("side", [-1, 1])
def test_yaw_sign_and_scale_on_both_sides(side):
    models = _models()
    dense = models.sessions["1k3d68"].run.return_value[0].reshape(-1, 3)[-68:]
    # Horizontal facial axis rotated about camera Y by +/-30 degrees.
    dense[:, 2] += side * dense[:, 0] * np.tan(np.pi / 6)
    obs = insight.infer_insight(np.zeros((224, 384, 3), np.uint8), models)
    assert obs.yaw == pytest.approx(30 * side, abs=0.01)


@pytest.mark.parametrize("bad", ["nan", "different_face", "missing", "unsupported_layout"])
def test_invalid_predictions_cannot_publish_or_select_a_second_face(bad):
    models = _models()
    if bad == "nan":
        models.sessions["1k3d68"].run.return_value[0][0, -1] = np.nan
    elif bad == "different_face":
        models.sessions["2d106det"].run.return_value[0][0, 2 * 38] += 0.5
    elif bad == "missing":
        models.sessions["scrfd"].run.return_value[1].fill(0)
    else:
        models.sessions["1k3d68"].run.return_value = [np.zeros((1, 204))]
    with Unified3DTracker(models=models, use_insightface=True, allow_mediapipe_fallback=False) as tracker:
        assert tracker.detect(np.zeros((224, 384, 3), np.uint8)) is None
        assert tracker.last_observation is None and tracker.onnx_frames == 0
        assert tracker.backend == ("unavailable" if bad == "unsupported_layout" else "onnx_3dmm")


@pytest.mark.parametrize("axis", [0, 1])
def test_agreeing_heads_cannot_leave_the_selected_foreground(axis):
    models = _models()
    dense = models.sessions["1k3d68"].run.return_value[0].reshape(-1, 3)
    dense[-68:, axis] += 0.75
    models.sessions["2d106det"].run.return_value[0].reshape(-1, 2)[:, axis] += 0.75
    with Unified3DTracker(models=models, use_insightface=True) as tracker:
        assert tracker.detect(np.zeros((448, 768, 3), np.uint8), foreground=(256, 64, 256, 320)) is None
        assert tracker.last_observation is None
        assert tracker.onnx_frames == tracker.fallback_frames == 0


def test_sparse_tracker_cannot_pass_as_dense_surface():
    comp, process = Mock(), Mock()
    with Unified3DTracker(models=_models(), use_insightface=True) as tracker:
        assert render_metric_frame(np.zeros((224, 384, 3), np.uint8), tracker, process, comp) is None
        assert tracker.onnx_frames == 1
        comp.reset.assert_called_once_with()
        process.swap.assert_not_called()


def _hybrid_mesh():
    # Same foreground as _models(), with a small independent detection error.
    mesh = np.zeros((478, 2), np.float32)
    mesh[:, 0] = np.linspace(240, 528, 478)
    mesh[:, 1] = np.linspace(120, 360, 478)
    mesh[[33, 133, 362, 263]] = ((315, 224), (355, 224), (412, 224), (452, 224))
    mesh[[1, 61, 291]] = ((385, 262), (348, 302), (420, 302))
    return mesh


@pytest.mark.parametrize("bad", ["neighbour", "nose", "yaw", "stale", "zero_span", "reverse", "missing_pose"])
def test_hybrid_rejects_pose_on_a_different_surface(bad):
    from imageguard.evaluation.face_3dmm import (
        FaceObservation3D,
        combine_hybrid_observation,
        euler_deg_to_rotation,
    )
    from imageguard.evaluation.face_mesh import mesh_anchors

    frame = np.zeros((448, 768, 3), np.uint8)
    sparse = insight.infer_insight(frame, _models())
    assert sparse is not None
    mesh = _hybrid_mesh()
    if bad == "neighbour":
        mesh[:, 0] += 65  # Still inside the foreground box tolerance.
    elif bad == "nose":
        mesh[1, 1] += 15
    elif bad == "zero_span":
        mesh[[33, 133, 362, 263]] = 0
    elif bad == "reverse":
        mesh[[33, 133, 362, 263]] = mesh[[263, 362, 133, 33]]
    dense = FaceObservation3D.from_pose(
        euler_deg_to_rotation(0, 11 if bad == "yaw" else 0, 0), np.array([0., 0., -55.]),
        anchors=sparse.anchors, landmarks_2d=mesh.copy(), source="mediapipe_face_mesh",
    )
    if bad == "stale":
        dense.landmarks_2d[159, 1] += 3
    if bad == "missing_pose":
        dense = None
    assert combine_hybrid_observation(sparse, dense, mesh) is None
    detection = ((250, 60, 270, 330), 0.9, mesh_anchors(mesh))
    provider = SimpleNamespace(observation_3d=dense, detect=lambda *_a, **_k: (detection, mesh))
    with Unified3DTracker(
        models=_models(), use_insightface=True, hybrid_dense=True,
        mediapipe_tracker_factory=lambda: provider,
    ) as tracker:
        result = tracker.detect(frame)
        assert result[0] is detection and result[1] is mesh
        assert tracker.last_observation is (None if bad == "stale" else dense)
        assert tracker.fallback_reason == "hybrid_geometry_mismatch"
        assert tracker.onnx_frames == 0 and tracker.fallback_frames == 1


def test_hybrid_tracker_uses_onnx_pose_and_dense_mediapipe_surface():
    from imageguard.evaluation.face_3dmm import FaceObservation3D
    from imageguard.evaluation.face_mesh import mesh_anchors

    frame = np.zeros((448, 768, 3), np.uint8)
    mesh = _hybrid_mesh()
    vertices = np.column_stack([mesh, np.linspace(-5.0, 5.0, 478)]).astype(np.float32)
    dense_detection = ((250, 60, 270, 330), 0.9, mesh_anchors(mesh))
    dense_obs = FaceObservation3D.from_pose(
        np.eye(3), np.array([0.0, 0.0, -55.0]), vertices=vertices,
        anchors=mesh_anchors(mesh), landmarks_2d=mesh, source="mediapipe_face_mesh",
    )

    class DenseTracker:
        observation_3d = dense_obs

        def __init__(self) -> None:
            self.calls = 0

        def detect(self, _frame, *, foreground=None, timestamp_ms=None):
            self.calls += 1
            return dense_detection, mesh

    dense = DenseTracker()
    with Unified3DTracker(
        models=_models(),
        use_insightface=True,
        hybrid_dense=True,
        mediapipe_tracker_factory=lambda: dense,
    ) as tracker:
        assert tracker.backend == "hybrid_onnx_mediapipe"
        assert tracker.using_fallback is False
        result = tracker.detect(frame)
        assert result is not None
        detection, returned_mesh = result
        assert detection[0] == (256, 64, 256, 320)
        assert detection[1] == pytest.approx(0.92)
        assert returned_mesh.shape == (478, 2)
        np.testing.assert_array_equal(returned_mesh, mesh)
        obs = tracker.last_observation
        assert obs is not None and obs.source == "hybrid_onnx_68_mediapipe_478"
        assert tracker.last_onnx_observation is not None
        assert tracker.last_onnx_observation.source == "insightface_68"
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert matched_pose(obs, returned_mesh) is not None
        # Downstream renderer accepts the hybrid dense surface and depth.
        process = Mock()
        crop = np.zeros((256, 256, 3), np.uint8)
        process.swap.return_value = (
            crop,
            {
                "swapped": True,
                "alignment_method": "3d_metric",
                "face_crop": crop,
                "crop_mask": np.ones((256, 256), np.float32),
                "crop_mat": np.eye(2, 3, dtype=np.float32),
                "landmarks": detection[2],
            },
        )
        comp = Mock()
        comp.composite.return_value = (frame + 5, "pasted")
        output = render_metric_frame(frame, tracker, process, comp)
        assert output is not None
        assert process.swap.call_args.kwargs["mesh_landmarks"].shape == (478, 2)
        update_kwargs = comp.update.call_args.kwargs
        assert update_kwargs["mesh_depth"] is not None
        assert update_kwargs["mesh_depth"].shape == (478,)

    # ONNX failure keeps the dense MediaPipe result instead of dropping the frame.
    with Unified3DTracker(
        models=_models(),
        use_insightface=True,
        hybrid_dense=True,
        mediapipe_tracker_factory=DenseTracker,
        insight_infer=lambda *_a, **_k: None,
    ) as tracker:
        result = tracker.detect(frame)
        assert result is not None and result[1] is mesh
        assert tracker.last_observation is dense_obs
        assert tracker.onnx_frames == 0 and tracker.fallback_frames == 1


def test_missing_fine_head_never_claims_full_stack():
    models = _models()
    del models.sessions["2d106det"]
    with Unified3DTracker(models=models, use_insightface=True) as tracker:
        assert tracker.using_fallback and tracker.fallback_reason == "onnx_models_missing"


def _capture_session():
    session = Mock()
    session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    session.get_provider_options.return_value = {"CUDAExecutionProvider": {"enable_cuda_graph": "1"}}
    session.get_inputs.return_value = [SimpleNamespace(name="data", shape=["N", 3, 192, 192], type="tensor(float)")]
    session.get_outputs.return_value = [SimpleNamespace(name="fc1", shape=[1, 212], type="tensor(float)")]
    return session


@pytest.mark.parametrize("bad", ["cpu", "disabled", "dynamic", "other_head", "batch"])
def test_landmark_graph_requires_cuda_and_the_expected_layout(bad):
    session = _capture_session()
    if bad == "cpu":
        session.get_providers.return_value.reverse()
    elif bad == "disabled":
        session.get_provider_options.return_value.clear()
    elif bad == "batch":
        session.get_inputs()[0].shape[0] = 2
    else:
        session.get_outputs()[0].shape[1] = "N" if bad == "dynamic" else 3309
    with pytest.raises((RuntimeError, ValueError)):
        insight._LandmarkGraph("2d106det", session)
    session.run.assert_not_called()


def test_landmark_graph_keeps_one_signature_and_retires_failed_capture(monkeypatch):
    from imageguard.forensics.ml import ort_runtime

    session = _capture_session()
    runner = Mock(last_used_iobinding=True)
    factory = Mock(return_value=runner)
    monkeypatch.setattr(ort_runtime, "OrtGpuIoRunner", factory)
    graph = insight._LandmarkGraph("2d106det", session)
    factory.assert_called_once_with(session, fixed_graph=True)
    feed = {"data": np.zeros((1, 3, 192, 192), np.float32)}
    with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(RuntimeError):
        pool.submit(graph.run, None, feed).result(timeout=2)
    for invalid in ({"data": feed["data"][:, :, :90]}, {"data": feed["data"].astype(np.float16)}, {}):
        with pytest.raises(ValueError):
            graph.run(None, invalid)
    runner.run.assert_not_called()
    assert graph.run(None, feed) is runner.run.return_value
    assert graph.runs == 1
    runner.run.side_effect = RuntimeError("capture interrupted")
    with pytest.raises(RuntimeError, match="interrupted"):
        graph.run(None, feed)
    with pytest.raises(RuntimeError, match="unavailable"):
        graph.run(None, feed)
    assert runner.run.call_count == 2 and graph.runs == 1
    session.run.assert_not_called()


def test_landmark_graph_factory_keeps_detector_outputs_dynamic(monkeypatch, tmp_path):
    from imageguard.evaluation import face_3dmm, neural_swap

    ordinary, captured = Mock(), Mock(return_value=_capture_session())
    monkeypatch.setattr(face_3dmm, "_create_onnx_session", ordinary)
    monkeypatch.setattr(neural_swap, "_make_session", captured)
    assert insight.landmark_graph_session("scrfd", tmp_path) is ordinary.return_value
    captured.assert_not_called()
    graph = insight.landmark_graph_session("2d106det", tmp_path)
    captured.assert_called_once_with(tmp_path, cuda_graph=True)
    captured.return_value.disable_fallback.assert_called_once_with()
    assert graph.get_providers()[0] == "CUDAExecutionProvider"
    assert graph.get_inputs()[0].name == "data"


def test_pose_audit_cannot_request_graphs_without_tracker_models(tmp_path):
    from tools.verify_live_pose import measure

    with pytest.raises(ValueError, match="tracker models"):
        measure(tmp_path, "absent", landmark_graphs=True)


def _detector_session():
    session = _capture_session()
    session.get_inputs.return_value[0].shape = [1, 3, 224, 384]
    session.get_outputs.return_value = [
        SimpleNamespace(name=f"out{i}", shape=list(array.shape), type="tensor(float)")
        for i, array in enumerate(_outputs())
    ]
    return session


@pytest.mark.parametrize("invalid", ["size", "grid", "unresolved", "few", "type", "order"])
def test_detector_graph_checks_inferred_layout(invalid):
    session = _detector_session()
    out = session.get_outputs()
    if invalid == "size":
        session.get_inputs.return_value[0].shape = [1, 3, 384, 224]
    elif invalid == "grid":
        out[0].shape[0] -= 1
    elif invalid == "unresolved":
        out[1].shape[0] = None
    elif invalid == "few":
        out.pop()
    elif invalid == "type":
        out[-1].type = "tensor(float16)"
    else:
        out[4], out[5] = out[5], out[4]
    with pytest.raises(ValueError):
        insight._LandmarkGraph("scrfd", session)


def _grid_model():
    """Return a dynamic grid so ORT must infer all nine output shapes."""
    import onnx

    h = onnx.helper
    spec = h.make_tensor_value_info
    nodes = [h.make_node("ReduceMean", ["data"], ["mono"], axes=[1])]
    outputs = []
    constants = []
    for stride in (8, 16, 32):
        size = [stride, stride]
        nodes.append(h.make_node("AveragePool", ["mono"], [f"s{stride}"], kernel_shape=size, strides=size))
    for width in (1, 4, 10):
        shape = f"shape{width}"
        constants.append(h.make_tensor(shape, onnx.TensorProto.INT64, [2], [-1, width]))
        for stride in (8, 16, 32):
            name = f"out{len(outputs)}"
            nodes.append(h.make_node("Concat", [f"s{stride}"] * (2 * width), [name + "_grid"], axis=1))
            nodes.append(h.make_node("Reshape", [name + "_grid", shape], [name]))
            outputs.append(spec(name, 1, [None, width]))
    graph = h.make_graph(nodes, "fixture", [spec("data", 1, [1, 3, "?", "?"])], outputs, constants)
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9).SerializeToString()


def test_detector_graph_uses_ort_shape_inference_and_keeps_original(monkeypatch, tmp_path):
    import onnx
    import onnxruntime as ort

    from imageguard.evaluation import neural_swap
    from imageguard.forensics.ml import ort_runtime

    original = _grid_model()
    fixture = tmp_path / "detector.onnx"
    with fixture.open("xb") as stream:
        stream.write(original)
    session = _detector_session()

    def load(_path, *, cuda_graph, model_bytes):
        assert cuda_graph and _path == fixture
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        cpu = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
        session.get_inputs.return_value = cpu.get_inputs()
        session.get_outputs.return_value = cpu.get_outputs()
        assert [tuple(o.shape) for o in cpu.get_outputs()] == [a.shape for a in _outputs()]
        return session

    make = Mock(side_effect=load)
    monkeypatch.setattr(neural_swap, "_make_session", make)
    runner = Mock(last_used_iobinding=True)
    runner.run.return_value = _outputs()
    monkeypatch.setattr(ort_runtime, "OrtGpuIoRunner", Mock(return_value=runner))
    detector = insight.tracker_graph_session("scrfd", fixture)
    make.assert_called_once()
    assert make.call_args.kwargs["cuda_graph"]
    graph = onnx.load_model_from_string(make.call_args.kwargs["model_bytes"]).graph
    assert [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] == [1, 3, 224, 384]
    assert not graph.output[0].type.tensor_type.shape.dim[0].HasField("dim_value")
    assert fixture.read_bytes() == original
    session.disable_fallback.assert_called_once_with()
    with pytest.raises(ValueError):
        detector.run(None, {"data": np.zeros((1, 3, 384, 224), np.float32)})
    runner.run.assert_not_called()
    feed = {"data": np.zeros((1, 3, 224, 384), np.float32)}
    assert detector.run(None, feed) is runner.run.return_value
    assert detector.runs == 1
    runner.last_used_iobinding = False
    with pytest.raises(RuntimeError):
        detector.run(None, feed)
    with pytest.raises(RuntimeError):
        detector.run(None, feed)
    assert detector.runs == 1 and runner.run.call_count == 2


def test_detector_graph_rejects_fixed_incompatible_image(tmp_path):
    import onnx

    info = onnx.helper.make_tensor_value_info("data", 1, [1, 3, 320, 320])
    fixture = tmp_path / "other.onnx"
    with fixture.open("xb") as stream:
        stream.write(onnx.helper.make_model(onnx.helper.make_graph([], "other", [info], [])).SerializeToString())
    with pytest.raises(ValueError, match="SCRFD"):
        insight.tracker_graph_session("scrfd", fixture)


def test_detector_graph_requires_explicit_model_directory(tmp_path):
    from tools.verify_live_pose import measure

    with pytest.raises(ValueError, match="tracker models"):
        measure(tmp_path, "absent", tracker_graphs=True)


def test_detector_graph_rejects_conflicting_capture_modes(tmp_path):
    from tools.verify_live_pose import measure

    with pytest.raises(ValueError, match="one"):
        measure(tmp_path, "absent", tracker_models=tmp_path, tracker_graphs=True, landmark_graphs=True)
