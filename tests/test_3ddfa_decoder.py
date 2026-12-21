"""Synthetic ONNX tests for the 3DDFA-V2 62-parameter decoder (no weights)."""

from __future__ import annotations

import numpy as np
import pytest

from imageguard.evaluation import face_3dmm as f3


def _params(scale: float = 1.0, yaw: float = 25.0) -> np.ndarray:
    rotation = f3.euler_deg_to_rotation(5.0, yaw, -3.0)
    linear = rotation * scale
    translation = np.array([2.5, -4.0, -55.0], dtype=np.float64)
    pose = np.hstack([linear, translation[:, None]]).reshape(-1)
    shape = np.linspace(-0.5, 0.5, f3.D3DFA_SHAPE_DIM, dtype=np.float64)
    expression = np.linspace(0.1, 1.0, f3.D3DFA_EXPRESSION_DIM, dtype=np.float64)
    return np.concatenate([pose, shape, expression]).astype(np.float32)


def test_parse_3ddfa_params_decomposes_pose_and_keeps_shape_expression() -> None:
    raw = _params(scale=1.25, yaw=25.0)
    parsed = f3.parse_3ddfa_params(raw)
    expected_rotation = f3.euler_deg_to_rotation(5.0, 25.0, -3.0)
    np.testing.assert_allclose(parsed.rotation, expected_rotation, atol=1e-5)
    assert np.linalg.det(parsed.rotation) == pytest.approx(1.0, abs=1e-6)
    assert parsed.scale == pytest.approx(1.25, abs=1e-5)
    np.testing.assert_allclose(parsed.translation, [2.5, -4.0, -55.0], atol=1e-5)
    assert parsed.pitch == pytest.approx(5.0, abs=1e-3)
    assert parsed.yaw == pytest.approx(25.0, abs=1e-3)
    assert parsed.roll == pytest.approx(-3.0, abs=1e-3)
    np.testing.assert_allclose(parsed.shape, raw[12:52], atol=1e-6)
    np.testing.assert_allclose(parsed.expression, raw[52:62], atol=1e-6)

    # Batch-shaped (1, 62) is accepted as well.
    parsed_batch = f3.parse_3ddfa_params(raw.reshape(1, -1))
    np.testing.assert_array_equal(parsed_batch.pose_raw, parsed.pose_raw)

    obs = parsed.as_observation(confidence=0.88)
    assert obs.source == "3ddfa_v2" and obs.confidence == pytest.approx(0.88)
    assert obs.expression.shape == (50,)
    assert obs.vertices is None and obs.anchors is None
    np.testing.assert_allclose(obs.pose_matrix[:3, :3], expected_rotation, atol=1e-5)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(61, np.float32),
        np.zeros((2, 62), np.float32),
        np.full(62, np.nan, np.float32),
    ],
)
def test_parse_3ddfa_params_rejects_invalid_outputs(bad) -> None:
    with pytest.raises(ValueError):
        f3.parse_3ddfa_params(bad)


def test_infer_3ddfa_params_with_synthetic_onnx_graph_and_preprocessing() -> None:
    import onnxruntime as ort
    from onnx import TensorProto, helper

    raw = _params(scale=0.9, yaw=-30.0)
    const = helper.make_tensor(
        "params", TensorProto.FLOAT, [1, f3.D3DFA_OUTPUT_DIM], raw.tolist()
    )
    graph = helper.make_graph(
        [helper.make_node("Identity", ["params"], ["out"])],
        "synthetic_3ddfa",
        [helper.make_tensor_value_info("image", TensorProto.FLOAT, [1, 3, 120, 120])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 62])],
        initializer=[const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    crop = np.full((80, 100, 3), 127, np.uint8)
    parsed = f3.infer_3ddfa_params(session, crop)
    assert parsed is not None
    assert parsed.yaw == pytest.approx(-30.0, abs=1e-3)
    assert parsed.scale == pytest.approx(0.9, abs=1e-5)
    np.testing.assert_allclose(parsed.translation, [2.5, -4.0, -55.0], atol=1e-5)

    # NHWC input layout and blob normalization are supported.
    class FakeInput:
        def __init__(self) -> None:
            self.name = "image"
            self.shape = [1, 120, 120, 3]
            self.type = "tensor(float)"

    class FakeSession:
        def __init__(self) -> None:
            self.feed = None

        def get_inputs(self):
            return [FakeInput()]

        def run(self, _names, feed):
            self.feed = feed
            return [raw.reshape(1, -1)]

    fake = FakeSession()
    parsed2 = f3.infer_3ddfa_params(fake, crop)
    assert parsed2 is not None and fake.feed is not None
    blob = fake.feed["image"]
    assert blob.shape == (1, 120, 120, 3) and blob.dtype == np.float32
    # A constant 127 BGR input normalizes to near zero.
    assert float(np.max(np.abs(blob))) < 0.01

    obs = f3.infer_3ddfa_observation(fake, crop, confidence=0.75)
    assert obs is not None and obs.source == "3ddfa_v2"
    assert obs.expression.shape == (50,)

    models = f3.Onnx3DModels({}, {"3ddfa_v2": session})
    decoded = models.decode_3ddfa_crop(crop)
    assert decoded is not None and decoded.yaw == pytest.approx(-30.0, abs=1e-3)
    assert f3.Onnx3DModels({}, {}).decode_3ddfa_crop(crop) is None

    # Multiple outputs whose concatenated flat vector is 62 are accepted.
    class SplitSession:
        def get_inputs(self):
            return [FakeInput()]

        def run(self, _names, _feed):
            return [raw[:12].reshape(1, 12), raw[12:].reshape(1, 50)]

    split = f3.infer_3ddfa_params(SplitSession(), crop)
    assert split is not None and split.yaw == pytest.approx(-30.0, abs=1e-3)


def _scrfd_outputs() -> list[np.ndarray]:
    counts = [2 * (384 // stride) * (224 // stride) for stride in (8, 16, 32)]
    heads = [np.zeros((n, d), np.float32) for d in (1, 4, 10) for n in counts]
    index = (7 * 24 + 12) * 2 + 1
    heads[1][index] = 0.92
    heads[4][index] = (4, 5, 4, 5)
    return heads


def test_unified_tracker_uses_scrfd_and_3ddfa_pose_with_fallback() -> None:
    from types import SimpleNamespace

    from imageguard.evaluation.face_3dmm import (
        FaceObservation3D,
        Onnx3DModels,
        Unified3DTracker,
    )
    from imageguard.evaluation.face_mesh import mesh_anchors

    frame = np.zeros((448, 768, 3), np.uint8)
    params = _params(scale=1.0, yaw=18.0)
    feeds: list[dict] = []

    class Session:
        def __init__(self, outputs) -> None:
            self.outputs = outputs

        def get_inputs(self):
            return [SimpleNamespace(
                name="data", shape=[1, 3, 120, 120], type="tensor(float)",
            )]

        def run(self, _names, feed):
            feeds.append(feed)
            return self.outputs

    models = Onnx3DModels({}, {
        "scrfd": Session(_scrfd_outputs()),
        "3ddfa_v2": Session([params.reshape(1, 62)]),
    })
    with Unified3DTracker(
        models=models, use_3ddfa=True, allow_mediapipe_fallback=False
    ) as tracker:
        assert tracker.backend == "onnx_3ddfa_pose"
        assert tracker.using_fallback is False
        obs = tracker.detect_observation(frame)
        assert obs is not None and obs.source == "3ddfa_v2"
        assert obs.yaw == pytest.approx(18.0, abs=1e-2)
        assert obs.detected_box == (256, 64, 256, 320)
        assert obs.vertices is None and obs.anchors is None
        assert obs.expression is not None and obs.expression.shape == (50,)
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert tracker.detect(frame) is None
        assert tracker.last_observation is not None
        assert any(feed["data"].shape == (1, 3, 120, 120) for feed in feeds if "data" in feed)

    class Failing3DDFA(Session):
        def run(self, _names, _feed):
            raise RuntimeError("synthetic 3ddfa failure")

    dense_obs = FaceObservation3D.from_pose(
        np.eye(3), np.array([0.0, 0.0, -55.0]), source="mediapipe_face_mesh"
    )
    mesh = np.zeros((478, 2), np.float32)
    detection = ((250, 60, 270, 330), 0.9, mesh_anchors(mesh))

    class Dense:
        observation_3d = dense_obs

        def detect(self, _frame, *, foreground=None, timestamp_ms=None):
            return detection, mesh

        def close(self):
            pass

    fallback_models = Onnx3DModels({}, {
        "scrfd": Session(_scrfd_outputs()),
        "3ddfa_v2": Failing3DDFA([]),
    })
    with Unified3DTracker(
        models=fallback_models,
        use_3ddfa=True,
        mediapipe_tracker_factory=lambda: Dense(),
    ) as tracker:
        assert tracker.backend == "onnx_3ddfa_pose"
        result = tracker.detect_observation(frame)
        assert result is dense_obs
        assert tracker.backend == "mediapipe_fallback"
        assert tracker.fallback_reason == "onnx_infer_failed"
        assert tracker.fallback_frames == 1

    with Unified3DTracker(
        models=Onnx3DModels({}, {}),
        use_3ddfa=True,
        mediapipe_tracker_factory=lambda: Dense(),
    ) as tracker:
        assert tracker.backend == "mediapipe_fallback"
        assert tracker.fallback_reason == "onnx_models_missing"
