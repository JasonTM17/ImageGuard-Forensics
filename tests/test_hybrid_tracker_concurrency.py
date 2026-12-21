"""Concurrency and fallback contracts for the hybrid 3D tracker.

The dense MediaPipe surface and the InsightFace ONNX pose are independent
until ``combine_hybrid_observation``. These tests use synthetic observations
and barriers (no weights/GPU) to prove both branches overlap, that the dense
branch runs on one reused worker thread, that branch failures keep the same
state/counter semantics, and that ``close`` drains and shuts the executor.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from imageguard.evaluation import insight_tracker as insight
from imageguard.evaluation.face_3dmm import (
    FaceObservation3D,
    Onnx3DModels,
    Unified3DTracker,
    combine_hybrid_observation,
)
from imageguard.evaluation.face_mesh import mesh_anchors


def _outputs():
    counts = [2 * (384 // stride) * (224 // stride) for stride in (8, 16, 32)]
    heads = [np.zeros((n, d), np.float32) for d in (1, 4, 10) for n in counts]
    index = (7 * 24 + 12) * 2 + 1
    heads[1][index] = 0.92
    heads[4][index] = (4, 5, 4, 5)
    return heads


def _models() -> Onnx3DModels:
    def session(outputs):
        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="data")],
            run=Mock(return_value=outputs),
        )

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


def _mesh() -> np.ndarray:
    mesh = np.zeros((478, 2), np.float32)
    mesh[:, 0] = np.linspace(240, 528, 478)
    mesh[:, 1] = np.linspace(120, 360, 478)
    mesh[[33, 133, 362, 263]] = ((315, 224), (355, 224), (412, 224), (452, 224))
    mesh[[1, 61, 291]] = ((385, 262), (348, 302), (420, 302))
    return mesh


def _dense_observation(mesh: np.ndarray) -> FaceObservation3D:
    vertices = np.column_stack(
        [mesh, np.linspace(-5.0, 5.0, len(mesh))]
    ).astype(np.float32)
    return FaceObservation3D.from_pose(
        np.eye(3),
        np.array([0.0, 0.0, -55.0]),
        vertices=vertices,
        anchors=mesh_anchors(mesh),
        landmarks_2d=mesh,
        source="mediapipe_face_mesh",
    )


def _frame() -> np.ndarray:
    return np.full((448, 768, 3), (15, 53, 194), np.uint8)


def _tracker(
    dense,
    *,
    insight_infer=None,
) -> Unified3DTracker:
    return Unified3DTracker(
        models=_models(),
        use_insightface=True,
        hybrid_dense=True,
        mediapipe_tracker_factory=lambda: dense,
        insight_infer=insight_infer,
    )


class DenseTracker:
    def __init__(self, mesh: np.ndarray) -> None:
        self.observation_3d = _dense_observation(mesh)
        self.result = ((250, 60, 270, 330), 0.9, mesh_anchors(mesh)), mesh
        self.threads: list[threading.Thread] = []
        self.on_detect = None
        self.calls = 0
        self.closed = False

    def detect(self, frame, *, foreground=None, timestamp_ms=None):
        self.calls += 1
        self.threads.append(threading.current_thread())
        if self.on_detect is not None:
            self.on_detect(self, frame, foreground, timestamp_ms)
        return self.result

    def close(self) -> None:
        self.closed = True


def test_hybrid_overlaps_branches_on_one_reused_worker_and_matches_expected_result():
    frame = _frame()
    mesh = _mesh()
    sparse = insight.infer_insight(frame, _models())
    assert sparse is not None
    barrier = threading.Barrier(2)
    main_thread = threading.current_thread()
    insight_threads: list[threading.Thread] = []
    insight_foregrounds: list[object] = []

    def overlapping_insight(_frame, _models_arg, *, foreground=None):
        insight_threads.append(threading.current_thread())
        insight_foregrounds.append(foreground)
        barrier.wait(timeout=5.0)
        return sparse

    dense = DenseTracker(mesh)

    def overlapping_dense(_self, _frame, _foreground, _timestamp_ms):
        barrier.wait(timeout=5.0)

    dense.on_detect = overlapping_dense
    with _tracker(dense, insight_infer=overlapping_insight) as tracker:
        assert tracker._hybrid_executor is None
        first = tracker.detect(frame, timestamp_ms=100)
        executor = tracker._hybrid_executor
        assert first is not None and executor is not None
        assert executor._max_workers == 1
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert tracker.fallback_reason is None
        first_observation = tracker.last_observation
        assert first_observation is not None

        second = tracker.detect(
            frame, foreground=(250, 60, 270, 330), timestamp_ms=133
        )
        assert second is not None
        assert tracker._hybrid_executor is executor
        assert dense.calls == 2
        assert len(dense.threads) == 2 and dense.threads[0] is dense.threads[1]
        assert dense.threads[0] is not main_thread
        assert insight_threads == [main_thread, main_thread]
        assert insight_foregrounds == [None, (250, 60, 270, 330)]
        assert tracker.onnx_frames == 2 and tracker.fallback_frames == 0
        assert tracker.last_onnx_observation is sparse
        assert tracker._last_dense_observation is dense.observation_3d

        detection, returned_mesh = second
        assert detection[0] == sparse.detected_box
        assert detection[1] == pytest.approx(sparse.confidence)
        np.testing.assert_allclose(
            detection[2],
            insight.anchors68(sparse.landmarks_2d).astype(np.float32),
        )
        np.testing.assert_array_equal(returned_mesh, mesh)

        expected = combine_hybrid_observation(sparse, dense.observation_3d, mesh)
        assert expected is not None
        observation = tracker.last_observation
        assert observation is not None
        assert observation.source == "hybrid_onnx_68_mediapipe_478"
        np.testing.assert_array_equal(observation.rotation, expected.rotation)
        np.testing.assert_array_equal(observation.translation, expected.translation)
        np.testing.assert_array_equal(observation.vertices, expected.vertices)
        np.testing.assert_array_equal(observation.landmarks_2d, expected.landmarks_2d)
        np.testing.assert_array_equal(
            observation.landmarks_106, expected.landmarks_106
        )
        assert first_observation.source == observation.source
        assert first[0][0] == second[0][0]
        assert first[0][1] == second[0][1]


@pytest.mark.parametrize("behavior", ["raise", "none"])
def test_hybrid_keeps_dense_result_when_insight_branch_fails_or_misses(behavior):
    frame = _frame()
    mesh = _mesh()
    sparse = insight.infer_insight(frame, _models())
    assert sparse is not None

    def insight_behavior(*_args, **_kwargs):
        if behavior == "raise":
            raise RuntimeError("onnx unavailable")

    dense = DenseTracker(mesh)
    with _tracker(dense, insight_infer=insight_behavior) as tracker:
        result = tracker.detect(frame)
        assert result is dense.result
        assert tracker.last_observation is dense.observation_3d
        assert tracker.last_onnx_observation is None
        assert tracker._last_dense_observation is dense.observation_3d
        assert tracker.onnx_frames == 0 and tracker.fallback_frames == 1
        assert tracker.fallback_reason == (
            "onnx_infer_failed" if behavior == "raise" else None
        )


def test_hybrid_dense_failure_and_miss_preserve_state_and_counter_contract():
    frame = _frame()
    mesh = _mesh()
    sparse = insight.infer_insight(frame, _models())
    assert sparse is not None
    behavior = {"mode": "ok"}

    class SwitchableDense:
        observation_3d = _dense_observation(mesh)
        result = ((250, 60, 270, 330), 0.9, mesh_anchors(mesh)), mesh

        def detect(self, frame, *, foreground=None, timestamp_ms=None):
            mode = behavior["mode"]
            if mode == "raise":
                raise RuntimeError("dense failed")
            if mode == "none":
                return None
            return self.result

        def close(self) -> None:
            return None

    dense = SwitchableDense()
    with _tracker(dense, insight_infer=lambda *_a, **_k: sparse) as tracker:
        assert tracker.detect(frame) is not None
        assert tracker.last_observation is not None
        assert tracker.last_onnx_observation is sparse
        assert tracker._last_dense_observation is dense.observation_3d
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert tracker.fallback_reason is None

        behavior["mode"] = "raise"
        assert tracker.detect(frame) is None
        assert tracker.last_observation is None
        assert tracker.last_onnx_observation is sparse
        assert tracker._last_dense_observation is dense.observation_3d
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert tracker.fallback_reason is None

        behavior["mode"] = "none"
        assert tracker.detect(frame) is None
        assert tracker.last_observation is None
        assert tracker.last_onnx_observation is None
        assert tracker._last_dense_observation is None
        assert tracker.onnx_frames == 1 and tracker.fallback_frames == 0
        assert tracker.fallback_reason is None

        behavior["mode"] = "ok"
        assert tracker.detect(frame) is not None
        assert tracker.onnx_frames == 2 and tracker.fallback_frames == 0


def test_hybrid_dense_failure_precedes_concurrent_insight_failure():
    frame = _frame()
    mesh = _mesh()

    class FailingDense:
        observation_3d = _dense_observation(mesh)

        def detect(self, frame, *, foreground=None, timestamp_ms=None):
            raise RuntimeError("dense failed")

        def close(self) -> None:
            return None

    def failing_insight(*_args, **_kwargs):
        raise ValueError("insight failed")

    with _tracker(FailingDense(), insight_infer=failing_insight) as tracker:
        assert tracker.detect(frame) is None
        assert tracker.last_observation is None
        assert tracker.last_onnx_observation is None
        assert tracker.onnx_frames == 0 and tracker.fallback_frames == 0
        assert tracker.fallback_reason is None


def test_hybrid_dense_type_error_retries_without_clock_and_propagates_retry_errors():
    frame = _frame()
    mesh = _mesh()
    sparse = insight.infer_insight(frame, _models())
    assert sparse is not None

    class LegacyDense:
        observation_3d = _dense_observation(mesh)
        result = ((250, 60, 270, 330), 0.9, mesh_anchors(mesh)), mesh

        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []

        def detect(self, frame, *, foreground=None, **kwargs):
            self.calls.append(dict(kwargs))
            if "timestamp_ms" in kwargs:
                raise TypeError("legacy tracker rejects timestamp_ms")
            return self.result

        def close(self) -> None:
            return None

    legacy = LegacyDense()
    with _tracker(legacy, insight_infer=lambda *_a, **_k: sparse) as tracker:
        result = tracker.detect(frame, foreground=(1, 2, 3, 4), timestamp_ms=77)
        assert result is not None
        assert legacy.calls == [{"timestamp_ms": 77}, {}]
        assert tracker.onnx_frames == 1

    class BrokenRetryDense:
        observation_3d = _dense_observation(mesh)

        def __init__(self, exc: Exception) -> None:
            self.exc = exc

        def detect(self, frame, *, foreground=None, **kwargs):
            if "timestamp_ms" in kwargs:
                raise TypeError("legacy tracker rejects timestamp_ms")
            raise self.exc

        def close(self) -> None:
            return None

    for exc_type in (TypeError, RuntimeError):
        dense = BrokenRetryDense(exc_type("retry failed"))
        with (
            _tracker(dense, insight_infer=lambda *_a, **_k: None) as tracker,
            pytest.raises(exc_type, match="retry failed"),
        ):
            tracker.detect(frame, timestamp_ms=10)


def test_close_waits_for_executor_and_shuts_it_down():
    frame = _frame()
    mesh = _mesh()
    sparse = insight.infer_insight(frame, _models())
    assert sparse is not None
    dense = DenseTracker(mesh)
    tracker = _tracker(dense, insight_infer=lambda *_a, **_k: sparse)
    release = threading.Event()
    closer: threading.Thread | None = None
    try:
        assert tracker._hybrid_executor is None
        assert tracker.detect(frame) is not None
        executor = tracker._hybrid_executor
        assert executor is not None
        worker = dense.threads[0]
        assert worker.is_alive()

        started = threading.Event()
        finished = threading.Event()

        def block_worker() -> None:
            started.set()
            if not release.wait(5.0):
                raise RuntimeError("test release timeout")
            finished.set()

        pending = executor.submit(block_worker)
        assert started.wait(2.0)
        shutdown_entered = threading.Event()
        shutdown_calls: list[tuple[tuple, dict]] = []
        original_shutdown = executor.shutdown

        def spy_shutdown(*args, **kwargs):
            shutdown_calls.append((args, kwargs))
            shutdown_entered.set()
            return original_shutdown(*args, **kwargs)

        executor.shutdown = spy_shutdown
        close_errors: list[BaseException] = []
        close_done = threading.Event()

        def run_close() -> None:
            try:
                tracker.close()
            except BaseException as exc:  # noqa: BLE001
                close_errors.append(exc)
            finally:
                close_done.set()

        closer = threading.Thread(target=run_close, name="close-hybrid", daemon=True)
        closer.start()
        assert shutdown_entered.wait(2.0)
        assert not close_done.is_set()
        assert not finished.is_set()
        assert dense.closed is False

        release.set()
        pending.result(timeout=2.0)
        closer.join(5.0)
        assert close_done.is_set() and not closer.is_alive()
        assert not close_errors
        assert finished.is_set()
        assert dense.closed is True
        assert tracker._hybrid_executor is None
        assert shutdown_calls and shutdown_calls[0][1].get("wait") is True
        assert not worker.is_alive()
        with pytest.raises(RuntimeError):
            executor.submit(lambda: None)
    finally:
        release.set()
        if closer is not None:
            closer.join(5.0)
        tracker.close()
