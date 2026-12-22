"""Explicit buffalo_m inference with its native 68-point and 106-point layouts.

The two heads share an RGB crop. The 68 points carry relative depth, while
the independent 106 points check the projected eye, nose and mouth locations.
Neither layout is compatible with the MediaPipe surface or iris indices.
"""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.evaluation import face_3dmm as mm
from imageguard.evaluation.face_3dmm import (
    FaceObservation3D,
    Onnx3DModels,
    rotation_to_euler_deg,
)
from imageguard.evaluation.face_mesh import (
    FaceBox,
    can_seed_foreground,
    matches_foreground_box,
)

_DETECT_SIZE = (384, 224)
_DETECT_INPUT = (1, 3, *_DETECT_SIZE[::-1])
_STRIDES = (8, 16, 32)
_GRID_COUNTS = tuple(2 * (_DETECT_SIZE[0] // s) * (_DETECT_SIZE[1] // s) for s in _STRIDES)
_LEFT = np.array([0, 1, 2, 3, 4, 5, 6, 7, 17, 18, 19, 20, 21, 31, 32, 36, 37, 38, 39, 40, 41])
_RIGHT = np.array([16, 15, 14, 13, 12, 11, 10, 9, 26, 25, 24, 23, 22, 35, 34, 45, 44, 43, 42, 47, 46])
_FINE_ANCHORS = [38, 88, 86, 52, 61]
_HEAD_WIDTHS = {"1k3d68": 3309, "2d106det": 212}
_BLOB_SCALE = 1 / 128
_BLOB_MEAN = (127.5,) * 3
_GRAPH_PROVIDER_LOCK = threading.Lock()
_POSE_KEYS = frozenset(("scrfd", *_HEAD_WIDTHS))
_STUDIO_PROVIDERS = {
    "cuda": "CUDAExecutionProvider",
    "cpu": "CPUExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "trt": "TensorrtExecutionProvider",
}
_TENSORRT_PROVIDERS = frozenset(("tensorrt", "trt"))


class _LandmarkGraph:
    """Own one fixed detector or landmark graph on the tracker thread."""

    def __init__(self, key: str, session: Any) -> None:
        from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

        options = session.get_provider_options().get("CUDAExecutionProvider", {})
        if session.get_providers()[:1] != ["CUDAExecutionProvider"] or options.get("enable_cuda_graph") != "1":
            raise RuntimeError("Tracker capture requires an active CUDA graph session")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if key == "scrfd":
            self._shape = _DETECT_INPUT
            expected = [(rows, cols) for cols in (1, 4, 10) for rows in _GRID_COUNTS]
        else:
            self._shape = (1, 3, 192, 192)
            expected = [(1, _HEAD_WIDTHS[key])]
        if (
            len(inputs) != 1 or inputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 4 or tuple(inputs[0].shape[1:]) != self._shape[1:]
            or ((key == "scrfd" or isinstance(inputs[0].shape[0], int)) and inputs[0].shape[0] != 1)
            or any(output.type != "tensor(float)" for output in outputs)
            or [tuple(output.shape) for output in outputs] != expected
        ):
            raise ValueError("Unexpected tracker graph layout")
        self._session = session
        self._owner = threading.current_thread()
        self._input = inputs[0].name
        self._runner = OrtGpuIoRunner(session, fixed_graph=True)
        self._failed = False
        self.runs = 0

    def get_inputs(self) -> list[Any]:
        return self._session.get_inputs()

    def get_providers(self) -> list[str]:
        return self._session.get_providers()

    def run(self, names: None, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        if self._failed or threading.current_thread() is not self._owner:
            raise RuntimeError("Tracker graph unavailable on this thread")
        data = feed.get(self._input)
        if (names is not None or len(feed) != 1 or data is None
                or data.shape != self._shape or data.dtype != np.float32):
            raise ValueError("Unexpected tracker input size or dtype")
        # A failed capture may leave the provider holding device addresses.
        # Retire that session instead of retrying it with another binding.
        self._failed = True
        outputs = self._runner.run(feed)
        if not self._runner.last_used_iobinding:
            raise RuntimeError("CUDA graph did not use the bound tracker buffers")
        self._failed = False
        self.runs += 1
        return outputs


def _graph_session(make_session: Any, path: Path, **kwargs: Any) -> Any:
    """Create a CUDA graph session even when the swap provider env is unset.

    ``neural_swap`` defaults an unset ``IMAGEGUARD_SWAP_PROVIDER`` to CPU, but
    fixed tracker graphs require CUDA. Treat only an unset/blank selection as
    CUDA for this call and restore it immediately; explicit CPU/DirectML/
    TensorRT selections still fail closed.
    """
    from imageguard.evaluation.neural_swap import SWAP_PROVIDER_ENV

    with _GRAPH_PROVIDER_LOCK:
        previous = os.environ.get(SWAP_PROVIDER_ENV)
        if previous is None or not previous.strip():
            os.environ[SWAP_PROVIDER_ENV] = "cuda"
            try:
                return make_session(path, cuda_graph=True, **kwargs)
            finally:
                if previous is None:
                    os.environ.pop(SWAP_PROVIDER_ENV, None)
                else:
                    os.environ[SWAP_PROVIDER_ENV] = previous
        return make_session(path, cuda_graph=True, **kwargs)


def landmark_graph_session(key: str, path: Path) -> Any:
    """Opt-in session factory. SCRFD keeps ORT-managed dynamic outputs."""
    from imageguard.evaluation.face_3dmm import _create_onnx_session
    from imageguard.evaluation.neural_swap import _make_session

    if key not in _HEAD_WIDTHS:
        return _create_onnx_session(path, prefer_gpu=True)
    session = _graph_session(_make_session, path)
    session.disable_fallback()
    return _LandmarkGraph(key, session)


def tracker_graph_session(key: str, path: Path) -> Any:
    """Capture SCRFD as well as both heads at the tracker's fixed input sizes."""
    if key != "scrfd":
        return landmark_graph_session(key, path)

    import onnx

    from imageguard.evaluation.neural_swap import _make_session

    # The released graph uses the same '?' for both spatial dimensions.
    # A free-dimension override cannot express this rectangular crop.
    # Specialise only the input in memory. ORT must infer every output
    # itself before any CUDA buffer is bound.
    model = onnx.load_model_from_string(path.read_bytes())
    inputs = model.graph.input
    if len(inputs) != 1:
        raise ValueError("Expected one SCRFD image")
    shape = inputs[0].type.tensor_type.shape.dim
    if len(shape) != 4:
        raise ValueError("Expected rank-four SCRFD input")
    for dim, value in zip(shape, _DETECT_INPUT, strict=True):
        if dim.HasField("dim_value") and dim.dim_value != value:
            raise ValueError("Incompatible SCRFD input size")
        dim.dim_value = value
    session = _graph_session(_make_session, path, model_bytes=model.SerializeToString())
    session.disable_fallback()
    return _LandmarkGraph(key, session)


def _studio_graph_session(key: str, path: Path) -> Any:
    """A graph-incompatible head can still run on the requested CUDA provider."""
    if key in _POSE_KEYS:
        try:
            return tracker_graph_session(key, path)
        except Exception:  # noqa: BLE001 - capture support varies across ORT builds
            logging.getLogger(__name__).debug("Tracker graph setup failed for %s", key)
    return mm._create_onnx_session(path, prefer_gpu=True)


class StudioPoseTracker:
    """Optional sparse pose sessions owned by one Studio detection worker."""

    def __init__(self) -> None:
        self._tracker: mm.Unified3DTracker | None = None
        self._provider: str | None = None
        self._attempted = False
        self._retired_graphs = False
        self.graph_count = 0

    @property
    def ready(self) -> bool:
        return self._tracker is not None

    @staticmethod
    def _selected_provider() -> str:
        from imageguard.evaluation.neural_swap import SWAP_PROVIDER_ENV

        return os.environ.get(SWAP_PROVIDER_ENV, "").strip().lower()

    def ensure(self) -> None:
        # Changing the provider in Studio does not restart the detector.
        # Release thread-owned graph bindings here, never on the Qt thread.
        provider = self._selected_provider()
        if provider != self._provider:
            self.close()
            self._provider = provider
            self._attempted = False
            self._retired_graphs = False
        if self._attempted:
            return
        self._attempted = True
        if provider in _TENSORRT_PROVIDERS:
            # TensorRT engine compilation belongs to the swap child process;
            # auxiliary tracker sessions stay off in the UI process.
            return
        if os.environ.get("IMAGEGUARD_LIVE_ONNX_TRACKER", "1") == "0":
            return
        from imageguard.evaluation.neural_swap import _io_binding_enabled

        capture = (
            not self._retired_graphs
            and provider == "cuda"
            and os.environ.get("IMAGEGUARD_LIVE_CUDA_GRAPH", "1").strip() == "1"
            and _io_binding_enabled()
        )
        models = None
        try:
            models = mm.Onnx3DModels.discover(session_factory=_studio_graph_session if capture else None)
            if not _POSE_KEYS.issubset(models.sessions):
                return
            # Each session reads the process-wide selection independently.
            # A CUDA -> CPU -> CUDA switch can leave only the middle head on CPU.
            expected = _STUDIO_PROVIDERS.get(provider)
            if expected and any(models.sessions[key].get_providers()[:1] != [expected] for key in _POSE_KEYS):
                self._retry_ordinary_once()
                return
            self._tracker = mm.Unified3DTracker(
                models=models, use_insightface=True, allow_mediapipe_fallback=False,
            )
            self.graph_count = sum(isinstance(s, _LandmarkGraph) for s in models.sessions.values())
        except Exception:
            logging.getLogger(__name__).debug("Optional Studio pose tracker unavailable", exc_info=True)
        finally:
            if models is not None and not self.ready:
                models.close()

    def _retry_ordinary_once(self) -> None:
        if not self._retired_graphs:
            self._retired_graphs = True
            self._attempted = False

    def detect_observation(self, frame: np.ndarray, *, foreground: FaceBox | None) -> FaceObservation3D | None:
        if self._tracker is None or self._provider != self._selected_provider():
            return None
        result = self._tracker.detect_observation(frame, foreground=foreground)
        if self._provider != self._selected_provider():
            return None
        if result is None and getattr(self._tracker, "active_backend", None) == "unavailable":
            # A failed capture can invalidate bound addresses. Use dense pose
            # for this frame and try ordinary sessions once on the next one.
            if self.graph_count:
                self._retry_ordinary_once()
            self.close()
        return result

    def close(self) -> None:
        tracker, self._tracker = self._tracker, None
        self.graph_count = 0
        if tracker is not None:
            tracker.close()


def _face_box(
    outputs: list[np.ndarray], shape: tuple[int, ...], scale: float, foreground: FaceBox | None,
) -> tuple[FaceBox, float] | None:
    """Decode SCRFD distances in source pixels. Only one matched box is needed."""
    if len(outputs) != 9:
        raise ValueError("Expected three SCRFD scales with five keypoints")
    height, width = shape[:2]
    candidates = []
    for i, stride in enumerate(_STRIDES):
        cols = _DETECT_SIZE[0] // stride
        count = _GRID_COUNTS[i]
        scores, offsets = outputs[i], outputs[i + 3]
        if scores.shape != (count, 1) or offsets.shape != (count, 4) or outputs[i + 6].shape != (count, 10):
            raise ValueError("Unexpected SCRFD grid")
        for row in np.flatnonzero(scores[:, 0] >= 0.5):
            score = float(scores[row, 0])
            if score > 1 or not np.isfinite(offsets[row]).all():
                continue
            y, x = divmod(int(row) // 2, cols)
            l, t, r, b = offsets[row]
            step = stride / scale
            x0, y0 = max(0, round((x - l) * step)), max(0, round((y - t) * step))
            x1, y1 = min(width, round((x + r) * step)), min(height, round((y + b) * step))
            box = x0, y0, x1 - x0, y1 - y0
            if min(box[2:]) < 24:
                continue
            if foreground is None:
                if not can_seed_foreground(box, shape):
                    continue
            elif not matches_foreground_box(foreground, box):
                continue
            candidates.append((box, score))
    return max(candidates, key=lambda item: item[1], default=None)


def anchors68(points: np.ndarray) -> np.ndarray:
    """Map the native landmarks to the crop convention, in pixels or camera space."""
    return np.vstack((
        (points[36] + points[39]) * 0.5,
        (points[42] + points[45]) * 0.5,
        # Point 30 is high on the nose relative to the dense crop anchor.
        # Interpolate along the projected nose, including lateral motion.
        (points[30] + points[33]) * 0.5,
        points[[48, 54]],
    ))


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(1e-8, float(np.linalg.norm(vector)))


def _observation(
    points: np.ndarray, fine: np.ndarray, shape: tuple[int, ...], box: FaceBox, score: float,
) -> FaceObservation3D | None:
    if not np.isfinite(points).all() or not np.isfinite(fine).all():
        return None
    height, width = shape[:2]
    five = anchors68(points)
    span = math.dist(five[0], five[1])
    if span < 12 or five[0, 0] >= five[1, 0]:
        return None
    if np.max(np.linalg.norm(fine[_FINE_ANCHORS] - five[:, :2], axis=1)) > 0.25 * span:
        return None
    # Both regressors see a crop wider than SCRFD's selected face. Agreement
    # alone cannot rule out a neighbour in that margin.
    x, y, w, h = box
    for anchors in (five[:, :2], fine[_FINE_ANCHORS], points[[30, 33], :2]):
        if np.any(anchors < (x, y)) or np.any(anchors >= (x + w, y + h)):
            return None

    # Under weak perspective, paired landmarks estimate the head's horizontal
    # axis. Weight longer baselines more and exclude the moving jaw tip/lips.
    vectors = points[_RIGHT] - points[_LEFT]
    horizontal = _unit((vectors * np.linalg.norm(vectors, axis=1, keepdims=True)).sum(axis=0))
    eye_mid = (five[0] + five[1]) * 0.5
    up = eye_mid - (five[3] + five[4]) * 0.5
    flip = np.array([1., -1., -1.])
    right = horizontal * flip
    normal = _unit(np.cross(right, up * flip))
    if normal[2] <= 0:
        return None
    local = np.column_stack((right, np.cross(normal, right), normal))

    # Undo the change in viewing direction due to an off-centre crop. Use
    # the same focal length and principal point as LiveMetricPose.crop.
    offset = (eye_mid[:2] - (width * 0.5, height * 0.5)) / width
    front = _unit(np.array([-offset[0], offset[1], 1.0]))
    across = _unit(np.array([1.0, 0.0, offset[0]]))
    rotation = np.column_stack((across, np.cross(front, across), front)) @ local
    if rotation[2, 2] <= 0:
        return None
    # Nominal 6.3 cm eye spacing sets scale only. Relative Z already contains
    # head rotation. Unproject each point once, keeping the observed pixels.
    distances = (width + points[:, 2] - eye_mid[2]) * (6.3 / span)
    if np.min(distances) <= 0:
        return None
    vertices = np.column_stack((
        (points[:, 0] - width * 0.5) * distances / width,
        (height * 0.5 - points[:, 1]) * distances / width,
        -distances,
    ))
    anchors = anchors68(vertices)
    pitch, yaw, roll = rotation_to_euler_deg(rotation)
    return FaceObservation3D(
        rotation=rotation, translation=(anchors[0] + anchors[1]) * 0.5,
        pitch=pitch, yaw=yaw, roll=roll, vertices=vertices, anchors=anchors,
        confidence=score, source="insightface_68", landmarks_2d=points[:, :2].copy(),
        landmarks_106=fine, detected_box=box,
    )


def _scrfd_blob(frame: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    dw, dh = _DETECT_SIZE
    scale = min(dw / width, dh / height)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    padded = cv2.copyMakeBorder(
        resized, 0, dh - resized.shape[0], 0, dw - resized.shape[1], cv2.BORDER_CONSTANT,
    )
    blob = cv2.dnn.blobFromImage(padded, _BLOB_SCALE, (0, 0), _BLOB_MEAN, True, False)
    return blob, scale


def detect_scrfd_box(
    frame: np.ndarray, models: Onnx3DModels, *, foreground: FaceBox | None = None,
) -> tuple[FaceBox, float] | None:
    """Run only the SCRFD detector session and return ``(box, score)`` in source pixels."""
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or min(frame.shape[:2]) < 24
        or "scrfd" not in models.sessions
    ):
        return None
    session = models.sessions["scrfd"]
    blob, scale = _scrfd_blob(frame)
    outputs = session.run(None, {session.get_inputs()[0].name: blob})
    return _face_box(outputs, frame.shape, scale, foreground)


def infer_insight(
    frame: np.ndarray, models: Onnx3DModels, *, foreground: FaceBox | None = None,
) -> FaceObservation3D | None:
    """Run the three pinned models on a single BGR exposure, without tracking history."""
    def run(key: str, data: np.ndarray) -> list[np.ndarray]:
        session = models.sessions[key]
        return session.run(None, {session.get_inputs()[0].name: data})

    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or min(frame.shape[:2]) < 24:
        return None
    blob, scale = _scrfd_blob(frame)
    found = _face_box(run("scrfd", blob), frame.shape, scale, foreground)
    if found is None:
        return None
    box, score = found
    x, y, w, h = box
    center = np.float32((x + w * 0.5, y + h * 0.5))
    radius = 0.75 * max(w, h)
    transform = np.eye(2, 3, dtype=np.float32) * (96 / radius)
    transform[:, 2] = 96 - center * (96 / radius)
    crop = cv2.warpAffine(frame, transform, (192, 192))
    # These release graphs normalize internally (bn_data / minus + multiply).
    rgb = cv2.dnn.blobFromImage(crop, swapRB=True)
    dense, fine = run("1k3d68", rgb)[0], run("2d106det", rgb)[0]
    if dense.shape != (1, 3309) or fine.shape != (1, 212):
        raise ValueError("Unexpected buffalo_m landmark layout")
    points = dense.reshape(-1, 3)[-68:] * radius
    points[:, :2] += center
    return _observation(points, fine.reshape(106, 2) * radius + center, frame.shape, box, score)
