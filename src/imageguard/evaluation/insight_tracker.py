"""Explicit buffalo_m inference with its native 68-point and 106-point layouts.

The two heads share an RGB crop. The 68 points carry relative depth, while
the independent 106 points check the projected eye, nose and mouth locations.
Neither layout is compatible with the MediaPipe surface or iris indices.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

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


def landmark_graph_session(key: str, path: Path) -> Any:
    """Opt-in session factory. SCRFD keeps ORT-managed dynamic outputs."""
    from imageguard.evaluation.face_3dmm import _create_onnx_session
    from imageguard.evaluation.neural_swap import _make_session

    if key not in _HEAD_WIDTHS:
        return _create_onnx_session(path, prefer_gpu=True)
    session = _make_session(path, cuda_graph=True)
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
    session = _make_session(path, cuda_graph=True, model_bytes=model.SerializeToString())
    session.disable_fallback()
    return _LandmarkGraph(key, session)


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
    blob = cv2.dnn.blobFromImage(padded, 1 / 128, mean=(127.5,) * 3, swapRB=True)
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
    height, width = frame.shape[:2]
    dw, dh = _DETECT_SIZE
    scale = min(dw / width, dh / height)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
    padded = cv2.copyMakeBorder(
        resized, 0, dh - resized.shape[0], 0, dw - resized.shape[1], cv2.BORDER_CONSTANT,
    )
    blob = cv2.dnn.blobFromImage(padded, 1 / 128, mean=(127.5,) * 3, swapRB=True)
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
