"""Optional 720p YuNet refresh for a single established Studio target.

OpenCV remains authoritative for acquisition, multiple faces and uncertain
results. The graph and its fixed buffers live on the detector thread only.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import FaceBox, matches_foreground_box
from imageguard.evaluation.live_metric_pose import metric_pose_enabled
from imageguard.forensics.ml import face_detect as fd
from imageguard.forensics.ml.ort_runtime import OrtGpuIoRunner

_STRIDES = (8, 16, 32)
_HEADS = [
    (f"{head}_{stride}", (1, (640 // stride) * (384 // stride), channels))
    for head, channels in (("cls", 1), ("obj", 1), ("bbox", 4), ("kps", 10))
    for stride in _STRIDES
]
_Detection = tuple[FaceBox, float, np.ndarray]


def _open_graph() -> OrtGpuIoRunner:
    from imageguard.evaluation.neural_swap import _make_session

    raw = fd.YUNET_MODEL_PATH.read_bytes()
    if len(raw) != fd.YUNET_MODEL_BYTES or hashlib.sha256(raw).hexdigest() != fd.YUNET_MODEL_SHA256:
        raise ValueError("Unexpected YuNet model")
    import onnx

    # FaceDetectorYN pads to multiples of 32. Specialize the pinned model
    # in memory so every output has a fixed size for ORT I/O binding.
    model = onnx.load_model_from_string(raw)
    model.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 384
    for output in model.graph.output:
        output.type.tensor_type.shape.dim[1].ClearField("dim_value")
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    session = _make_session(fd.YUNET_MODEL_PATH, cuda_graph=True, model_bytes=model.SerializeToString())
    if session.get_providers()[:1] != ["CUDAExecutionProvider"]:
        raise RuntimeError("YuNet requires CUDA")
    if [(head.name, tuple(head.shape)) for head in session.get_outputs()] != _HEADS:
        raise ValueError("Unexpected YuNet output layout")
    return OrtGpuIoRunner(session, fixed_graph=True)


def _decode(outputs: list[np.ndarray]) -> _Detection | None:
    if len(outputs) != len(_HEADS) or any(
        value.shape != shape or value.dtype != np.float32 or not np.isfinite(value).all()
        for value, (_, shape) in zip(outputs, _HEADS, strict=True)
    ):
        return None

    # Include proposals just below OpenCV's 0.6 threshold. Only proceed
    # when even this larger set collapses to one clear NMS winner.
    candidates = []
    for k, stride in enumerate(_STRIDES):
        cls, obj = outputs[k][0, :, 0], outputs[k + 3][0, :, 0]
        scores = np.sqrt(np.clip(cls, 0, 1) * np.clip(obj, 0, 1))
        indices = np.flatnonzero(scores >= 0.59)
        if not len(indices):
            continue
        rows, cols = np.divmod(indices, 640 // stride)
        origins = np.column_stack((cols, rows)).astype(np.float32)
        offsets = outputs[k + 6][0, indices]
        if (np.abs(offsets) > 12).any():
            return None
        size = np.exp(offsets[:, 2:]) * stride
        xy = (origins + offsets[:, :2]) * stride - size * 0.5
        points = outputs[k + 9][0, indices].reshape(-1, 5, 2)
        points = points + origins[:, None, :]
        # Bound finite offsets before multiplication. Even a finite float32
        # can overflow here, and the bottom 24 padded rows aren't camera pixels.
        if (points < 0).any() or (points >= (640 / stride, 360 / stride)).any():
            return None
        points *= stride
        candidates.append(np.column_stack((xy, size, points.reshape(-1, 10), scores[indices])))
    if not candidates:
        return None
    proposals = np.concatenate(candidates)
    scores = proposals[:, -1]
    best = int(np.argmax(scores))
    if scores[best] < 0.65 or np.count_nonzero(scores >= scores[best] - 0.001) != 1:
        return None
    if len(proposals) > 1:
        # Stricter overlap than YuNet's 0.3. Send borderline suppression
        # and distinct subjects back through the original multi-face path.
        keep = cv2.dnn.NMSBoxes(proposals[:, :4].astype(np.int32).tolist(), scores.tolist(), 0.58, 0.35)
        if len(keep) != 1:
            return None
    winner = proposals[best]
    box = winner[:4] * 2
    rounded = np.rint(box)
    if (np.abs(box - rounded) > 0.45).any():
        return None
    x, y, w, h = map(int, rounded)
    left, top = max(0, x), max(0, y)
    width, height = min(1280, x + w) - left, min(720, y + h) - top
    if min(width, height) < fd._MIN_FACE_SIDE:
        return None
    pts = winner[4:14].astype(np.float64).reshape(5, 2) * 2
    for start in (0, 3):
        if pts[start, 0] > pts[start + 1, 0]:
            pts[[start, start + 1]] = pts[[start + 1, start]]
    return (left, top, width, height), float(winner[-1]), pts


def _enabled() -> bool:
    from imageguard.evaluation.neural_swap import SWAP_PROVIDER_ENV

    return (
        os.getenv("IMAGEGUARD_LIVE_YUNET_CUDA") == "1"
        and os.getenv(SWAP_PROVIDER_ENV, "").strip().lower() == "cuda"
        and metric_pose_enabled()
    )


class StudioYuNet:
    def __init__(self, runner: OrtGpuIoRunner):
        self._runner: OrtGpuIoRunner | None = runner

    @classmethod
    def open(cls) -> StudioYuNet | None:
        if not _enabled():
            return None
        detector = None
        try:
            detector = cls(_open_graph())
            detector._run(np.zeros((1, 3, 384, 640), np.float32))
            if _enabled():
                return detector
        except Exception:  # noqa: BLE001 - optional ORT and ONNX backends have separate exception types
            logging.getLogger(__name__).debug("Optional Studio YuNet graph unavailable")
        if detector is not None:
            detector.close()
        return None

    def _run(self, blob: np.ndarray) -> list[np.ndarray]:
        runner = self._runner
        if runner is None:
            raise RuntimeError("YuNet graph closed")
        outputs = runner.run({"input": blob})
        if not runner.last_used_iobinding:
            raise RuntimeError("YuNet requires fixed bindings")
        return outputs

    def refresh(self, frame: np.ndarray, foreground: FaceBox | None) -> _Detection | None:
        if self._runner is None:
            return None
        if not _enabled():
            self.close()
            return None
        if foreground is None or frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
            return None
        try:
            resized = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
            padded = cv2.copyMakeBorder(resized, 0, 24, 0, 0, cv2.BORDER_CONSTANT)
            detection = _decode(self._run(cv2.dnn.blobFromImage(padded)))
            if not _enabled():
                self.close()
                return None
            if detection is not None and matches_foreground_box(foreground, detection[0]):
                return detection
        except Exception:  # noqa: BLE001 - retire a failed graph before re-running OpenCV on this frame
            self.close()
        return None

    def close(self) -> None:
        runner, self._runner = self._runner, None
        if runner is not None:
            with contextlib.suppress(Exception):
                runner.close()
