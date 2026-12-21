"""Metric 3DMM face observation, SE(3) filtering and 3D-aware crop alignment.

The module is a pure-NumPy core that can be imported without loading any model
runtime.  It provides:

* :class:`FaceObservation3D` -- a 6-DoF metric face observation compatible with
  the MediaPipe ``facial_transformation_matrixes[0]`` fallback path.
* :class:`SE3OneEuroFilter` -- SLERP/One-Euro filtering on quaternion rotation
  plus translation, with a separate high-cutoff filter for expression values.
* :func:`align_face_3d_metric` -- perspective/3D-aware canonical crop transform
  that compensates head yaw/pitch so the generator crop keeps a stable scale.
* :class:`Unified3DTracker` -- optional loaders for local SCRFD-2.5G,
  3DDFA-V2, 1k3d68 and 2d106det ONNX weights (no downloads, no network), with
  graceful degradation to the MediaPipe :class:`FaceMeshTracker` metric pose.

Pose convention
---------------
``rotation`` maps canonical face-model coordinates to camera coordinates and
``translation`` is the canonical origin in camera coordinates.  Camera axes
are ``x`` right, ``y`` up and ``z`` toward the viewer, so a face in front of
the camera has negative ``z`` translation (matching the MediaPipe matrix
convention used by :func:`imageguard.evaluation.face_mesh._view_from_face_transform`).
Euler angles are in degrees and follow ``R = Rz(roll) @ Ry(yaw) @ Rx(pitch)``.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

import numpy as np

from imageguard.core.paths import model_root

_LOG = logging.getLogger(__name__)

# Normalized 5-point canonical crop anchors (left eye, right eye, nose tip,
# left mouth corner, right mouth corner), matching the ARC128 template layout.
_DEFAULT_ANCHOR_TEMPLATE = np.array(
    (
        (0.36167656, 0.40387734),
        (0.63696719, 0.40235469),
        (0.50019687, 0.56044219),
        (0.38710391, 0.72160547),
        (0.61507734, 0.72034453),
    ),
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Pose helpers
# ---------------------------------------------------------------------------

def orthonormalize_rotation(rotation: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) (orthonormal, determinant +1)."""
    arr = np.asarray(rotation, dtype=np.float64)
    if arr.shape == (4, 4):
        arr = arr[:3, :3]
    if arr.shape != (3, 3) or not np.isfinite(arr).all():
        raise ValueError("rotation must be a finite 3x3 matrix")
    u, _, vt = np.linalg.svd(arr)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
        u = u.copy()
        u[:, -1] *= -1.0
        rot = u @ vt
    if not np.isfinite(rot).all():
        raise ValueError("rotation could not be orthonormalized")
    return rot


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Return unit quaternion ``[w, x, y, z]`` for a rotation matrix."""
    r = np.asarray(rotation, dtype=np.float64)
    if r.shape != (3, 3) or not np.isfinite(r).all():
        raise ValueError("rotation must be a finite 3x3 matrix")
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array(
            (0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s),
            dtype=np.float64,
        )
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + r[0, 0] - r[1, 1] - r[2, 2])) * 2.0
        q = np.array(
            ((r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s),
            dtype=np.float64,
        )
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(max(0.0, 1.0 + r[1, 1] - r[0, 0] - r[2, 2])) * 2.0
        q = np.array(
            ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s),
            dtype=np.float64,
        )
    else:
        s = math.sqrt(max(0.0, 1.0 + r[2, 2] - r[0, 0] - r[1, 1])) * 2.0
        q = np.array(
            ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s),
            dtype=np.float64,
        )
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.array((1.0, 0.0, 0.0, 0.0), dtype=np.float64)
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q


def quaternion_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    """Return an SO(3) matrix for a quaternion ``[w, x, y, z]``."""
    q = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("quaternion must be a finite 4-vector")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("quaternion norm is zero")
    w, x, y, z = q / norm
    matrix = np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )
    return orthonormalize_rotation(matrix)


def slerp_quaternion(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc spherical interpolation between two unit quaternions."""
    a = np.asarray(q0, dtype=np.float64).reshape(4).copy()
    b = np.asarray(q1, dtype=np.float64).reshape(4).copy()
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("quaternions must be finite")
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        raise ValueError("quaternion norm is zero")
    a /= na
    b /= nb
    dot = float(a @ b)
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    t = float(np.clip(alpha, 0.0, 1.0))
    if dot > 0.9995 or t <= 0.0 or t >= 1.0:
        if t >= 1.0:
            out = b
        elif t <= 0.0:
            out = a
        else:
            out = a + t * (b - a)
        out = out / max(float(np.linalg.norm(out)), 1e-12)
        return out
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - t) * theta) / sin_theta
    w1 = math.sin(t * theta) / sin_theta
    out = w0 * a + w1 * b
    return out / max(float(np.linalg.norm(out)), 1e-12)


def _euler_deg_from_orthonormal(r: np.ndarray) -> tuple[float, float, float]:
    cy = math.hypot(float(r[0, 0]), float(r[1, 0]))
    if cy > 1e-8:
        pitch = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(-float(r[2, 0]), cy)
        roll = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        # Gimbal lock: fold the residual roll into pitch and report roll=0.
        yaw = math.copysign(math.pi / 2.0, -float(r[2, 0]))
        pitch = math.atan2(-float(r[1, 2]), float(r[1, 1]))
        roll = 0.0
    return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)


def rotation_to_euler_deg(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return ``(pitch, yaw, roll)`` degrees for ``Rz(roll) Ry(yaw) Rx(pitch)``."""
    return _euler_deg_from_orthonormal(orthonormalize_rotation(rotation))


def euler_deg_to_rotation(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Build ``Rz(roll) @ Ry(yaw) @ Rx(pitch)`` from Euler degrees."""
    p, y, r = math.radians(float(pitch)), math.radians(float(yaw)), math.radians(float(roll))
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    cr, sr = math.cos(r), math.sin(r)
    rx = np.array(((1.0, 0.0, 0.0), (0.0, cp, -sp), (0.0, sp, cp)), dtype=np.float64)
    ry = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)), dtype=np.float64)
    rz = np.array(((cr, -sr, 0.0), (sr, cr, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64)
    return orthonormalize_rotation(rz @ ry @ rx)


# Common aliases used by downstream integrations.
euler_to_rotation = euler_deg_to_rotation


def extract_pose_from_matrix(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
    """Decompose a 4x4 facial transformation matrix into ``(R, t, pitch, yaw, roll)``.

    Returns ``None`` for a malformed, non-finite, singular/reflection, or
    non-affine matrix.  ``R`` is orthonormalized to determinant +1 while
    ``t`` is taken from the fourth column.
    """
    try:
        arr = np.asarray(matrix, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        return None
    bottom = arr[3]
    if (
        abs(float(bottom[0])) > 1e-2
        or abs(float(bottom[1])) > 1e-2
        or abs(float(bottom[2])) > 1e-2
        or abs(float(bottom[3]) - 1.0) > 1e-2
    ):
        return None
    raw = arr[:3, :3]
    det_raw = float(np.linalg.det(raw))
    if not np.isfinite(det_raw) or det_raw <= 1e-12:
        return None
    try:
        rotation = orthonormalize_rotation(raw)
    except ValueError:
        return None
    translation = arr[:3, 3].copy()
    if not np.isfinite(translation).all():
        return None
    pitch, yaw, roll = _euler_deg_from_orthonormal(rotation)
    return rotation, translation, pitch, yaw, roll


def pose_from_matrix(
    matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float] | None:
    """Alias of :func:`extract_pose_from_matrix`."""
    return extract_pose_from_matrix(matrix)


def metric_vertices_from_pose(
    points_px: np.ndarray,
    relative_z: np.ndarray,
    matrix: np.ndarray,
    image_size: tuple[int, int],
    *,
    focal_length: float | None = None,
) -> np.ndarray | None:
    """Reconstruct metric camera-frame vertices from 2D landmarks and a pose matrix.

    MediaPipe's relative depth already includes head rotation. Scale it at
    the pose origin and unproject along the measured pixel rays. The result
    is an estimate in pose units, dependent on the assumed focal length.
    Image size follows the NumPy (height, width) convention.
    """
    pose = extract_pose_from_matrix(matrix)
    if pose is None:
        return None
    translation = pose[1]
    pts = np.asarray(points_px, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2 or pts.shape[0] == 0:
        return None
    pts = pts[:, :2]
    rel = np.asarray(relative_z, dtype=np.float64).reshape(-1)
    if rel.shape[0] != pts.shape[0]:
        return None
    if not np.isfinite(pts).all() or not np.isfinite(rel).all():
        return None
    try:
        height, width = int(image_size[0]), int(image_size[1])
    except (TypeError, ValueError, IndexError):
        return None
    if height <= 0 or width <= 0:
        return None
    focal = float(focal_length) if focal_length is not None else float(width)
    if not np.isfinite(focal) or focal <= 1e-6:
        return None

    depth = -float(translation[2])
    if depth <= 1e-6:
        return None
    distances = depth * (1.0 + rel * (width / focal))
    if np.any(distances <= 1e-6):
        return None
    cx, cy = width * 0.5, height * 0.5
    # Image Y increases downwards. Camera Y points up and Z towards the viewer.
    vertices = np.column_stack(
        ((pts[:, 0] - cx) * distances / focal, (cy - pts[:, 1]) * distances / focal, -distances)
    )
    if not np.isfinite(vertices).all():
        return None
    return vertices


# ---------------------------------------------------------------------------
# Observation dataclass
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class FaceObservation3D:
    """Unified metric 3D face observation (6-DoF pose, mesh, expression)."""

    rotation: np.ndarray
    translation: np.ndarray
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    vertices: np.ndarray | None = None
    normals: np.ndarray | None = None
    anchors: np.ndarray | None = None
    ear_left: float = 0.0
    ear_right: float = 0.0
    mar: float = 0.0
    gaze: np.ndarray | None = None
    iris: np.ndarray | None = None
    confidence: float = 1.0
    source: str = "unknown"
    matrix: np.ndarray | None = None
    landmarks_2d: np.ndarray | None = None
    expression: np.ndarray | None = None
    landmarks_106: np.ndarray | None = None
    detected_box: tuple[int, int, int, int] | None = None

    def __post_init__(self) -> None:
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        self.translation = np.asarray(self.translation, dtype=np.float64).reshape(-1)
        if self.rotation.shape != (3, 3):
            raise ValueError("FaceObservation3D.rotation must be 3x3")
        if self.translation.shape != (3,):
            raise ValueError("FaceObservation3D.translation must have shape (3,)")
        if not (np.isfinite(self.rotation).all() and np.isfinite(self.translation).all()):
            raise ValueError("FaceObservation3D pose must be finite")
        # Keep the pose independent of caller-owned buffers: a later in-place
        # update of a tracker array must not desynchronize rotation/translation
        # from this observation's cached matrix.
        self.rotation = self.rotation.copy()
        self.translation = self.translation.copy()
        self.pitch = float(self.pitch)
        self.yaw = float(self.yaw)
        self.roll = float(self.roll)
        self.ear_left = float(self.ear_left)
        self.ear_right = float(self.ear_right)
        self.mar = float(self.mar)
        self.confidence = float(self.confidence)
        self.source = str(self.source)
        for name in ("vertices", "normals", "anchors", "gaze", "iris", "landmarks_2d", "expression", "landmarks_106"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, np.asarray(value))
        if self.matrix is not None:
            self.matrix = np.asarray(self.matrix, dtype=np.float64)

    @property
    def R(self) -> np.ndarray:
        return self.rotation

    @property
    def t(self) -> np.ndarray:
        return self.translation

    @property
    def pitch_deg(self) -> float:
        return self.pitch

    @property
    def yaw_deg(self) -> float:
        return self.yaw

    @property
    def roll_deg(self) -> float:
        return self.roll

    @property
    def euler_angles(self) -> tuple[float, float, float]:
        return self.pitch, self.yaw, self.roll

    @property
    def vertices_3d(self) -> np.ndarray | None:
        return self.vertices

    @property
    def anchors_5(self) -> np.ndarray | None:
        return self.anchors

    @property
    def pose_matrix(self) -> np.ndarray:
        if self.matrix is not None:
            return self.matrix
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = self.rotation
        out[:3, 3] = self.translation
        return out

    @property
    def transform_matrix(self) -> np.ndarray:
        return self.pose_matrix

    @property
    def matrix_4x4(self) -> np.ndarray:
        return self.pose_matrix

    @classmethod
    def from_pose(
        cls,
        rotation: np.ndarray,
        translation: np.ndarray,
        **kwargs: Any,
    ) -> FaceObservation3D:
        rot = orthonormalize_rotation(rotation)
        trans = np.asarray(translation, dtype=np.float64).reshape(3)
        pitch, yaw, roll = _euler_deg_from_orthonormal(rot)
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = rot
        matrix[:3, 3] = trans
        kwargs.setdefault("matrix", matrix)
        return cls(rot, trans, pitch, yaw, roll, **kwargs)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, **kwargs: Any) -> FaceObservation3D | None:
        pose = extract_pose_from_matrix(matrix)
        if pose is None:
            return None
        rotation, translation, pitch, yaw, roll = pose
        kwargs.setdefault("matrix", np.asarray(matrix, dtype=np.float64).copy())
        return cls(rotation, translation, pitch, yaw, roll, **kwargs)


# ---------------------------------------------------------------------------
# SE(3) One-Euro filter
# ---------------------------------------------------------------------------

def _smoothing_alpha(dt: float, cutoff: float) -> float:
    cutoff = max(float(cutoff), 1e-6)
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / max(dt, 1e-9))


class _OneEuroVector:
    __slots__ = ("beta", "d_cutoff", "dx", "initialized", "min_cutoff", "raw", "x")

    def __init__(self, min_cutoff: float, beta: float, d_cutoff: float) -> None:
        if min_cutoff <= 0.0 or d_cutoff <= 0.0 or beta < 0.0:
            raise ValueError("One-Euro cutoffs must be positive and beta non-negative")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.x: np.ndarray | None = None
        self.raw: np.ndarray | None = None
        self.dx: np.ndarray | None = None
        self.initialized = False

    def reset(self) -> None:
        self.x = self.raw = self.dx = None
        self.initialized = False

    def filter(self, value: np.ndarray, dt: float | None) -> np.ndarray:
        arr = np.asarray(value, dtype=np.float64)
        if (
            not self.initialized
            or self.x is None
            or self.raw is None
            or self.dx is None
            or dt is None
            or self.x.shape != arr.shape
        ):
            self.x = arr.copy()
            self.raw = arr.copy()
            self.dx = np.zeros_like(arr)
            self.initialized = True
            return self.x.copy()
        dx = (arr - self.raw) / dt
        alpha_d = _smoothing_alpha(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = np.array([_smoothing_alpha(dt, float(c)) for c in np.ravel(cutoff)], dtype=np.float64)
        alpha = alpha.reshape(arr.shape)
        new_x = alpha * arr + (1.0 - alpha) * self.x
        self.x = new_x
        self.raw = arr.copy()
        self.dx = dx_hat
        return new_x.copy()


@dataclass(slots=True)
class FilteredPose:
    """Output of :meth:`SE3OneEuroFilter.filter` (unpackable as ``R, t``)."""

    rotation: np.ndarray
    translation: np.ndarray
    expression: np.ndarray | None = None

    def __iter__(self):
        yield self.rotation
        yield self.translation


class SE3OneEuroFilter:
    """One-Euro filter on SE(3) pose with a separate expression low-pass.

    Rotation is represented by unit quaternions and smoothed with shortest-arc
    SLERP using an angular-speed-adaptive cutoff; translation is smoothed per
    component with the translation cutoff.  The returned rotation is always
    projected back onto SO(3) (``R^T R = I``, ``det R = +1``).
    """

    _DEFAULT_DT = 1.0 / 30.0

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
        *,
        rotation_min_cutoff: float = 0.7,
        rotation_beta: float = 0.01,
        expression_min_cutoff: float = 12.0,
        expression_beta: float = 0.0,
        expression_cutoff: float | None = None,
    ) -> None:
        if rotation_min_cutoff <= 0.0 or rotation_beta < 0.0:
            raise ValueError("rotation cutoffs must be positive and beta non-negative")
        if expression_cutoff is not None:
            expression_min_cutoff = float(expression_cutoff)
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.rotation_min_cutoff = float(rotation_min_cutoff)
        self.rotation_beta = float(rotation_beta)
        self.expression_min_cutoff = float(expression_min_cutoff)
        self.expression_beta = float(expression_beta)
        self._translation = _OneEuroVector(self.min_cutoff, self.beta, self.d_cutoff)
        self._expression = _OneEuroVector(self.expression_min_cutoff, self.expression_beta, self.d_cutoff)
        self._q: np.ndarray | None = None
        self._q_raw: np.ndarray | None = None
        self._omega: float = 0.0
        self._last_t_rotation: float | None = None
        self._last_t_translation: float | None = None
        self._last_t_expression: float | None = None
        self._last_dt = self._DEFAULT_DT
        self._last_dt_expression = self._DEFAULT_DT

    def reset(self) -> None:
        self._translation.reset()
        self._expression.reset()
        self._q = None
        self._q_raw = None
        self._omega = 0.0
        self._last_t_rotation = None
        self._last_t_translation = None
        self._last_t_expression = None
        self._last_dt = self._DEFAULT_DT
        self._last_dt_expression = self._DEFAULT_DT

    @staticmethod
    def _clock(timestamp: float | None) -> float:
        return time.perf_counter() if timestamp is None else float(timestamp)

    def _rotation_dt(self, timestamp: float | None) -> float | None:
        now = self._clock(timestamp)
        last = self._last_t_rotation
        if last is None:
            self._last_t_rotation = now
            return None
        dt = now - last
        if not np.isfinite(dt) or dt <= 1e-6:
            dt = self._last_dt
        else:
            self._last_dt = dt
        self._last_t_rotation = now
        return dt

    def _translation_dt(self, timestamp: float | None) -> float | None:
        now = self._clock(timestamp)
        last = self._last_t_translation
        if last is None:
            self._last_t_translation = now
            return None
        dt = now - last
        if not np.isfinite(dt) or dt <= 1e-6:
            dt = self._last_dt
        self._last_t_translation = now
        return dt

    def _expression_dt(self, timestamp: float | None) -> float | None:
        now = self._clock(timestamp)
        last = self._last_t_expression
        if last is None:
            self._last_t_expression = now
            return None
        dt = now - last
        if not np.isfinite(dt) or dt <= 1e-6:
            dt = self._last_dt_expression
        else:
            self._last_dt_expression = dt
        self._last_t_expression = now
        return dt

    def filter_rotation(self, rotation: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        """Filter a 3x3 rotation with quaternion SLERP One-Euro."""
        q_new = rotation_to_quaternion(orthonormalize_rotation(rotation))
        dt = self._rotation_dt(timestamp)
        if self._q is None or self._q_raw is None or dt is None:
            self._q = q_new.copy()
            self._q_raw = q_new.copy()
            self._omega = 0.0
            return quaternion_to_rotation(self._q)
        q_new = q_new.copy()
        if float(q_new @ self._q_raw) < 0.0:
            q_new = -q_new
        dot = float(np.clip(abs(float(self._q_raw @ q_new)), -1.0, 1.0))
        angle = 2.0 * math.acos(dot)
        omega_raw = angle / max(dt, 1e-9)
        alpha_d = _smoothing_alpha(dt, self.d_cutoff)
        self._omega = alpha_d * omega_raw + (1.0 - alpha_d) * self._omega
        cutoff = self.rotation_min_cutoff + self.rotation_beta * self._omega
        alpha = _smoothing_alpha(dt, cutoff)
        q_filt = slerp_quaternion(self._q, q_new, alpha)
        self._q = q_filt
        self._q_raw = q_new
        return quaternion_to_rotation(q_filt)

    def filter_translation(self, translation: np.ndarray, timestamp: float | None = None) -> np.ndarray:
        """Filter a 3-vector translation with One-Euro."""
        arr = np.asarray(translation, dtype=np.float64).reshape(-1)
        if arr.shape != (3,) or not np.isfinite(arr).all():
            raise ValueError("translation must be a finite 3-vector")
        dt = self._translation_dt(timestamp)
        return self._translation.filter(arr, dt)

    def filter_expression(
        self, expression: np.ndarray | Sequence[float], timestamp: float | None = None
    ) -> np.ndarray:
        """Filter expression parameters with the separate high-cutoff low-pass."""
        arr = np.asarray(expression, dtype=np.float64)
        if not np.isfinite(arr).all():
            raise ValueError("expression values must be finite")
        shape = arr.shape
        flat = arr.reshape(-1)
        dt = self._expression_dt(timestamp)
        out = self._expression.filter(flat, dt)
        return out.reshape(shape)

    def filter(
        self,
        rotation: np.ndarray,
        translation: np.ndarray,
        timestamp: float | None = None,
        *,
        expression: np.ndarray | Sequence[float] | None = None,
    ) -> FilteredPose:
        """Filter pose and optional expression values at the same timestamp."""
        now = self._clock(timestamp) if timestamp is not None else None
        rad = self.filter_rotation(rotation, now)
        trans = self.filter_translation(translation, now)
        expr = None
        if expression is not None:
            expr = self.filter_expression(expression, now)
        return FilteredPose(rad, trans, expr)

    # Alias for callers that prefer an explicit name.
    filter_pose = filter

    def filter_observation(
        self, observation: FaceObservation3D, timestamp: float | None = None
    ) -> FaceObservation3D:
        """Return a copy of an observation with filtered pose and EAR/MAR."""
        now = self._clock(timestamp) if timestamp is not None else None
        pose = self.filter(
            observation.rotation,
            observation.translation,
            now,
            expression=np.array(
                (observation.ear_left, observation.ear_right, observation.mar), dtype=np.float64
            ),
        )
        assert pose.expression is not None
        pitch, yaw, roll = _euler_deg_from_orthonormal(pose.rotation)
        matrix = observation.matrix
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=np.float64).copy()
            matrix[:3, :3] = pose.rotation
            matrix[:3, 3] = pose.translation
        return replace(
            observation,
            rotation=pose.rotation,
            translation=pose.translation,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            ear_left=float(pose.expression[0]),
            ear_right=float(pose.expression[1]),
            mar=float(pose.expression[2]),
            matrix=matrix,
        )


# ---------------------------------------------------------------------------
# 3D-aware canonical crop alignment
# ---------------------------------------------------------------------------

def _similarity_2d(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares 2D similarity: ``dst ≈ scale * rot @ src + translation``."""
    s = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if s.shape != d.shape or s.shape[0] < 2:
        raise ValueError("similarity needs matching point sets with at least 2 points")
    if not (np.isfinite(s).all() and np.isfinite(d).all()):
        raise ValueError("similarity points must be finite")
    mu_s = s.mean(axis=0)
    mu_d = d.mean(axis=0)
    sc = s - mu_s
    dc = d - mu_d
    var_src = float(np.sum(sc * sc))
    if var_src <= 1e-12:
        raise ValueError("source points are degenerate")
    cov = sc.T @ dc
    u, sv, vt = np.linalg.svd(cov)
    correction = np.eye(2, dtype=np.float64)
    correction[1, 1] = 1.0 if float(np.linalg.det(vt.T @ u.T)) >= 0.0 else -1.0
    rot = vt.T @ correction @ u.T
    scale = float(np.sum(sv * np.diag(correction))) / var_src
    if not np.isfinite(scale) or abs(scale) < 1e-12:
        raise ValueError("similarity scale is degenerate")
    trans = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans, mu_s


def _coerce_output_size(output_size: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(output_size, (int, np.integer)):
        size = int(output_size)
        if size <= 0:
            raise ValueError("output_size must be positive")
        return size, size
    values = tuple(int(v) for v in output_size)
    if len(values) != 2 or values[0] <= 0 or values[1] <= 0:
        raise ValueError("output_size must be a positive int or (width, height)")
    return values


def _default_template(output_size: tuple[int, int]) -> np.ndarray:
    width, height = output_size
    template = _DEFAULT_ANCHOR_TEMPLATE.copy()
    template[:, 0] *= width
    template[:, 1] *= height
    return template


def _homogeneous_affine(linear: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(3, dtype=np.float64)
    out[:2, :2] = linear
    out[:2, 2] = translation
    return out


def _finite_points_3d(value: Any, count: int) -> np.ndarray | None:
    """Coerce optional 3D anchor input to finite ``(count, 3)``, else ``None``."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 0 or arr.size != count * 3:
        return None
    try:
        arr = arr.reshape(-1, 3)
    except ValueError:
        return None
    if arr.shape[0] != count or not np.isfinite(arr).all():
        return None
    return arr


def align_face_3d_metric(
    anchors_2d: np.ndarray,
    observation: FaceObservation3D | None = None,
    *,
    rotation: np.ndarray | None = None,
    translation: np.ndarray | None = None,
    anchors_3d: np.ndarray | None = None,
    canonical_anchors: np.ndarray | None = None,
    template: np.ndarray | None = None,
    output_size: int | Sequence[int] = 256,
    image_size: tuple[int, int] | None = None,
    focal_length: float | None = None,
    principal_point: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build a perspective/3D-aware canonical crop transform.

    Returns ``(matrix, metadata)`` where ``matrix`` is a float32 ``2x3`` affine
    mapping image pixel coordinates to output crop pixel coordinates (the
    ``cv2.warpAffine`` convention used by ``_align_face``).  ``metadata``
    includes the homogeneous ``matrix_3x3``, the inverse ``crop_to_image``,
    the canonical-to-image ``projection_3x4`` (3x4 camera projection matrix),
    and crop/pose diagnostics.

    The scale is derived from the metric 3D anchors and the face-origin depth
    (``-t_z``) instead of the foreshortened 2D eye distance, so yaw/pitch do
    not shrink or clip the generator crop.  If 3D data is unavailable the
    function degrades to a plain 2D similarity estimate.
    """
    anchors = np.asarray(anchors_2d, dtype=np.float64).reshape(-1, 2)
    if anchors.shape[0] < 3 or not np.isfinite(anchors).all():
        raise ValueError("anchors_2d must contain at least 3 finite 2D points")
    out_w, out_h = _coerce_output_size(output_size)
    if template is None:
        tpl = _default_template((out_w, out_h))
    else:
        tpl = np.asarray(template, dtype=np.float64).reshape(-1, 2)
    if tpl.shape[0] != anchors.shape[0] or not np.isfinite(tpl).all():
        raise ValueError("template must match anchors_2d count and be finite")

    # Resolve pose from an observation when explicit arguments are omitted.
    if observation is not None:
        if rotation is None:
            rotation = observation.rotation
        if translation is None:
            translation = observation.translation
        if anchors_3d is None and observation.anchors is not None:
            anchors_3d = observation.anchors

    if rotation is None or translation is None:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    try:
        rot = orthonormalize_rotation(rotation)
    except (TypeError, ValueError):
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    try:
        trans = np.asarray(translation, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    if trans.shape != (3,) or not np.isfinite(trans).all():
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    depth = -float(trans[2])
    if not np.isfinite(depth) or depth <= 1e-6:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    # Anchor geometry in the canonical face frame (pose removed).
    camera_anchors = (
        _finite_points_3d(anchors_3d, anchors.shape[0])
        if anchors_3d is not None
        else None
    )
    canonical = None
    if camera_anchors is not None:
        canonical = (camera_anchors - trans[None, :]) @ rot
    elif canonical_anchors is not None:
        canonical = _finite_points_3d(canonical_anchors, anchors.shape[0])
    if canonical is None:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    # Camera-frame 3D anchors used to fit the pinhole focal length.  With
    # MediaPipe's convention the face sits at negative z (depth = -z).
    if camera_anchors is None:
        camera_anchors = canonical @ rot.T + trans[None, :]
    z_negative = -camera_anchors[:, 2]
    if not np.isfinite(z_negative).all() or np.any(z_negative <= 1e-6):
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    xn = camera_anchors[:, 0] / z_negative
    # Image y points down while camera y points up: v = cy - f * Y / depth.
    yn_img = -camera_anchors[:, 1] / z_negative

    focal = None
    if focal_length is not None:
        try:
            focal = float(focal_length)
        except (TypeError, ValueError):
            return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
        if not np.isfinite(focal) or focal <= 1e-6:
            return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    principal = None
    if principal_point is not None:
        try:
            principal = (float(principal_point[0]), float(principal_point[1]))
        except (TypeError, ValueError, IndexError, KeyError):
            return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
        if not (np.isfinite(principal[0]) and np.isfinite(principal[1])):
            return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    if focal is None:
        if principal is None:
            # Solve [cx, cy, f] from u = cx + f*xn and v = cy + f*yn_img.
            a = np.zeros((anchors.shape[0] * 2, 3), dtype=np.float64)
            b = np.empty(anchors.shape[0] * 2, dtype=np.float64)
            a[0::2, 0] = 1.0
            a[0::2, 2] = xn
            b[0::2] = anchors[:, 0]
            a[1::2, 1] = 1.0
            a[1::2, 2] = yn_img
            b[1::2] = anchors[:, 1]
            try:
                solution, *_ = np.linalg.lstsq(a, b, rcond=None)
            except np.linalg.LinAlgError:
                return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
            cx, cy, focal = float(solution[0]), float(solution[1]), float(solution[2])
        else:
            cx, cy = principal
            denom_f = float(np.sum(xn * xn + yn_img * yn_img))
            if denom_f <= 1e-12:
                return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
            focal = float(
                np.sum(xn * (anchors[:, 0] - cx) + yn_img * (anchors[:, 1] - cy)) / denom_f
            )
    else:
        if principal is None:
            cx = float(np.mean(anchors[:, 0] - focal * xn))
            cy = float(np.mean(anchors[:, 1] - focal * yn_img))
        else:
            cx, cy = principal
    if not np.isfinite(focal) or focal <= 1e-6:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    # Projected anchor layout at the frontal face plane (image-axis convention).
    canonical_xy = np.column_stack((canonical[:, 0], -canonical[:, 1]))
    try:
        s_sim, r_sim, _, _ = _similarity_2d(tpl, canonical_xy)
    except ValueError:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    if not np.isfinite(s_sim) or s_sim <= 1e-12:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    # Pixels per metric unit at the face origin depth is invariant to yaw/pitch.
    px_per_metric = float(focal / depth)
    if not np.isfinite(px_per_metric) or px_per_metric <= 1e-12:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    # Image-plane angle of the face's canonical +x axis (y-down image axes).
    angle_img = math.atan2(-float(rot[1, 0]), float(rot[0, 0]))
    cos_a, sin_a = math.cos(angle_img), math.sin(angle_img)
    r_img = np.array(((cos_a, -sin_a), (sin_a, cos_a)), dtype=np.float64)
    crop_to_image_linear = (px_per_metric * s_sim) * (r_img @ r_sim)
    if not np.isfinite(crop_to_image_linear).all():
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    try:
        image_to_crop_linear = np.linalg.inv(crop_to_image_linear)
    except np.linalg.LinAlgError:
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    if not np.isfinite(image_to_crop_linear).all():
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    mu_anchor = anchors.mean(axis=0)
    mu_template = tpl.mean(axis=0)
    translation_crop = mu_template - image_to_crop_linear @ mu_anchor
    if not np.isfinite(translation_crop).all():
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))
    matrix = np.column_stack((image_to_crop_linear, translation_crop)).astype(np.float32)
    if not np.isfinite(matrix).all():
        return _align_face_2d_fallback(anchors, tpl, (out_w, out_h))

    matrix_3x3 = _homogeneous_affine(image_to_crop_linear, translation_crop)
    crop_to_image = np.column_stack(
        (crop_to_image_linear, mu_anchor - crop_to_image_linear @ mu_template)
    )
    tilt = np.column_stack((rot, trans))
    projection_3x4 = np.empty((3, 4), dtype=np.float64)
    projection_3x4[0] = focal * tilt[0] - cx * tilt[2]
    projection_3x4[1] = -focal * tilt[1] - cy * tilt[2]
    projection_3x4[2] = -tilt[2]

    pitch_deg, yaw_deg, roll_deg = rotation_to_euler_deg(rot)
    # Reprojection error of the fitted pinhole on the observed anchors.
    pred_u = cx + focal * xn
    pred_v = cy + focal * yn_img
    reproj_error = float(
        np.mean(np.hypot(pred_u - anchors[:, 0], pred_v - anchors[:, 1]))
    )
    meta: dict[str, Any] = {
        "method": "3d_metric",
        "output_size": (out_w, out_h),
        "image_size": tuple(int(v) for v in image_size) if image_size is not None else None,
        "matrix": matrix.copy(),
        "matrix_3x3": matrix_3x3,
        "matrix_3x4": projection_3x4,
        "projection_3x4": projection_3x4,
        "crop_to_image": crop_to_image,
        "template": tpl,
        "scale": float(1.0 / (px_per_metric * s_sim)),
        "crop_to_image_scale": float(px_per_metric * s_sim),
        "scale_px_per_metric": px_per_metric,
        "metric_per_template_px": float(s_sim),
        "focal_length": float(focal),
        "principal_point": (float(cx), float(cy)),
        "depth": float(depth),
        "pitch_deg": float(pitch_deg),
        "yaw_deg": float(yaw_deg),
        "roll_deg": float(roll_deg),
        "image_roll_deg": float(math.degrees(angle_img)),
        "yaw_compensation": float(1.0 / max(math.cos(math.radians(yaw_deg)), 1e-3)),
        "pitch_compensation": float(1.0 / max(math.cos(math.radians(pitch_deg)), 1e-3)),
        "reprojection_error_px": reproj_error,
        "anchor_residual_px": reproj_error,
    }
    return matrix, meta


def _align_face_2d_fallback(
    anchors: np.ndarray, tpl: np.ndarray, output_size: tuple[int, int]
) -> tuple[np.ndarray, dict[str, Any]]:
    try:
        scale, rot, trans, _ = _similarity_2d(anchors, tpl)
        linear = scale * rot
        matrix = np.column_stack((linear, trans)).astype(np.float32)
    except ValueError:
        # Degenerate anchors: return identity crop transform.
        linear = np.eye(2, dtype=np.float64)
        trans = np.zeros(2, dtype=np.float64)
        matrix = np.column_stack((linear, trans)).astype(np.float32)
        scale = 1.0
    meta: dict[str, Any] = {
        "method": "2d_similarity_fallback",
        "output_size": output_size,
        "matrix": matrix.copy(),
        "matrix_3x3": _homogeneous_affine(linear, trans),
        "matrix_3x4": None,
        "projection_3x4": None,
        "crop_to_image": None,
        "template": tpl,
        "scale": float(scale),
        "yaw_deg": 0.0,
        "pitch_deg": 0.0,
        "roll_deg": 0.0,
        "yaw_compensation": 1.0,
        "pitch_compensation": 1.0,
    }
    return matrix, meta


# ---------------------------------------------------------------------------
# Optional local ONNX models and unified tracker
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 3DDFA-V2 parameter decoding (62-D: 12 pose + 40 shape + 10 expression)
# ---------------------------------------------------------------------------

D3DFA_OUTPUT_DIM = 62
D3DFA_POSE_DIM = 12
D3DFA_SHAPE_DIM = 40
D3DFA_EXPRESSION_DIM = 10
D3DFA_INPUT_SIZE = 120


@dataclass(frozen=True, slots=True)
class D3DFAParams:
    """Decoded 3DDFA-V2 parameters with an orthonormalized rotation pose."""

    pose_raw: np.ndarray
    rotation: np.ndarray
    scale: float
    translation: np.ndarray
    shape: np.ndarray
    expression: np.ndarray
    pitch: float
    yaw: float
    roll: float

    def as_observation(
        self,
        *,
        confidence: float = 1.0,
        landmarks_2d: np.ndarray | None = None,
    ) -> FaceObservation3D:
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = self.rotation
        matrix[:3, 3] = self.translation
        expression = np.concatenate((self.shape, self.expression)).astype(np.float32)
        return FaceObservation3D(
            rotation=self.rotation.copy(),
            translation=self.translation.copy(),
            pitch=self.pitch,
            yaw=self.yaw,
            roll=self.roll,
            confidence=float(confidence),
            source="3ddfa_v2",
            matrix=matrix,
            landmarks_2d=None if landmarks_2d is None else np.asarray(landmarks_2d, dtype=np.float32),
            expression=expression,
        )


def parse_3ddfa_params(raw: Any) -> D3DFAParams:
    """Decode a 62-D 3DDFA-V2 parameter vector into pose + shape/expression.

    Layout matches the 3DDFA-V2 MobileNetV1 head: ``pose[12]`` is a row-major
    3×4 affine camera matrix, ``shape[40]`` are identity parameters and
    ``expression[10]`` are expression parameters. The linear block is decomposed
    into a proper rotation (SVD polar decomposition, ``det=+1``) and mean scale.
    This does not require the BFM vertex basis and never fabricates vertices.
    """
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.size != D3DFA_OUTPUT_DIM:
        raise ValueError(
            f"3DDFA-V2 output phải có shape (62,) hoặc (1, 62), nhận {arr.shape}"
        )
    if not np.isfinite(arr).all():
        raise ValueError("3DDFA-V2 output chứa giá trị không hữu hạn")
    pose_raw = arr[:D3DFA_POSE_DIM].reshape(3, 4).copy()
    shape = arr[D3DFA_POSE_DIM:D3DFA_POSE_DIM + D3DFA_SHAPE_DIM].astype(np.float32).copy()
    expression = arr[D3DFA_POSE_DIM + D3DFA_SHAPE_DIM:].astype(np.float32).copy()
    linear = pose_raw[:, :3]
    u, singular, vt = np.linalg.svd(linear)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1.0
        rotation = u @ vt
    scale = float(np.mean(singular))
    if not np.isfinite(scale) or scale < 0.0:
        raise ValueError("3DDFA-V2 pose scale không hợp lệ")
    translation = pose_raw[:, 3].astype(np.float64).copy()
    rotation = orthonormalize_rotation(rotation)
    pitch, yaw, roll = _euler_deg_from_orthonormal(rotation)
    return D3DFAParams(
        pose_raw=pose_raw.astype(np.float32),
        rotation=rotation,
        scale=scale,
        translation=translation,
        shape=shape,
        expression=expression,
        pitch=float(pitch),
        yaw=float(yaw),
        roll=float(roll),
    )


def _3ddfa_input_tensor(image_bgr: np.ndarray, shape: Sequence[Any]) -> np.ndarray:
    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or min(image_bgr.shape[:2]) < 2
    ):
        raise ValueError("3DDFA-V2 cần ảnh BGR H×W×3")
    dims = list(shape) if shape is not None else []
    nhwc = len(dims) == 4 and dims[-1] == 3 and dims[1] not in (3,)
    if len(dims) == 4 and not nhwc:
        height = dims[2] if isinstance(dims[2], int) else D3DFA_INPUT_SIZE
        width = dims[3] if isinstance(dims[3], int) else D3DFA_INPUT_SIZE
    elif nhwc:
        height = dims[1] if isinstance(dims[1], int) else D3DFA_INPUT_SIZE
        width = dims[2] if isinstance(dims[2], int) else D3DFA_INPUT_SIZE
    else:
        height = width = D3DFA_INPUT_SIZE
    import cv2

    resized = cv2.resize(
        image_bgr, (int(width), int(height)), interpolation=cv2.INTER_LINEAR
    )
    normalized = (resized.astype(np.float32) - 127.5) / 127.5
    if nhwc:
        return np.ascontiguousarray(normalized[None], dtype=np.float32)
    return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=np.float32)


def infer_3ddfa_params(session: Any, image_bgr: np.ndarray) -> D3DFAParams | None:
    """Run a 3DDFA-V2 ONNX session on one aligned BGR crop and decode 62 params.

    Missing/invalid outputs raise ``ValueError``; an inference exception is
    propagated so callers can degrade explicitly. Preprocessing resizes to the
    session input shape (default 120×120) and maps BGR to ``(x-127.5)/127.5``.
    """
    inputs = list(session.get_inputs())
    if not inputs:
        raise ValueError("3DDFA-V2 ONNX không có input")
    inp = inputs[0]
    blob = _3ddfa_input_tensor(image_bgr, getattr(inp, "shape", None))
    if str(getattr(inp, "type", "")).endswith("float16"):
        blob = blob.astype(np.float16)
    outputs = session.run(None, {inp.name: blob})
    if not outputs:
        raise ValueError("3DDFA-V2 ONNX trả về 0 output")
    flat = [np.asarray(output).reshape(-1) for output in outputs]
    raw = flat[0] if flat[0].size == D3DFA_OUTPUT_DIM else np.concatenate(flat)
    return parse_3ddfa_params(raw)


def infer_3ddfa_observation(
    session: Any,
    image_bgr: np.ndarray,
    *,
    confidence: float = 1.0,
    landmarks_2d: np.ndarray | None = None,
) -> FaceObservation3D | None:
    params = infer_3ddfa_params(session, image_bgr)
    if params is None:
        return None
    return params.as_observation(confidence=confidence, landmarks_2d=landmarks_2d)


def _align_3ddfa_crop(frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Deterministic 120×120 square crop around a detected face box (BGR)."""
    import cv2

    height, width = frame_bgr.shape[:2]
    x, y, w, h = (float(v) for v in box)
    center_x = x + w * 0.5
    center_y = y + h * 0.5
    side = max(24.0, 1.2 * max(w, h))
    scale = float(D3DFA_INPUT_SIZE) / side
    matrix = np.array(
        [
            [scale, 0.0, D3DFA_INPUT_SIZE * 0.5 - center_x * scale],
            [0.0, scale, D3DFA_INPUT_SIZE * 0.5 - center_y * scale],
        ],
        dtype=np.float32,
    )
    # Keep the crop independent of the frame outside its bounds.
    if not (0 <= center_x < width and 0 <= center_y < height):
        return np.zeros((D3DFA_INPUT_SIZE, D3DFA_INPUT_SIZE, 3), np.uint8)
    return cv2.warpAffine(
        frame_bgr,
        matrix,
        (D3DFA_INPUT_SIZE, D3DFA_INPUT_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def infer_3ddfa_pose(
    frame: np.ndarray,
    models: Onnx3DModels,
    *,
    foreground: tuple[int, int, int, int] | None = None,
) -> FaceObservation3D | None:
    """Detect a face with SCRFD and decode 3DDFA-V2 pose/expression (pose-only).

    No BFM vertex basis is present in this repository, so the returned observation
    has ``vertices=None`` and ``anchors=None``; it cannot be used as a dense
    surface by the renderer and is intended for pose/expression consumers.
    """
    from imageguard.evaluation.insight_tracker import detect_scrfd_box

    if "scrfd" not in models.sessions or "3ddfa_v2" not in models.sessions:
        return None
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        return None
    found = detect_scrfd_box(frame, models, foreground=foreground)
    if found is None:
        return None
    box, score = found
    crop = _align_3ddfa_crop(frame, box)
    params = models.decode_3ddfa_crop(crop)
    if params is None:
        return None
    observation = params.as_observation(confidence=float(score))
    return replace(observation, detected_box=box)


@dataclass(frozen=True, slots=True)
class Model3DSpec:
    key: str
    filename: str
    env_var: str


MODEL_3D_SPECS: tuple[Model3DSpec, ...] = (
    Model3DSpec("scrfd", "scrfd_2.5g_bnkps.onnx", "IMAGEGUARD_SCRFD_MODEL"),
    Model3DSpec("3ddfa_v2", "3ddfa_v2_mb1_120x120.onnx", "IMAGEGUARD_3DDFA_MODEL"),
    Model3DSpec("1k3d68", "1k3d68.onnx", "IMAGEGUARD_1K3D68_MODEL"),
    Model3DSpec("2d106det", "2d106det.onnx", "IMAGEGUARD_2D106DET_MODEL"),
)


def resolve_3d_model_paths(model_dir: str | os.PathLike[str] | None = None) -> dict[str, Path]:
    """Resolve local paths for optional 3D perception weights.

    Precedence: explicit ``model_dir`` argument, then per-model environment
    override (``IMAGEGUARD_*_MODEL``), then ``IMAGEGUARD_3DMM_MODEL_DIR``, then
    ``model_root() / "models"``.  No files are downloaded or created.
    """
    if model_dir is not None:
        base = Path(model_dir)
        per_model_env = False
    else:
        env_dir = os.environ.get("IMAGEGUARD_3DMM_MODEL_DIR")
        base = Path(env_dir) if env_dir else model_root() / "models"
        per_model_env = True
    paths: dict[str, Path] = {}
    for spec in MODEL_3D_SPECS:
        override = os.environ.get(spec.env_var) if per_model_env else None
        paths[spec.key] = Path(override) if override else base / spec.filename
    return paths


def _is_usable_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _create_onnx_session(path: Path, *, prefer_gpu: bool = True) -> Any:
    """Open a local ONNX file; returns a session or raises on failure."""
    if prefer_gpu:
        from imageguard.forensics.ml.ort_runtime import create_onnx_session

        session = create_onnx_session(path, env_var="IMAGEGUARD_SWAP_PROVIDER", strict=True)
        session.disable_fallback()
        return session

    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


# Module-level ownership registry for optional 3D perception sessions. The
# lifecycle hook mirrors neural_swap.unload_swap_sessions(): callers can drop
# module-owned sessions when switching model stacks or closing the Studio.
_ACTIVE_3D_SESSIONS: dict[str, list[tuple[Onnx3DModels, Any]]] = {}


@dataclass(slots=True)
class Onnx3DModels:
    """Discovered local ONNX weights and their loaded sessions."""

    paths: dict[str, Path]
    sessions: dict[str, Any]

    @classmethod
    def discover(
        cls,
        model_dir: str | os.PathLike[str] | None = None,
        *,
        prefer_gpu: bool = True,
        session_factory: Callable[[str, Path], Any] | None = None,
    ) -> Onnx3DModels:
        paths = resolve_3d_model_paths(model_dir)
        sessions: dict[str, Any] = {}
        for spec in MODEL_3D_SPECS:
            path = paths[spec.key]
            if not _is_usable_file(path):
                continue
            try:
                if session_factory is not None:
                    session = session_factory(spec.key, path)
                else:
                    session = _create_onnx_session(path, prefer_gpu=prefer_gpu)
            except Exception:  # noqa: BLE001 - optional backend must degrade gracefully
                _LOG.debug("Optional 3D model %s could not be loaded", spec.key, exc_info=True)
                session = None
            if session is not None:
                sessions[spec.key] = session
        model = cls(paths=paths, sessions=sessions)
        for key, session in sessions.items():
            _ACTIVE_3D_SESSIONS.setdefault(key, []).append((model, session))
        return model

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(spec.key for spec in MODEL_3D_SPECS if spec.key in self.sessions)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(spec.key for spec in MODEL_3D_SPECS if spec.key not in self.sessions)

    def has_3dmm_stack(self) -> bool:
        """True when a detector and a 3DMM regressor are locally available."""
        return "scrfd" in self.sessions and (
            "3ddfa_v2" in self.sessions or "1k3d68" in self.sessions
        )

    def status(self) -> dict[str, dict[str, Any]]:
        return {
            spec.key: {
                "path": str(self.paths.get(spec.key, "")),
                "exists": _is_usable_file(self.paths[spec.key]) if spec.key in self.paths else False,
                "loaded": spec.key in self.sessions,
            }
            for spec in MODEL_3D_SPECS
        }

    def decode_3ddfa_crop(self, aligned_crop_bgr: np.ndarray) -> D3DFAParams | None:
        """Run the locally discovered 3DDFA-V2 session and decode its 62 params."""
        session = self.sessions.get("3ddfa_v2")
        if session is None:
            return None
        return infer_3ddfa_params(session, aligned_crop_bgr)

    def close(self) -> None:
        for key, session in list(self.sessions.items()):
            entries = _ACTIVE_3D_SESSIONS.get(key)
            if entries:
                remaining = [
                    (owner, owned)
                    for owner, owned in entries
                    if not (owner is self and owned is session)
                ]
                if remaining:
                    _ACTIVE_3D_SESSIONS[key] = remaining
                else:
                    _ACTIVE_3D_SESSIONS.pop(key, None)
        self.sessions.clear()


def unload_3d_sessions(keep: set[str] | None = None) -> list[str]:
    """Release module-registered 3D perception sessions (excluding ``keep``).

    Tracker instances and sessions owned exclusively by a caller remain the
    caller's responsibility; this hook covers the shared registry populated by
    :meth:`Onnx3DModels.discover`. Returns the list of released model keys.
    """
    keep_set = {str(key) for key in keep} if keep else set()
    released: list[str] = []
    for key in list(_ACTIVE_3D_SESSIONS):
        if key in keep_set:
            continue
        entries = _ACTIVE_3D_SESSIONS.pop(key)
        removed = False
        for model, session in entries:
            if model.sessions.get(key) is session:
                model.sessions.pop(key, None)
                removed = True
        if removed:
            released.append(key)
    return released


def hybrid_anchor_points(onnx_obs: FaceObservation3D | None) -> np.ndarray | None:
    """Return 5 anchor points matching InsightFace pose anchors, or ``None``."""
    if not isinstance(onnx_obs, FaceObservation3D) or onnx_obs.source != "insightface_68":
        return None
    points = onnx_obs.landmarks_2d
    if (
        not isinstance(points, np.ndarray)
        or points.shape != (68, 2)
        or onnx_obs.detected_box is None
    ):
        return None
    from imageguard.evaluation.insight_tracker import anchors68

    return anchors68(points).astype(np.float32)


def _hybrid_geometry_matches(
    onnx_obs: FaceObservation3D, dense_obs: FaceObservation3D, mesh: np.ndarray,
) -> bool:
    """Check agreement before assigning the current surface to an independent pose."""
    from imageguard.evaluation.face_mesh import mesh_anchors

    sparse = hybrid_anchor_points(onnx_obs)
    if sparse is None or not np.isfinite(sparse).all() or not np.isfinite(mesh).all():
        return False
    dense = mesh_anchors(mesh)
    if dense[1, 0] <= dense[0, 0] or sparse[1, 0] <= sparse[0, 0]:
        return False
    # The two foreground boxes can overlap even when they describe different
    # faces. Use the same limits as the paired 68/478 tracking benchmark.
    eye_span = math.dist(dense[0], dense[1])
    if np.max(np.linalg.norm(sparse - dense, axis=1)) > 0.15 * eye_span:
        return False
    if not np.array_equal(dense_obs.landmarks_2d, mesh):
        return False
    sparse_yaw = _euler_deg_from_orthonormal(onnx_obs.rotation)[1]
    dense_yaw = _euler_deg_from_orthonormal(dense_obs.rotation)[1]
    return abs(sparse_yaw - dense_yaw) <= 10.0


def combine_hybrid_observation(
    onnx_obs: FaceObservation3D | None,
    dense_obs: FaceObservation3D | None,
    mesh: np.ndarray,
) -> FaceObservation3D | None:
    """Combine InsightFace pose/anchors with a dense MediaPipe 478 surface."""
    if not isinstance(onnx_obs, FaceObservation3D) or not isinstance(dense_obs, FaceObservation3D):
        return None
    mesh_arr = np.asarray(mesh)
    if (
        mesh_arr.shape not in ((468, 2), (478, 2))
        or mesh_arr.dtype.kind not in "fiu"
        or not _hybrid_geometry_matches(onnx_obs, dense_obs, mesh_arr)
    ):
        return None
    vertices = dense_obs.vertices
    if (
        not isinstance(vertices, np.ndarray)
        or vertices.ndim != 2
        or vertices.shape[0] != len(mesh_arr)
    ):
        vertices = None
    return FaceObservation3D(
        rotation=onnx_obs.rotation,
        translation=onnx_obs.translation,
        pitch=onnx_obs.pitch,
        yaw=onnx_obs.yaw,
        roll=onnx_obs.roll,
        vertices=vertices,
        normals=onnx_obs.normals,
        anchors=onnx_obs.anchors,
        ear_left=dense_obs.ear_left,
        ear_right=dense_obs.ear_right,
        mar=dense_obs.mar,
        gaze=dense_obs.gaze,
        iris=dense_obs.iris,
        confidence=onnx_obs.confidence,
        source="hybrid_onnx_68_mediapipe_478",
        matrix=onnx_obs.pose_matrix,
        landmarks_2d=mesh_arr.copy(),
        expression=dense_obs.expression if dense_obs.expression is not None else onnx_obs.expression,
        landmarks_106=onnx_obs.landmarks_106,
        detected_box=onnx_obs.detected_box,
    )


class Unified3DTracker:
    """Unified 3D tracker facade with optional ONNX GPU backend.

    Missing weights or an unconfigured/failed ONNX inference callback degrade
    gracefully to the MediaPipe :class:`FaceMeshTracker` metric pose path.
    No model is downloaded and no network call is ever made.
    """

    def __init__(
        self,
        *,
        model_dir: str | os.PathLike[str] | None = None,
        models: Onnx3DModels | None = None,
        prefer_gpu: bool = True,
        session_factory: Callable[[str, Path], Any] | None = None,
        onnx_infer: Callable[[np.ndarray, Onnx3DModels], FaceObservation3D | None] | None = None,
        use_insightface: bool = False,
        allow_mediapipe_fallback: bool = True,
        mediapipe_tracker_factory: Callable[[], Any] | None = None,
        tracker_factory: Callable[[], Any] | None = None,
        still: bool = False,
        hybrid_dense: bool = False,
        use_3ddfa: bool = False,
        insight_infer: Callable[..., FaceObservation3D | None] | None = None,
    ) -> None:
        if use_insightface and onnx_infer is not None:
            raise ValueError("Choose one ONNX inference adapter")
        self.models = (
            models
            if models is not None
            else Onnx3DModels.discover(
                model_dir,
                prefer_gpu=prefer_gpu,
                session_factory=session_factory,
            )
        )
        self._onnx_infer = onnx_infer
        self._insight_infer = insight_infer
        self._insightface = use_insightface and {"scrfd", "1k3d68", "2d106det"} <= self.models.sessions.keys()
        self._allow_mediapipe_fallback = bool(allow_mediapipe_fallback)
        self._mediapipe_tracker_factory = mediapipe_tracker_factory or tracker_factory
        self._still = bool(still)
        self._tracker: Any | None = None
        self._tracker_failed = False
        self._hybrid_executor: ThreadPoolExecutor | None = None
        self._hybrid_dense = bool(hybrid_dense)
        self._hybrid_active = bool(
            self._hybrid_dense and self._insightface and self._allow_mediapipe_fallback
        )
        self._d3dfa = bool(
            use_3ddfa and {"scrfd", "3ddfa_v2"} <= self.models.sessions.keys()
        )
        self.last_observation: FaceObservation3D | None = None
        self.last_onnx_observation: FaceObservation3D | None = None
        self._last_dense_observation: FaceObservation3D | None = None
        self.fallback_frames = 0
        self.onnx_frames = 0
        self._fallback_reason: str | None = None

        if self._hybrid_active:
            self.active_backend = "hybrid_onnx_mediapipe"
        elif self._insightface or (self._onnx_infer is not None and self.models.has_3dmm_stack()):
            self.active_backend = "onnx_3dmm"
        elif self._d3dfa:
            self.active_backend = "onnx_3ddfa_pose"
        elif self._allow_mediapipe_fallback:
            self.active_backend = "mediapipe_fallback"
            if use_insightface or use_3ddfa:
                self._fallback_reason = "onnx_models_missing"
            elif self._onnx_infer is None and self.models.has_3dmm_stack():
                self._fallback_reason = "onnx_infer_not_configured"
            elif not self.models.has_3dmm_stack():
                self._fallback_reason = "onnx_models_missing"
        else:
            self.active_backend = "unavailable"
            self._fallback_reason = "onnx_infer_unavailable"

    @property
    def backend(self) -> str:
        return self.active_backend

    @property
    def using_fallback(self) -> bool:
        return self.active_backend not in (
            "onnx_3dmm", "hybrid_onnx_mediapipe", "onnx_3ddfa_pose"
        )

    @property
    def fallback_reason(self) -> str | None:
        return self._fallback_reason

    @property
    def depth(self) -> np.ndarray | None:
        """Dense MediaPipe surface depth when the dense tracker is active.

        Returning the dense tracker's own depth keeps ``render_metric_frame``
        in one coordinate system even when a hybrid observation takes its
        rotation/translation from the InsightFace ONNX pose.
        """
        tracker = self._tracker
        depth = getattr(tracker, "depth", None) if tracker is not None else None
        return depth if isinstance(depth, np.ndarray) else None

    @property
    def dense_observation(self) -> FaceObservation3D | None:
        """Latest MediaPipe observation used by the hybrid dense surface."""
        dense = self._last_dense_observation
        return dense if isinstance(dense, FaceObservation3D) else None

    def model_status(self) -> dict[str, dict[str, Any]]:
        return self.models.status()

    def _get_mediapipe_tracker(self) -> Any | None:
        if self._tracker is not None:
            return self._tracker
        if self._tracker_failed or not self._allow_mediapipe_fallback:
            return None
        try:
            if self._mediapipe_tracker_factory is not None:
                tracker = self._mediapipe_tracker_factory()
            else:
                from imageguard.evaluation.face_mesh import FaceMeshTracker

                tracker = FaceMeshTracker(still=self._still, track_view=True)
        except Exception:  # noqa: BLE001 - unavailable fallback must not crash live loop
            _LOG.debug("MediaPipe face-mesh fallback unavailable", exc_info=True)
            self._tracker_failed = True
            return None
        if tracker is None:
            self._tracker_failed = True
            return None
        self._tracker = tracker
        return tracker

    def _activate_fallback(self, reason: str) -> None:
        if self._allow_mediapipe_fallback:
            self.active_backend = "mediapipe_fallback"
            self._fallback_reason = reason
        else:
            self.active_backend = "unavailable"

    def _run_insight_observation(
        self, frame: np.ndarray, *, foreground: tuple[int, int, int, int] | None = None,
    ) -> FaceObservation3D | None:
        if self._insight_infer is not None:
            return self._insight_infer(frame, self.models, foreground=foreground)
        from imageguard.evaluation.insight_tracker import infer_insight

        return infer_insight(frame, self.models, foreground=foreground)

    def detect_observation(
        self, frame: np.ndarray, *, foreground: tuple[int, int, int, int] | None = None
    ) -> FaceObservation3D | None:
        """Return a metric 3D observation for ``frame`` or ``None``."""
        if self.active_backend == "hybrid_onnx_mediapipe":
            result = self.detect(frame, foreground=foreground)
            return self.last_observation if result is not None else None
        if self.active_backend == "onnx_3ddfa_pose":
            try:
                observation = infer_3ddfa_pose(frame, self.models, foreground=foreground)
                if isinstance(observation, FaceObservation3D):
                    self.onnx_frames += 1
                    self.last_observation = observation
                    return observation
                self.last_observation = None
                return None
            except Exception:  # noqa: BLE001 - graceful fallback on backend failure
                _LOG.debug("3DDFA pose tracker failed; using MediaPipe fallback", exc_info=True)
                self._activate_fallback("onnx_infer_failed")
        if self.active_backend == "onnx_3dmm":
            try:
                if self._insightface:
                    observation = self._run_insight_observation(
                        frame, foreground=foreground
                    )
                else:
                    assert self._onnx_infer is not None
                    observation = self._onnx_infer(frame, self.models)
                if isinstance(observation, FaceObservation3D):
                    self.onnx_frames += 1
                    self.last_observation = observation
                    return observation
                # A configured ONNX backend returning no observation means no
                # face was found; do not mask that with a second detector.
                self.last_observation = None
                return None
            except Exception:  # noqa: BLE001 - graceful fallback on backend failure
                _LOG.debug("ONNX 3D tracker failed; using MediaPipe fallback", exc_info=True)
                self._activate_fallback("onnx_infer_failed")
        if self.active_backend != "mediapipe_fallback":
            self.last_observation = None
            return None
        tracker = self._get_mediapipe_tracker()
        if tracker is None:
            self.last_observation = None
            return None
        try:
            result = tracker.detect(frame, foreground=foreground)
        except Exception:  # noqa: BLE001 - fallback must not kill the caller
            _LOG.debug("MediaPipe fallback detect failed", exc_info=True)
            self.last_observation = None
            return None
        if result is None:
            self.last_observation = None
            return None
        observation = getattr(tracker, "observation_3d", None)
        if not isinstance(observation, FaceObservation3D):
            observation = self._observation_from_fallback_result(tracker, result)
        self.fallback_frames += 1
        self.last_observation = observation
        return observation

    observe = detect_observation

    def _get_hybrid_executor(self) -> ThreadPoolExecutor:
        executor = self._hybrid_executor
        if executor is None:
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="hybrid-dense"
            )
            self._hybrid_executor = executor
        return executor

    @staticmethod
    def _hybrid_dense_attempt(
        tracker: Any, frame: np.ndarray, foreground: tuple[int, int, int, int] | None,
        clock: dict[str, int],
    ) -> tuple[Any, BaseException | None, bool]:
        try:
            result = tracker.detect(frame, foreground=foreground, **clock)
        except TypeError:
            try:
                return tracker.detect(frame, foreground=foreground), None, True
            except BaseException as exc:  # noqa: BLE001 - retry errors keep sequential propagation
                return None, exc, True
        except Exception as exc:  # noqa: BLE001 - first-call failure degrades to dense observation
            return None, exc, False
        return result, None, False

    def _detect_hybrid(
        self, frame: np.ndarray, *, foreground: tuple[int, int, int, int] | None = None,
        timestamp_ms: int | None = None,
    ) -> tuple[Any, np.ndarray] | None:
        """Use ONNX InsightFace pose/anchors with a dense MediaPipe surface mesh.

        Dense MediaPipe runs on the tracker's single-worker executor while
        InsightFace ONNX runs on the calling thread (which owns any CUDA graph
        sessions). State is published only after both branches finish.
        """
        tracker = self._get_mediapipe_tracker()
        if tracker is None:
            self.last_observation = None
            self.last_onnx_observation = None
            return None
        clock = {} if timestamp_ms is None else {"timestamp_ms": timestamp_ms}
        future = self._get_hybrid_executor().submit(
            self._hybrid_dense_attempt, tracker, frame, foreground, clock
        )
        onnx_obs: FaceObservation3D | None = None
        insight_error: Exception | None = None
        try:
            onnx_obs = self._run_insight_observation(frame, foreground=foreground)
        except Exception as exc:  # noqa: BLE001 - keep dense surface if ONNX fails
            insight_error = exc
        dense_result, dense_error, dense_retried = future.result()
        if dense_error is not None:
            if dense_retried or not isinstance(dense_error, Exception):
                raise dense_error
            _LOG.debug(
                "Hybrid dense tracker detect failed",
                exc_info=(type(dense_error), dense_error, dense_error.__traceback__),
            )
            self.last_observation = None
            return None
        if dense_result is None:
            self.last_observation = None
            self.last_onnx_observation = None
            self._last_dense_observation = None
            return None
        dense_obs = getattr(tracker, "observation_3d", None)
        if not isinstance(dense_obs, FaceObservation3D):
            dense_obs = self._observation_from_fallback_result(tracker, dense_result)
        self._last_dense_observation = (
            dense_obs if isinstance(dense_obs, FaceObservation3D) else None
        )
        self._fallback_reason = None
        if insight_error is not None:
            _LOG.debug(
                "Hybrid ONNX pose failed; using dense observation",
                exc_info=(type(insight_error), insight_error, insight_error.__traceback__),
            )
            onnx_obs = None
            self._fallback_reason = "onnx_infer_failed"
        if not isinstance(onnx_obs, FaceObservation3D):
            self.last_onnx_observation = None
            self.fallback_frames += 1
            self.last_observation = dense_obs
            return dense_result
        self.last_onnx_observation = onnx_obs
        dense_det, mesh = dense_result
        mesh_arr = np.asarray(mesh)
        combined = combine_hybrid_observation(onnx_obs, dense_obs, mesh_arr)
        if combined is None:
            self._fallback_reason = "hybrid_geometry_mismatch"
            self.fallback_frames += 1
            self.last_observation = (
                dense_obs if dense_obs is not None and np.array_equal(dense_obs.landmarks_2d, mesh_arr)
                else None
            )
            return dense_result
        detection = dense_det
        anchors_2d = hybrid_anchor_points(onnx_obs)
        if anchors_2d is not None:
            detection = (
                onnx_obs.detected_box,
                float(onnx_obs.confidence),
                anchors_2d,
            )
        self.onnx_frames += 1
        self.last_observation = combined
        return detection, mesh_arr

    def detect(
        self, frame: np.ndarray, *, foreground: tuple[int, int, int, int] | None = None,
        timestamp_ms: int | None = None,
    ) -> tuple[Any, np.ndarray] | None:
        """Return a detection with native points (68 for the opt-in InsightFace adapter)."""
        if self.active_backend == "hybrid_onnx_mediapipe":
            return self._detect_hybrid(frame, foreground=foreground, timestamp_ms=timestamp_ms)
        if self.active_backend == "onnx_3ddfa_pose":
            self.detect_observation(frame, foreground=foreground)
            if self.active_backend == "onnx_3ddfa_pose":
                # 3DDFA here is pose-only (no BFM vertices/dense surface): callers
                # needing a dense mesh must use detect_observation or another backend.
                return None
        if self.active_backend == "onnx_3dmm":
            observation = self.detect_observation(frame, foreground=foreground)
            if observation is None:
                return None
            converted = self._detection_from_observation(observation)
            return converted
        tracker = self._get_mediapipe_tracker()
        if tracker is None:
            self.last_observation = None
            return None
        try:
            clock = {} if timestamp_ms is None else {"timestamp_ms": timestamp_ms}
            result = tracker.detect(frame, foreground=foreground, **clock)
        except Exception:  # noqa: BLE001
            _LOG.debug("MediaPipe fallback detect failed", exc_info=True)
            self.last_observation = None
            return None
        if result is None:
            self.last_observation = None
            return None
        observation = getattr(tracker, "observation_3d", None)
        if not isinstance(observation, FaceObservation3D):
            observation = self._observation_from_fallback_result(tracker, result)
        self.fallback_frames += 1
        self.last_observation = observation
        return result

    def _observation_from_fallback_result(
        self, tracker: Any, result: tuple[Any, np.ndarray]
    ) -> FaceObservation3D | None:
        """Build an observation when a minimal/fake MediaPipe tracker lacks one."""
        try:
            points = np.asarray(result[1], dtype=np.float64)
        except (TypeError, IndexError):
            return None
        if points.ndim != 2 or points.shape[1] < 2 or points.shape[0] < 468:
            return None
        matrix = getattr(tracker, "transform_matrix", None)
        if matrix is None:
            return None
        vertices = getattr(tracker, "metric_vertices", None)
        pose = extract_pose_from_matrix(matrix)
        if pose is None:
            return None
        rotation, translation, pitch, yaw, roll = pose
        anchors = None
        if isinstance(vertices, np.ndarray) and vertices.shape[0] >= 468:
            anchors = np.vstack(
                (
                    vertices[[33, 133]].mean(axis=0),
                    vertices[[362, 263]].mean(axis=0),
                    vertices[[1, 61, 291]],
                )
            )
        return FaceObservation3D(
            rotation=rotation,
            translation=translation,
            pitch=pitch,
            yaw=yaw,
            roll=roll,
            vertices=vertices if isinstance(vertices, np.ndarray) else None,
            anchors=anchors,
            confidence=float(result[0][1]),
            source="mediapipe_fallback",
            matrix=np.asarray(matrix, dtype=np.float64).copy(),
            landmarks_2d=points.astype(np.float64),
        )

    @staticmethod
    def _detection_from_observation(
        observation: FaceObservation3D,
    ) -> tuple[Any, np.ndarray] | None:
        points = observation.landmarks_2d
        if points is None or points.ndim != 2 or points.shape[1] < 2:
            return None
        pts = np.asarray(points, dtype=np.float32)[:, :2]
        if not np.isfinite(pts).all() or pts.shape[0] < 3:
            return None
        if observation.source == "insightface_68":
            from imageguard.evaluation.insight_tracker import anchors68

            if pts.shape != (68, 2) or observation.detected_box is None:
                return None
            return (observation.detected_box, observation.confidence, anchors68(pts)), pts
        lo = np.floor(pts.min(axis=0))
        hi = np.ceil(pts.max(axis=0))
        size = hi - lo
        bbox = (int(lo[0]), int(lo[1]), int(size[0]), int(size[1]))
        if size.min() < 1:
            return None
        if pts.shape[0] >= 468:
            anchors = np.vstack(
                (
                    pts[[33, 133]].mean(axis=0),
                    pts[[362, 263]].mean(axis=0),
                    pts[[1, 61, 291]],
                )
            )
        else:
            anchors = pts[: min(5, pts.shape[0])].astype(np.float32) + np.array(
                (bbox[0], bbox[1]), dtype=np.float32
            )
        detection = (bbox, float(observation.confidence), anchors.astype(np.float32))
        return detection, pts

    def close(self) -> None:
        executor = self._hybrid_executor
        self._hybrid_executor = None
        if executor is not None:
            try:
                executor.shutdown(wait=True)
            except Exception:  # noqa: BLE001
                _LOG.debug("Hybrid dense executor shutdown failed", exc_info=True)
        tracker = self._tracker
        self._tracker = None
        if tracker is not None:
            close = getattr(tracker, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # noqa: BLE001
                    _LOG.debug("Fallback tracker close failed", exc_info=True)
        self.models.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
