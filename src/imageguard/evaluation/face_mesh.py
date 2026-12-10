"""Optional MediaPipe tracking for live neural face-swap presets."""

from __future__ import annotations

import time

import cv2
import numpy as np

from imageguard.core.paths import model_root
from imageguard.forensics.ml.face_detect import cached_sha256_file

FACE_MESH_PATH = model_root() / "models" / "face_landmarker.task"
FACE_MESH_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"

MESH_PERIMETER_POINTS = (10, 127, 356, 234, 454, 172, 397, 152)
# Eye closures, nose, inner and outer lips, then the face perimeter.
MESH_CONTROL_POINTS = (
    33, 133, 159, 145, 362, 263, 386, 374,
    1, 6, 98, 327,
    61, 291, 0, 17, 13, 14, 78, 308, 37, 267, 84, 314,
) + MESH_PERIMETER_POINTS
# MediaPipe's closed inner-lip contour, traced along the lower and upper edges.
INNER_LIP_CONTOUR = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
)
OUTER_LIP_CONTOUR = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)
NOSE_CONTOUR = (6, 115, 48, 64, 98, 97, 2, 326, 327, 294, 278, 344)
TEXTURE_ANCHORS = (1, 98, 327, 61, 291, 13, 14)
# Interior cheeks, below the eyes and outside the nose and lip contours.
CHEEK_CONTOURS = ((123, 50, 101, 36, 206, 187, 147), (352, 280, 330, 266, 426, 411, 376))
# MediaPipe 36-point closed face oval boundary for fast moving-head clipping.
FACE_OVAL_CONTOUR = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)
FaceDetection = tuple[tuple[int, int, int, int], float, np.ndarray]


def mesh_anchors(points: np.ndarray) -> np.ndarray:
    """Eye centers, nose tip, and lip corners in the image's left-to-right order."""
    return np.vstack(
        (points[[33, 133]].mean(axis=0), points[[362, 263]].mean(axis=0), points[[1, 61, 291]])
    )


def lip_opening(contour: np.ndarray) -> tuple[float, float]:
    """Mouth width and inner opening ratio in the plane of the face image."""
    axis = contour[10] - contour[0]
    width = float(np.linalg.norm(axis))
    if width < 1.0:
        return width, 0.0
    # Project onto the perpendicular so head roll doesn't affect the result.
    rise = contour[5] - contour[15]
    cross = float(axis[0] * rise[1] - axis[1] * rise[0])
    return width, abs(cross) / (width * width)


def mesh_fit_inliers(
    error: np.ndarray, limit: float, *, allow_perimeter_change: bool
) -> np.ndarray | None:
    """Keep coherent inner features when part of the face outline changes visibility."""
    if not np.isfinite(error).all():
        return None
    inliers = error <= limit
    rejected = int(np.count_nonzero(~inliers))
    if rejected and (
        not allow_perimeter_change
        or rejected > 3
        or not inliers[:-len(MESH_PERIMETER_POINTS)].all()
    ):
        return None
    return inliers


class FaceMeshTracker:
    """One landmarker owned by either the camera or FaceDancer worker."""

    def __init__(self, *, still: bool = False) -> None:
        import mediapipe as mp

        if cached_sha256_file(FACE_MESH_PATH) != FACE_MESH_SHA256:
            raise ValueError("MediaPipe Face Landmarker model checksum mismatch")
        vision = mp.tasks.vision
        self._mp = mp
        self._still = still
        self._engine = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MESH_PATH)),
                running_mode=vision.RunningMode.IMAGE if still else vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        )
        self._last_ms = -1

    def detect(self, frame: np.ndarray) -> tuple[FaceDetection, np.ndarray] | None:
        height, width = frame.shape[:2]
        scale = min(1.0, 480.0 / max(height, width))
        small = (
            cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else frame
        )
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._still:
            faces = self._engine.detect(image).face_landmarks
        else:
            self._last_ms = max(self._last_ms + 1, time.monotonic_ns() // 1_000_000)
            faces = self._engine.detect_for_video(image, self._last_ms).face_landmarks
        if not faces or len(faces[0]) < 468:
            return None
        points = np.array([(point.x * width, point.y * height) for point in faces[0]], np.float32)
        if not np.isfinite(points).all():
            return None
        lo = np.maximum(np.floor(points.min(axis=0)), 0).astype(int)
        hi = np.minimum(np.ceil(points.max(axis=0)), (width, height)).astype(int)
        size = hi - lo
        if size.min() < 24:
            return None
        bbox = int(lo[0]), int(lo[1]), int(size[0]), int(size[1])
        return (bbox, 1.0, mesh_anchors(points)), points

    def close(self) -> None:
        self._engine.close()


def generated_face_offsets(
    shape: tuple[int, int], generated_mesh: np.ndarray, target_mesh: np.ndarray
) -> np.ndarray | None:
    """Inverse displacement from the camera-aligned crop to the generated crop."""
    from imageguard.evaluation.neural_swap import _tps_crop_offsets

    if any(points.shape not in ((468, 2), (478, 2)) for points in (generated_mesh, target_mesh)):
        return None
    target = np.take(target_mesh, MESH_CONTROL_POINTS, axis=0)
    source = np.take(generated_mesh, MESH_CONTROL_POINTS, axis=0)
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        return None
    anchors = mesh_anchors(target_mesh)
    eye_span = float(np.linalg.norm(anchors[0] - anchors[1]))
    delta = target - source
    error = np.linalg.norm(delta, axis=1)
    if eye_span < 20.0 or float(np.median(error)) > 0.20 * eye_span:
        return None
    inliers = mesh_fit_inliers(error, 0.32 * eye_span, allow_perimeter_change=True)
    if inliers is None or float(error[inliers].max()) < 1.25:
        return None
    # Correct eyes, nose and mouth more strongly than baseline jaw shape.
    strength = np.array([0.8] * 12 + [0.9] * 12 + [0.38] * 8, dtype=np.float32)[:, None]
    desired = source + delta * strength
    offsets = _tps_crop_offsets(shape, source[inliers], desired[inliers], grid_step=8, reg=7.5)
    if offsets is None:
        return None
    height, width = shape
    return cv2.resize(cv2.merge(offsets), (width, height), interpolation=cv2.INTER_CUBIC)
