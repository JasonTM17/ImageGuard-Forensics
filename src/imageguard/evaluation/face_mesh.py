"""Optional MediaPipe tracking for live neural face-swap presets."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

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
# Eye contours follow the bottom edge, then return along the upper edge.
EYE_CONTOURS = (
    (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
    (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398),
)
BROW_CONTOURS = (
    (46, 53, 52, 65, 55, 107, 66, 105, 63, 70),
    (285, 295, 282, 283, 276, 300, 293, 334, 296, 336),
)
EYE_DETAIL_POINTS = (
    (144, 153, 158, 160, 53, 65, 63, 105, 66),
    (380, 373, 387, 385, 283, 295, 293, 334, 296),
)
IRIS_CENTERS = (468, 473)
EYE_CLOSED_RATIO = 0.10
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
FaceBox = tuple[int, int, int, int]
FaceDetection = tuple[FaceBox, float, np.ndarray]
FaceViewDirection = tuple[float, float, float]

# Process-wide serializer for mediapipe landmarker construction — see
# FaceMeshTracker.__init__ for the deadlock evidence.
_LANDMARKER_CREATE_LOCK = threading.Lock()


def matches_foreground_box(reference: FaceBox, detected: FaceBox) -> bool:
    """Reject a nearby but much smaller face as well as a jump across the image."""
    x, y, width, height = reference
    px, py, peer_width, peer_height = detected
    return (
        width * 0.60 <= peer_width <= width * 1.75
        and height * 0.60 <= peer_height <= height * 1.75
        and abs((px + peer_width / 2) - (x + width / 2)) <= width * 0.55
        and abs((py + peer_height / 2) - (y + height / 2)) <= height * 0.55
    )


def can_seed_foreground(box: FaceBox, image_shape: tuple[int, ...]) -> bool:
    x, _, width, height = box
    frame_height, frame_width = image_shape[:2]
    # Allow a smaller face near the center, while a face at the edge needs
    # enough image area to be considered a foreground subject.
    centered = abs(x + width / 2 - frame_width / 2) <= 0.30 * frame_width
    return min(width, height) >= 0.14 * min(frame_height, frame_width) and (
        centered or height >= 0.21 * frame_height
    )


@dataclass(frozen=True, slots=True)
class MeshInputConfig:
    """Limit work on 720p video while preserving the full landmarker input."""

    foreground_window: bool = False


def _foreground_bounds(
    box: FaceBox, w: int, h: int, scale_x: float, scale_y: float,
) -> tuple[int, int, int, int]:
    x, y, width, height = box
    left = int(np.clip((x - 0.45 * width) * scale_x, 0, w))
    right = int(np.clip((x + 1.45 * width) * scale_x + 1, 0, w))
    top = int(np.clip((y - 0.45 * height) * scale_y, 0, h))
    bottom = int(np.clip((y + 1.45 * height) * scale_y + 1, 0, h))
    return left, top, right, bottom


def _isolate_foreground(image: np.ndarray, box: FaceBox, scale_x: float, scale_y: float) -> None:
    """Hide unrelated faces while retaining the landmarker camera's full field coordinates."""
    h, w = image.shape[:2]
    left, top, right, bottom = _foreground_bounds(box, w, h, scale_x, scale_y)
    image[:top] = 127
    image[bottom:] = 127
    image[top:bottom, :left] = 127
    image[top:bottom, right:] = 127


def _foreground_rgb_720p(frame: np.ndarray, box: FaceBox) -> np.ndarray:
    """Resize only the exact area-filter footprint visible to the tracker."""
    # 1280x720 -> 480x270 maps eight camera samples to three detector
    # samples. Round outward in whole groups to preserve the sampling phase.
    src, dst = 8, 3
    scale = dst / src
    left, top, right, bottom = _foreground_bounds(box, 480, 270, scale, scale)
    rgb = np.full((270, 480, 3), 127, np.uint8)
    if left >= right or top >= bottom:
        return rgb
    x0, y0 = left // dst, top // dst
    x1, y1 = (right + dst - 1) // dst, (bottom + dst - 1) // dst
    small = cv2.resize(
        frame[y0 * src:y1 * src, x0 * src:x1 * src],
        ((x1 - x0) * dst, (y1 - y0) * dst),
        interpolation=cv2.INTER_AREA,
    )
    visible = small[top - y0 * dst:bottom - y0 * dst, left - x0 * dst:right - x0 * dst]
    cv2.cvtColor(visible, cv2.COLOR_BGR2RGB, dst=rgb[top:bottom, left:right])
    return rgb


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


def eye_opening(contour: np.ndarray) -> tuple[float, float]:
    """Eye width and lid separation with head roll removed."""
    axis = contour[8] - contour[0]
    width_sq = float(axis @ axis)
    if width_sq < 1.0:
        return 0.0, 0.0
    rise = contour[4] - contour[12]
    return float(np.sqrt(width_sq)), abs(float(axis[0] * rise[1] - axis[1] * rise[0])) / width_sq


def visible_iris(mesh: np.ndarray, eye_index: int, eye: np.ndarray) -> np.ndarray | None:
    index = IRIS_CENTERS[eye_index]
    if index >= len(mesh) or not np.isfinite(eye).all() or eye_opening(eye)[1] <= EYE_CLOSED_RATIO:
        return None
    center = mesh[index]
    if (
        np.isfinite(center).all()
        and cv2.pointPolygonTest(eye.astype(np.float32, copy=False), tuple(map(float, center)), False) >= 0
    ):
        return center
    return None


def expression_control_pairs(
    source: np.ndarray, target: np.ndarray, *, limit: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Add eyelid, brow and visible iris constraints without trusting missing points."""
    src_parts, dst_parts = [], []
    for side, contour in enumerate(EYE_CONTOURS):
        src_eye, dst_eye = np.take(source, contour, axis=0), np.take(target, contour, axis=0)
        src_width, _ = eye_opening(src_eye)
        dst_width, _ = eye_opening(dst_eye)
        if min(src_width, dst_width) < 6.0:
            continue
        indices = EYE_DETAIL_POINTS[side]
        src, dst = np.take(source, indices, axis=0), np.take(target, indices, axis=0)
        valid = (
            (np.linalg.norm(src - (src_eye[0] + src_eye[8]) * 0.5, axis=1) <= src_width)
            & (np.linalg.norm(dst - (dst_eye[0] + dst_eye[8]) * 0.5, axis=1) <= dst_width)
            & (np.linalg.norm(src - dst, axis=1) <= limit)
        )
        src_parts.append(src[valid])
        dst_parts.append(dst[valid])
        src_iris = visible_iris(source, side, src_eye)
        dst_iris = visible_iris(target, side, dst_eye)
        if src_iris is not None and dst_iris is not None and np.linalg.norm(src_iris - dst_iris) <= limit:
            # Support a small disk so the warp moves the iris instead of stretching
            # a single highlighted pixel towards the new center.
            src_disk = _iris_support(src_eye, src_iris)
            dst_disk = _iris_support(dst_eye, dst_iris)
            visible = np.fromiter(
                (
                    cv2.pointPolygonTest(src_eye.astype(np.float32, copy=False), tuple(map(float, a)), True) > 0.75
                    and cv2.pointPolygonTest(dst_eye.astype(np.float32, copy=False), tuple(map(float, b)), True) > 0.75
                    for a, b in zip(src_disk, dst_disk, strict=True)
                ),
                dtype=bool,
                count=len(src_disk),
            )
            src_parts.append(np.vstack((src_iris, src_disk[visible])))
            dst_parts.append(np.vstack((dst_iris, dst_disk[visible])))
    if not src_parts:
        return source[:0], target[:0]
    return np.vstack(src_parts), np.vstack(dst_parts)


def _iris_support(eye: np.ndarray, center: np.ndarray) -> np.ndarray:
    axis = eye[8] - eye[0]
    tangential = axis * 0.10
    normal = np.array((-axis[1], axis[0]), dtype=np.float32) * 0.07
    return center + np.stack((tangential, -tangential, normal, -normal))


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

    def __init__(
        self, *, still: bool = False, track_view: bool = False, input_config: MeshInputConfig | None = None,
    ) -> None:
        import mediapipe as mp

        if cached_sha256_file(FACE_MESH_PATH) != FACE_MESH_SHA256:
            raise ValueError("MediaPipe Face Landmarker model checksum mismatch")
        vision = mp.tasks.vision
        self._mp = mp
        self._still = still
        self._track_view = track_view
        if input_config is None:
            # Track view (live) mặc định tối ưu cửa sổ foreground — pixel-identical
            # với resize toàn khung nhưng bỏ resize/cvtColor ngoài vùng mặt.
            default_window = "1" if track_view else "0"
            input_config = MeshInputConfig(
                foreground_window=os.environ.get(
                    "IMAGEGUARD_LIVE_MESH_WINDOW", default_window
                ) == "1",
            )
        self._input_config = input_config
        self.view_direction: FaceViewDirection | None = None
        self.depth: np.ndarray | None = None
        # Native creation deadlocks when two threads construct landmarkers
        # concurrently (observed: LiveFaceDetector stuck in create_from_options
        # while the neural worker built its refinement tracker). Serialize it
        # process-wide; construction is one-shot so the cost is negligible.
        with _LANDMARKER_CREATE_LOCK:
            self._engine = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(FACE_MESH_PATH)),
                    running_mode=vision.RunningMode.IMAGE if still else vision.RunningMode.VIDEO,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_face_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                    output_facial_transformation_matrixes=track_view,
                )
            )
        self._last_ms = -1

    def detect(
        self, frame: np.ndarray, *, foreground: FaceBox | None = None,
    ) -> tuple[FaceDetection, np.ndarray] | None:
        self.view_direction = None
        self.depth = None
        height, width = frame.shape[:2]
        if (
            not self._still and foreground is not None and self._input_config.foreground_window
            and frame.shape == (720, 1280, 3) and frame.dtype == np.uint8
        ):
            rgb = _foreground_rgb_720p(frame, foreground)
        else:
            scale = min(1.0, 480.0 / max(height, width))
            small = (
                cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
                if scale < 1.0
                else frame
            )
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            if foreground is not None:
                _isolate_foreground(rgb, foreground, small.shape[1] / width, small.shape[0] / height)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._still:
            result = self._engine.detect(image)
        else:
            self._last_ms = max(self._last_ms + 1, time.monotonic_ns() // 1_000_000)
            result = self._engine.detect_for_video(image, self._last_ms)
        faces = result.face_landmarks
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
        if self._track_view and result.facial_transformation_matrixes:
            self.view_direction = _view_from_face_transform(result.facial_transformation_matrixes[0])
            # The landmark model expresses depth on the same relative scale as X.
            depth = np.array([point.z for point in faces[0]], dtype=np.float32) * width
            if np.isfinite(depth).all():
                self.depth = depth
        bbox = int(lo[0]), int(lo[1]), int(size[0]), int(size[1])
        return (bbox, 1.0, mesh_anchors(points)), points

    def close(self) -> None:
        self._engine.close()


def _view_from_face_transform(matrix: np.ndarray) -> FaceViewDirection | None:
    """Express the ray from the face center to the camera in face coordinates."""
    if matrix.shape != (4, 4):
        return None
    ray = -matrix[:3, 3]
    if ray[2] <= 0.0:
        return None
    x, y, z = (float(value) for value in matrix[:3, :3].T @ ray)
    length = float(np.linalg.norm((x, y, z)))
    if not np.isfinite(length) or length < 1e-6 or z <= 0.0:
        return None
    return x / length, y / length, z / length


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
    if inliers is None:
        return None
    src_detail, dst_detail = expression_control_pairs(
        generated_mesh, target_mesh, limit=0.24 * eye_span,
    )
    detail_error = np.linalg.norm(src_detail - dst_detail, axis=1).max(initial=0.0)
    if max(float(error[inliers].max()), detail_error) < 1.25:
        return None
    # Correct eyes, nose and mouth more strongly than baseline jaw shape.
    strength = np.array([0.8] * 12 + [0.9] * 12 + [0.38] * 8, dtype=np.float32)[:, None]
    desired = source + delta * strength
    offsets = _tps_crop_offsets(
        shape, np.vstack((source[inliers], src_detail)), np.vstack((desired[inliers], dst_detail)),
        grid_step=6, reg=7.5,
    )
    if offsets is None:
        return None
    height, width = shape
    return cv2.resize(cv2.merge(offsets), (width, height), interpolation=cv2.INTER_CUBIC)
