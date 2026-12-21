"""Optional MediaPipe tracking for live neural face-swap presets."""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from imageguard.core.paths import model_root
from imageguard.evaluation.face_3dmm import (
    FaceObservation3D,
    extract_pose_from_matrix,
    metric_vertices_from_pose,
)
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


def signed_eye_opening(contour: np.ndarray) -> tuple[float, float]:
    """Eye width and roll-independent gap, negative for crossed eyelids."""
    axis = contour[8] - contour[0]
    width_sq = float(axis @ axis)
    if width_sq < 1.0:
        return 0.0, 0.0
    rise = contour[4] - contour[12]
    return float(np.sqrt(width_sq)), float(axis[0] * rise[1] - axis[1] * rise[0]) / width_sq


def eye_opening(contour: np.ndarray) -> tuple[float, float]:
    """Eye width and lid separation with head roll removed."""
    width, gap = signed_eye_opening(contour)
    return width, abs(gap)


def _release_closing_lids(points: np.ndarray, delta: np.ndarray, ramp: np.ndarray) -> None:
    """Pass a narrowing aperture through the noise filter one eye at a time."""
    # Individually subpixel movements of opposing lids can add up to a
    # blink. Require three pairs to converge along the rolled eye normal,
    # so a rigid translation or jitter of one landmark cannot trigger it.
    for ids in EYE_CONTOURS:
        x, y = points[ids[8]] - points[ids[0]]
        width_sq = float(x * x + y * y)
        if width_sq < 64:
            continue
        a, b = points[ids[4]] - points[ids[12]]
        gap = float(x * b - y * a)
        if not 0 <= gap < (EYE_CLOSED_RATIO + 0.08) * width_sq:
            continue
        # In projected units the minimum is 0.35 px or 1.5% of eye width.
        threshold = max(0.35 * math.sqrt(width_sq), 0.015 * width_sq)
        for i in (4, 3, 5):
            dx, dy = delta[ids[i]] - delta[ids[-i]]
            if y * dx - x * dy <= threshold:
                break
        else:
            ramp[[ids[i] for i in (3, 4, 5, 11, 12, 13)]] = 1.0


def iris_inside_lids(mesh: np.ndarray, eye_index: int, eye: np.ndarray) -> np.ndarray | None:
    """Check containment only. Callers decide which apertures are usable."""
    index = IRIS_CENTERS[eye_index]
    if index >= len(mesh) or not np.isfinite(eye).all():
        return None
    center = mesh[index]
    if (
        np.isfinite(center).all()
        and cv2.pointPolygonTest(eye.astype(np.float32, copy=False), tuple(map(float, center)), False) >= 0
    ):
        return center
    return None


def visible_iris(mesh: np.ndarray, eye_index: int, eye: np.ndarray) -> np.ndarray | None:
    center = iris_inside_lids(mesh, eye_index, eye)
    if center is None or eye_opening(eye)[1] <= EYE_CLOSED_RATIO:
        return None
    return center


def lid_spline_controls(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Bound opposing TPS displacements as either eye closes or reopens.

    Almost coincident lid controls demanding opposite motions can invert
    the map far beyond the aperture. Keep the translation of each pair
    and limit its differential to a quarter of the narrower gap. The
    actual contours and iris visibility still come from the observations.
    """
    result = source
    for ids in EYE_CONTOURS:
        src = np.take(source, ids, axis=0)
        dst = np.take(target, ids, axis=0)
        sw, so = eye_opening(src)
        tw, to = eye_opening(dst)
        gap = min(so, to)
        if min(sw, tw) < 5 or gap >= EYE_CLOSED_RATIO + 0.08:
            continue
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            continue
        t = min(1.0, (EYE_CLOSED_RATIO + 0.08 - gap) / 0.08)
        weight = t * t * (3.0 - 2.0 * t)
        if result is source:
            result = source.copy()
        for i, j in ((3, 13), (4, 12), (5, 11)):
            a, b = src[i] - src[j], dst[i] - dst[j]
            difference = a - b
            limit = 0.25 * min(math.hypot(*a), math.hypot(*b))
            distance = math.hypot(*difference)
            if distance > limit:
                correction = difference * (0.5 * weight * (1.0 - limit / distance))
                result[ids[i]] -= correction
                result[ids[j]] += correction
    return result


def expression_control_pairs(
    source: np.ndarray, target: np.ndarray, *, limit: float, controls: np.ndarray | None = None,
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
        if controls is not None and controls is not source:
            # The first four detail controls are two lower and two upper
            # lid points in reverse order. Never let a rejected partner
            # modify a good point or pull it outside the original bounds.
            corrected = np.take(controls, indices[:4], axis=0)
            inside = (
                (np.linalg.norm(corrected - (src_eye[0] + src_eye[8]) * 0.5, axis=1) <= src_width)
                & (np.linalg.norm(corrected - dst[:4], axis=1) <= limit)
                & valid[:4]
            )
            pair = inside & inside[::-1]
            np.copyto(src[:4], corrected, where=pair[:, None])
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
        # Metric 6-DoF pose / 3DMM-compatible observation (MediaPipe matrix path).
        self.transform_matrix: np.ndarray | None = None
        self.pose_matrix: np.ndarray | None = None
        self.rotation: np.ndarray | None = None
        self.translation: np.ndarray | None = None
        self.euler_angles: tuple[float, float, float] | None = None
        self.euler_deg: tuple[float, float, float] | None = None
        self.pitch: float | None = None
        self.yaw: float | None = None
        self.roll: float | None = None
        self.metric_vertices: np.ndarray | None = None
        self.vertices_3d: np.ndarray | None = None
        self.observation_3d: FaceObservation3D | None = None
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
        self._live_points: np.ndarray | None = None
        self._live_size: tuple[int, int] | None = None

    def _steady_mesh(self, points: np.ndarray, elapsed_ms: int, size: tuple[int, int]) -> np.ndarray:
        """Damp subpixel detector noise before deriving both crop and paste anchors."""
        previous = self._live_points
        if (
            previous is not None and previous.shape == points.shape
            and self._live_size == size and 0 < elapsed_ms <= 180
        ):
            # A fixed amount of smoothing would make the eyes and mouth trail
            # a turn. Release the whole mesh on head movement, or individual
            # vertices immediately on a blink, gaze change or lip movement.
            span = float(np.linalg.norm(points[263] - points[33]))
            radius = min(1.6, max(0.55, span * 0.009))
            delta = points - previous
            rigid = delta[[33, 133, 362, 263, 1, 6]]
            # Fade the history for all vertices together on a pan so one
            # brow cannot lag behind its eye corner. A single noisy anchor
            # can still release independently without moving both brows.
            pan = np.median(rigid, axis=0)
            travel = float(np.linalg.norm(pan))
            if travel < 1.2 * radius:
                # Roll and zoom move opposite sides in opposite directions.
                # Confirm the eye-span change against both temples so a single
                # noisy corner cannot release the entire face.
                across = rigid[3] - rigid[0]
                wide = delta[454] - delta[234]
                separation = float(across @ across)
                if separation > (0.8 * radius) ** 2:
                    # Discount motion perpendicular to the change at the eyes.
                    cross = abs(float(across[0] * wide[1] - across[1] * wide[0]))
                    # Both corners must move away from the common pan in
                    # opposite directions. One eye and cheek can jump together
                    # under an occluding hand while the other side stays put.
                    left = float(across @ (pan - rigid[0]))
                    right = float(across @ (rigid[3] - pan))
                    support = min(left, right, 0.5 * (float(across @ wide) - cross))
                    travel = max(travel, support / math.sqrt(separation))
            if travel < 1.2 * radius and np.count_nonzero(
                np.max(np.abs(rigid), axis=1) >= 2.0 * radius
            ) < 2:
                distance = cv2.magnitude(delta[:, 0], delta[:, 1])
                # Let retained distance fall linearly from radius to zero.
                # A linear gain gave d*(2-d/r) with slope near -2 at
                # release, alternating long and short steps on a steady pan.
                ramp = np.clip(2.0 - 2.0 * radius / np.maximum(distance, radius), 0.0, 1.0)
                _release_closing_lids(points, delta, ramp)
                history = min(0.87, 0.8 ** (elapsed_ms / 50.0))
                # Full damping below 0.4r. Above it the common lag falls
                # as (1.2r - travel)/2 and reaches zero at 1.2r.
                if travel > 0.4 * radius:
                    history *= (1.2 * radius - travel) / (2.0 * travel)
                points = points - delta * (history * (1.0 - ramp))
        self._live_points = points.copy()
        self._live_size = size
        return points

    def detect(
        self, frame: np.ndarray, *, foreground: FaceBox | None = None,
        timestamp_ms: int | None = None,
    ) -> tuple[FaceDetection, np.ndarray] | None:
        self.view_direction = None
        self.depth = None
        self.transform_matrix = None
        self.pose_matrix = None
        self.rotation = None
        self.translation = None
        self.euler_angles = None
        self.euler_deg = None
        self.pitch = None
        self.yaw = None
        self.roll = None
        self.metric_vertices = None
        self.vertices_3d = None
        self.observation_3d = None
        height, width = frame.shape[:2]
        last_ms = self._last_ms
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
            # Filtering depends on the capture clock. Inference completion
            # intervals also include scheduling jitter and offline decode time.
            capture_ms = time.monotonic_ns() // 1_000_000 if timestamp_ms is None else int(timestamp_ms)
            self._last_ms = max(self._last_ms + 1, capture_ms)
            result = self._engine.detect_for_video(image, self._last_ms)
        faces = result.face_landmarks
        if not faces or len(faces[0]) < 468:
            self._live_points = None
            return None
        points = np.array([(point.x * width, point.y * height) for point in faces[0]], np.float32)
        if not np.isfinite(points).all():
            self._live_points = None
            return None
        if self._track_view and not self._still:
            points = self._steady_mesh(points, self._last_ms - last_ms, (height, width))
        lo = np.maximum(np.floor(points.min(axis=0)), 0).astype(int)
        hi = np.minimum(np.ceil(points.max(axis=0)), (width, height)).astype(int)
        size = hi - lo
        if size.min() < 24:
            self._live_points = None
            return None
        matrices = getattr(result, "facial_transformation_matrixes", None)
        if self._track_view and matrices:
            self.view_direction = _view_from_face_transform(matrices[0])
            # The landmark model expresses depth on the same relative scale as X.
            depth = np.array([point.z for point in faces[0]], dtype=np.float32) * width
            if np.isfinite(depth).all():
                self.depth = depth
        if matrices:
            self._update_metric_pose(faces[0], points, matrices[0], (height, width))
        bbox = int(lo[0]), int(lo[1]), int(size[0]), int(size[1])
        return (bbox, 1.0, mesh_anchors(points)), points

    def _update_metric_pose(
        self,
        landmarks: list,
        points: np.ndarray,
        matrix: np.ndarray,
        image_size: tuple[int, int],
    ) -> None:
        """Expose SO(3) pose, Euler degrees and metric 3D vertices from MediaPipe."""
        try:
            pose = extract_pose_from_matrix(matrix)
        except (TypeError, ValueError):
            pose = None
        if pose is None:
            return
        rotation, translation, pitch, yaw, roll = pose
        matrix_arr = np.asarray(matrix, dtype=np.float64).copy()
        self.transform_matrix = matrix_arr
        self.pose_matrix = matrix_arr.copy()
        self.rotation = rotation
        self.translation = translation
        self.euler_angles = (pitch, yaw, roll)
        self.euler_deg = self.euler_angles
        self.pitch, self.yaw, self.roll = pitch, yaw, roll
        relative_z = np.array([point.z for point in landmarks], dtype=np.float64)
        vertices = metric_vertices_from_pose(points, relative_z, matrix_arr, image_size)
        if vertices is not None:
            self.metric_vertices = vertices
            self.vertices_3d = vertices
        self.observation_3d = _build_observation_3d(
            points,
            vertices,
            matrix_arr,
            self.euler_angles,
            rotation,
            translation,
        )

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


def _build_observation_3d(
    points: np.ndarray,
    vertices: np.ndarray | None,
    matrix: np.ndarray,
    euler: tuple[float, float, float],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> FaceObservation3D:
    """Assemble a FaceObservation3D from MediaPipe landmarks and metric pose."""
    pitch, yaw, roll = euler
    anchors = None
    if vertices is not None and len(vertices) >= 468:
        anchors = np.vstack(
            (
                vertices[[33, 133]].mean(axis=0),
                vertices[[362, 263]].mean(axis=0),
                vertices[[1, 61, 291]],
            )
        ).astype(np.float64)
    ear_left = ear_right = mar = 0.0
    max_eye_index = max(max(contour) for contour in EYE_CONTOURS)
    if len(points) > max_eye_index:
        ear_left = float(eye_opening(np.take(points, EYE_CONTOURS[0], axis=0))[1])
        ear_right = float(eye_opening(np.take(points, EYE_CONTOURS[1], axis=0))[1])
    if len(points) > max(INNER_LIP_CONTOUR):
        _, mar = lip_opening(np.take(points, INNER_LIP_CONTOUR, axis=0))
        mar = float(mar)
    iris = None
    gaze = None
    if len(points) > max(IRIS_CENTERS):
        candidate = np.asarray(points, dtype=np.float64)[list(IRIS_CENTERS)]
        if np.isfinite(candidate).all():
            iris = candidate.copy()
            anchors_2d = mesh_anchors(points).astype(np.float64)
            eye_widths = np.array(
                [
                    eye_opening(np.take(points, EYE_CONTOURS[0], axis=0))[0],
                    eye_opening(np.take(points, EYE_CONTOURS[1], axis=0))[0],
                ],
                dtype=np.float64,
            )
            if np.isfinite(eye_widths).all() and (eye_widths > 1e-3).all():
                gaze = (iris - anchors_2d[:2]) / eye_widths[:, None]
    return FaceObservation3D(
        rotation=rotation,
        translation=translation,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        vertices=vertices,
        normals=None,
        anchors=anchors,
        ear_left=ear_left,
        ear_right=ear_right,
        mar=mar,
        gaze=gaze,
        iris=iris,
        confidence=1.0,
        source="mediapipe_face_mesh",
        matrix=matrix.copy(),
        landmarks_2d=np.asarray(points, dtype=np.float64).copy(),
        expression=np.array((ear_left, ear_right, mar), dtype=np.float64),
    )


def generated_face_offsets_status(
    shape: tuple[int, int], generated_mesh: np.ndarray, target_mesh: np.ndarray
) -> tuple[np.ndarray | None, str]:
    """Return ``(offsets, reason)`` while preserving the public ``None`` contract.

    ``reason == "aligned"`` means the generated mesh already matches the target
    within the 1.25 px tolerance: no warp field is needed, and the caller can
    safely use a zero displacement field to keep the fast same-frame path.
    ``"ok"`` carries a non-zero TPS field; any other reason is a rejected fit.
    """
    from imageguard.evaluation.neural_swap import _expand_tps_offsets, _tps_crop_offsets

    if any(points.shape not in ((468, 2), (478, 2)) for points in (generated_mesh, target_mesh)):
        return None, "invalid_shape"
    target = np.take(target_mesh, MESH_CONTROL_POINTS, axis=0)
    source = np.take(generated_mesh, MESH_CONTROL_POINTS, axis=0)
    if not (np.isfinite(source).all() and np.isfinite(target).all()):
        return None, "nonfinite"
    anchors = mesh_anchors(target_mesh)
    eye_span = float(np.linalg.norm(anchors[0] - anchors[1]))
    delta = target - source
    error = np.linalg.norm(delta, axis=1)
    if eye_span < 20.0 or float(np.median(error)) > 0.20 * eye_span:
        return None, "eye_span_or_delta"
    inliers = mesh_fit_inliers(error, 0.32 * eye_span, allow_perimeter_change=True)
    if inliers is None:
        return None, "no_inliers"
    controls = lid_spline_controls(generated_mesh, target_mesh)
    src_detail, dst_detail = expression_control_pairs(
        generated_mesh, target_mesh, limit=0.24 * eye_span, controls=controls,
    )
    detail_error = np.linalg.norm(src_detail - dst_detail, axis=1).max(initial=0.0)
    if max(float(error[inliers].max()), detail_error) < 1.25:
        return None, "aligned"
    # Correct eyes, nose and mouth more strongly than baseline jaw shape.
    strength = np.array([0.8] * 12 + [0.9] * 12 + [0.38] * 8, dtype=np.float32)[:, None]
    if controls is not generated_mesh:
        source = np.take(controls, MESH_CONTROL_POINTS, axis=0)
        delta = target - source
    desired = source + delta * strength
    offsets = _tps_crop_offsets(
        shape, np.vstack((source[inliers], src_detail)), np.vstack((desired[inliers], dst_detail)),
        grid_step=6, reg=7.5,
    )
    if offsets is None:
        return None, "no_tps"
    return _expand_tps_offsets(offsets, shape, cv2.INTER_CUBIC), "ok"


def generated_face_offsets(
    shape: tuple[int, int], generated_mesh: np.ndarray, target_mesh: np.ndarray
) -> np.ndarray | None:
    """Inverse displacement from the camera-aligned crop to the generated crop."""
    offsets, _reason = generated_face_offsets_status(shape, generated_mesh, target_mesh)
    return offsets
