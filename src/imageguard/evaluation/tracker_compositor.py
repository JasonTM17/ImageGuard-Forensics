"""Face tracker-compositor cho camera live (03/12) — che độ trễ của swap.

Vấn đề đo được: ``RealtimeFaceSwapper`` mất ~0,5 s mỗi lần, trong khi camera
cho khung mỗi ~33–70 ms. Cách hiển thị cũ đặt **nguyên khung ảnh đã swap** lên
màn hình cho tới khi lần swap kế tiếp xong, nên nền cũng đứng yên ~0,5 s rồi
nhảy — cảm giác "giật" và "nhấp nháy" giữa mặt thật và mặt giả.

Lớp này tách hai nhịp:

* **Nền**: MỌI khung camera mới hiển thị ngay (full fps của camera).
* **Mặt**: crop mặt từ lần swap gần nhất được warp theo 5 mốc **hiện tại** rồi
  dán lên khung mới. Khi đầu quay nhẹ, mặt vẫn bám đúng vị trí giữa hai lần
  swap. Khi mốc nhảy quá ``max_jump`` (quay nhanh/mất mặt) thì không dán để
  tránh kéo mặt sai chỗ — chờ lần swap kế tiếp.

Luồng nhanh còn dùng DIS optical flow trên crop xám 128 px để bám chuyển
động cục bộ ở mắt, miệng và viền mặt giữa hai lần sinh. Vùng khó theo dõi
giữ phép căn chỉnh 5 mốc. Cả hai bước dùng OpenCV, không suy luận thêm.
"""

from __future__ import annotations

import functools
import math
import os
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    BROW_CONTOURS,
    CHEEK_CONTOURS,
    EYE_CLOSED_RATIO,
    EYE_CONTOURS,
    FACE_OVAL_CONTOUR,
    INNER_LIP_CONTOUR,
    IRIS_CENTERS,
    MESH_CONTROL_POINTS,
    NOSE_CONTOUR,
    OUTER_LIP_CONTOUR,
    TEXTURE_ANCHORS,
    FaceViewDirection,
    expression_control_pairs,
    eye_opening,
    lid_spline_controls,
    lip_opening,
    mesh_anchors,
    mesh_fit_inliers,
)
from imageguard.evaluation.face_surface import FaceSurfaceReference
from imageguard.evaluation.live_eye_texture import (
    BrowHistory,
    align_reopening_eyes,
    align_visible_irises,
    recover_eye_texture,
    stabilize_brows,
    sync_closed_lids,
)
from imageguard.evaluation.live_eyewear import (
    EyewearConfig,
    LensMatch,
    LensWorker,
    _apply_layers,
    current_light_rims,
    current_rims,
    profile_lens_plane,
    recheck_lenses,
    recover_blurred_rims,
    recover_profile_rims,
)
from imageguard.evaluation.live_smile import enamel_weight, model_smile
from imageguard.evaluation.neural_swap import (
    OneEuroLandmarkFilter,
    _expand_tps_offsets,
    _tps_crop_offsets,
    _warp_crop_roi_bounds,
    umeyama_similarity,
)

if TYPE_CHECKING:
    from imageguard.evaluation.face_renderer_3d import BlendWorkspace

LIVE_MOTION_SIZE = 128
_RIGID_FACE_POINTS = (33, 133, 362, 263, 6, 1)
# Unit normals fitted to the two cheek regions in MediaPipe's canonical face.
_CHEEK_NORMALS = np.array(
    ((-0.61024, -0.02053, 0.79195), (0.61024, -0.02053, 0.79195)), dtype=np.float32,
)
_PROFILE_CHEEKS = (
    (234, 93, 132, 58, 172, 147, 187, 206, 36, 101, 50, 123),
    (454, 323, 361, 288, 397, 376, 411, 426, 266, 330, 280, 352),
)
_CHEEK_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))


def live_motion_reference(aligned_bgr: np.ndarray) -> np.ndarray:
    """Keep a small grayscale view of the camera crop used for inference."""
    small = cv2.resize(
        aligned_bgr, (LIVE_MOTION_SIZE, LIVE_MOTION_SIZE), interpolation=cv2.INTER_AREA
    )
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def _affine_crop_maps(
    crop_to_roi: np.ndarray, size: tuple[int, int], offset: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    matrix = cv2.invertAffineTransform(crop_to_roi).astype(np.float32)
    left, top = offset
    width, height = size
    rows = np.arange(top, top + height, dtype=np.float32)[:, None]
    cols = np.arange(left, left + width, dtype=np.float32)
    return (
        matrix[0, 0] * cols + matrix[0, 1] * rows + matrix[0, 2],
        matrix[1, 0] * cols + matrix[1, 1] * rows + matrix[1, 2],
    )


def live_closeup_render_enabled(*, coherent_3d_mode: bool = False) -> bool:
    raw = os.environ.get("IMAGEGUARD_LIVE_CLOSEUP_RENDER")
    if raw is not None:
        return raw.strip() == "1"
    return not coherent_3d_mode


def live_blink_detail_enabled() -> bool:
    return os.environ.get("IMAGEGUARD_LIVE_BLINK_DETAIL", "1") == "1"


def view_delta_deg(
    source: FaceViewDirection | None, current: FaceViewDirection | None
) -> float | None:
    """Góc lệch (độ) giữa hướng nhìn của khung nguồn texture và khung hiện tại.

    ``FaceViewDirection`` là vector đơn vị tia từ tâm mặt tới camera trong hệ
    toạ độ mặt, nên góc giữa hai vector chính là độ thay đổi góc nhìn đầu.
    Trả ``None`` khi thiếu một phía hoặc vector không hợp lệ — caller coi như
    không đủ dữ kiện để gate (không suy diễn).
    """
    if source is None or current is None:
        return None
    a = np.asarray(source, dtype=np.float64).reshape(-1)
    b = np.asarray(current, dtype=np.float64).reshape(-1)
    if a.shape != (3,) or b.shape != (3,):
        return None
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-6 or norm_b < 1e-6:
        return None
    cosine = float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0))
    return float(math.degrees(math.acos(cosine)))


@dataclass(frozen=True, slots=True)
class PoseDeltaGate:
    """Từ chối warp texture qua độ lệch góc nhìn mà bản đồ motion không còn trung thực.

    Bằng chứng đo trên webcam thật (data/live_benchmark/model-dispatch/
    capture-clock/stream-replay/parts/yaw14, 12/2026): mặt đang hiển thị được
    generator tạo từ khung cũ 4–12 khung, lệch góc nhìn 13,3–35,2° so với khung
    hiện tại; warp qua khoảng lệch đó gập lưới vùng mày/má (892 ô đảo chiều
    quanh mày) — "mày bị kéo, má méo, mắt lệch".

    QUAN TRỌNG — vì sao mặc định TẮT: machinery hiện hữu được thiết kế và đã
    kiểm chứng để xử lý đổi góc nhìn (``_surface_motion`` graded 5–15° + depth
    field; test ``test_profile_texture_keeps_the_cheek_revealed_by_a_new_view``
    verify paste qua lệch ~55°). Folding ở yaw14 là khiếm khuyết CỤC BỘ trong
    các cấu hình hình học đó, không phải mọi delta lớn đều sai — nên gate
    blanket bật mặc định sẽ phá hành vi đã verify. Gate này là biện pháp
    giảm nhẹ OPT-IN, trạng thái UNVERIFIED trên phần cứng thật: chỉ bật để
    A/B trên webcam thật, so sánh với hành vi cũ.

    Fail-closed đúng policy plan 261210 khi được bật: vượt ngưỡng → held thay
    vì warp méo; inference latest-wins đang chạy sẵn nên hold chỉ tới khi
    texture mới về.

    Tuning lúc chạy (không cần sửa code):
    - ``IMAGEGUARD_LIVE_POSE_DELTA=1`` bật gate (mặc định 0 = tắt, hành vi cũ).
    - ``IMAGEGUARD_LIVE_POSE_DELTA_DEG=<độ>`` đổi ngưỡng (mặc định 15 khi bật);
      hạ thấp → ít méo hơn nhưng giữ khung thường hơn khi quay nhanh.
    """

    enabled: bool = False
    max_delta_deg: float = 15.0

    @classmethod
    def from_env(cls) -> PoseDeltaGate:
        raw = os.getenv("IMAGEGUARD_LIVE_POSE_DELTA", "0").strip().lower()
        enabled = raw in {"1", "on", "true", "yes"}
        try:
            max_delta = float(os.getenv("IMAGEGUARD_LIVE_POSE_DELTA_DEG", "15"))
        except ValueError:
            max_delta = 15.0
        if not math.isfinite(max_delta) or max_delta <= 0.0:
            enabled = False
            max_delta = 15.0
        return cls(enabled=enabled, max_delta_deg=max_delta)


def _camera_region(
    frame: np.ndarray, x: int, y: int, width: int, height: int, scale: float,
) -> np.ndarray:
    """Match a crop of the 3/4 working grid without resampling the background."""
    if scale == 1.0:
        return frame[y:y + height, x:x + width]
    if scale != 0.75:
        raise ValueError("unsupported live render scale")
    # Align to 8 source pixels (6 output pixels). Even offsets preserve
    # resize rounding at odd-sized camera borders, including ties to even.
    left, top = x // 6 * 8, y // 6 * 8
    right, bottom = (x + width + 2) // 3 * 4, (y + height + 2) // 3 * 4
    patch = cv2.resize(
        frame[top:bottom, left:right], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA,
    )
    dx, dy = x % 6, y % 6
    return patch[dy:dy + height, dx:dx + width]


def _expand_face_layer(
    face: np.ndarray, alpha: np.ndarray, x: int, y: int, scale: float, frame_shape: tuple[int, int],
    render_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[slice, slice]]:
    """Sample the face layer on the native camera grid before blending pixels."""
    height, width = alpha.shape
    h, w = frame_shape
    left, top = max(0, int(x / scale) - 2), max(0, int(y / scale) - 2)
    right = min(w, int(np.ceil((x + width) / scale)) + 2)
    bottom = min(h, int(np.ceil((y + height) / scale)) + 2)
    native_to_layer = np.float32(((scale, 0, (left + 0.5) * scale - 0.5 - x),
                                 (0, scale, (top + 0.5) * scale - 0.5 - y)))
    size = right - left, bottom - top
    if scale == 0.75:
        # Three samples on the working grid span four camera pixels. Pad
        # through aligned blocks so separable cubic resize hits exactly the
        # old affine sample centres, including a two-pixel border on each side.
        px, py = 3 + x % 3, 3 + y % 3
        padded = cv2.copyMakeBorder(
            face, py, 3 + (-(height + py)) % 3, px, 3 + (-(width + px)) % 3, cv2.BORDER_REPLICATE,
        )
        expanded = cv2.resize(
            padded, (padded.shape[1] // 3 * 4, padded.shape[0] // 3 * 4), interpolation=cv2.INTER_CUBIC,
        )
        dx, dy = left - (x - px) // 3 * 4, top - (y - py) // 3 * 4
        face = expanded[dy:dy + size[1], dx:dx + size[0]]
    else:
        face = cv2.warpAffine(
            face, native_to_layer, size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    # Replicate coverage at camera boundaries; outside an interior layer,
    # zero remains the correct alpha. The extra sample covers resize rounding.
    edge_left = int(x == 0)
    edge_right = int(x + width == render_shape[1])
    edge_top = int(y == 0)
    edge_bottom = int(y + height == render_shape[0])
    if edge_left or edge_right or edge_top or edge_bottom:
        alpha = cv2.copyMakeBorder(alpha, edge_top, edge_bottom, edge_left, edge_right, cv2.BORDER_REPLICATE)
        native_to_layer[:, 2] += (edge_left, edge_top)
    alpha = cv2.warpAffine(
        alpha,
        native_to_layer,
        size,
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )
    return face, alpha, (slice(top, bottom), slice(left, right))


def _feather_mask(mask: np.ndarray, sigma: float, *, large_mesh_crop: bool) -> np.ndarray:
    height, width = mask.shape
    if large_mesh_crop and sigma >= 3.0 and min(width, height) >= 128:
        size = ((width + 1) // 2, (height + 1) // 2)
        reduced = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
        feathered = cv2.GaussianBlur(
            reduced, (0, 0), sigmaX=sigma * size[0] / width, sigmaY=sigma * size[1] / height
        )
        return cv2.resize(feathered, (width, height), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(mask, (0, 0), sigma)


def _keep_visible_mouth(
    alpha: np.ndarray,
    mesh: np.ndarray,
    left: int,
    top: int,
    eye_span: float,
    generated_opening: float | None = None,
    alignment_strength: float = 0.0,
    *,
    pixel_scale: float = 1.0,
) -> None:
    """Keep the live mouth where the generated expression would leave a double edge."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return
    contour = np.take(mesh, INNER_LIP_CONTOUR, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(contour).all():
        return
    lip_width, opening = lip_opening(contour)
    if not max(10.0 * pixel_scale, 0.20 * eye_span) <= lip_width <= 1.3 * eye_span or opening > 1.0:
        return
    center = (contour[0] + contour[10]) * 0.5
    if float(np.linalg.norm(contour - center, axis=1).max()) > 0.80 * lip_width:
        return

    # Once the jaw opens wide, keep the visible lip and cavity contours together.
    # Reprojecting an old, flatter texture cannot reproduce the material revealed.
    opening_strength = min(1.0, max(0.0, (opening - 0.10) / 0.06))
    strength = max(alignment_strength, opening_strength)
    margin = round(0.08 * lip_width * alignment_strength)
    if generated_opening is not None and 0.0 <= generated_opening <= 1.0:
        difference = opening - generated_opening
        strength = max(strength, min(1.0, max(0.0, (abs(difference) - 0.07) / 0.10)))
        # When the generated mouth lags a closure, cover its residual edge.
        margin = max(margin, round(min(0.10, max(0.0, -difference) / 4) * lip_width))
    if strength > 0.0:
        outer = np.take(mesh, OUTER_LIP_CONTOUR, axis=0).astype(np.float32, copy=False)
        if np.isfinite(outer).all():
            outer_width, _ = lip_opening(outer)
            if lip_width <= outer_width <= 1.6 * lip_width:
                # Start the transition outside the lip outline. Feathering
                # through it would mix the old lip edge back into the opening.
                feather = max(3, min(8, round(0.09 * outer_width)))
                _preserve_camera_region(
                    alpha, outer, left, top, strength, margin=margin, feather=feather,
                )

    gap = opening * lip_width / pixel_scale
    if gap >= max(3.0, 0.07 * lip_width / pixel_scale):
        # Preserve visible teeth and the aperture edge during small syllables too.
        # The matte stops at the inner contour so the generated lips remain outside it.
        strength = min(1.0, (gap - 2.0) / 2.0)
        _preserve_camera_region(alpha, contour, left, top, strength, margin=0)


def _preserve_camera_region(
    alpha: np.ndarray,
    contour: np.ndarray,
    left: int,
    top: int,
    strength: float,
    *,
    margin: int,
    feather: int = 0,
) -> None:
    contour -= (left, top)
    x, y, width, height = cv2.boundingRect(contour)
    pad = max(0, margin) + feather + 1
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(alpha.shape[1], x + width + pad), min(alpha.shape[0], y + height + pad)
    if min(x1 - x0, y1 - y0) < 3:
        return
    local = np.round((contour - (x0, y0)) * 16.0).astype(np.int32)
    interior = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(interior, [local], 255, lineType=cv2.LINE_AA, shift=4)
    if margin < 0:
        interior = cv2.erode(interior, np.ones((3, 3), np.uint8))
    elif margin > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
        interior = cv2.dilate(interior, kernel)
    if feather:
        outside = cv2.compare(interior, 128, cv2.CMP_LT)
        distance = cv2.distanceTransform(outside, cv2.DIST_L2, cv2.DIST_MASK_3)
        ramp = np.clip(distance / feather, 0.0, 1.0)
        preserve = 1.0 - ramp * ramp * (3.0 - 2.0 * ramp)
    else:
        preserve = cv2.GaussianBlur(interior, (3, 3), 0.65).astype(np.float32) / 255.0
    alpha[y0:y1, x0:x1] *= 1.0 - preserve * strength


def _texture_alignment_strengths(
    mesh: np.ndarray,
    patch: _Patched,
    crop_to_roi: np.ndarray,
    motion_maps: tuple[np.ndarray, np.ndarray] | None,
    roi_shape: tuple[int, int],
    left: int,
    top: int,
) -> tuple[float, float]:
    """Return camera contribution at the nose and lips from actual texture error."""
    generated = patch.generated_anchors
    if generated is None or mesh.shape not in ((468, 2), (478, 2)):
        return 0.0, 0.0
    points = np.take(mesh, TEXTURE_ANCHORS, axis=0).astype(np.float32, copy=False)
    points -= (left, top)
    sample = _sample_generated_points(points, patch, crop_to_roi, motion_maps, roi_shape)
    if sample is None:
        return 0.0, 0.0
    eye_span = float(np.linalg.norm(patch.pts[1] - patch.pts[0]))
    if eye_span < 12.0:
        return 0.0, 0.0
    error = np.linalg.norm(sample - generated, axis=1) / eye_span
    nose_gap = float((error[0] + error[1:3].mean()) * 0.5)
    lip_gap = float(max(error[3:5].mean(), error[5:7].mean()))
    return min(1.0, max(0.0, (nose_gap - 0.12) / 0.12)), min(
        1.0, max(0.0, (lip_gap - 0.10) / 0.10)
    )


def _sample_generated_points(
    points: np.ndarray,
    patch: _Patched,
    crop_to_roi: np.ndarray,
    motion_maps: tuple[np.ndarray, np.ndarray] | None,
    roi_shape: tuple[int, int],
) -> np.ndarray | None:
    if not np.isfinite(points).all() or np.any((points < 0) | (points >= roi_shape[::-1])):
        return None
    if motion_maps is None:
        sample = cv2.transform(points[None], cv2.invertAffineTransform(crop_to_roi))[0]
    else:
        x, y = (axis[:, None].copy() for axis in points.T)
        sample = np.column_stack([cv2.remap(m, x, y, cv2.INTER_LINEAR)[:, 0] for m in motion_maps])
    if patch.fit_offsets is not None:
        x, y = (axis[:, None].copy() for axis in sample.T)
        sample += cv2.remap(patch.fit_offsets, x, y, cv2.INTER_LINEAR)[:, 0]
    return sample


def _smoothstep(value: float, start: float, end: float) -> float:
    fraction = min(1.0, max(0.0, (value - start) / (end - start)))
    return fraction * fraction * (3.0 - 2.0 * fraction)


def _texture_iris(
    mesh: np.ndarray, side: int, eye: np.ndarray, width: float,
) -> tuple[np.ndarray | None, float]:
    index = IRIS_CENTERS[side]
    if index >= len(mesh) or not np.isfinite(mesh[index]).all():
        return None, 0.0
    iris = mesh[index]
    clearance = cv2.pointPolygonTest(eye, tuple(map(float, iris)), True) / width
    # A partly hidden iris is a good reason to keep the camera detail.
    # An implausible point far outside the eyelid is not an iris observation.
    edge = _smoothstep(clearance, -0.35, -0.15) * (1.0 - _smoothstep(clearance, 0.0, 0.075))
    return iris if clearance >= 0.0 else None, edge


def _camera_brow(
    mesh: np.ndarray, side: int, eye: np.ndarray, width: float,
) -> tuple[np.ndarray, int, int, np.ndarray, float] | None:
    brow = np.take(mesh, BROW_CONTOURS[side], axis=0).astype(np.float32, copy=False)
    if not np.isfinite(brow).all() or cv2.contourArea(brow) < 0.04 * width**2:
        return None
    axis = (eye[8] - eye[0]) / width
    normal = np.array((-axis[1], axis[0]), np.float32)
    center = (eye[0] + eye[8]) * 0.5
    along = (brow - center) @ axis
    above = (brow - center) @ normal
    if (
        not 0.35 * width <= float(np.ptp(along)) <= 1.55 * width
        or abs(float(along.mean())) > 0.62 * width
        or not -1.4 * width <= float(above.mean()) <= -0.07 * width
    ):
        return None
    gap = float(((eye - center) @ normal).min() - above.max())
    if gap < 2.0:
        return None
    margin = min(max(1, round(0.12 * width)), int(gap / 2), int(gap) - 2)
    feather = min(max(2, round(0.15 * width)), 8, int(gap) - margin)
    return brow, margin, feather, normal, gap


def _keep_visible_eyes(
    alpha: np.ndarray,
    mesh: np.ndarray,
    patch: _Patched,
    crop_to_roi: np.ndarray,
    motion_maps: tuple[np.ndarray, np.ndarray] | None,
    left: int,
    top: int,
    eye_span: float,
) -> None:
    """Resolve blink topology and large gaze residuals with local camera detail."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return
    for side, indices in enumerate(EYE_CONTOURS):
        contour = np.take(mesh, indices, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(contour).all():
            continue
        width, opening = eye_opening(contour)
        if not max(8.0, 0.16 * eye_span) <= width <= 0.70 * eye_span or opening > 0.65:
            continue
        eyebrow = _camera_brow(mesh, side, contour, width)
        if eyebrow is not None:
            brow, margin, feather, normal, gap = eyebrow
            # The actual brow follows the wearer even when two generated crops
            # put different colors or shapes at the same apparent landmarks.
            _preserve_camera_region(alpha, brow.copy(), left, top, 1.0, margin=margin, feather=feather)
        # Use the current lid through a blink, even if a new model crop arrives
        # during closure. Ease in before the aperture reaches the closed state.
        blink = 1.0 - _smoothstep(opening, EYE_CLOSED_RATIO, EYE_CLOSED_RATIO + 0.08)
        generated = patch.generated_mesh
        if generated is None:
            if blink > 0.0:
                _preserve_eye(alpha, contour, left, top, width, opening, 0.40, blink)
            continue
        generated_eye = np.take(generated, indices, axis=0)
        gen_width, gen_opening = eye_opening(generated_eye)
        if gen_width < 6.0 or gen_opening > 0.65:
            if blink > 0.0:
                prior_opening = 0.40 if gen_width < 6.0 else min(gen_opening, 0.72)
                _preserve_eye(alpha, contour, left, top, width, opening, prior_opening, blink)
            continue
        if eyebrow is not None:
            local_brow = brow - np.float32((left, top))
            sampled_brow = _sample_generated_points(
                local_brow, patch, crop_to_roi, motion_maps, alpha.shape,
            )
            if sampled_brow is not None:
                gen_brow = np.take(generated, BROW_CONTOURS[side], axis=0)
                offset = crop_to_roi[:, :2] @ np.median(gen_brow - sampled_brow, axis=0)
                distance = float(np.linalg.norm(offset)) / width
                strength = _smoothstep(distance, 0.12, 0.20) * (
                    1.0 - _smoothstep(distance, 0.32, 0.45)
                )
                if strength > 0.0:
                    # Protect the old brow edge as needed, within the space above the eyelid.
                    offset += normal * min(0.0, gap - feather - 1.0 - float(offset @ normal))
                    sweep = cv2.convexHull(np.vstack((brow, brow + offset))).reshape(-1, 2)
                    _preserve_camera_region(alpha, sweep, left, top, strength, margin=1, feather=feather)
        mismatch = _smoothstep(abs(opening - gen_opening), 0.05, 0.15)
        iris, edge = _texture_iris(mesh, side, contour, width)
        gen_iris, gen_edge = _texture_iris(generated, side, generated_eye, gen_width)
        strength = max(blink, mismatch, edge, gen_edge)
        if strength < 1.0 and iris is not None and gen_iris is not None:
            focus = iris[None].copy()
            focus -= (left, top)
            sampled = _sample_generated_points(focus, patch, crop_to_roi, motion_maps, alpha.shape)
            if sampled is not None:
                error = float(np.linalg.norm(sampled[0] - gen_iris)) / gen_width
                gaze_delta = float(np.linalg.norm(
                    _iris_position(iris, contour) - _iris_position(gen_iris, generated_eye)
                ))
                strength = max(
                    strength, _smoothstep(error, 0.055, 0.12), _smoothstep(gaze_delta, 0.07, 0.13)
                )
        if strength > 0.0:
            _preserve_eye(alpha, contour, left, top, width, opening, gen_opening, strength)


def _remove_extra_fringe(
    alpha: np.ndarray, camera: np.ndarray, face: np.ndarray,
    mesh: np.ndarray, left: int, top: int, span: float,
) -> None:
    """Suppress new dark strands above the brows, retaining model skin and natural bangs."""
    if span < 32 or mesh.shape not in ((468, 2), (478, 2)):
        return
    # The five upper points on each brow run right to left on the image.
    arch = np.take(mesh, BROW_CONTOURS[0][5:][::-1] + BROW_CONTOURS[1][5:][::-1], axis=0)
    arch = arch - np.float32([left, top])
    if not np.isfinite(arch).all():
        return
    # In profile the far brow tail can project just inside the next point.
    # Follow the higher point only for a single, short downward fold.
    steps = np.diff(arch[:, 0])
    if np.any(steps <= 0):
        if steps[0] <= 0 and np.all(steps[1:] > 0):
            tip, arch = arch[0], arch[1:]
            inner = arch[0]
        elif steps[-1] <= 0 and np.all(steps[:-1] > 0):
            tip, arch = arch[-1], arch[:-1]
            inner = arch[-1]
        else:
            return
        if abs(tip[0] - inner[0]) > 0.03 * span or not 0 <= tip[1] - inner[1] <= 0.20 * span:
            return
        # Leave clearance for rounding at the projected brow edge.
        arch[:, 1] -= 1.5
    if not span < arch[-1, 0] - arch[0, 0] < 2.5 * span:
        return
    h = min(alpha.shape[0], int(np.ceil(arch[:, 1].max())))
    if h < 4:
        return
    # A uniform skin-tone difference or a line already on the camera must
    # not trigger correction. Measure local contrast on the visible blend.
    live = cv2.cvtColor(camera[:h], cv2.COLOR_BGR2GRAY)
    model = cv2.cvtColor(face[:h], cv2.COLOR_BGR2GRAY)
    dark = cv2.subtract(live, model).astype(np.float32) * alpha[:h]
    radius = max(4, round(0.36 * span))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * radius + 1, 1))
    ridge = cv2.morphologyEx(dark, cv2.MORPH_TOPHAT, kernel)
    confidence = np.clip((ridge - 14.0) / 24.0, 0.0, 1.0)
    support = cv2.dilate(confidence, np.ones((7, 7), np.uint8))
    support = cv2.GaussianBlur(support, (9, 9), 1.75)
    support *= np.clip(dark / 16.0, 0.0, 1.0)
    boundary = np.interp(np.arange(alpha.shape[1]), arch[:, 0], arch[:, 1]).astype(np.float32)
    fade = (boundary - np.arange(h, dtype=np.float32)[:, None]) / (0.06 * span)
    np.clip(fade, 0.0, 1.0, out=fade)
    alpha[:h] *= 1.0 - support * (fade * fade * (3.0 - 2.0 * fade))


def _model_eyes_in_lenses(
    transmission: np.ndarray, mesh: np.ndarray, generated: np.ndarray,
    left: int, top: int, eye_span: float,
    *, texture: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> int:
    """Open only the tracked eyelids in the glasses mask. Keep closed lids live."""
    protected = cv2.subtract(1.0, transmission)
    count = 0
    for indices in EYE_CONTOURS:
        contour = np.take(mesh, indices, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(contour).all():
            continue
        width, opening = eye_opening(contour)
        gen_width, gen_opening = eye_opening(np.take(generated, indices, axis=0))
        if (
            not max(8.0, 0.16 * eye_span) <= width <= 0.70 * eye_span
            or gen_width < 6.0 or max(opening, gen_opening) > 0.65
        ):
            continue
        strength = _smoothstep(min(opening, gen_opening), EYE_CLOSED_RATIO, EYE_CLOSED_RATIO + 0.10)
        if strength > 0.0:
            feather = max(2, round(0.10 * width))
            _preserve_camera_region(
                protected, contour, left, top, strength,
                margin=0, feather=feather,
            )
            if texture is not None:
                face, source, uv, reference = texture
                prior = np.take(reference, indices, axis=0)
                prior_width, prior_opening = eye_opening(prior)
                if prior_width >= 6.0 and prior_opening <= EYE_CLOSED_RATIO:
                    # _preserve_camera_region translates contour into ROI coordinates.
                    recover_eye_texture(
                        face, source, uv, contour, np.take(generated, indices, axis=0),
                        transmission, protected, feather,
                    )
            count += 1
    if count:
        cv2.subtract(1.0, protected, dst=transmission)
    return count


def _transfer_camera_eye_detail(
    face: np.ndarray,
    camera: np.ndarray,
    mesh: np.ndarray,
    generated: np.ndarray | None,
    left: int,
    top: int,
    eye_span: float,
) -> bool:
    """Use camera edge detail during an incompatible blink, keeping model color."""
    if generated is None or mesh.shape not in ((468, 2), (478, 2)):
        return False
    applied = False
    for indices in EYE_CONTOURS:
        observed = np.take(mesh, indices, axis=0).astype(np.float32, copy=False)
        reference = np.take(generated, indices, axis=0)
        if not (np.isfinite(observed).all() and np.isfinite(reference).all()):
            continue
        width, opening = eye_opening(observed)
        gen_width, gen_opening = eye_opening(reference)
        if not max(8.0, 0.16 * eye_span) <= width <= 0.70 * eye_span or gen_width < 8.0:
            continue
        if max(opening, gen_opening) > 0.65:
            continue
        blink = 1.0 - _smoothstep(min(opening, gen_opening), EYE_CLOSED_RATIO, EYE_CLOSED_RATIO + 0.08)
        strength = blink * _smoothstep(abs(opening - gen_opening), 0.04, 0.13)
        if strength <= 0.0:
            continue
        axis = observed[8] - observed[0]
        normal = np.array((-axis[1], axis[0]), dtype=np.float32)
        center = (observed[0] + observed[8]) * 0.5 - 0.05 * normal
        angle = np.linspace(0, 2 * np.pi, 24, endpoint=False, dtype=np.float32)[:, None]
        band = center + 0.83 * np.cos(angle) * axis + 0.54 * np.sin(angle) * normal
        band -= (left, top)
        x, y, region_w, region_h = cv2.boundingRect(band)
        sigma = max(1.0, 0.065 * width)
        feather = max(3, round(0.18 * width))
        pad = feather + int(np.ceil(3.0 * sigma)) + 1
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(face.shape[1], x + region_w + pad), min(face.shape[0], y + region_h + pad)
        if x1 - x0 < 3 or y1 - y0 < 3:
            continue
        area = np.s_[y0:y1, x0:x1]
        mix = np.ones((y1 - y0, x1 - x0), dtype=np.float32)
        _preserve_camera_region(mix, band, x0, y0, strength, margin=0, feather=feather)
        camera_luma = cv2.cvtColor(camera[area], cv2.COLOR_BGR2GRAY)
        model_luma = cv2.cvtColor(face[area], cv2.COLOR_BGR2GRAY)
        # Subtract a local luma mean so the camera restores eye detail
        # while the model retains its shading and color.
        contrast = cv2.addWeighted(camera_luma, 0.5, model_luma, -0.5, 128.0)
        radius = max(1, round((np.sqrt(12.0) * sigma - 1.0) / 2.0))
        window = 2 * radius + 1
        smooth = cv2.blur(contrast, (window, window))
        detail = cv2.subtract(contrast, smooth, dtype=cv2.CV_16S)
        correction = np.rint(detail * (2.0 * (1.0 - mix))).astype(np.int16)
        face[area] = np.clip(face[area] + correction[..., None], 0, 255).astype(np.uint8)
        applied = True
    return applied


def _preserve_eye(
    alpha: np.ndarray, contour: np.ndarray, left: int, top: int,
    width: float, opening: float, previous_opening: float, strength: float,
) -> None:
    # Sweep along the lid normal to cover any residual iris in the old texture.
    axis = contour[8] - contour[0]
    sweep = np.array((-axis[1], axis[0]), dtype=np.float32) * (
        0.5 * max(0.0, previous_opening - opening)
    )
    old_aperture = cv2.convexHull(np.vstack((contour + sweep, contour - sweep))).reshape(-1, 2)
    _preserve_camera_region(
        alpha, old_aperture, left, top, strength,
        margin=max(2, round(0.06 * width)), feather=max(2, min(5, round(0.06 * width))),
    )


def _iris_position(iris: np.ndarray, eye: np.ndarray) -> np.ndarray:
    axis = eye[8] - eye[0]
    delta = iris - (eye[0] + eye[8]) * 0.5
    normal = np.array((-axis[1], axis[0]), dtype=np.float32)
    return np.array((delta @ axis, delta @ normal)) / float(axis @ axis)


def _organ_alpha_ratio(
    alpha: np.ndarray, mesh: np.ndarray, left: int, top: int, rim: np.ndarray | None,
) -> float | None:
    """Measure low alpha in the brow and lip polygons before foreground compositing."""
    from imageguard.evaluation.facefit_3d_metrics import ALPHA_CUTOUT_THRESHOLD

    if mesh.shape not in ((468, 2), (478, 2)):
        return None
    eligible = np.zeros(alpha.shape, np.uint8)
    for indices in (*BROW_CONTOURS, OUTER_LIP_CONTOUR, INNER_LIP_CONTOUR):
        points = np.take(mesh, indices, axis=0)
        points = points[np.any(points != 0, axis=1)]
        if len(points) < 3 or not np.isfinite(points).all():
            continue
        polygon = np.rint(points - (left, top)).astype(np.int32)
        cv2.fillPoly(eligible, [polygon], 0 if indices == INNER_LIP_CONTOUR else 255)
    if rim is not None:
        eligible[rim > 0.05] = 0
    total = cv2.countNonZero(eligible)
    if not total:
        return None
    low = cv2.compare(alpha, ALPHA_CUTOUT_THRESHOLD, cv2.CMP_LT)
    return cv2.countNonZero(cv2.bitwise_and(low, eligible)) / total


def _smooth_motion_cells(field: np.ndarray, bad: np.ndarray, size: int) -> np.ndarray:
    """Taper the repair into the surrounding displacement, never into RGB."""
    # Two box passes give a triangular kernel with finite support. Include
    # both ends of each failed edge in the full-weight part of the repair.
    halo = cv2.dilate(bad, np.ones((2 * size + 1, 2 * size + 1), np.uint8))
    kernel = (size, size)
    weight = cv2.blur(cv2.blur(halo.astype(field.dtype), kernel), kernel)
    smooth = cv2.blur(cv2.blur(field, kernel), kernel)
    delta = cv2.multiply(cv2.subtract(smooth, field), cv2.merge((weight, weight)))
    return cv2.add(field, delta)


def _ordered_offsets(
    offsets: np.ndarray, *, local_motion: bool = False, tracked: bool = False,
) -> np.ndarray:
    """Keep the inverse mesh ordered during a strong blink or jaw movement.

    Check both one-sided derivatives in each direction. A bilinear cell's
    determinant is affine within the cell, so all four corners must pass.
    Smooth just the residual field, never the colour crop or the rigid pose.
    """
    if not np.isfinite(offsets).all():
        return np.zeros_like(offsets)
    if min(offsets.shape[:2]) < 2:
        return offsets
    field = offsets
    bad = None
    # Residual flow can stop abruptly at unreliable pixels on a turn.
    # Leave extra room for resampling and the generated-face warp until
    # the next measured mesh. Preserve measured lid and lip movement.
    min_area, max_area = (0.28, 2.3) if local_motion and tracked else (0.15, 3.0)
    levels = (0, 3, 7, 13, 19) if local_motion else (0.0, 1.2, 2.5, 5.0)
    for level in levels:
        if local_motion and bad is not None:
            field = _smooth_motion_cells(field, bad, int(level))
        elif level:
            field = cv2.GaussianBlur(field, (0, 0), level)
        # Smoothing can overflow even with finite input. OpenCV extrema
        # can ignore NaNs, so reject a broken repair before testing bounds.
        if level and not np.isfinite(field).all():
            return np.zeros_like(offsets)
        dx, dy = cv2.split(field)
        a = cv2.subtract(dx[:, 1:], dx[:, :-1])
        d = cv2.subtract(dy[1:], dy[:-1])
        a += 1.0
        d += 1.0
        # Certify all four corners at once when the global lower bound
        # on a*d - b*c clears the margin. Keep the exact test near it.
        amin, amax, _, _ = cv2.minMaxLoc(a)
        dmin, dmax, _, _ = cv2.minMaxLoc(d)
        if amin > 0 and dmin > 0:
            # The two-input infinity norm bounds the same cross derivatives
            # without allocating both planes on every well-behaved frame.
            cross = cv2.norm(dx[1:], dx[:-1], cv2.NORM_INF) * cv2.norm(
                dy[:, 1:], dy[:, :-1], cv2.NORM_INF,
            )
            # Allow for float32 product rounding, including cancellation
            # on large shears. Only the exact test decides close cases.
            # The bound uses Python doubles. Never let it certify inf - inf
            # in the original grid's precision.
            diagonal = amin * dmin
            if (
                diagonal < float(np.finfo(a.dtype).max)
                and diagonal - cross > min_area + 0.001 + 1e-6 * cross
                and (not local_motion or amax * dmax + cross < max_area - 0.001)
            ):
                return field
        # A rapid turn can skip several source pixels even without a fold.
        # For local motion, also bound expansion relative to the rigid cell area.
        # Recheck every seam after each pass before accepting the field.
        b = cv2.subtract(dx[1:], dx[:-1])
        c = cv2.subtract(dy[:, 1:], dy[:, :-1])
        bad = None
        for rows in (slice(None, -1), slice(1, None)):
            for cols in (slice(None, -1), slice(1, None)):
                det = cv2.subtract(cv2.multiply(a[rows], d[:, cols]), cv2.multiply(c[rows], b[:, cols]))
                if float(det.min()) > min_area and (not local_motion or float(det.max()) < max_area):
                    continue
                if bad is None:
                    bad = np.zeros(field.shape[:2], np.uint8)
                invalid = ~(det > min_area)
                if local_motion:
                    invalid |= det >= max_area
                # Keep the 0/1 repair weights and merge into the strided
                # corner mask just once. The final row and column stay zero.
                cells = bad[:-1, :-1]
                cv2.bitwise_or(cells, invalid.astype(np.uint8), dst=cells)
        if bad is None:
            return field
    # Even a depth discontinuity must not turn a lip inside out. Bound
    # the displacement gradient's infinity norm below one in this case.
    gradient = max(np.max(np.abs(a - 1)), np.max(np.abs(b)),
                   np.max(np.abs(c)), np.max(np.abs(d - 1)))
    if not np.isfinite(gradient):
        return np.zeros_like(field)
    return field * (0.35 / max(0.35, float(gradient)))


def _grid_corners_positive(
    du: np.ndarray, dv: np.ndarray, eu: np.ndarray, ev: np.ndarray,
) -> bool:
    """Certify all edge pairings, including rotations past 45 degrees."""
    # Every one-sided corner determinant is du * ev - dv * eu. The
    # extrema of a product on two intervals are attained at endpoints.
    def products(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
        lo, hi, _, _ = cv2.minMaxLoc(x)
        left, right, _, _ = cv2.minMaxLoc(y)
        return lo * left, lo * right, hi * left, hi * right

    diagonal = products(du, ev)
    cross = products(dv, eu)
    # Finite coordinates can still overflow during subtraction or
    # multiplication. Leave those and float32 cancellation to the exact test.
    if not all(abs(p) < 1e30 for p in (*diagonal, *cross)):
        return False
    lower, upper = min(diagonal), max(cross)
    return lower - upper > 1e-6 * (1.0 + abs(lower) + abs(upper))


def _ordered_sample_grid(
    grid: np.ndarray, crop_to_frame: np.ndarray, origin: tuple[int, int],
    *, workspace: BlendWorkspace | None = None,
) -> np.ndarray:
    """Check the final pixel grid after motion and generated offsets are resampled.

    Ordered input fields can still acquire a small inversion from discrete
    interpolation. Repair coordinates only, before the single RGB lookup.
    """
    h, w = grid.shape[:2]

    def rigid_grid() -> np.ndarray:
        affine = cv2.merge(_affine_crop_maps(crop_to_frame, (w, h), origin))
        return affine.astype(np.float64) if grid.dtype == np.float64 else affine

    # A sheared cell can have a positive infinite determinant at every
    # affected corner. Reject non-finite samples before any early success.
    if not np.isfinite(grid).all():
        return rigid_grid()
    if min(h, w) < 2:
        return grid

    def inverted_cells(uv: np.ndarray) -> np.ndarray | None:
        # A centred derivative can miss a reversal between adjacent samples.
        # Only the initial grid is full sized. Local repairs have their
        # own bounds and must not borrow a differently shaped plane.
        scratch = None
        if uv is grid and uv.dtype == np.float32 and workspace is not None:
            scratch = workspace.borrow(h, w)
        if scratch is None:
            u, v = cv2.split(uv)
            du = dv = eu = ev = None
        else:
            # Each BGR buffer is contiguous, even when the pool has slack
            # between buffers. Pack two coordinates and four derivatives.
            u, v, dx = scratch[0].reshape(3, h, w)
            dy, eu, ev = scratch[1].reshape(3, h, w)
            u, v = cv2.split(uv, (u, v))
            du = dx.ravel()[:h * (w - 1)].reshape(h, w - 1)
            dv = dy.ravel()[:h * (w - 1)].reshape(h, w - 1)
            eu, ev = eu[:-1], ev[:-1]
        du = cv2.subtract(u[:, 1:], u[:, :-1], dst=du)
        dv = cv2.subtract(v[:, 1:], v[:, :-1], dst=dv)
        eu = cv2.subtract(u[1:], u[:-1], dst=eu)
        ev = cv2.subtract(v[1:], v[:-1], dst=ev)
        if uv is grid and uv.dtype == np.float32 and _grid_corners_positive(du, dv, eu, ev):
            return None
        bad = None
        for rows in (slice(None, -1), slice(1, None)):
            for cols in (slice(None, -1), slice(1, None)):
                det = cv2.subtract(cv2.multiply(du[rows], ev[:, cols]), cv2.multiply(dv[rows], eu[:, cols]))
                if not np.min(det) > 0:
                    if bad is None:
                        bad = np.zeros(uv.shape[:2], np.uint8)
                    bad[:-1, :-1] |= ~(det > 0)
        return bad

    bad = inverted_cells(grid)
    if bad is None:
        return grid
    rigid = rigid_grid()
    residual = cv2.subtract(grid, rigid)
    # Preserve detail elsewhere on the face. Extend the correction if its
    # perimeter introduces another inversion, then back off to the camera pose.
    for size in (5, 11):
        local = cv2.dilate(bad, np.ones((size, size), np.uint8))
        x, y, width, height = cv2.boundingRect(local)
        right, bottom = x + width, y + height
        # Include one unchanged neighbour for all cells crossing the seam.
        check = np.s_[max(0, y - 1):bottom + 1, max(0, x - 1):right + 1]
        # Use full rows to preserve OpenCV's rounding across SIMD lanes.
        # Pad by the kernel radius for the same vertical neighbourhood.
        pad = size // 2
        area = slice(max(0, y - pad), bottom + pad)
        smooth = cv2.GaussianBlur(residual[area], (size, size), 0, borderType=cv2.BORDER_REPLICATE)
        candidate = grid.copy()
        cv2.copyTo(cv2.add(rigid[area], smooth), local[area], candidate[area])
        remaining = inverted_cells(candidate[check])
        if remaining is None:
            return candidate
        bad[check] |= remaining
    for weight in (0.75, 0.5, 0.25):
        candidate = cv2.addWeighted(rigid, 1 - weight, grid, weight, 0)
        if inverted_cells(candidate) is None:
            return candidate
    return rigid


def _add_luma_delta(roi: np.ndarray, delta: np.ndarray) -> None:
    """Apply a rounded signed correction equally to BGR with byte saturation."""
    channels = cv2.merge((delta, delta, delta))
    # A normal camera ROI may have row padding. OpenCV cannot write to
    # reversed or subsampled columns, so copy back for those views only.
    if roi.dtype == np.uint8 and roi.strides[1:] == (3, 1) and roi.strides[0] >= roi.shape[1] * 3:
        cv2.add(roi, channels, dst=roi, dtype=cv2.CV_8U)
    else:
        roi[:] = cv2.add(roi, channels, dtype=cv2.CV_8U)


def _apply_live_sensor_micrograin(
    warped_roi: np.ndarray,
    camera_roi: np.ndarray,
    eff_mask: np.ndarray,
) -> bool:
    """Blend edge-guarded camera sensor micrograin into flat interior swapped skin."""
    if (
        warped_roi.ndim != 3
        or camera_roi.shape != warped_roi.shape
        or eff_mask.shape[:2] != warped_roi.shape[:2]
        or min(warped_roi.shape[:2]) < 48
    ):
        return False
    cam_gray = cv2.cvtColor(camera_roi, cv2.COLOR_BGR2GRAY)
    face_gray = cv2.cvtColor(warped_roi, cv2.COLOR_BGR2GRAY)
    # Max minus min of byte samples is exact in a byte. Only the blur and
    # signed residual need float precision on the live BGR path.
    if cam_gray.dtype != face_gray.dtype:
        cam_gray = cam_gray.astype(np.float32, copy=False)
        face_gray = face_gray.astype(np.float32, copy=False)
    gray = cam_gray.astype(np.float32, copy=False)
    grain = gray - cv2.GaussianBlur(gray, (3, 3), 0.75)
    edge_cam = cv2.morphologyEx(cam_gray, cv2.MORPH_GRADIENT, None)
    edge_face = cv2.morphologyEx(face_gray, cv2.MORPH_GRADIENT, None)
    flat = np.subtract(10.0, cv2.max(edge_cam, edge_face), dtype=np.float32)
    flat /= 7.0
    np.clip(flat, 0.0, 1.0, out=flat)
    interior = eff_mask - 0.65
    interior /= 0.30
    np.clip(interior, 0.0, 1.0, out=interior)
    grain *= 0.30
    grain *= flat
    delta = grain * interior
    np.clip(delta, -4.0, 4.0, out=delta)
    if cv2.norm(delta, cv2.NORM_INF) < 0.5:
        return False
    _add_luma_delta(warped_roi, np.rint(delta).astype(np.int16))
    return True


def _weighted_detail(
    gray: np.ndarray,
    weights_h: np.ndarray,
    kernel: int,
    sigma: float,
    limit: float,
    *,
    weights: np.ndarray | None = None,
    detail: np.ndarray | None = None,
    check_nonzero: bool = True,
) -> np.ndarray | None:
    """Build one signed luma correction, reusing the two full-size work buffers."""
    if check_nonzero and not cv2.countNonZero(weights_h):
        return None
    weights = cv2.resize(weights_h, gray.shape[::-1], dst=weights, interpolation=cv2.INTER_LINEAR)
    detail = cv2.GaussianBlur(gray, (kernel, kernel), sigma, dst=detail)
    np.subtract(gray, detail, out=detail)
    detail *= weights
    np.clip(detail, -limit, limit, out=detail)
    np.abs(detail, out=weights)
    return detail if float(np.max(weights)) >= 0.5 else None


def _apply_live_upscale_and_micrograin(
    warped_roi: np.ndarray,
    camera_roi: np.ndarray,
    eff_mask: np.ndarray,
    upscale: float,
    *,
    enable_deconv: bool = True,
    enable_grain: bool = True,
    workspace: BlendWorkspace | None = None,
) -> tuple[bool, bool]:
    """Restore full-face 256->720p/1080p upscale sharpness and sensor micrograin in one pass."""
    if (
        warped_roi.ndim != 3
        or eff_mask.shape[:2] != warped_roi.shape[:2]
        or min(warped_roi.shape[:2]) < 48
    ):
        return False, False
    sharpen = enable_deconv and math.isfinite(upscale) and upscale > 1.08
    grain = enable_grain and camera_roi.shape == warped_roi.shape
    if not (sharpen or grain):
        return False, False
    rh, rw = warped_roi.shape[:2]
    half = (rw // 2, rh // 2)
    mask_h = cv2.resize(eff_mask, half, interpolation=cv2.INTER_AREA)
    up_w_h = None
    has_sharpen = False
    if sharpen:
        sigma = min(1.85, max(0.95, 0.58 * upscale))
        gain = min(0.65, (upscale - 1.05) * 0.48)
        up_w_h = (mask_h - 0.20) * (1.0 / 0.55)
        np.clip(up_w_h, 0.0, 1.0, out=up_w_h)
        up_w_h *= gain
        has_sharpen = bool(cv2.countNonZero(up_w_h))
    has_grain = grain
    if grain and not has_sharpen:
        # Without any sharpen weight, only an interior mask above 0.65 can
        # produce grain weights; skip the gray/morphology work otherwise.
        has_grain = bool(
            cv2.countNonZero(cv2.compare(mask_h, float(np.float32(0.65)), cv2.CMP_GT))
        )
    if not (has_sharpen or has_grain):
        return False, False
    # Lighting has finished. The two corrections must stay separate until
    # their sum is capped, but can share the temporary interpolation weights.
    planes = workspace.borrow(rh, rw) if workspace is not None else None
    weights = sharpen_dst = grain_dst = None
    if planes is not None:
        face_gray, cam_gray, weights = planes[0].reshape(3, rh, rw)
        sharpen_dst, grain_dst, _ = planes[1].reshape(3, rh, rw)
        np.copyto(face_gray, cv2.cvtColor(warped_roi, cv2.COLOR_BGR2GRAY))
    else:
        face_gray = cv2.cvtColor(warped_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    total = None
    if has_sharpen:
        total = _weighted_detail(
            face_gray, up_w_h.astype(np.float32, copy=False), 0, sigma, 10.0,
            weights=weights, detail=sharpen_dst, check_nonzero=False,
        )
    did_deconv = total is not None
    did_grain = False
    if has_grain:
        if planes is not None:
            np.copyto(cam_gray, cv2.cvtColor(camera_roi, cv2.COLOR_BGR2GRAY))
        else:
            cam_gray = cv2.cvtColor(camera_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        face_h = cv2.resize(face_gray, half, interpolation=cv2.INTER_AREA)
        cam_h = cv2.resize(cam_gray, half, interpolation=cv2.INTER_AREA)
        edge_h = cv2.morphologyEx(cam_h, cv2.MORPH_GRADIENT, None)
        np.maximum(edge_h, cv2.morphologyEx(face_h, cv2.MORPH_GRADIENT, None), out=edge_h)
        flat_h = (10.0 - edge_h) * (1.0 / 7.0)
        np.clip(flat_h, 0.0, 1.0, out=flat_h)
        int_h = (mask_h - 0.65) * (1.0 / 0.30)
        np.clip(int_h, 0.0, 1.0, out=int_h)
        int_h *= flat_h
        int_h *= 0.30
        g_term = _weighted_detail(
            cam_gray, int_h.astype(np.float32, copy=False), 3, 0.75, 4.0,
            weights=weights, detail=grain_dst,
        )
        if g_term is not None:
            did_grain = True
            if total is None:
                total = g_term
            else:
                # Only two active effects can cancel each other or exceed the combined cap.
                total += g_term
                if float(np.max(np.abs(total, out=weights))) < 0.5:
                    return False, False
                np.clip(total, -12.0, 12.0, out=total)
    if total is None:
        return False, False
    np.rint(total, out=total)
    if planes is not None and warped_roi.dtype == np.uint8 and warped_roi.flags.c_contiguous:
        # Rounded deltas are exact in float32. Saturate on the final byte add.
        channels = cv2.merge((total, total, total), dst=planes[2])
        cv2.add(warped_roi, channels, dst=warped_roi, dtype=cv2.CV_8U)
    else:
        _add_luma_delta(warped_roi, total.astype(np.int16))
    return did_deconv, did_grain


def _sh_normals_from_points(
    pts: np.ndarray,
    depth: np.ndarray,
    valid: np.ndarray,
    x0: int,
    y0: int,
    rw: int,
    rh: int,
    grid: int,
) -> np.ndarray | None:
    """Build the normal grid from already validated 468-point arrays."""
    if int(np.count_nonzero(valid)) < 64:
        return None
    pts_v = pts[valid]
    z_v = depth[valid]
    z_scale = float(grid) / float(max(rw, rh, 1))
    z_rel = (z_v - float(np.median(z_v))) * z_scale
    lx = np.clip(np.rint((pts_v[:, 0] - float(x0)) * ((grid - 1) / float(max(1, rw - 1)))), 0, grid - 1).astype(np.int32)
    ly = np.clip(np.rint((pts_v[:, 1] - float(y0)) * ((grid - 1) / float(max(1, rh - 1)))), 0, grid - 1).astype(np.int32)
    z_sum = np.zeros((grid, grid), dtype=np.float32)
    w_sum = np.zeros((grid, grid), dtype=np.float32)
    np.add.at(z_sum, (ly, lx), z_rel)
    np.add.at(w_sum, (ly, lx), 1.0)
    z_blur = cv2.GaussianBlur(z_sum, (5, 5), 1.5)
    w_blur = cv2.GaussianBlur(w_sum, (5, 5), 1.5)
    z_field = z_blur / np.maximum(w_blur, np.float32(1e-4))
    dz_dy, dz_dx = np.gradient(z_field)
    dz_dx = np.clip(dz_dx, -2.5, 2.5)
    dz_dy = np.clip(dz_dy, -2.5, 2.5)
    normals = np.dstack((-dz_dx, -dz_dy, np.ones((grid, grid), dtype=np.float32)))
    norm = np.linalg.norm(normals, axis=-1, keepdims=True)
    return (normals / np.maximum(norm, np.float32(1e-6))).astype(np.float32, copy=False)


def _reconstruct_sh_normals_grid(
    mesh_landmarks: np.ndarray,
    mesh_depth: np.ndarray,
    x0: int,
    y0: int,
    rw: int,
    rh: int,
    grid: int = 24,
) -> np.ndarray | None:
    """Reconstruct a smooth coarse (grid, grid, 3) normal field from 3D mesh depth."""
    pts = np.asarray(mesh_landmarks[:468], dtype=np.float32)
    depth = np.asarray(mesh_depth[:468], dtype=np.float32).reshape(-1)
    if pts.shape != (468, 2) or depth.shape != (468,):
        return None
    valid = np.isfinite(pts).all(axis=1) & np.isfinite(depth)
    return _sh_normals_from_points(pts, depth, valid, x0, y0, rw, rh, grid)


def _apply_3d_sh_relighting(
    comp: FaceTrackerCompositor,
    warped_roi: np.ndarray,
    camera_roi: np.ndarray,
    eff_mask: np.ndarray,
    mesh_landmarks: np.ndarray,
    mesh_depth: np.ndarray,
    x0: int,
    y0: int,
) -> bool:
    """Apply smoothed 3D spherical-harmonics relighting inside the swapped face ROI."""
    rh, rw = warped_roi.shape[:2]
    if min(rw, rh) < 48 or camera_roi.shape != warped_roi.shape:
        comp._sh_ratio_small = None
        return False
    grid = 24
    mask_small = cv2.resize(eff_mask, (grid, grid), interpolation=cv2.INTER_AREA)
    skin_small = mask_small > 0.55
    if int(np.count_nonzero(skin_small)) < 48:
        comp._sh_ratio_small = None
        return False
    # Do not reuse a cached lighting ratio after a geometry or exposure gap.
    pts_check = np.asarray(mesh_landmarks[:468], dtype=np.float32)
    depth_check = np.asarray(mesh_depth[:468], dtype=np.float32).reshape(-1)
    if pts_check.shape != (468, 2) or depth_check.shape != (468,):
        comp._sh_ratio_small = None
        return False
    depth_valid = np.isfinite(pts_check).all(axis=1) & np.isfinite(depth_check)
    if int(np.count_nonzero(depth_valid)) < 64:
        comp._sh_ratio_small = None
        return False
    relighter = comp._sh_relighter
    if relighter is None:
        from imageguard.evaluation.sh_relighting import SphericalHarmonicsRelighter

        relighter = SphericalHarmonicsRelighter(
            ratio_min=0.78,
            ratio_max=1.26,
            min_samples=64,
            max_samples=160,
            ema_alpha=0.35,
        )
        comp._sh_relighter = relighter
    cam_small = cv2.resize(camera_roi, (grid, grid), interpolation=cv2.INTER_AREA)
    cam_float = cam_small.astype(np.float32)
    luma_small = cam_float @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
    min_luma = float(getattr(relighter, "min_luma", 30.0))
    max_luma = float(getattr(relighter, "max_luma", 245.0))
    valid_cam = (
        skin_small
        & (luma_small >= min_luma)
        & (cam_float.max(axis=2) <= max_luma)
    )
    if int(np.count_nonzero(valid_cam)) < 4:
        comp._sh_ratio_small = None
        return False
    comp._sh_step = int(getattr(comp, "_sh_step", 0)) + 1
    if comp._sh_ratio_small is None or comp._sh_step % 2 == 1:
        cache = getattr(comp, "_sh_normals_cache", None)
        geometry = (x0, y0, rw, rh, grid)
        normals = None
        if (
            cache is not None
            and cache[0] == geometry
            and cache[1].shape == pts_check.shape
            and cache[2].shape == depth_check.shape
            and np.array_equal(cache[1], pts_check)
            and np.array_equal(cache[2], depth_check)
        ):
            normals = cache[3]
        if normals is None:
            normals = _sh_normals_from_points(
                pts_check, depth_check, depth_valid, x0, y0, rw, rh, grid,
            )
            if normals is None:
                comp._sh_ratio_small = None
                return False
            comp._sh_normals_cache = (
                geometry, pts_check.copy(), depth_check.copy(), normals,
            )
        face_small = cv2.resize(warped_roi, (grid, grid), interpolation=cv2.INTER_AREA)
        donor_fit = relighter.update_donor(face_small, normals, skin_small)
        target_fit = relighter.update_target(cam_small, normals, skin_small)
        if donor_fit is None or target_fit is None or not relighter.has_lighting:
            comp._sh_ratio_small = None
            return False
        comp._sh_ratio_small = relighter.light_ratio(normals, normals)
    ratio_small = comp._sh_ratio_small
    if ratio_small is None or float(np.max(np.abs(ratio_small - 1.0))) < 0.015:
        return False
    # Interpolate the lighting, then apply the current pixel's coverage.
    # Downsampling the coverage smears the gain over protected rims and hair.
    # Only the resized copy is scratch. The cached ratio stays unmasked.
    # Lighting finishes before the same compositor borrows these planes
    # for blending. No view into them can survive this call.
    workspace = getattr(comp, "_blend_workspace", None)
    ratio_dst = weight_dst = mask_dst = None
    if workspace is not None and eff_mask.dtype == ratio_small.dtype == np.float32:
        buffers = workspace.borrow(rh, rw)
        if buffers is not None:
            ratio_dst, weight_dst, scratch = buffers
            mask_dst = scratch.reshape(3, rh, rw)[0]
    ratio_full = cv2.resize(ratio_small, (rw, rh), dst=ratio_dst, interpolation=cv2.INTER_LINEAR)
    blend_w = np.clip(eff_mask, 0.0, 1.0, out=mask_dst)
    blend_w *= 0.65
    ratio_full -= 1.0
    ratio_full *= cv2.merge((blend_w, blend_w, blend_w), dst=weight_dst)
    ratio_full += 1.0
    if warped_roi.flags.c_contiguous:
        cv2.multiply(warped_roi, ratio_full, dst=warped_roi, scale=1.0, dtype=cv2.CV_8U)
    else:
        warped_roi[:] = cv2.multiply(warped_roi, ratio_full, scale=1.0, dtype=cv2.CV_8U)
    return True


def _balance_lens_exposure(
    face: np.ndarray, camera: np.ndarray, alpha: np.ndarray, mesh: np.ndarray, left: int, top: int,
) -> None:
    """Match excess eye brightness behind clear lenses using one scalar per eye."""
    for indices in EYE_CONTOURS:
        contour = np.take(mesh, indices, axis=0)
        if not np.isfinite(contour).all() or eye_opening(contour)[1] <= EYE_CLOSED_RATIO:
            continue
        poly = np.rint(contour - (left, top)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        if w < 10 or h < 4 or x < 0 or y < 0 or x + w > face.shape[1] or y + h > face.shape[0]:
            continue
        area = np.s_[y:y + h, x:x + w]
        valid = np.zeros((h, w), np.uint8)
        cv2.fillPoly(valid, [poly], 1, offset=(-x, -y))
        valid[alpha[area] < 0.9] = 0
        if cv2.countNonZero(valid) < 0.35 * w * h:
            continue
        roi = face[area]
        luma = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        target = cv2.cvtColor(camera[area], cv2.COLOR_BGR2GRAY)
        excess = cv2.mean(luma, mask=valid)[0] - cv2.mean(target, mask=valid)[0] - 10.0
        if excess <= 0:
            continue
        # Protect specular points and feather inside the lids. Neither the
        # camera's iris texture nor the rim is pasted onto the generated eye.
        weight = cv2.GaussianBlur(valid.astype(np.float32), (5, 5), 1.0)
        weight *= valid * np.clip((230.0 - luma.astype(np.float32)) / 45.0, 0, 1)
        delta = np.rint(weight * -min(34.0, 0.6 * excess)).astype(np.int16)
        _add_luma_delta(roi, delta)


def _tracked_detail_aligned(
    mesh: np.ndarray, pose: np.ndarray, span: float, patch: _Patched,
    grid: np.ndarray, left: int, top: int,
) -> bool:
    """Require both pose agreement and a valid back-map into the fitted texture."""
    if (
        patch.generated_mesh is None or patch.mesh_crop is None or mesh.shape != patch.mesh_crop.shape
        or mesh.shape not in ((468, 2), (478, 2)) or span < 12 or not np.isfinite(mesh).all()
    ):
        return False
    anchors = mesh_anchors(mesh)
    if np.max(np.linalg.norm(anchors - pose, axis=1)) > 0.09 * span:
        return False
    # A rigid correction moves mesh and detection together. Check the actual
    # sampling grid too, since flow can carry a lid or lip away from the mask.
    local = np.asarray(anchors - (left, top), dtype=np.float32)
    if np.any(local < 0) or np.any(local >= (grid.shape[1] - 1, grid.shape[0] - 1)):
        return False
    sampled = cv2.remap(grid, local[:, None, :], None, cv2.INTER_LINEAR)[:, 0]
    expected = mesh_anchors(patch.generated_mesh)
    limit = 0.12 * np.linalg.norm(expected[1] - expected[0])
    return bool(limit > 0 and np.max(np.linalg.norm(sampled - expected, axis=1)) <= limit)


def _restore_feature_detail(
    face: np.ndarray, alpha: np.ndarray, mesh: np.ndarray, left: int, top: int, span: float,
    *, tracked: bool = False,
) -> None:
    """Restore mid-frequency contrast lost in successive lid/lip and pose warps."""
    gains = (1.0, 1.0, 1.0)
    if tracked:
        # Projected corner distances are roll invariant. As the far eye
        # narrows, a rigid update overstates its detail and the lip edge.
        # Keep the near eye in focus and taper the other two continuously.
        widths = [math.dist(mesh[i], mesh[j]) for i, j in ((33, 133), (362, 263))]
        ratio = min(widths) / max(1.0, *widths)
        reduced = 0.85 * _smoothstep(ratio, 0.60, 0.72)
        gains = (reduced, 0.85, reduced) if widths[0] < widths[1] else (0.85, reduced, reduced)
    for indices, amount, gain_scale in zip(
        (*EYE_CONTOURS, OUTER_LIP_CONTOUR), (0.82, 0.82, 0.48), gains, strict=True,
    ):
        if gain_scale == 0:
            continue
        pts = np.take(mesh, indices, axis=0)
        if not np.isfinite(pts).all():
            continue
        poly = np.rint(pts - (left, top)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(poly)
        if not 9 <= w <= 1.35 * span or not 2 <= h <= 0.85 * span or cv2.contourArea(poly) < 5:
            continue
        sigma = min(2.0, max(1.15, span * 0.020))
        pad = math.ceil(4 * sigma)
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(face.shape[1], x + w + pad), min(face.shape[0], y + h + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        # Camera-only lenses have zero sharpening weight. Avoid three
        # Gaussian passes over a completely hidden eye.
        local_alpha = alpha[y0:y1, x0:x1]
        if cv2.minMaxLoc(local_alpha)[1] <= 0.65:
            continue
        roi = face[y0:y1, x0:x1]
        coverage = np.zeros(roi.shape[:2], np.float32)
        cv2.fillPoly(coverage, [poly], 1.0, offset=(-x0, -y0))
        coverage = cv2.GaussianBlur(coverage, (0, 0), sigma)
        coverage *= np.clip((local_alpha - 0.65) / 0.35, 0, 1)
        # Use only generated luminance, excluding camera texture, sensor
        # noise and high-contrast rims. Limit channel change near edges.
        luma = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        band = cv2.GaussianBlur(luma, (3, 3), 0.55) - cv2.GaussianBlur(luma, (0, 0), sigma)
        magnitude = np.abs(band)
        gain = np.clip((magnitude - 0.6) / 2.0, 0, 1) * coverage
        detail = np.clip(band * amount, -12, 12) * gain
        if indices != OUTER_LIP_CONTOUR and (opening := eye_opening(pts)[1]) > 0.18:
            # Resolve soft edges inside the aperture. Avoid sharpening
            # isolated sensor noise, clipped highlights or the skin.
            edge = np.clip((magnitude - 1.0) / 3.0, 0.0, 1.0) * coverage * coverage
            edge *= np.clip((225.0 - luma) / 35.0, 0, 1)
            edge *= np.clip((luma - 18.0) / 30.0, 0, 1)
            detail = np.clip(detail + edge * band * (0.75 * _smoothstep(opening, 0.18, 0.22)), -12, 12)
        if tracked:
            detail *= gain_scale
        if indices == OUTER_LIP_CONTOUR:
            inner = np.take(mesh, INNER_LIP_CONTOUR, axis=0)
            if np.isfinite(inner).all():
                width, opening = lip_opening(inner)
                if 0.2 * span <= width <= 1.3 * span and 0.06 < opening <= 1.0:
                    # Avoid a second sharpening halo along the teeth. Roll off
                    # reflections and lift only neutral midtones, never the gaps.
                    aperture = np.zeros_like(coverage)
                    contour = np.rint(inner - (left + x0, top + y0)).astype(np.int32)
                    cv2.fillPoly(aperture, [contour], 1.0)
                    if tracked:
                        # Stale contours cannot tell teeth from tongue or glare.
                        detail *= 1.0 - aperture
                    else:
                        aperture *= cv2.GaussianBlur(aperture, (5, 5), 0.9)
                        aperture *= min(1.0, (opening - 0.06) / 0.08)
                        tone = np.clip((175.0 - luma) * 0.17, -12, 9) * enamel_weight(roi)
                        detail += aperture * (tone * coverage - detail)
        delta = np.rint(detail).astype(np.int16)
        _add_luma_delta(roi, delta)


def _eye_alpha(
    alpha: np.ndarray, mesh: np.ndarray, left: int, top: int,
) -> tuple[float | None, float | None]:
    """Mean final blend weights within each visible eyelid, before hand occlusion."""
    def measure(indices: tuple[int, ...]) -> float | None:
        points = np.take(mesh, indices, axis=0)
        if not np.isfinite(points).all():
            return None
        polygon = np.rint(points - (left, top)).astype(np.int32)
        x, y, w, h = cv2.boundingRect(polygon)
        if w < 4 or h < 2 or cv2.contourArea(polygon) < 3:
            return None
        if x < 0 or y < 0 or x + w > alpha.shape[1] or y + h > alpha.shape[0]:
            return None
        local = np.zeros((h, w), np.uint8)
        cv2.fillPoly(local, [polygon], 255, offset=(-x, -y))
        return round(cv2.mean(alpha[y:y + h, x:x + w], mask=local)[0], 4)

    return measure(EYE_CONTOURS[0]), measure(EYE_CONTOURS[1])


def _usable_face_oval(mesh: np.ndarray, eye_span: float) -> np.ndarray | None:
    if mesh.shape not in ((468, 2), (478, 2)):
        return None
    oval = np.take(mesh, FACE_OVAL_CONTOUR, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(oval).all():
        return None
    if int(np.count_nonzero(np.linalg.norm(oval, axis=1) > 1e-3)) < len(FACE_OVAL_CONTOUR):
        return None
    if cv2.contourArea(oval) < 0.40 * eye_span * eye_span:
        return None
    return oval


def _visible_oval_bounds(
    bounds: tuple[int, int, int, int], mesh: np.ndarray, eye_span: float, sigma: float,
) -> tuple[int, int, int, int]:
    """Discard only pixels outside both the oval feather and its sampling halo."""
    oval = _usable_face_oval(mesh, eye_span)
    if oval is None:
        return bounds
    x, y, w, h = cv2.boundingRect(oval)
    # Allow for oval dilation, the two Gaussian supports and half-grid rounding.
    pad = math.ceil(max(3, 0.06 * eye_span) + 4 * max(2, 0.025 * eye_span) + 4 * sigma) + 8
    x0, y0, x1, y1 = bounds
    left = x0 + max(0, (x - pad - x0) // 2) * 2
    top = y0 + max(0, (y - pad - y0) // 2) * 2
    right = x1 - max(0, (x1 - x - w - pad) // 2) * 2
    bottom = y1 - max(0, (y1 - y - h - pad) // 2) * 2
    if min(right - left, bottom - top) < 160:
        return bounds
    return left, top, right, bottom


def _face_oval_weights(
    shape: tuple[int, int], mesh: np.ndarray, left: int, top: int, eye_span: float,
) -> np.ndarray | None:
    """Build the current 36-point border independently of the motion warp."""
    oval = _usable_face_oval(mesh, eye_span)
    if oval is None:
        return None
    h, w = shape
    local = oval - (float(left), float(top))
    pad = max(3, round(0.06 * eye_span))
    sigma = max(1.5, 0.025 * eye_span)
    if min(h, w) >= 160:
        # Low-frequency feather mask: half-grid keeps sub-pixel edge accuracy
        # while cutting fill/dilate/blur work ~4x on close-up ROI.
        sc = 0.5
        sw, sh = max(1, (w + 1) // 2), max(1, (h + 1) // 2)
        poly_s = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillPoly(
            poly_s, [np.round(local * sc * 16.0).astype(np.int32)],
            255, lineType=cv2.LINE_AA, shift=4,
        )
        pad_s = max(1, round(pad * sc))
        k_s = 2 * pad_s + 1
        dil_s = cv2.dilate(
            poly_s, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_s, k_s)),
        )
        soft_s = cv2.GaussianBlur(dil_s, (0, 0), max(1.0, sigma * sc))
        # Keep the same 2:1 sample centres when the tracked width is odd.
        soft = cv2.resize(
            soft_s, (sw * 2, sh * 2), interpolation=cv2.INTER_LINEAR,
        )[:h, :w].astype(np.float32)
    else:
        poly = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(poly, [np.round(local * 16.0).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
        k = 2 * pad + 1
        dil = cv2.dilate(poly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        soft = cv2.GaussianBlur(dil, (0, 0), sigma).astype(np.float32)
    soft *= 1.0 / 255.0
    return soft


def _sample_fitted_face(
    face: np.ndarray, grid: np.ndarray, worker: LensWorker | None,
) -> np.ndarray:
    """Split only output rows. Both halves sample the full face, even at the seam."""
    h, w = grid.shape[:2]
    if (
        worker is not None and h * w >= 65536 and h >= 2
        and face.dtype == np.uint8 and face.shape[2:] == (3,)
    ):
        mid = h // 2
        out = np.empty((h, w, 3), dtype=np.uint8)

        def sample_rows(start: int, stop: int) -> None:
            cv2.remap(
                face, grid[start:stop], None, cv2.INTER_CUBIC,
                dst=out[start:stop], borderMode=cv2.BORDER_REFLECT_101,
            )

        job = worker.submit_if_idle(functools.partial(sample_rows, 0, mid))
        if job is not None:
            try:
                sample_rows(mid, h)
            finally:
                # The input grid may be reused as soon as this call exits.
                job.result()
            return out
    return cv2.remap(face, grid, None, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)


@functools.lru_cache(maxsize=8)
def _forehead_transition(
    brow_bytes: bytes,
    left: int,
    top: int,
    width: int,
    eye_span: float,
) -> np.ndarray | None:
    """Fit the brow line and return per-column transition ends for one brow pose."""
    brows = np.frombuffer(brow_bytes, dtype=np.float32).reshape(-1, 2)
    # Fit in camera coordinates. A cropped ROI must not change the brow line.
    order = np.argsort(brows[:, 0])
    xs, ys = brows[order, 0], brows[order, 1]
    if not math.isfinite(eye_span) or eye_span <= 0 or xs[-1] - xs[0] < 0.5 * eye_span:
        return None
    # Sample the upper envelope (top of each brow arch), then fit a smooth
    # curve across brow x-range.  Six x-bins tolerate roll/pitch corners.
    edges = np.linspace(float(xs[0]), float(xs[-1]), 7)
    env_x: list[float] = []
    env_y: list[float] = []
    for i in range(6):
        sel = (xs >= edges[i]) & ((xs < edges[i + 1]) if i < 5 else True)
        if np.any(sel):
            k = int(np.argmin(ys[sel]))
            env_x.append(float(xs[sel][k]))
            env_y.append(float(ys[sel][k]))
    if len(env_x) < 4:
        return None
    try:
        coef = np.polyfit(
            np.asarray(env_x, dtype=np.float32),
            np.asarray(env_y, dtype=np.float32),
            2 if len(env_x) >= 5 else 1,
        )
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return None
    cols = np.arange(left, left + width, dtype=np.float32)
    # End the transition above both brow arches. Do not extrapolate the
    # quadratic into the temples or blur camera skin back over the brows.
    line = np.polyval(coef, np.clip(cols, env_x[0], env_x[-1]))
    overshoot = max(0.0, float(np.max(np.polyval(coef, xs) - ys)))
    return (line - overshoot - max(2.0, 0.02 * eye_span) - top).astype(np.float32)


def _keep_camera_forehead(
    alpha: np.ndarray, mesh: np.ndarray, left: int, top: int, eye_span: float,
) -> bool:
    """Leave camera hair/forehead above the eyebrow line.

    The generator preserves the target's fringe/forehead, which mixes donor
    skin with the target's hair into blotchy patches.  Above the current
    eyebrows the camera image is already correct and identity-neutral; start
    the generated face at the brow line with a soft transition instead.
    """
    if mesh.shape not in ((468, 2), (478, 2)):
        return False
    brows = np.take(mesh, BROW_CONTOURS[0] + BROW_CONTOURS[1], axis=0).astype(np.float32)
    if not np.isfinite(brows).all():
        return False
    h, w = alpha.shape[:2]
    if h < 4 or w < 4:
        return False
    end = _forehead_transition(brows.tobytes(), int(left), int(top), int(w), float(eye_span))
    if end is None:
        return False
    bottom = min(h, max(0, int(np.ceil(end.max()))))
    if bottom:
        feather = max(4.0, 0.10 * eye_span)
        # Rows above every arch have zero weight. Keep one row of margin
        # at the transition so float32 rounding cannot clip the feather.
        start = min(bottom, max(0, math.floor(float(end.min()) - feather) - 1))
        alpha[:start] = 0
        rows = np.arange(start, bottom, dtype=np.float32)[:, None]
        blend = (rows - end) / feather + 1.0
        np.clip(blend, 0.0, 1.0, out=blend)
        alpha[start:bottom] *= blend * blend * (3.0 - 2.0 * blend)
    return True


def _preserve_revealed_cheeks(
    alpha: np.ndarray,
    mesh: np.ndarray,
    source_view: FaceViewDirection,
    current_view: FaceViewDirection,
    left: int,
    top: int,
    eye_span: float,
) -> tuple[float, float]:
    """Use live skin where the reusable crop saw the cheek at a grazing angle."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return 0.0, 0.0
    from_cos = _CHEEK_NORMALS @ np.asarray(source_view, dtype=np.float32)
    to_cos = _CHEEK_NORMALS @ np.asarray(current_view, dtype=np.float32)
    # cos(65°) is about 0.42. Fade only when the old view had a narrow
    # projection of the cheek and the current frame exposes appreciably more.
    narrow = np.clip((0.42 - from_cos) / 0.36, 0.0, 1.0)
    revealed = np.clip((to_cos - from_cos - 0.12) / 0.25, 0.0, 1.0)
    strengths = narrow * revealed
    applied = [0.0, 0.0]
    for side, indices in enumerate(_PROFILE_CHEEKS):
        strength = float(strengths[side])
        if not strength > 0.05:
            continue
        contour = np.take(mesh, indices, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(contour).all() or np.any(np.linalg.norm(contour, axis=1) < 1e-3):
            continue
        hull = cv2.convexHull(contour).reshape(-1, 2)
        if not 0.02 * eye_span**2 <= cv2.contourArea(hull) <= 1.25 * eye_span**2:
            continue
        feather = max(3, min(12, round(0.07 * eye_span)))
        _preserve_camera_region(alpha, hull, left, top, strength, margin=0, feather=feather)
        applied[side] = strength
    return applied[0], applied[1]


def _adapt_live_lighting(
    warped_roi: np.ndarray, camera_roi: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """Gently adapt swapped skin brightness/tone to the current live camera frame."""
    h, w = alpha.shape[:2]
    if min(h, w) < 16 or warped_roi.dtype != np.uint8:
        return warped_roi
    # A strided sample changes phase as the face moves by even one pixel.
    # Accumulate all visible pixels in native code to avoid tint flicker.
    step = max(1, int(np.ceil(max(h, w) / 64.0)))
    sel = cv2.compare(alpha, 0.70, cv2.CMP_GT)
    if cv2.countNonZero(sel) < 24 * step**2:
        return warped_roi
    w_mean, w_std = cv2.meanStdDev(warped_roi, mask=sel)
    c_mean, c_std = cv2.meanStdDev(camera_roi, mask=sel)
    # Per-channel affine transfer in BGR via one 256-entry LUT: equivalent
    # brightness/tone adaptation without two full-ROI BGR<->LAB conversions.
    bins = np.arange(256, dtype=np.float32)
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    bins_u8 = np.arange(256, dtype=np.uint8)
    identity = True
    for ch in range(3):
        wm, cm = float(w_mean[ch, 0]), float(c_mean[ch, 0])
        ws, cs = float(w_std[ch, 0]), float(c_std[ch, 0])
        gain = (
            1.0 + 0.42 * (float(np.clip(cs / ws, 0.78, 1.25)) - 1.0)
            if ws > 2.0 and cs > 2.0
            else 1.0
        )
        shift = float(np.clip((cm - wm) * 0.42, -18.0, 18.0))
        mapped = np.clip((bins - wm) * gain + wm + shift, 0.0, 255.0)
        col = np.rint(mapped).astype(np.uint8)
        lut[:, 0, ch] = col
        if identity and not np.array_equal(col, bins_u8):
            identity = False
    if identity:
        return warped_roi
    return cv2.LUT(warped_roi, lut)


def _add_cheek_detail(
    face: np.ndarray, camera: np.ndarray, alpha: np.ndarray, mesh: np.ndarray, left: int, top: int
) -> None:
    """Restore fine luminance from the paired camera frame within visible cheek skin."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return
    height, width = alpha.shape
    margin = 5  # Radius of the wider blur below.
    for indices in CHEEK_CONTOURS:
        contour = np.take(mesh, indices, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(contour).all():
            continue
        contour -= (left, top)
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 2 * margin + 4 or cv2.contourArea(contour) < 0.38 * w * h:
            continue
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
        if min(x1 - x0, y1 - y0) < 2 * margin + 1:
            continue
        area = np.s_[y0:y1, x0:x1]
        region = np.zeros((y1 - y0, x1 - x0), np.uint8)
        local = np.round(contour - (x0, y0)).astype(np.int32)
        cv2.fillPoly(region, [local], 255)
        skin = cv2.bitwise_and(region, cv2.compare(alpha[area], 0.75, cv2.CMP_GE))
        core = cv2.erode(skin, _CHEEK_KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        cx, cy, cw, ch = cv2.boundingRect(core)
        if not cw:
            continue
        # The erosion guarantees five real neighbours on every side.
        # Both the coarse blur and fine blur + grain filter reach exactly
        # that far. Keep this halo for filtering, write only the visible box.
        x0, y0 = x0 + cx, y0 + cy
        sample = camera[y0 - margin:y0 + ch + margin, x0 - margin:x0 + cw + margin]
        inner = np.s_[margin:-margin, margin:-margin]
        luma = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        fine = cv2.GaussianBlur(luma, (5, 5), 0.65)
        coarse = cv2.GaussianBlur(luma, (11, 11), 2.0)
        detail = cv2.subtract(fine[inner], coarse[inner], dtype=cv2.CV_32F)
        # Strong edges can be glasses, hair or a shadow. Keep only gentle detail.
        gain = np.clip((10.0 - np.abs(detail)) / 5.0, 0.0, 1.0)
        # Suppress fine-grained camera noise before adding cheek detail.
        # Structured skin variation survives the small blur more consistently.
        grain = cv2.blur(cv2.absdiff(luma, fine).astype(np.float32), (7, 7))
        gain *= np.clip((3.0 - grain[inner]) / 1.8, 0.12, 1.0)
        core = core[cy:cy + ch, cx:cx + cw]
        feather = cv2.GaussianBlur(core, (5, 5), 1.0, borderType=cv2.BORDER_CONSTANT) / 255.0
        feather[core == 0] = 0.0
        correction = np.rint(detail * gain * feather * 0.9).astype(np.int16)
        _add_luma_delta(face[y0:y0 + ch, x0:x0 + cw], correction)


def correct_stale_pose_transform(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray,
    *,
    max_rotation_deg: float = 25.0,
    min_scale: float = 0.85,
    max_scale: float = 1.18,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Ước lượng correction similarity (xoay+scale+tịnh tiến) cho detection stale.

    Khác correction translation-only trước đây, hàm này theo dõi cụm feature
    trong vùng mặt bằng Lucas–Kanade hai chiều rồi fit ``estimateAffinePartial2D``
    (RANSAC). Trả ``(pts5 đã hiệu chỉnh, ma trận 2×3 hệ toạ độ khung đầy đủ)`` —
    ma trận dùng để hiệu chỉnh luôn mesh/bbox cùng phép biến đổi. Trả ``None``
    khi chuyển động không tin được (quá nhanh, thiếu feature, không nhất quán);
    caller phải fail-closed thay vì dùng mốc cũ không bù.
    """
    if (
        previous_bgr.shape != current_bgr.shape
        or previous_bgr.ndim != 3
        or previous_bgr.shape[2] != 3
        or previous_bgr.dtype != np.uint8
        or current_bgr.dtype != np.uint8
    ):
        return None
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (5, 2) or not np.isfinite(pts).all():
        return None
    eye_axis = pts[1] - pts[0]
    eye_span = float(np.linalg.norm(eye_axis))
    x, y, w, h = bbox
    if eye_span < 8.0 or min(w, h) <= 0:
        return None

    frame_height, frame_width = previous_bgr.shape[:2]
    padding = max(12, round(0.55 * eye_span))
    left, top = max(0, x - padding), max(0, y - padding)
    right, bottom = min(frame_width, x + w + padding), min(frame_height, y + h + padding)
    width, height = right - left, bottom - top
    if min(width, height) < 24:
        return None
    scale = min(1.0, 128.0 / max(width, height))
    size = (max(24, round(width * scale)), max(24, round(height * scale)))

    before = previous_bgr[top:bottom, left:right]
    after = current_bgr[top:bottom, left:right]
    if scale < 1.0:
        before = cv2.resize(before, size, interpolation=cv2.INTER_LINEAR)
        after = cv2.resize(after, size, interpolation=cv2.INTER_LINEAR)
    before = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)

    # Chỉ lấy feature TRONG vùng mặt (ellipse theo bbox): feature nền tĩnh trong
    # vùng padding sẽ kéo estimation về phép đồng nhất và làm mất rotation/scale.
    box_in_crop = np.array(
        ((x - left) * scale, (y - top) * scale, w * scale, h * scale), dtype=np.float32
    )
    feature_mask = np.zeros(size[::-1], np.uint8)
    cx = box_in_crop[0] + box_in_crop[2] / 2.0
    cy = box_in_crop[1] + box_in_crop[3] / 2.0
    cv2.ellipse(
        feature_mask,
        (round(cx), round(cy)),
        (max(4, round(box_in_crop[2] * 0.52)), max(4, round(box_in_crop[3] * 0.58))),
        0, 0, 360, 255, -1,
    )
    margin = 4
    feature_mask[:margin, :] = 0
    feature_mask[-margin:, :] = 0
    feature_mask[:, :margin] = 0
    feature_mask[:, -margin:] = 0
    corners = cv2.goodFeaturesToTrack(
        before, maxCorners=40, qualityLevel=0.008,
        minDistance=max(4.0, 0.045 * min(size)), mask=feature_mask,
    )
    if corners is None or len(corners) < 8:
        return None
    start = corners.reshape(-1, 2).astype(np.float32)

    lk = {
        "winSize": (15, 15),
        "maxLevel": 1,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 0.03),
    }
    try:
        moved, status, error = cv2.calcOpticalFlowPyrLK(before, after, start, None, **lk)
        valid = status.ravel().astype(bool) & np.isfinite(moved).all(axis=1)
        valid &= (error.ravel() <= 20.0) & ((moved >= 0) & (moved < size)).all(axis=1)
        if np.count_nonzero(valid) < 8:
            return None
        start_v, end_v = start[valid], moved[valid]
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(after, before, end_v, None, **lk)
    except cv2.error:
        return None
    stable = back_status.ravel().astype(bool) & (np.linalg.norm(back - start_v, axis=1) <= 1.25)
    if np.count_nonzero(stable) < 8:
        return None
    src, dst = start_v[stable], end_v[stable]
    try:
        mat_s, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
    except cv2.error:
        return None
    if mat_s is None or inliers is None:
        return None
    inl = inliers.ravel().astype(bool)
    if np.count_nonzero(inl) < max(8, round(0.5 * len(src))):
        return None

    # Kiểm tra biên độ similarity trong scaled space (bất biến với uniform scale).
    a = np.asarray(mat_s[:, :2], dtype=np.float64)
    det = float(np.linalg.det(a))
    if det <= 0.0:
        return None
    est_scale = float(np.sqrt(det))
    est_rot = float(np.degrees(np.arctan2(a[1, 0], a[0, 0])))
    if not (min_scale <= est_scale <= max_scale):
        return None
    if abs(est_rot) > max_rotation_deg:
        return None

    # Quy đổi về hệ toạ độ khung đầy đủ: q = (p - o)·s; q' = A·q + b
    # → p' = A·p + (b/s + o − A·o). Phần tuyến tính A bất biến với uniform scale.
    origin = np.array((left, top), dtype=np.float64)
    b = np.asarray(mat_s[:, 2], dtype=np.float64)
    t_full = b / scale + origin - a @ origin
    mat_full = np.hstack([a, t_full[:, None]]).astype(np.float32)

    ones = np.ones((5, 1), dtype=np.float32)
    corrected = (np.hstack([pts.astype(np.float32), ones]) @ mat_full.T).astype(np.float32)
    shift_mag = float(np.mean(np.linalg.norm(corrected - pts, axis=1)))
    if shift_mag > 1.1 * eye_span:
        return None
    if np.any((corrected < -4) | (corrected >= (frame_width + 4, frame_height + 4))):
        return None
    return corrected, mat_full


def correct_stale_face_pose(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray,
) -> np.ndarray | None:
    """Mốc 5 điểm đã hiệu chỉnh rotation/scale/translation cho detection stale.

    ``None`` nghĩa là correction không tin được — caller KHÔNG được dùng mốc cũ
    không bù (fail-closed), khác với hành vi translation-only trước đây.
    """
    result = correct_stale_pose_transform(previous_bgr, current_bgr, bbox, landmarks)
    return None if result is None else result[0]


@dataclass
class _Patched:
    """Mặt đã swap + 5 mốc tại thời điểm swap (hỗ trợ cả crop sạch lẫn ảnh đã ghép)."""

    face_rgb: np.ndarray  # crop mặt đã swap (BGR)
    box: tuple[int, int, int, int]  # (x, y, w, h) trong ảnh gốc (chế độ legacy)
    pts: np.ndarray  # (5, 2) mốc trong hệ toạ độ face_rgb
    mask: np.ndarray | None = None  # mask ngữ nghĩa [0, 1] trong hệ toạ độ face_rgb
    mask_bounds: tuple[int, int, int, int] | None = None  # (x, y, w, h) in the crop
    rim: np.ndarray | None = None  # mask gọng kính đã giãn [0, 1] trong hệ toạ độ crop
    orig_pts: np.ndarray | None = None  # (5, 2) mốc hệ toạ độ khung gốc lúc swap
    is_clean_crop: bool = False  # True nếu face_rgb là crop sinh thuần (chưa pha nền)
    motion_ref: np.ndarray | None = None
    motion_support: np.ndarray | None = None
    mesh_crop: np.ndarray | None = None
    fit_offsets: np.ndarray | None = None
    generated_lip_opening: float | None = None
    generated_anchors: np.ndarray | None = None
    generated_mesh: np.ndarray | None = None
    mesh_view: FaceViewDirection | None = None
    mesh_depth: np.ndarray | None = None
    surface_reference: FaceSurfaceReference | None = None
    frame_to_crop: np.ndarray | None = None


class FaceTrackerCompositor:
    """Dán mặt đã swap (lần trước) lên khung camera mới theo mốc hiện tại."""

    def __init__(
        self,
        *,
        max_jump: float = 0.45,
        pad: float = 0.35,
        smooth: bool = False,
        max_missed_frames: int = 0,
        hold_grace: int = 0,
        fade_seconds: float = 0.18,
        live_relight: bool = False,
        eyewear: EyewearConfig | None = None,
        parallel_lenses: bool = False,
        pose_gate: PoseDeltaGate | None = None,
        model_eyes: bool | None = None,
        coherent_3d_mode: bool | None = None,
        full_face: bool = False,
        fast_preview: bool = False,
    ) -> None:
        self._patched: _Patched | None = None
        if coherent_3d_mode is None:
            coherent_3d_mode = (
                os.environ.get("IMAGEGUARD_LIVE_3D_PIPELINE", "v1").strip().lower() == "v2"
            )
        self.coherent_3d_mode = bool(coherent_3d_mode)
        self._fast_preview = fast_preview and self.coherent_3d_mode
        self._blend_workspace = None
        self.full_face = full_face or self.coherent_3d_mode
        self._pose_gate = pose_gate if pose_gate is not None else PoseDeltaGate.from_env()
        self.max_jump = float(max_jump)  # tỷ lệ so với khoảng cách 2 mắt
        self.pad = float(pad)
        self._smooth = bool(smooth)
        self._live_relight = bool(live_relight)
        lens_mode = os.environ.get("IMAGEGUARD_LIVE_RECHECK_LENSES", "tracked" if parallel_lenses else "0")
        self._lens_worker: LensWorker | None = None
        self._lens_confirmed_at: float | None = None
        self._brow_history: BrowHistory = {}
        self._lens_confirmed_eyes: np.ndarray | None = None
        self.eyewear = eyewear or EyewearConfig(
            # Keep the whole real lens/rim from camera so generated glasses
            # cannot be drawn a second time inside clear lenses. Generated
            # pixels fill the face around the glasses; an obstruction still
            # protects the full lens. rim_only stays opt-in for explicit
            # callers (e.g. tests/diagnostics that request generated eyes).
            rim_only=False,
            recheck_obstruction=self.full_face,
            keep_lenses=os.environ.get("IMAGEGUARD_LIVE_KEEP_LENSES", "1") == "1",
            follow_bridge=os.environ.get("IMAGEGUARD_LIVE_FOLLOW_BRIDGE", "1") == "1",
            recheck_lenses=lens_mode == "1",
            parallel_recheck=lens_mode in ("parallel", "tracked"),
            parallel_tracked=lens_mode == "tracked",
            recover_motion=os.environ.get("IMAGEGUARD_LIVE_BLURRED_RIMS", "1") == "1",
            recover_profile=os.environ.get("IMAGEGUARD_LIVE_PROFILE_RIMS", "1") == "1",
            turn_bridge=os.environ.get("IMAGEGUARD_LIVE_TURN_BRIDGE", "1") == "1",
            compact_lenses=os.environ.get("IMAGEGUARD_LIVE_COMPACT_LENSES", "1") == "1",
            keep_temples=os.environ.get("IMAGEGUARD_LIVE_KEEP_TEMPLES", "1") == "1",
            recover_eye_texture=os.environ.get("IMAGEGUARD_LIVE_EYE_TEXTURE", "1") == "1",
        )
        self._closeup_render = live_closeup_render_enabled(
            coherent_3d_mode=self.coherent_3d_mode
        )
        self._closeup_active = False
        self._sh_relighter: Any = None
        self._sh_ratio_small: np.ndarray | None = None
        self._sh_normals_cache: tuple[Any, ...] | None = None
        self._sh_step = 0
        self._blink_detail = live_blink_detail_enabled()
        self._model_eyes = (
            bool(model_eyes)
            if model_eyes is not None
            else os.environ.get("IMAGEGUARD_LIVE_MODEL_EYES", "1") == "1"
        )
        self._model_smile = os.environ.get("IMAGEGUARD_LIVE_MODEL_SMILE", "1") == "1"
        self._keep_hairline = os.environ.get("IMAGEGUARD_LIVE_KEEP_HAIRLINE", "1") == "1"
        self._max_missed = max(0, int(max_missed_frames))
        self._missed = 0
        self._last_pts: np.ndarray | None = None
        self._last_pts_ts: float | None = None
        self._confirmed_pose: tuple[np.ndarray, float] | None = None
        # A lost track breaks velocity continuity even while the jump guard
        # still needs the last confirmed pose to reject an unrelated face.
        self._velocity_anchor: tuple[np.ndarray, float] | None = None
        self._jump_pending = False
        self._last_filter_ts: float | None = None
        # W5 (12/2026): số khung liên tiếp được ngoại suy mốc theo vận tốc thay vì
        # flash khung thật khi mốc nhảy xa/mất dấu (0 = hành vi cũ).
        self._hold_grace = max(0, int(hold_grace))
        self._grace_left = 0
        self._vel: np.ndarray | None = None
        # W5 (12/2026): crossfade giữa crop cũ và crop mới trong fade_seconds để
        # mặt không "bật" mỗi lần swap cập nhật (~0,6 s/lần trên CPU).
        self.fade_s = max(0.0, float(fade_seconds))
        self._prev_patched: _Patched | None = None
        self._swap_ts: float | None = None
        self._motion_flow: cv2.DISOpticalFlow | None = None
        self._lm_filter = (
            OneEuroLandmarkFilter(min_cutoff=6.0, beta=0.65, fps=30.0)
            if self._smooth
            else None
        )
        self.stats = {"frames": 0, "pasted": 0, "held_back": 0}
        self.last_decision: dict[str, object] = {}
        self._decision: dict[str, object] = {}

    @property
    def pose_gate(self) -> PoseDeltaGate:
        """Cổng lệch góc nhìn hiện hành (W6)."""
        return self._pose_gate

    def set_pose_gate(self, gate: PoseDeltaGate) -> None:
        """Cập nhật trực tiếp ``PoseDeltaGate`` lúc chạy mà không cần reset texture."""
        self._pose_gate = gate

    def reset(self) -> None:
        self._blend_workspace = None
        self._brow_history.clear()
        self._lens_confirmed_at = None
        self._lens_confirmed_eyes = None
        if self._lens_worker is not None:
            self._lens_worker.close()
            self._lens_worker = None
        self._patched = None
        self._closeup_active = False
        if self._sh_relighter is not None:
            self._sh_relighter.reset()
        self._sh_ratio_small = None
        self._sh_normals_cache = None
        self._sh_step = 0
        self._missed = 0
        self._last_pts = None
        self._last_pts_ts = None
        self._confirmed_pose = None
        self._velocity_anchor = None
        self._jump_pending = False
        self._last_filter_ts = None
        self._grace_left = 0
        self._vel = None
        self._prev_patched = None
        self._swap_ts = None
        self._motion_flow = None
        if self._lm_filter is not None:
            self._lm_filter.reset()
        self.stats = {"frames": 0, "pasted": 0, "held_back": 0}

    def _update_velocity(self, cur: np.ndarray, now: float) -> None:
        """EMA vận tốc mốc (px/s) từ các khung dán thành công liền trước."""
        if self.coherent_3d_mode:
            # A prediction advances _last_pts but isn't a measurement. A
            # shorter interval on recovery can turn its error into a reversal.
            previous = self._velocity_anchor
            if previous is None or self._jump_pending or not 1.0 / 240.0 < now - previous[1] < 0.5:
                self._vel = None
            else:
                inst = (cur - previous[0]) / (now - previous[1])
                if self._vel is None or self._last_pts_ts != previous[1]:
                    self._vel = inst
                else:
                    self._vel = 0.5 * (inst + self._vel)
        elif self._last_pts is not None and self._last_pts_ts is not None:
            dt = now - self._last_pts_ts
            if 1.0 / 240.0 < dt < 0.5:
                inst = (cur - self._last_pts) / dt
                self._vel = inst if self._vel is None else 0.5 * (inst + self._vel)
        self._last_pts_ts = now

    def _extrapolate(self, now: float) -> np.ndarray:
        """Ngoại suy mốc theo vận tốc gần nhất để bám đà quay đầu trong hạn mức grace."""
        dt = 1.0 / 24.0
        if self._last_pts_ts is not None:
            dt = min(0.25, max(1.0 / 120.0, now - self._last_pts_ts))
        if self.coherent_3d_mode and (
            self._velocity_anchor is None or now - self._velocity_anchor[1] >= 0.5
        ):
            self._vel = None
        vel = (
            self._vel
            if self._vel is not None
            else np.zeros_like(self._last_pts, dtype=np.float32)
        )
        cur = self._last_pts + vel * dt
        self._grace_left = max(0, self._grace_left - 1)
        self._last_pts = cur.copy()
        self._last_pts_ts = now
        return cur

    def update(
        self,
        swapped_bgr: np.ndarray,
        landmarks: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        face_crop: np.ndarray | None = None,
        crop_mat: np.ndarray | None = None,
        crop_mask: np.ndarray | None = None,
        crop_rim: np.ndarray | None = None,
        motion_ref: np.ndarray | None = None,
        mesh_landmarks: np.ndarray | None = None,
        crop_fit_offsets: np.ndarray | None = None,
        generated_lip_opening: float | None = None,
        generated_anchors: np.ndarray | None = None,
        generated_mesh: np.ndarray | None = None,
        mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None,
    ) -> None:
        """Ghi nhận kết quả swap mới.

        Ưu tiên dùng cặp ``face_crop`` + ``crop_mat`` + ``crop_mask`` (crop sinh thuần
        từ generator, chưa pha nền/kính) để tránh bóng ma kép khi đầu chuyển động và
        chỉ làm mờ biên đúng một lần. Giữ nguyên đường cắt từ ``swapped_bgr`` cho
        caller cũ.
        """
        pts = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
        if not np.isfinite(pts).all():
            return
        # The new texture can come from an older inference frame. Keep a live
        # position and its remaining hold budget until tracking is lost.
        if self._last_pts is None or (
            self._missed >= self._max_missed and self._grace_left == 0
        ):
            self._last_pts = pts.copy()
            self._last_pts_ts = time.perf_counter()
            self._velocity_anchor = None
            self._missed = 0
            self._grace_left = self._hold_grace
            self._vel = None
        if self.fade_s > 0.0 and self._patched is not None and self._patched.is_clean_crop:
            self._prev_patched = self._patched
            self._swap_ts = time.perf_counter()
        else:
            self._prev_patched = None
            self._swap_ts = None
        if (
            face_crop is not None
            and crop_mat is not None
            and isinstance(face_crop, np.ndarray)
            and face_crop.ndim == 3
            and face_crop.size > 0
        ):
            mat_a = np.asarray(crop_mat, dtype=np.float32).reshape(2, 3)
            ones = np.ones((5, 1), dtype=np.float32)
            pts_crop = (np.hstack([pts, ones]) @ mat_a.T).astype(np.float32)
            ch, cw = face_crop.shape[:2]
            m_clean: np.ndarray | None = None
            if crop_mask is not None and crop_mask.shape[:2] == (ch, cw):
                m_clean = np.clip(
                    np.asarray(crop_mask, dtype=np.float32), 0.0, 1.0
                )
            motion_support = None
            if (
                self.fade_s == 0.0
                and ch == cw
                and m_clean is not None
                and motion_ref is not None
                and motion_ref.shape == (LIVE_MOTION_SIZE, LIVE_MOTION_SIZE)
                and motion_ref.dtype == np.uint8
            ):
                motion_support = (
                    cv2.resize(
                        m_clean,
                        (LIVE_MOTION_SIZE, LIVE_MOTION_SIZE),
                        interpolation=cv2.INTER_AREA,
                    )
                    > 0.4
                )
            r_clean: np.ndarray | None = None
            if (
                crop_rim is not None
                and crop_rim.shape[:2] == (ch, cw)
                and float(np.max(crop_rim)) > 0.05
            ):
                r_clean = np.clip(
                    np.asarray(crop_rim, dtype=np.float32), 0.0, 1.0
                )
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                r_clean = cv2.dilate(r_clean, kernel)
            fit_offsets = None
            if (
                self.fade_s == 0.0 and crop_fit_offsets is not None
                and crop_fit_offsets.shape == (ch, cw, 2)
                and crop_fit_offsets.dtype == np.float32 and np.isfinite(crop_fit_offsets).all()
            ):
                fit_offsets = crop_fit_offsets.copy()
                if self.coherent_3d_mode:
                    fit_offsets = _ordered_offsets(fit_offsets)
            self._patched = _Patched(
                face_rgb=np.ascontiguousarray(face_crop).copy(),
                box=(0, 0, cw, ch),
                pts=pts_crop,
                mask=m_clean,
                mask_bounds=(
                    cv2.boundingRect(cv2.compare(m_clean, 0.0, cv2.CMP_GT))
                    if self.fade_s == 0.0 and m_clean is not None and mesh_landmarks is not None
                    else None
                ),
                rim=r_clean,
                orig_pts=pts.copy(),
                is_clean_crop=True,
                frame_to_crop=mat_a.copy(),
                fit_offsets=fit_offsets,
                generated_lip_opening=generated_lip_opening if self.fade_s == 0.0 else None,
                generated_anchors=(
                    generated_anchors.astype(np.float32)
                    if self.fade_s == 0.0
                    and generated_anchors is not None
                    and generated_anchors.shape == (len(TEXTURE_ANCHORS), 2)
                    and np.isfinite(generated_anchors).all()
                    else None
                ),
                generated_mesh=(
                    generated_mesh.astype(np.float32)
                    if self.fade_s == 0.0
                    and generated_mesh is not None
                    and generated_mesh.shape in ((468, 2), (478, 2))
                    and np.isfinite(generated_mesh).all()
                    else None
                ),
                mesh_view=mesh_view if self.fade_s == 0.0 else None,
                mesh_depth=(
                    np.asarray(mesh_depth, dtype=np.float32) * np.linalg.norm(mat_a[0, :2])
                    if self.fade_s == 0.0
                    and mesh_landmarks is not None and mesh_depth is not None
                    and mesh_depth.shape == (len(mesh_landmarks),)
                    and np.isfinite(mesh_depth).all()
                    else None
                ),
                motion_ref=motion_ref.copy() if motion_support is not None else None,
                motion_support=motion_support,
                mesh_crop=(
                    cv2.transform(mesh_landmarks[None], mat_a)[0]
                    if mesh_landmarks is not None
                    and mesh_landmarks.shape in ((468, 2), (478, 2))
                    and np.isfinite(mesh_landmarks).all()
                    else None
                ),
            )
            return

        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        eye = float(np.linalg.norm(pts[1] - pts[0])) or 1.0
        r = eye * 2.15 + 4.0
        h, w = swapped_bgr.shape[:2]
        x0, y0 = int(max(0, cx - r)), int(max(0, cy - r))
        x1, y1 = int(min(w, cx + r)), int(min(h, cy + r))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        mask_crop: np.ndarray | None = None
        if mask is not None and mask.shape[:2] == swapped_bgr.shape[:2]:
            mask_crop = np.clip(
                np.asarray(mask[y0:y1, x0:x1], dtype=np.float32), 0.0, 1.0
            )
        self._patched = _Patched(
            face_rgb=swapped_bgr[y0:y1, x0:x1].copy(),
            box=(x0, y0, x1 - x0, y1 - y0),
            pts=pts - np.array([x0, y0], dtype=np.float32),
            mask=mask_crop,
            orig_pts=pts.copy(),
            is_clean_crop=False,
        )

    def _live_motion_maps(
        self,
        frame_bgr: np.ndarray,
        p: _Patched,
        crop_to_frame: np.ndarray,
        crop_to_roi: np.ndarray,
        roi_size: tuple[int, int],
        mesh_landmarks: np.ndarray | None = None,
        mesh_current: bool = False,
        mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None,
        render_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Estimate the residual motion after the global five-point alignment."""
        if p.motion_ref is None or p.motion_support is None:
            return None
        n = LIVE_MOTION_SIZE
        scale = p.face_rgb.shape[1] / n
        to_frame = crop_to_frame.copy()
        # Match the pixel-center convention of the downsampled reference.
        to_frame[:, 2] += to_frame[:, :2].sum(axis=1) * (scale - 1.0) / 2.0
        to_frame[:, :2] *= scale
        frame_to_grid = cv2.invertAffineTransform(to_frame)
        fitted = False
        estimated_motion = not mesh_current
        if mesh_current:
            inverse = self._mesh_motion(p, mesh_landmarks, frame_to_grid, True)
            if mesh_landmarks is not None and mesh_depth is not None and mesh_view is not None:
                corrected = self._surface_motion(
                    p, mesh_landmarks, mesh_depth, mesh_view, frame_to_grid, inverse
                )
                if corrected is not None and corrected is not inverse:
                    inverse = corrected
                    self._decision["surface_motion"] = True
                # Count only a fitted generated face with depth on both poses.
                # Optical flow alone cannot certify the current facial geometry.
                fitted = (
                    corrected is not None and p.mesh_crop is not None and p.mesh_depth is not None
                    and p.mesh_view is not None and p.generated_mesh is not None
                    and p.fit_offsets is not None
                    and mesh_landmarks.shape == p.mesh_crop.shape
                    and mesh_depth.shape == p.mesh_depth.shape
                    and bool(np.isfinite(mesh_depth).all())
                )
            if inverse is None:
                # The mesh belongs to this frame but could not drive the
                # warp. The residual now comes from optical flow alone.
                estimated_motion = True
                # Fallback flow reads the native camera. Only the mask and
                # motion grid use scaled coordinates during a close-up.
                sample = to_frame
                if render_scale != 1.0:
                    sample = to_frame.copy()
                    sample[:, 2] += 0.5 * (1.0 - render_scale)
                    sample /= render_scale
                inverse = self._flow_motion(frame_bgr, p.motion_ref, p.motion_support, sample)
        else:
            # Stale mesh is only a similarity-transformed copy of the texture mesh:
            # its TPS residual is near-identity and would hide the real mouth/eye
            # motion. Prefer residual optical flow against the texture reference;
            # fall back to the rigid-corrected mesh TPS if flow is unreliable.
            inverse = self._flow_motion(frame_bgr, p.motion_ref, p.motion_support, to_frame)
            if inverse is None:
                inverse = self._mesh_motion(p, mesh_landmarks, frame_to_grid, False)
        if inverse is None:
            return None
        # Repair a compressed or stretched cheek locally in both pipelines.
        # Smoothing the entire motion field also moves the opposite eye.
        # Estimated motion needs the stricter area bounds even on a fresh frame.
        if self.full_face:
            inverse = _ordered_offsets(inverse, local_motion=True, tracked=estimated_motion)
        to_roi = to_frame.copy()
        to_roi[:, 2] += crop_to_roi[:, 2] - crop_to_frame[:, 2]
        # Continue displacement across the padded crop. A jump to zero
        # can fold the grid in the feather and displace the whole face.
        # The separate alpha warp still uses zero outside its support.
        # Only the interleaved warp is transient. The two coordinate
        # maps must survive subsequent grid checks, lighting and blending.
        w, h = roi_size
        dst = None
        if self._blend_workspace is not None and inverse.dtype == np.float32:
            scratch = self._blend_workspace.borrow(h, w)
            if scratch is not None:
                dst = scratch[0].ravel()[:2 * h * w].reshape(h, w, 2)
        warped = cv2.warpAffine(
            inverse, to_roi, roi_size, dst=dst, flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE if self.full_face else cv2.BORDER_CONSTANT,
        )
        maps = None if dst is None else (np.empty((h, w), np.float32), np.empty((h, w), np.float32))
        offset_x, offset_y = cv2.split(warped, maps)
        del warped
        matrix = cv2.invertAffineTransform(crop_to_roi)
        rows = np.arange(roi_size[1], dtype=np.float32)[:, None]
        cols = np.arange(roi_size[0], dtype=np.float32)
        offset_x *= scale
        offset_y *= scale
        offset_x += matrix[0, 0] * cols + matrix[0, 2]
        offset_x += matrix[0, 1] * rows
        offset_y += matrix[1, 0] * cols + matrix[1, 2]
        offset_y += matrix[1, 1] * rows
        self._decision["fit_3d"] = fitted
        return offset_x, offset_y

    @staticmethod
    def _surface_motion(
        patch: _Patched, mesh: np.ndarray, depth: np.ndarray, view: FaceViewDirection,
        frame_to_grid: np.ndarray, fallback: np.ndarray | None,
    ) -> np.ndarray | None:
        if (
            patch.mesh_crop is None or patch.mesh_depth is None or patch.mesh_view is None
            or depth.shape != (len(mesh),) or mesh.shape != patch.mesh_crop.shape
        ):
            return None
        cosine = np.clip(np.dot(patch.mesh_view, view), -1.0, 1.0)
        if not np.isfinite(cosine):
            return None
        # Use the depth field during a change of viewpoint. A graded handoff
        # avoids a visible jump when the head begins to turn.
        strength = _smoothstep(float(np.degrees(np.arccos(cosine))), 5.0, 15.0)
        if strength == 0.0 and fallback is not None:
            # Same view: the existing mesh map is sufficient. Reserve None for
            # invalid geometry or a failed surface fit during a change of view.
            return fallback
        scale = LIVE_MOTION_SIZE / patch.face_rgb.shape[1]
        xy = cv2.transform(mesh[None], frame_to_grid)[0]
        if fallback is None:
            # A large expression change can invalidate the sparse fit at almost
            # the same viewing angle. Use surface correspondence where it is
            # still visible, with rigid placement outside the observed surface.
            before = (patch.mesh_crop + 0.5) * scale - 0.5
            offset = np.linalg.norm(xy - before, axis=1)
            deformation = max(float(np.median(offset[list(group)])) for group in (
                OUTER_LIP_CONTOUR, FACE_OVAL_CONTOUR, *CHEEK_CONTOURS,
            ))
            strength = max(strength, _smoothstep(deformation, 1.5, 5.0))
            if strength == 0.0:
                return None
            fallback = np.zeros((LIVE_MOTION_SIZE, LIVE_MOTION_SIZE, 2), dtype=np.float32)
        if patch.surface_reference is None:
            source = np.column_stack((
                (patch.mesh_crop + 0.5) * scale - 0.5, patch.mesh_depth * scale,
            ))
            patch.surface_reference = FaceSurfaceReference.from_points(source, LIVE_MOTION_SIZE)
        if patch.surface_reference is None:
            return None
        depth = depth * np.linalg.norm(frame_to_grid[0, :2])
        return patch.surface_reference.correct_motion(fallback, np.column_stack((xy, depth)), strength)

    @staticmethod
    def _mesh_motion(
        patch: _Patched,
        mesh: np.ndarray | None,
        frame_to_grid: np.ndarray,
        mesh_current: bool,
    ) -> np.ndarray | None:
        if mesh is None or patch.mesh_crop is None or mesh.shape != patch.mesh_crop.shape:
            return None
        n = LIVE_MOTION_SIZE
        scale = patch.face_rgb.shape[1] / n
        prior_mesh = (patch.mesh_crop + 0.5) / scale - 0.5
        current_mesh = cv2.transform(mesh[None], frame_to_grid)[0]
        prior = np.take(prior_mesh, MESH_CONTROL_POINTS, axis=0)
        current = np.take(current_mesh, MESH_CONTROL_POINTS, axis=0)
        change = np.linalg.norm(prior - current, axis=1)
        inliers = mesh_fit_inliers(
            change,
            (0.18 if mesh_current else 0.12) * n,
            allow_perimeter_change=mesh_current,
        )
        if inliers is None:
            return None
        prior, current = prior[inliers], current[inliers]
        if mesh_current:
            # Global placement is already in frame_to_grid. Do not amplify
            # subpixel residuals through a TPS solve on an otherwise still
            # face. Check every vertex, including lids, irises and lips.
            if (
                np.isfinite(current_mesh).all() and np.isfinite(prior_mesh).all()
                and np.max(np.abs(current_mesh - prior_mesh)) <= 0.15
            ):
                return np.zeros((n, n, 2), dtype=np.float32)
            controls = lid_spline_controls(prior_mesh, current_mesh)
            if controls is not prior_mesh:
                prior = np.take(controls, MESH_CONTROL_POINTS, axis=0)[inliers]
            src_details, dst_details = expression_control_pairs(
                prior_mesh, current_mesh, limit=0.12 * n, controls=controls,
            )
            prior = np.vstack((prior, src_details))
            current = np.vstack((current, dst_details))
        # Apply relative motion between target meshes to preserve the generator's
        # identity geometry. An independent match is required for each patch.
        offsets = _tps_crop_offsets(
            (n, n),
            prior,
            current,
            grid_step=4,
            reg=2.5 if mesh_current else 3.0,
            max_shift_frac=0.14 if mesh_current else 0.055,
        )
        if offsets is None:
            return None
        return _expand_tps_offsets(offsets, (n, n), cv2.INTER_LINEAR)

    def _flow_motion(
        self, frame_bgr: np.ndarray, reference: np.ndarray, support: np.ndarray, to_frame: np.ndarray
    ) -> np.ndarray | None:
        n = LIVE_MOTION_SIZE
        current = cv2.warpAffine(
            frame_bgr,
            to_frame,
            (n, n),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        current = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
        before_error = cv2.absdiff(current, reference)
        if np.count_nonzero(support & (before_error > 3)) < 32:
            return None
        if self._motion_flow is None:
            self._motion_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        inverse = self._motion_flow.calc(current, reference, None)
        grid_y, grid_x = np.indices(current.shape, dtype=np.float32)
        x, y = grid_x + inverse[..., 0], grid_y + inverse[..., 1]
        fitted = cv2.remap(reference, x, y, cv2.INTER_LINEAR)
        magnitude = cv2.magnitude(*cv2.split(inverse))
        after_error = cv2.absdiff(current, fitted)
        reliable = (
            support
            & (magnitude < 0.08 * n)
            & (after_error < 24)
            & (after_error <= cv2.add(before_error, 2))
            & (x >= 0)
            & (x < n - 1)
            & (y >= 0)
            & (y < n - 1)
        )
        improved = (magnitude > 0.75) & (before_error > after_error)
        # Reverse flow can only reject more points. Skip it if the first pass
        # already falls short of the minimum number of improved points.
        if np.count_nonzero(reliable & improved) < 32:
            return None
        forward = self._motion_flow.calc(reference, current, None)
        return_motion = cv2.remap(forward, x, y, cv2.INTER_LINEAR)
        round_trip = cv2.magnitude(*cv2.split(inverse + return_motion))
        reliable &= round_trip < 1.5
        if np.count_nonzero(reliable & improved) < 32:
            return None
        # Taper out unsupported vectors around visibility changes and mask edges.
        inverse[~reliable] = 0.0
        return cv2.GaussianBlur(inverse, (5, 5), 1.0)

    def composite(
        self,
        frame_bgr: np.ndarray,
        landmarks: np.ndarray | None,
        *,
        mesh_landmarks: np.ndarray | None = None,
        mesh_current: bool = False,
        mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None,
        frame_sync: bool = False,
    ) -> tuple[np.ndarray, str]:
        """Trả ``(khung hiển thị, trạng thái)``; trạng thái ∈ pasted/held/none.

        Mọi quyết định đều được ghi vào ``self.last_decision`` (state + reason +
        ngữ cảnh) để chẩn đoán — không bao giờ là quyết định "mờ" không giải thích.
        """
        self._decision = {
            "had_landmarks": landmarks is not None,
            "mesh_present": mesh_landmarks is not None,
            "mesh_current": bool(mesh_current),
        }
        lighting_step = self._sh_step
        if self._fast_preview and self._blend_workspace is None:
            # Direct alpha blending skips the pyramid stage that normally
            # creates this per-stream workspace for motion and sharpening.
            from imageguard.evaluation.face_renderer_3d import BlendWorkspace

            self._blend_workspace = BlendWorkspace()
        out, state = self._composite(
            frame_bgr, landmarks,
            mesh_landmarks=mesh_landmarks, mesh_current=mesh_current,
            mesh_view=mesh_view, mesh_depth=mesh_depth,
            frame_sync=frame_sync,
        )
        # A held frame or a missing mesh bypasses the lighting helper.
        # Only adjacent valid observations may share the fitted ratio.
        if self._sh_step == lighting_step:
            self._sh_ratio_small = None
        self._decision["state"] = state
        self.last_decision = dict(self._decision)
        return out, state

    @staticmethod
    def _rigid_pose_points(
        patch: _Patched,
        landmarks: np.ndarray,
        mesh: np.ndarray | None,
        eye_span: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Keep mouth movement out of head placement when current mesh is reliable."""
        if patch.mesh_crop is None:
            return patch.pts, landmarks
        stable_pair = patch.pts[:3], landmarks[:3]
        if mesh is None or mesh.shape != patch.mesh_crop.shape:
            return stable_pair
        source = np.take(patch.mesh_crop, _RIGID_FACE_POINTS, axis=0)
        target = np.take(mesh, _RIGID_FACE_POINTS, axis=0)
        for points, anchors in ((source, patch.pts), (target, landmarks)):
            eyes = points[:4].reshape(2, 2, 2).mean(axis=1)
            span = float(np.linalg.norm(anchors[0] - anchors[1]))
            if not np.isfinite(points).all() or span < 12.0:
                return stable_pair
            if float(np.linalg.norm(eyes - anchors[:2], axis=1).max()) > 0.18 * span:
                return stable_pair
        if float(np.linalg.norm(target[5] - landmarks[2])) > 0.09 * eye_span:
            return stable_pair
        return source, target

    def _composite(
        self,
        frame_bgr: np.ndarray,
        landmarks: np.ndarray | None,
        *,
        mesh_landmarks: np.ndarray | None = None,
        mesh_current: bool = False,
        mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None,
        frame_sync: bool = False,
    ) -> tuple[np.ndarray, str]:
        self.stats["frames"] += 1
        # A missed observation or rejected frame invalidates both brow anchors.
        prior_brows, self._brow_history = self._brow_history, {}
        p = self._patched
        if p is None:
            self._decision["reason"] = "no_texture"
            return frame_bgr, "none"
        if self._pose_gate.enabled and mesh_current and p.mesh_view is not None:
            # W6 (12/2026, OPT-IN qua IMAGEGUARD_LIVE_POSE_DELTA=1): so sánh góc
            # nhìn khung NGUỒN của texture với khung HIỆN TẠI trước khi warp.
            # Vượt ngưỡng → fail-closed (held) thay vì warp qua độ lệch mà bản
            # đồ motion gập lưới (đo thật yaw14: 13–35° gây méo mày/má). Mặc
            # định TẮT vì machinery surface-motion đã verify xử lý đổi góc nhìn;
            # chỉ bật để A/B trên webcam thật. Texture mới về theo latest-wins.
            delta = view_delta_deg(p.mesh_view, mesh_view)
            if delta is not None:
                self._decision["pose_delta_deg"] = round(delta, 2)
                if delta > self._pose_gate.max_delta_deg:
                    self.stats["held_back"] += 1
                    self._decision["reason"] = "pose_delta"
                    return frame_bgr, "held"
        now = time.perf_counter()
        extrapolated_jump = False
        exact_pose = (
            self.fade_s == 0.0 and mesh_current and p.mesh_crop is not None
            and mesh_landmarks is not None and mesh_landmarks.shape == p.mesh_crop.shape
            and np.isfinite(mesh_landmarks).all()
        )
        recv: np.ndarray | None = None
        if landmarks is not None:
            recv = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
            if not np.isfinite(recv).all():
                self._decision["reason"] = "invalid_landmarks"
                return frame_bgr, "none"
            self._missed = 0
            if self._lm_filter is not None and not exact_pose:
                dt_f: float | None = None
                if self._last_filter_ts is not None:
                    elapsed = now - self._last_filter_ts
                    if elapsed > 0.5:
                        self._lm_filter.reset()
                    else:
                        dt_f = max(1.0 / 120.0, min(elapsed, 0.25))
                self._last_filter_ts = now
                recv = self._lm_filter.filter(recv, dt=dt_f)
        if recv is not None:
            cur = recv
        elif self._jump_pending:
            self.stats["held_back"] += 1
            self._decision["reason"] = "jump_too_far"
            return frame_bgr, "held"
        elif self._last_pts is not None and self._missed < self._max_missed:
            self._missed += 1
            cur = self._last_pts
            if self.coherent_3d_mode:
                # Consume this interval without moving. Catching up several
                # held frames at once causes a jump on the first prediction.
                self._last_pts_ts = now
        elif self._grace_left > 0 and self._last_pts is not None:
            cur = self._extrapolate(now)
        else:
            self._velocity_anchor = None
            self._decision["reason"] = "lost_track"
            self._decision["missed"] = self._missed
            return frame_bgr, "none"

        eye = float(np.linalg.norm(cur[1] - cur[0])) or 1.0
        prev_abs = (
            p.orig_pts
            if p.orig_pts is not None
            else p.pts + np.array([p.box[0], p.box[1]], dtype=np.float32)
        )
        confirmed = self._confirmed_pose
        if (
            recv is not None and self.fade_s == 0.0 and p.mesh_crop is not None
            and confirmed is not None and now - confirmed[1] <= 0.5
        ):
            # A face can move far relative to the old texture while every
            # confirmed observation still belongs to the same tracked face.
            prev_abs = confirmed[0]
        jump = float(np.mean(np.linalg.norm(cur - prev_abs, axis=1)))
        if jump > self.max_jump * eye:
            # W5 (12/2026): trong hạn mức grace, ngoại suy mốc theo vận tốc để tiếp
            # tục dán mặt thay vì flash khung thật giữa chừng quay đầu nhanh.
            # In v2 an observation outside the track invalidates the old
            # velocity. Extrapolating here paints a second face on the frame.
            if (
                not self.full_face and recv is not None
                and self._grace_left > 0 and self._last_pts is not None
            ):
                cur = self._extrapolate(now)
                extrapolated_jump = True
                eye = float(np.linalg.norm(cur[1] - cur[0])) or 1.0
            else:
                self._jump_pending = self.full_face
                self.stats["held_back"] += 1
                self._decision["reason"] = "jump_too_far"
                self._decision["jump_norm"] = round(jump / eye, 3)
                return frame_bgr, "held"
        # Same exposure and same geometry: invert the actual crop matrix.
        # Keep generated-to-target fit, rim protection and occlusion handling.
        direct = (
            frame_sync and self.coherent_3d_mode and exact_pose and recv is not None
            and not extrapolated_jump and p.frame_to_crop is not None and p.is_clean_crop
            and p.fit_offsets is not None and p.generated_mesh is not None
            and p.mesh_view is not None and mesh_view is not None
            and p.mesh_depth is not None and mesh_depth is not None
            and mesh_depth.shape == p.mesh_depth.shape and np.isfinite(mesh_depth).all()
            and np.linalg.det(p.frame_to_crop[:, :2]) > 1e-8
            and np.array_equal(cv2.transform(mesh_landmarks[None], p.frame_to_crop)[0], p.mesh_crop)
        )
        try:
            if direct:
                mat = cv2.invertAffineTransform(p.frame_to_crop)
            else:
                pose_source, pose_target = p.pts, cur
                if self.fade_s == 0.0:
                    pose_mesh = mesh_landmarks if recv is not None and not extrapolated_jump else None
                    pose_source, pose_target = self._rigid_pose_points(p, cur, pose_mesh, eye)
                mat = umeyama_similarity(pose_source, pose_target)
        except ValueError:
            self.stats["held_back"] += 1
            self._decision["reason"] = "degenerate_transform"
            return frame_bgr, "held"
        if not np.isfinite(mat).all():
            self.stats["held_back"] += 1
            self._decision["reason"] = "degenerate_transform"
            return frame_bgr, "held"
        h, w = frame_bgr.shape[:2]
        if p.is_clean_crop and p.mask is not None:
            sigma = max(1.6, eye * 0.026)
        else:
            sigma = max(2.0, eye * (0.06 if p.is_clean_crop else 0.045))
        pad = max(16, int(np.ceil(4.5 * sigma)) + 4)
        bounds = _warp_crop_roi_bounds(
            p.face_rgb.shape[0], p.face_rgb.shape[1], mat, (h, w), pad
        )
        if bounds is None:
            self.stats["held_back"] += 1
            self._decision["reason"] = "out_of_frame"
            return frame_bgr, "held"
        x0, y0, x1, y1 = bounds
        if p.mask_bounds is not None:
            mx, my, mw, mh = p.mask_bounds
            if mw and mh:
                # Include both the largest residual displacement and the linear sampler's edge.
                extra = 2 + (int(np.ceil(0.14 * p.face_rgb.shape[1])) if p.motion_ref is not None else 0)
                mask_to_frame = mat.copy()
                mask_to_frame[:, 2] += mat[:, :2] @ np.array((mx - extra, my - extra))
                mask_bounds = _warp_crop_roi_bounds(
                    mh + 2 * extra, mw + 2 * extra, mask_to_frame, (h, w), pad
                )
                if mask_bounds is not None:
                    a, b, c, d = mask_bounds
                    x0, y0, x1, y1 = max(x0, a), max(y0, b), min(x1, c), min(y1, d)
        rw, rh = x1 - x0, y1 - y0
        render_scale = 1.0
        native_eye_span = eye
        render_shape = (h, w)
        # Small changes to the generated mask used to alternate the sampling
        # grid on a stationary face. Leave close-up mode only after retreating
        # beyond a separate exit threshold. A stale pose always stays native.
        if self._closeup_render and exact_pose and not extrapolated_jump and p.mask_bounds is not None:
            short, long = (328, 464) if self._closeup_active else (360, 512)
            self._closeup_active = min(rw, rh) >= short and max(rw, rh) >= long
        else:
            self._closeup_active = False
        if self._closeup_active:
            # The generated face is 256 px. The lower working grid still
            # oversamples it for a close-up while keeping the camera native.
            render_scale = 0.75
            render_shape = (round(h * render_scale), round(w * render_scale))
            mat = mat * render_scale
            mat[:, 2] += (render_scale - 1.0) * 0.5
            mesh_landmarks = (mesh_landmarks + 0.5) * render_scale - 0.5
            if mesh_depth is not None:
                mesh_depth = mesh_depth * render_scale
            x0, y0 = int(x0 * render_scale), int(y0 * render_scale)
            x1 = min(render_shape[1], int(np.ceil(x1 * render_scale)))
            y1 = min(render_shape[0], int(np.ceil(y1 * render_scale)))
            rw, rh = x1 - x0, y1 - y0
            eye *= render_scale
            sigma *= render_scale
        self._decision["render_scale"] = render_scale
        if (
            self.full_face and p.is_clean_crop and exact_pose and not extrapolated_jump
            and p.fit_offsets is not None and mesh_landmarks is not None and min(rw, rh) >= 240
        ):
            x0, y0, x1, y1 = _visible_oval_bounds(
                (x0, y0, x1, y1), mesh_landmarks, eye, sigma,
            )
            rw, rh = x1 - x0, y1 - y0
        mat_roi = mat.copy()
        mat_roi[0, 2] -= float(x0)
        mat_roi[1, 2] -= float(y0)
        # Overlap the first missing mesh's lens check with the face warp.
        # Only this call holds the ticket. A late mask cannot cross frames.
        lens_check = None
        stale_eyes = None
        lens_reference = (
            self._lens_confirmed_eyes
            if self._lens_confirmed_eyes is not None
            else (confirmed[0][:2] if confirmed is not None else None)
        )
        if (
            not mesh_current and self.fade_s == 0.0 and p.is_clean_crop
            and self.eyewear.keep_lenses and (self.eyewear.recheck_lenses or self.eyewear.parallel_recheck)
            and not extrapolated_jump and recv is not None and landmarks is not None
            and confirmed is not None and self._lens_confirmed_at is not None
            and lens_reference is not None
            and 0 <= now - self._lens_confirmed_at <= self.eyewear.stale_recheck_gap_s
        ):
            eyes = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)[:2]
            stale_eyes = eyes
            if not self.eyewear.recheck_lenses:
                if self._lens_worker is None:
                    self._lens_worker = LensWorker()
                lens_check = self._lens_worker.start(
                    frame_bgr[y0:y1, x0:x1], eyes, x0, y0, lens_reference, self.eyewear,
                )
        render_worker = None
        oval_job = None
        if (
            self.coherent_3d_mode and self.eyewear.parallel_tracked and self.eyewear.keep_lenses
            and exact_pose and not extrapolated_jump and p.is_clean_crop
            and mesh_landmarks is not None and p.fit_offsets is not None and rw * rh >= 65536
        ):
            if self._lens_worker is None:
                self._lens_worker = LensWorker()
            render_worker = self._lens_worker
            # The oval depends only on this pose. Keep its ticket local and
            # snapshot the small mesh in case this render exits early.
            oval_job = render_worker.submit_if_idle(functools.partial(
                _face_oval_weights, (rh, rw), mesh_landmarks.copy(), x0, y0, eye,
            ))
        motion_maps = None
        if direct:
            self._decision.update(frame_sync_direct=True, fit_3d=True)
        elif recv is not None and not extrapolated_jump and p.motion_ref is not None:
            try:
                motion_maps = self._live_motion_maps(
                    frame_bgr, p, mat, mat_roi, (rw, rh),
                    mesh_landmarks, mesh_current, mesh_view, mesh_depth, render_scale,
                )
            except cv2.error:
                pass

        def warp_current(
            image: np.ndarray,
            border_mode: int = cv2.BORDER_CONSTANT,
            interpolation: int = cv2.INTER_LINEAR,
        ) -> np.ndarray:
            if motion_maps is not None:
                return cv2.remap(
                    image, *motion_maps, interpolation, borderMode=border_mode
                )
            return cv2.warpAffine(
                image, mat_roi, (rw, rh), flags=interpolation, borderMode=border_mode
            )

        live_mesh_crop = p.mask_bounds is not None
        # Use the same pixel-centred remap when a close-up has no residual
        # motion. Affine rasterization rounds differently as mask bounds move.
        sample_visible_rgb = p.fit_offsets is not None or (
            live_mesh_crop and (motion_maps is not None or self._closeup_active)
        )
        if self.full_face and motion_maps is not None and p.fit_offsets is None:
            # Flow can also drive a square crop without any mesh. Guard it
            # before the early RGB warp, in the coordinate system of mat.
            motion_maps = cv2.split(_ordered_sample_grid(
                cv2.merge(motion_maps), mat, (x0, y0), workspace=self._blend_workspace,
            ))
        warped_roi = (
            None
            if sample_visible_rgb
            else warp_current(p.face_rgb, cv2.BORDER_REFLECT_101, cv2.INTER_CUBIC)
        )
        if p.mask is not None and p.mask.shape[:2] == p.face_rgb.shape[:2]:
            m_src = p.mask
        else:
            # Fallback mask ellipse mềm khi caller không truyền mask ngữ nghĩa.
            m_u8 = np.zeros(p.face_rgb.shape[:2], np.uint8)
            cv2.ellipse(
                m_u8,
                (p.face_rgb.shape[1] // 2, p.face_rgb.shape[0] // 2),
                (int(p.face_rgb.shape[1] * 0.48), int(p.face_rgb.shape[0] * 0.48)),
                0,
                0,
                360,
                255,
                -1,
            )
            m_src = m_u8.astype(np.float32) / 255.0
        # Masks are clamped when the patch is built. Linear interpolation and
        # Gaussian blur preserve that range without extra passes over the ROI.
        m_roi = warp_current(m_src)
        prev = self._prev_patched
        if (
            warped_roi is not None
            and self.fade_s > 0.0
            and self._swap_ts is not None
            and prev is not None
            and prev.is_clean_crop
            and p.is_clean_crop
            and prev.face_rgb.shape == p.face_rgb.shape
            and prev.mask is not None
            and prev.mask.shape[:2] == prev.face_rgb.shape[:2]
        ):
            age = now - self._swap_ts
            if 0.0 < age < self.fade_s:
                alpha = age / self.fade_s
                try:
                    mat_p = umeyama_similarity(prev.pts, cur)
                except ValueError:
                    mat_p = None
                if mat_p is not None and np.isfinite(mat_p).all():
                    mat_p_roi = mat_p.copy()
                    mat_p_roi[0, 2] -= float(x0)
                    mat_p_roi[1, 2] -= float(y0)
                    warp_p = cv2.warpAffine(
                        prev.face_rgb,
                        mat_p_roi,
                        (rw, rh),
                        flags=cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                    m_roi_p = cv2.warpAffine(
                        prev.mask, mat_p_roi, (rw, rh), flags=cv2.INTER_LINEAR
                    )
                    warped_roi = cv2.addWeighted(
                        warp_p, 1.0 - alpha, warped_roi, alpha, 0.0, dtype=cv2.CV_8U
                    )
                    cv2.addWeighted(
                        m_roi_p, 1.0 - alpha, m_roi, alpha, 0.0, dst=m_roi
                    )
        eff_mask = _feather_mask(m_roi, sigma, large_mesh_crop=live_mesh_crop)
        model_alpha = None
        smile = None
        if p.rim is not None:
            warped_rim = warp_current(p.rim)
            soft_rim = cv2.GaussianBlur(warped_rim, (0, 0), 0.85)
            if float(np.max(soft_rim)) > 0.05:
                cv2.multiply(eff_mask, cv2.subtract(1.0, soft_rim), dst=eff_mask)
        if (
            p.is_clean_crop and mesh_current and mesh_landmarks is not None
            and not extrapolated_jump
        ):
            oval = (
                oval_job.result() if oval_job is not None
                else _face_oval_weights((rh, rw), mesh_landmarks, x0, y0, eye)
            )
            if oval is not None:
                eff_mask *= oval
            if not self.full_face:
                if p.mesh_view is not None and mesh_view is not None:
                    revealed = _preserve_revealed_cheeks(
                        eff_mask, mesh_landmarks, p.mesh_view, mesh_view, x0, y0, eye,
                    )
                    if any(revealed):
                        self._decision["revealed_cheek"] = revealed
                nose_strength, lip_strength = _texture_alignment_strengths(
                    mesh_landmarks, p, mat_roi, motion_maps, (rh, rw), x0, y0
                )
                if self._model_smile and self.fade_s == 0.0 and p.generated_mesh is not None:
                    smile = model_smile(mesh_landmarks, p.generated_mesh, p.face_rgb, eff_mask, x0, y0, eye)
                _keep_visible_mouth(
                    eff_mask, mesh_landmarks, x0, y0, eye, p.generated_lip_opening, lip_strength,
                    pixel_scale=render_scale,
                )
                if nose_strength > 0.0:
                    contour = np.take(mesh_landmarks, NOSE_CONTOUR, axis=0).astype(np.float32, copy=False)
                    if np.isfinite(contour).all() and 0.01 * eye**2 <= cv2.contourArea(contour) <= eye**2:
                        _preserve_camera_region(
                            eff_mask, contour, x0, y0, 0.9 * nose_strength,
                            margin=round(0.06 * eye * nose_strength),
                        )
            else:
                self._decision["full_face"] = True
                if self.coherent_3d_mode:
                    self._decision["coherent_3d_mode"] = True
                self._decision["frankenstein_cutout_ratio"] = _organ_alpha_ratio(
                    eff_mask, mesh_landmarks, x0, y0, soft_rim if p.rim is not None else None,
                )
                if self._model_smile and self.fade_s == 0.0 and p.generated_mesh is not None:
                    smile = model_smile(mesh_landmarks, p.generated_mesh, p.face_rgb, eff_mask, x0, y0, eye)
            if self.fade_s == 0.0 and not self.full_face:
                if self._model_eyes and self.eyewear.keep_lenses and p.generated_mesh is not None:
                    # Keep the model brows and eyes only if this exact frame
                    # later confirms glasses. Retain all prior occlusion masks.
                    model_alpha = eff_mask.copy()
                _keep_visible_eyes(eff_mask, mesh_landmarks, p, mat_roi, motion_maps, x0, y0, eye)
        if self.full_face and mesh_landmarks is not None:
            _keep_camera_forehead(eff_mask, mesh_landmarks, x0, y0, eye)
        if cv2.minMaxLoc(eff_mask)[1] <= 0.0:
            self.stats["held_back"] += 1
            self._decision["reason"] = "mask_empty"
            return frame_bgr, "held"
        out = frame_bgr.copy()
        tracked_lenses = None
        # On a turn, camera rims around generated pupils can move in opposite
        # directions. Keep both lenses from this capture only when detected.
        # Use the same policy for the worker and its synchronous fallback.
        lenses = self.eyewear
        turn_lenses = (
            self.full_face and self.coherent_3d_mode and lenses.rim_only
            and lenses.keep_lenses and lenses.follow_bridge and lenses.protect_rims
            and mesh_current and mesh_landmarks is not None and not extrapolated_jump
            and profile_lens_plane(
                mesh_landmarks, x0, y0, min_offset=6.0 if self.last_decision.get("turn_lenses") else 7.5,
            ) is not None
        )
        if turn_lenses:
            lenses = replace(lenses, rim_only=False)
        adjusted = None
        camera_roi = None
        if sample_visible_rgb:
            # Finish camera-space alpha first. Only pixels with nonzero alpha
            # need the composed bicubic RGB sample, including the soft edges.
            left, top, width, height = cv2.boundingRect(cv2.compare(eff_mask, 0, cv2.CMP_GT))
            if width and height:
                area = np.s_[top : top + height, left : left + width]
                if (
                    self.eyewear.parallel_tracked and self.eyewear.keep_lenses
                    and mesh_current and mesh_landmarks is not None and not extrapolated_jump
                    and self.fade_s == 0.0 and p.is_clean_crop
                ):
                    # Match the exact ROI used below, including replicated
                    # borders. Interleave lens projection with RGB remapping.
                    if self._lens_worker is None:
                        self._lens_worker = LensWorker()
                    cx, cy = x0 + left, y0 + top
                    camera_roi = _camera_region(frame_bgr, cx, cy, width, height, render_scale)
                    tracked_lenses = self._lens_worker.track(
                        camera_roi, mesh_landmarks, cx, cy, lenses,
                    )
                if motion_maps is None:
                    mx, my = _affine_crop_maps(mat, (width, height), (x0 + left, y0 + top))
                else:
                    mx, my = (coords[area] for coords in motion_maps)
                if p.fit_offsets is not None:
                    adjusted = cv2.remap(
                        p.fit_offsets, mx, my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE if self.full_face else cv2.BORDER_CONSTANT,
                    )
                    cv2.add(adjusted, cv2.merge((mx, my)), dst=adjusted)
                    # Even a frame-synchronous crop can jitter relative to the
                    # current brow. Correct the texture, never the tracked pose.
                    if (
                        self.full_face and self._smooth
                        and exact_pose and recv is not None and p.generated_mesh is not None
                        and mesh_landmarks is not None and len(mesh_landmarks) >= 468
                    ):
                        if confirmed is None or not 0 <= now - confirmed[1] <= 0.25:
                            prior_brows = {}
                        self._brow_history = stabilize_brows(
                            adjusted, eff_mask[area], p.face_rgb, mesh_landmarks,
                            mat, (x0 + left, y0 + top), eye, prior_brows, jump / native_eye_span,
                        )
                    # Rotation can turn a valid shear on the motion lattice
                    # into a reversed corner on the final RGB sampling grid.
                    if self.full_face:
                        adjusted = _ordered_sample_grid(
                            adjusted, mat, (x0 + left, y0 + top), workspace=self._blend_workspace,
                        )
                    if (
                        self.full_face and mesh_current and not extrapolated_jump
                        and mesh_landmarks is not None and len(mesh_landmarks) >= 468
                        and p.mesh_crop is not None and p.generated_mesh is not None
                    ):
                        self._decision["reopened_eyes"] = align_reopening_eyes(
                            adjusted, eff_mask[area], mesh_landmarks, p.mesh_crop,
                            p.generated_mesh, x0 + left, y0 + top, eye, p.face_rgb.shape[:2],
                        )
                        self._decision["aligned_irises"] = align_visible_irises(
                            adjusted, eff_mask[area], mesh_landmarks, p.generated_mesh,
                            x0 + left, y0 + top, eye, p.face_rgb.shape[:2],
                        )
                    warped_roi = _sample_fitted_face(p.face_rgb, adjusted, render_worker)
                else:
                    warped_roi = cv2.remap(
                        p.face_rgb, mx, my, cv2.INTER_CUBIC,
                        borderMode=cv2.BORDER_REFLECT_101,
                    )
                x0, y0 = x0 + left, y0 + top
                x1, y1 = x0 + width, y0 + height
                eff_mask = eff_mask[area]
                if model_alpha is not None:
                    model_alpha = model_alpha[area]
        if warped_roi is not None:
            region = np.s_[y0:y1, x0:x1]
            if camera_roi is None:
                camera_roi = _camera_region(frame_bgr, x0, y0, x1 - x0, y1 - y0, render_scale)
            if (
                mesh_current and mesh_landmarks is not None and p.mesh_crop is not None
                and not extrapolated_jump
            ):
                _add_cheek_detail(warped_roi, camera_roi, eff_mask, mesh_landmarks, x0, y0)
            if getattr(self, "_live_relight", False) and p.is_clean_crop:
                warped_roi = _adapt_live_lighting(warped_roi, camera_roi, eff_mask)
            if smile is not None:
                self._decision["model_smile"] = smile.apply(warped_roi, eff_mask, x0, y0)
                if model_alpha is not None:
                    cv2.max(model_alpha, eff_mask, dst=model_alpha)
            if (
                not self.full_face and self._blink_detail and self.fade_s == 0.0 and p.is_clean_crop
                and mesh_current and mesh_landmarks is not None and not extrapolated_jump
            ):
                # Keep the change local after lighting has been matched on the
                # existing mask. A blink must not recolor the rest of the face.
                self._decision["blink_eye_detail"] = _transfer_camera_eye_detail(
                    warped_roi, camera_roi, mesh_landmarks, p.generated_mesh, x0, y0, eye,
                )
            # A generated rim can move inside the camera lens on a turn.
            rims = ()
            recent_lenses = (
                self._lens_confirmed_at is not None
                and 0 <= now - self._lens_confirmed_at <= self.eyewear.profile_window_s
            )
            if (
                self.fade_s == 0.0 and p.is_clean_crop
                and self.eyewear.protect_rims
                and (self.eyewear.keep_lenses or (p.rim is None and p.mesh_crop is not None))
                and mesh_current and mesh_landmarks is not None
                and not extrapolated_jump
            ):
                rims = current_rims(
                    camera_roi, mesh_landmarks, x0, y0,
                    keep_lenses=self.eyewear.keep_lenses,
                    follow_bridge=self.eyewear.follow_bridge,
                    compact_lenses=self.eyewear.compact_lenses,
                    keep_temples=self.eyewear.keep_temples, pending=tracked_lenses,
                    turn_bridge=self.eyewear.turn_bridge,
                    rim_only=lenses.rim_only,
                )
                if (
                    not rims and self.coherent_3d_mode and p.rim is None
                    and self.eyewear.keep_lenses and self.eyewear.rim_only
                ):
                    rims = current_light_rims(camera_roi, mesh_landmarks, x0, y0, mesh_view)
                    if rims:
                        self._decision["light_rim"] = True
            if rims:
                self._decision["camera_rim"] = True
                if turn_lenses and not self._decision.get("light_rim"):
                    self._decision["turn_lenses"] = True
                self._decision["rim_only"] = (
                    self.eyewear.rim_only and not self._decision.get("turn_lenses") and not rims[0].obstructed
                )
                self._decision["camera_lenses"] = self.eyewear.keep_lenses
                if model_alpha is not None and p.generated_mesh is not None and not rims[0].obstructed:
                    lens_mask = np.ones(eff_mask.shape, np.float32)
                    _apply_layers(lens_mask, rims)
                    self._decision["model_eyes"] = _model_eyes_in_lenses(
                        lens_mask, mesh_landmarks, p.generated_mesh, x0, y0, eye,
                        texture=(warped_roi, p.face_rgb, adjusted, p.mesh_crop)
                        if self.eyewear.recover_eye_texture and adjusted is not None and p.mesh_crop is not None
                        else None,
                    )
                    cv2.multiply(model_alpha, lens_mask, dst=eff_mask)
                else:
                    _apply_layers(eff_mask, rims)
                # A wire reflection is evidence only for this precise pose.
                if self.eyewear.keep_lenses and not self._decision.get("light_rim"):
                    self._lens_confirmed_at = now
                    self._lens_confirmed_eyes = np.asarray(
                        landmarks, dtype=np.float32,
                    ).reshape(5, 2)[:2].copy()
            elif (
                mesh_current and mesh_landmarks is not None and not extrapolated_jump
                and self.fade_s == 0.0 and p.is_clean_crop and self.eyewear.keep_lenses
                and self.eyewear.recover_motion and self._lens_confirmed_at is not None
                and 0 <= now - self._lens_confirmed_at <= self.eyewear.max_gap_s
                and self.last_decision.get("camera_lenses") and self.last_decision.get("mesh_current")
                and recover_blurred_rims(camera_roi, eff_mask, mesh_landmarks, x0, y0, self.eyewear)
            ):
                # Do not renew the deadline from inferred lower rims.
                self._decision.update(camera_rim=True, camera_lenses=True, blurred_rims=True)
            elif (
                mesh_current and mesh_landmarks is not None and not extrapolated_jump
                and self.fade_s == 0.0 and p.is_clean_crop and self.eyewear.keep_lenses
                and self.eyewear.recover_profile and self.eyewear.keep_temples and self.eyewear.follow_bridge
                and (recent_lenses or turn_lenses)
                and recover_profile_rims(
                    camera_roi, eff_mask, mesh_landmarks, x0, y0,
                    require_outer_wall=not recent_lenses,
                )
            ):
                # Even in rim-only mode, keep the current camera lens while
                # the far wall is missing rather than inventing a second rim.
                # Only the normal two-lens detector renews the time limit.
                self._decision.update(camera_rim=True, camera_lenses=True, profile_rims=True)
            else:
                lens_ready = bool(
                    lens_check is not None and lens_check.job.done()
                    and not lens_check.job.cancelled()
                    and lens_check.job.exception() is None
                )
                if lens_check is not None and not lens_ready and self._lens_worker is not None:
                    # Worker missed the compose window under load: abandon it and
                    # check this frame synchronously so camera lenses/eyes never
                    # flicker for one frame (late worker output is never applied).
                    self._lens_worker.cancel_pending()
                match = LensMatch.NONE
                if lens_ready and lens_check is not None:
                    match = lens_check.apply_ready(eff_mask, x0, y0)
                elif stale_eyes is not None and lens_reference is not None:
                    match = recheck_lenses(
                        camera_roi, eff_mask, stale_eyes, x0, y0, lens_reference, self.eyewear,
                    )
                if match:
                    # Leave mesh_current false: recheck dùng landmarks 5 điểm hiện tại
                    # và không gia hạn _lens_confirmed_at, nên chỉ kéo dài tối đa tới
                    # stale_recheck_gap_s kể từ lần xác nhận lens thật gần nhất.
                    self._decision.update(camera_rim=True, camera_lenses=True, lens_recheck=True)
                    self._decision["rim_only"] = self.eyewear.rim_only and match == LensMatch.CLEAR
            if (
                self._keep_hairline and mesh_current and mesh_landmarks is not None
                and self._decision.get("camera_lenses") and not extrapolated_jump
                # A bright wire must not switch on hair restoration above
                # the stabilized brows when a reflection comes and goes.
                and not self._decision.get("light_rim")
            ):
                _remove_extra_fringe(eff_mask, camera_roi, warped_roi, mesh_landmarks, x0, y0, eye)
            if self.full_face and mesh_current and mesh_landmarks is not None and len(mesh_landmarks) >= 468:
                self._decision["eye_alpha"] = _eye_alpha(eff_mask, mesh_landmarks, x0, y0)
                if p.is_clean_crop and self.fade_s == 0.0:
                    if (
                        self.coherent_3d_mode and self._live_relight
                        and self._decision.get("rim_only") and not extrapolated_jump
                    ):
                        _balance_lens_exposure(warped_roi, camera_roi, eff_mask, mesh_landmarks, x0, y0)
                    _restore_feature_detail(warped_roi, eff_mask, mesh_landmarks, x0, y0, eye)
                    if not extrapolated_jump and (
                        not self._decision.get("camera_lenses") or self._decision.get("rim_only")
                    ):
                        self._decision["closed_lids"] = sync_closed_lids(
                            warped_roi, camera_roi, eff_mask, mesh_landmarks, p.generated_mesh,
                            x0, y0, eye, clear_lenses=self.eyewear.rim_only,
                            reference=p.mesh_crop,
                        )
            elif (
                self.full_face and not mesh_current and self.fade_s == 0.0 and p.is_clean_crop
                and recv is not None and not extrapolated_jump and mesh_landmarks is not None
                and motion_maps is not None and adjusted is not None
                and _tracked_detail_aligned(mesh_landmarks, recv, eye, p, adjusted, x0, y0)
            ):
                # Contrast only, after occlusions. Do not renew a lens match,
                # transfer camera detail, or promote the pose to a 3D fit.
                _restore_feature_detail(warped_roi, eff_mask, mesh_landmarks, x0, y0, eye, tracked=True)
                self._decision["tracked_detail"] = True
            if (
                self.coherent_3d_mode and not self._fast_preview and self._live_relight and mesh_current
                and not extrapolated_jump and mesh_landmarks is not None
                and mesh_depth is not None and len(mesh_landmarks) >= 468
                and len(mesh_depth) >= 468
                and os.environ.get("IMAGEGUARD_LIVE_SH_RELIGHT", "1") == "1"
                and _apply_3d_sh_relighting(
                    self, warped_roi, camera_roi, eff_mask,
                    mesh_landmarks, mesh_depth, x0, y0,
                )
            ):
                self._decision["sh_relight"] = True
            if render_scale < 1.0:
                warped_roi, eff_mask, region = _expand_face_layer(
                    warped_roi, eff_mask, x0, y0, render_scale, (h, w), render_shape,
                )
                camera_roi = frame_bgr[region]
            if (self.coherent_3d_mode or p.is_clean_crop) and not extrapolated_jump:
                upscale_factor = (
                    float(math.hypot(float(mat_roi[0, 0]), float(mat_roi[1, 0])))
                    / float(render_scale)
                )
                did_up, did_gr = _apply_live_upscale_and_micrograin(
                    warped_roi,
                    camera_roi,
                    eff_mask,
                    upscale_factor,
                    enable_deconv=os.environ.get("IMAGEGUARD_LIVE_UPSCALE_SHARPEN", "1") == "1",
                    enable_grain=(
                        self.coherent_3d_mode and not self._fast_preview
                        and os.environ.get("IMAGEGUARD_LIVE_MICROGRAIN", "1") == "1"
                    ),
                    workspace=self._blend_workspace,
                )
                if did_up:
                    self._decision["upscale_sharpen"] = True
                if did_gr:
                    self._decision["sensor_micrograin"] = True
            # Studio fast preview already matched the live lighting above.
            # Keep native sharpening and use the fitted alpha directly,
            # avoiding the extra image pyramids on every camera frame.
            if self.coherent_3d_mode and not self._fast_preview:
                from imageguard.evaluation.face_renderer_3d import (
                    BlendWorkspace,
                    fast_two_band_blend_roi,
                )

                if self._blend_workspace is None:
                    self._blend_workspace = BlendWorkspace()
                fast_two_band_blend_roi(
                    warped_roi, camera_roi, eff_mask, out=out[region], workspace=self._blend_workspace,
                )
            else:
                cv2.blendLinear(
                    warped_roi,
                    camera_roi,
                    eff_mask,
                    cv2.subtract(1.0, eff_mask),
                    dst=out[region],
                )
        if recv is not None and not extrapolated_jump:
            self._update_velocity(recv, now)
            self._jump_pending = False
            self._last_pts = recv.copy()
            self._confirmed_pose = self._last_pts, now
            self._velocity_anchor = self._confirmed_pose
            self._grace_left = self._hold_grace
            if exact_pose and self._lm_filter is not None:
                # A future fallback starts from the last accepted exact pose.
                self._lm_filter.reset()
                self._lm_filter.filter(recv)
                self._last_filter_ts = now
        self.stats["pasted"] += 1
        self._decision["reason"] = "pasted"
        self._decision["extrapolated"] = extrapolated_jump
        self._decision["motion_correction"] = motion_maps is not None
        self._decision["jump_norm"] = round(jump / native_eye_span, 3)
        return out, "pasted"
