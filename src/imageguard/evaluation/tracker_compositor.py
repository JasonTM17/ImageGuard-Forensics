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

import time
from dataclasses import dataclass

import cv2
import numpy as np

from imageguard.evaluation.face_mesh import (
    CHEEK_CONTOURS,
    FACE_OVAL_CONTOUR,
    INNER_LIP_CONTOUR,
    MESH_CONTROL_POINTS,
    NOSE_CONTOUR,
    OUTER_LIP_CONTOUR,
    TEXTURE_ANCHORS,
    lip_opening,
    mesh_fit_inliers,
)
from imageguard.evaluation.neural_swap import (
    OneEuroLandmarkFilter,
    _tps_crop_offsets,
    _warp_crop_roi_bounds,
    umeyama_similarity,
)

LIVE_MOTION_SIZE = 128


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


def _feather_mask(mask: np.ndarray, sigma: float, *, large_mesh_crop: bool) -> np.ndarray:
    height, width = mask.shape
    if large_mesh_crop and sigma >= 6.0 and min(width, height) >= 320:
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
) -> None:
    """Keep the live mouth where the generated expression would leave a double edge."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return
    contour = np.take(mesh, INNER_LIP_CONTOUR, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(contour).all():
        return
    lip_width, opening = lip_opening(contour)
    if not 0.20 * eye_span <= lip_width <= 1.3 * eye_span or lip_width < 10.0:
        return

    strength = alignment_strength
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
                _preserve_camera_region(alpha, outer, left, top, strength, margin=margin)

    if opening * lip_width >= max(3.0, 0.12 * lip_width):
        strength = min(1.0, (opening - 0.12) / 0.08)
        _preserve_camera_region(alpha, contour, left, top, strength, margin=-1)


def _preserve_camera_region(
    alpha: np.ndarray, contour: np.ndarray, left: int, top: int, strength: float, *, margin: int
) -> None:
    contour -= (left, top)
    x, y, width, height = cv2.boundingRect(contour)
    pad = max(0, margin) + 1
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
    if not np.isfinite(points).all() or np.any((points < 0) | (points >= roi_shape[::-1])):
        return 0.0, 0.0
    if motion_maps is None:
        sample = cv2.transform(points[None], cv2.invertAffineTransform(crop_to_roi))[0]
    else:
        x, y = (axis[:, None].copy() for axis in points.T)
        sample = np.column_stack([cv2.remap(m, x, y, cv2.INTER_LINEAR)[:, 0] for m in motion_maps])
    if patch.fit_offsets is not None:
        x, y = (axis[:, None].copy() for axis in sample.T)
        sample += cv2.remap(patch.fit_offsets, x, y, cv2.INTER_LINEAR)[:, 0]
    eye_span = float(np.linalg.norm(patch.pts[1] - patch.pts[0]))
    if eye_span < 12.0:
        return 0.0, 0.0
    error = np.linalg.norm(sample - generated, axis=1) / eye_span
    nose_gap = float((error[0] + error[1:3].mean()) * 0.5)
    lip_gap = float(max(error[3:5].mean(), error[5:7].mean()))
    return min(1.0, max(0.0, (nose_gap - 0.12) / 0.12)), min(
        1.0, max(0.0, (lip_gap - 0.10) / 0.10)
    )


def _clip_to_face_oval(
    alpha: np.ndarray, mesh: np.ndarray, left: int, top: int, eye_span: float
) -> None:
    """Clip swapped border to the current frame's 36-point face oval on head turns."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return
    oval = np.take(mesh, FACE_OVAL_CONTOUR, axis=0).astype(np.float32, copy=False)
    if not np.isfinite(oval).all():
        return
    if int(np.count_nonzero(np.linalg.norm(oval, axis=1) > 1e-3)) < len(FACE_OVAL_CONTOUR):
        return
    if cv2.contourArea(oval) < 0.40 * eye_span * eye_span:
        return
    h, w = alpha.shape[:2]
    local = oval - (float(left), float(top))
    poly = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly, [np.round(local * 16.0).astype(np.int32)], 255, lineType=cv2.LINE_AA, shift=4)
    pad = max(3, round(0.06 * eye_span))
    k = 2 * pad + 1
    dil = cv2.dilate(poly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    sigma = max(1.5, 0.025 * eye_span)
    soft = cv2.GaussianBlur(dil.astype(np.float32) / 255.0, (0, 0), sigma)
    alpha *= soft


def _adapt_live_lighting(
    warped_roi: np.ndarray, camera_roi: np.ndarray, alpha: np.ndarray
) -> np.ndarray:
    """Gently adapt swapped skin brightness/tone to the current live camera frame."""
    h, w = alpha.shape[:2]
    if min(h, w) < 16:
        return warped_roi
    scale = min(1.0, 64.0 / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(8, round(w * scale)), max(8, round(h * scale))
        a_s = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
        w_s = cv2.resize(warped_roi, (sw, sh), interpolation=cv2.INTER_AREA)
        c_s = cv2.resize(camera_roi, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        a_s, w_s, c_s = alpha, warped_roi, camera_roi
    sel = a_s > 0.70
    if int(np.count_nonzero(sel)) < 24:
        return warped_roi
    w_lab_s = cv2.cvtColor(w_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    c_lab_s = cv2.cvtColor(c_s, cv2.COLOR_BGR2LAB).astype(np.float32)
    shifts = np.zeros(3, dtype=np.float32)
    gains = np.ones(3, dtype=np.float32)
    w_means = np.zeros(3, dtype=np.float32)
    for ch, max_shift, strength in ((0, 18.0, 0.45), (1, 8.0, 0.40), (2, 8.0, 0.40)):
        wv = w_lab_s[:, :, ch][sel]
        cv_vals = c_lab_s[:, :, ch][sel]
        wm, cm = float(wv.mean()), float(cv_vals.mean())
        ws, cs = float(wv.std()), float(cv_vals.std())
        w_means[ch] = wm
        if ws > 2.0 and cs > 2.0:
            gains[ch] = 1.0 + strength * (float(np.clip(cs / ws, 0.78, 1.25)) - 1.0)
        shifts[ch] = float(np.clip((cm - wm) * strength, -max_shift, max_shift))
    if float(np.max(np.abs(shifts))) < 0.75 and float(np.max(np.abs(gains - 1.0))) < 0.03:
        return warped_roi
    w_lab = cv2.cvtColor(warped_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    for ch in range(3):
        if gains[ch] != 1.0:
            w_lab[:, :, ch] = (w_lab[:, :, ch] - w_means[ch]) * gains[ch] + w_means[ch] + shifts[ch]
        else:
            w_lab[:, :, ch] += shifts[ch]
    np.clip(w_lab, 0.0, 255.0, out=w_lab)
    return cv2.cvtColor(np.rint(w_lab).astype(np.uint8), cv2.COLOR_LAB2BGR)


def _add_cheek_detail(
    face: np.ndarray, camera: np.ndarray, alpha: np.ndarray, mesh: np.ndarray, left: int, top: int
) -> None:
    """Restore fine luminance from the paired camera frame within visible cheek skin."""
    if mesh.shape not in ((468, 2), (478, 2)):
        return
    height, width = alpha.shape
    margin = 5  # Radius of the wider blur below.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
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
        core = cv2.erode(skin, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        if cv2.countNonZero(core) == 0:
            continue
        luma = cv2.cvtColor(camera[area], cv2.COLOR_BGR2GRAY)
        fine = cv2.GaussianBlur(luma, (5, 5), 0.65)
        coarse = cv2.GaussianBlur(luma, (11, 11), 2.0)
        detail = cv2.subtract(fine, coarse, dtype=cv2.CV_32F)
        # Strong edges can be glasses, hair or a shadow. Keep only gentle detail.
        gain = np.clip((10.0 - np.abs(detail)) / 5.0, 0.0, 1.0)
        feather = cv2.GaussianBlur(core, (5, 5), 1.0) / 255.0
        feather[core == 0] = 0.0
        correction = np.rint(detail * gain * feather * 0.9).astype(np.int16)
        cv2.add(
            face[area], cv2.merge((correction, correction, correction)),
            dst=face[area], dtype=cv2.CV_8U,
        )


def track_face_translation(
    previous_bgr: np.ndarray,
    current_bgr: np.ndarray,
    bbox: tuple[int, int, int, int],
    landmarks: np.ndarray,
) -> np.ndarray | None:
    """Move recent detector landmarks to the current frame when motion agrees.

    The box and five landmarks belong to ``previous_bgr``. This short-gap
    correction models translation only; the detector still owns face identity
    and changes in pose. An uncertain result leaves positional fallback to the caller.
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
    if min(width, height) < 16:
        return None
    scale = min(1.0, 128.0 / max(width, height))
    size = (round(width * scale), round(height * scale))
    if min(size) < 16:
        return None
    scales = np.array((size[0] / width, size[1] / height), dtype=np.float32)
    cropped_pts = (pts - np.array((left, top), dtype=np.float32)) * scales
    if np.any((cropped_pts < 0) | (cropped_pts >= size)):
        return None

    before = previous_bgr[top:bottom, left:right]
    after = current_bgr[top:bottom, left:right]
    if scale < 1.0:
        before = cv2.resize(before, size, interpolation=cv2.INTER_LINEAR)
        after = cv2.resize(after, size, interpolation=cv2.INTER_LINEAR)
    before = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    after = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    lk = {
        "winSize": (15, 15),
        "maxLevel": 1,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 15, 0.03),
    }
    try:
        moved, status, error = cv2.calcOpticalFlowPyrLK(before, after, cropped_pts, None, **lk)
        valid = status.ravel().astype(bool) & np.isfinite(moved).all(axis=1)
        valid &= (error.ravel() <= 15.0) & ((moved >= 0) & (moved < size)).all(axis=1)
        if np.count_nonzero(valid) < 3:
            return None
        start, end = cropped_pts[valid], moved[valid]
        back, back_status, _ = cv2.calcOpticalFlowPyrLK(after, before, end, None, **lk)
    except cv2.error:
        return None

    stable = back_status.ravel().astype(bool) & (np.linalg.norm(back - start, axis=1) <= 1.25)
    offsets = (end[stable] - start[stable]) / scales
    if len(offsets) < 3:
        return None
    shift = np.median(offsets, axis=0)
    inliers = np.linalg.norm(offsets - shift, axis=1) <= max(2.0, 0.06 * eye_span)
    if np.count_nonzero(inliers) < 3 or np.linalg.norm(shift) > 0.5 * eye_span:
        return None
    # Agreement confined to one side can occur even during a head turn.
    support_axis = (start[stable][inliers] / scales) @ (eye_axis / eye_span)
    if np.ptp(support_axis) < 0.6 * eye_span:
        return None
    moved_pts = pts + shift
    if np.any((moved_pts < 0) | (moved_pts >= (frame_width, frame_height))):
        return None
    return moved_pts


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
    ) -> None:
        self._patched: _Patched | None = None
        self.max_jump = float(max_jump)  # tỷ lệ so với khoảng cách 2 mắt
        self.pad = float(pad)
        self._smooth = bool(smooth)
        self._live_relight = bool(live_relight)
        self._max_missed = max(0, int(max_missed_frames))
        self._missed = 0
        self._last_pts: np.ndarray | None = None
        self._last_pts_ts: float | None = None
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

    def reset(self) -> None:
        self._patched = None
        self._missed = 0
        self._last_pts = None
        self._last_pts_ts = None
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
        if self._last_pts is not None and self._last_pts_ts is not None:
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
                fit_offsets=(
                    crop_fit_offsets.copy()
                    if self.fade_s == 0.0
                    and crop_fit_offsets is not None
                    and crop_fit_offsets.shape == (ch, cw, 2)
                    and crop_fit_offsets.dtype == np.float32
                    and np.isfinite(crop_fit_offsets).all()
                    else None
                ),
                generated_lip_opening=generated_lip_opening if self.fade_s == 0.0 else None,
                generated_anchors=(
                    generated_anchors.astype(np.float32)
                    if self.fade_s == 0.0
                    and generated_anchors is not None
                    and generated_anchors.shape == (len(TEXTURE_ANCHORS), 2)
                    and np.isfinite(generated_anchors).all()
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
        inverse = self._mesh_motion(
            p, mesh_landmarks, cv2.invertAffineTransform(to_frame), mesh_current
        )
        if inverse is None:
            inverse = self._flow_motion(frame_bgr, p.motion_ref, p.motion_support, to_frame)
        if inverse is None:
            return None
        to_roi = to_frame.copy()
        to_roi[:, 2] += crop_to_roi[:, 2] - crop_to_frame[:, 2]
        offset_x, offset_y = cv2.split(
            cv2.warpAffine(inverse, to_roi, roi_size, flags=cv2.INTER_LINEAR)
        )
        matrix = cv2.invertAffineTransform(crop_to_roi)
        rows = np.arange(roi_size[1], dtype=np.float32)[:, None]
        cols = np.arange(roi_size[0], dtype=np.float32)
        offset_x *= scale
        offset_y *= scale
        offset_x += matrix[0, 0] * cols + matrix[0, 2]
        offset_x += matrix[0, 1] * rows
        offset_y += matrix[1, 0] * cols + matrix[1, 2]
        offset_y += matrix[1, 1] * rows
        return offset_x, offset_y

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
        prior = np.take(patch.mesh_crop, MESH_CONTROL_POINTS, axis=0)
        prior = (prior + 0.5) / scale - 0.5
        current = cv2.transform(np.take(mesh, MESH_CONTROL_POINTS, axis=0)[None], frame_to_grid)[0]
        change = np.linalg.norm(prior - current, axis=1)
        inliers = mesh_fit_inliers(
            change,
            (0.18 if mesh_current else 0.12) * n,
            allow_perimeter_change=mesh_current,
        )
        if inliers is None:
            return None
        # Apply relative motion between target meshes to preserve the generator's
        # identity geometry. An independent match is required for each patch.
        offsets = _tps_crop_offsets(
            (n, n),
            prior[inliers],
            current[inliers],
            grid_step=4,
            reg=2.5 if mesh_current else 3.0,
            max_shift_frac=0.14 if mesh_current else 0.055,
        )
        if offsets is None:
            return None
        return cv2.resize(cv2.merge(offsets), (n, n), interpolation=cv2.INTER_LINEAR)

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
        forward = self._motion_flow.calc(reference, current, None)
        grid_y, grid_x = np.indices(current.shape, dtype=np.float32)
        x, y = grid_x + inverse[..., 0], grid_y + inverse[..., 1]
        fitted = cv2.remap(reference, x, y, cv2.INTER_LINEAR)
        return_motion = cv2.remap(forward, x, y, cv2.INTER_LINEAR)
        round_trip = cv2.magnitude(*cv2.split(inverse + return_motion))
        magnitude = cv2.magnitude(*cv2.split(inverse))
        after_error = cv2.absdiff(current, fitted)
        reliable = (
            support
            & (round_trip < 1.5)
            & (magnitude < 0.08 * n)
            & (after_error < 24)
            & (after_error <= cv2.add(before_error, 2))
            & (x >= 0)
            & (x < n - 1)
            & (y >= 0)
            & (y < n - 1)
        )
        if np.count_nonzero(reliable & (magnitude > 0.75) & (before_error > after_error)) < 32:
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
    ) -> tuple[np.ndarray, str]:
        """Trả ``(khung hiển thị, trạng thái)``; trạng thái ∈ pasted/held/none."""
        self.stats["frames"] += 1
        p = self._patched
        if p is None:
            return frame_bgr, "none"
        now = time.perf_counter()
        extrapolated_jump = False
        recv: np.ndarray | None = None
        if landmarks is not None:
            recv = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
            if not np.isfinite(recv).all():
                return frame_bgr, "none"
            self._missed = 0
            if self._lm_filter is not None:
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
        elif self._last_pts is not None and self._missed < self._max_missed:
            self._missed += 1
            cur = self._last_pts
        elif self._grace_left > 0 and self._last_pts is not None:
            cur = self._extrapolate(now)
        else:
            return frame_bgr, "none"

        eye = float(np.linalg.norm(cur[1] - cur[0])) or 1.0
        prev_abs = (
            p.orig_pts
            if p.orig_pts is not None
            else p.pts + np.array([p.box[0], p.box[1]], dtype=np.float32)
        )
        jump = float(np.mean(np.linalg.norm(cur - prev_abs, axis=1)))
        if jump > self.max_jump * eye:
            # W5 (12/2026): trong hạn mức grace, ngoại suy mốc theo vận tốc để tiếp
            # tục dán mặt thay vì flash khung thật giữa chừng quay đầu nhanh.
            if recv is not None and self._grace_left > 0 and self._last_pts is not None:
                cur = self._extrapolate(now)
                extrapolated_jump = True
                eye = float(np.linalg.norm(cur[1] - cur[0])) or 1.0
            else:
                self.stats["held_back"] += 1
                return frame_bgr, "held"
        try:
            mat = umeyama_similarity(p.pts, cur)
        except ValueError:
            self.stats["held_back"] += 1
            return frame_bgr, "held"
        if not np.isfinite(mat).all():
            self.stats["held_back"] += 1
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
        mat_roi = mat.copy()
        mat_roi[0, 2] -= float(x0)
        mat_roi[1, 2] -= float(y0)
        motion_maps = None
        if recv is not None and not extrapolated_jump and p.motion_ref is not None:
            try:
                motion_maps = self._live_motion_maps(
                    frame_bgr, p, mat, mat_roi, (rw, rh), mesh_landmarks, mesh_current
                )
            except cv2.error:
                pass

        def warp_current(
            image: np.ndarray, border_mode: int = cv2.BORDER_CONSTANT
        ) -> np.ndarray:
            if motion_maps is not None:
                return cv2.remap(
                    image, *motion_maps, cv2.INTER_LINEAR, borderMode=border_mode
                )
            return cv2.warpAffine(
                image, mat_roi, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=border_mode
            )

        live_mesh_crop = p.mask_bounds is not None
        sample_visible_rgb = p.fit_offsets is not None or (live_mesh_crop and motion_maps is not None)
        warped_roi = (
            None if sample_visible_rgb else warp_current(p.face_rgb, cv2.BORDER_REFLECT_101)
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
                        flags=cv2.INTER_LINEAR,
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
        if p.rim is not None:
            warped_rim = warp_current(p.rim)
            soft_rim = cv2.GaussianBlur(warped_rim, (0, 0), 0.85)
            if float(np.max(soft_rim)) > 0.05:
                cv2.multiply(eff_mask, cv2.subtract(1.0, soft_rim), dst=eff_mask)
        if (
            p.is_clean_crop and mesh_current and mesh_landmarks is not None
            and not extrapolated_jump
        ):
            _clip_to_face_oval(eff_mask, mesh_landmarks, x0, y0, eye)
            nose_strength, lip_strength = _texture_alignment_strengths(
                mesh_landmarks, p, mat_roi, motion_maps, (rh, rw), x0, y0
            )
            _keep_visible_mouth(
                eff_mask, mesh_landmarks, x0, y0, eye, p.generated_lip_opening, lip_strength
            )
            if nose_strength > 0.0:
                contour = np.take(mesh_landmarks, NOSE_CONTOUR, axis=0).astype(np.float32, copy=False)
                if np.isfinite(contour).all() and 0.01 * eye**2 <= cv2.contourArea(contour) <= eye**2:
                    _preserve_camera_region(
                        eff_mask, contour, x0, y0, 0.9 * nose_strength,
                        margin=round(0.06 * eye * nose_strength),
                    )
        if cv2.minMaxLoc(eff_mask)[1] <= 0.0:
            self.stats["held_back"] += 1
            return frame_bgr, "held"
        out = frame_bgr.copy()
        if sample_visible_rgb:
            # Finish camera-space alpha first. Only pixels with nonzero alpha
            # need the composed bicubic RGB sample, including the soft edges.
            left, top, width, height = cv2.boundingRect(cv2.compare(eff_mask, 0, cv2.CMP_GT))
            if width and height:
                area = np.s_[top : top + height, left : left + width]
                if motion_maps is None:
                    mx, my = _affine_crop_maps(mat_roi, (width, height), (left, top))
                else:
                    mx, my = (coords[area] for coords in motion_maps)
                interpolation = cv2.INTER_LINEAR
                if p.fit_offsets is not None:
                    dx, dy = cv2.split(cv2.remap(p.fit_offsets, mx, my, cv2.INTER_LINEAR))
                    mx, my = mx + dx, my + dy
                    interpolation = cv2.INTER_CUBIC
                warped_roi = cv2.remap(
                    p.face_rgb, mx, my, interpolation,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                x0, y0 = x0 + left, y0 + top
                x1, y1 = x0 + width, y0 + height
                eff_mask = eff_mask[area]
        if warped_roi is not None:
            camera_roi = frame_bgr[y0:y1, x0:x1]
            if (
                mesh_current and mesh_landmarks is not None and p.mesh_crop is not None
                and not extrapolated_jump
            ):
                _add_cheek_detail(warped_roi, camera_roi, eff_mask, mesh_landmarks, x0, y0)
            if getattr(self, "_live_relight", False) and p.is_clean_crop:
                warped_roi = _adapt_live_lighting(warped_roi, camera_roi, eff_mask)
            cv2.blendLinear(
                warped_roi,
                camera_roi,
                eff_mask,
                cv2.subtract(1.0, eff_mask),
                dst=out[y0:y1, x0:x1],
            )
        if recv is not None and not extrapolated_jump:
            self._update_velocity(recv, now)
            self._last_pts = recv.copy()
            self._grace_left = self._hold_grace
        self.stats["pasted"] += 1
        return out, "pasted"
