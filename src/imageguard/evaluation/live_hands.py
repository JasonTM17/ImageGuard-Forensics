"""Keep the current camera hand in front of a rendered face."""

from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import model_root
from imageguard.evaluation.face_mesh import _LANDMARKER_CREATE_LOCK
from imageguard.forensics.ml.face_detect import cached_sha256_file

HAND_PATH = model_root() / "models" / "hand_landmarker.task"
HAND_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
# Trim weak Gaussian tails without making float temporaries at camera resolution.
_HAND_ALPHA = np.clip((np.arange(256, dtype=np.float32) / 255 - 0.10) / 0.80, 0, 1)
_TIP_CROSS_SECTION = np.linspace(-1.4, 1.4, 29, dtype=np.float32)[None, None, :, None]
_TIP_DEPTHS = np.float32([0.0, 0.2, 0.4])[None, :, None]


@dataclass(frozen=True, slots=True)
class HandConfig:
    """Radius and soft border are fractions of the palm size."""

    enabled: bool = True
    max_hands: int = 2
    detector_width: int = 384
    wait_s: float = 0.004
    finger_radii: tuple[float, ...] = (0.145, 0.13, 0.13, 0.12, 0.11)
    tip_scale: float = 0.86
    feather: float = 0.012
    # Bàn tay phủ ra ngoài các khớp xương; bù thêm biên để lòng bàn tay
    # không bị trong suốt ở mép (fake face không lộ qua viền tay).
    palm_margin: float = 0.06
    min_palm_px: float = 14.0


@dataclass(frozen=True, slots=True)
class _HandMotion:
    """Small detector view paired with the original joints, never a render result."""

    shape: tuple[int, int]
    gray: np.ndarray
    joints: tuple[np.ndarray, ...]
    config: HandConfig


@dataclass(frozen=True, slots=True)
class HandMask:
    area: tuple[slice, slice]
    opacity: np.ndarray
    count: int = 1
    observed_at: float = 0.0
    motion: _HandMotion | None = None


def combine_hands(masks: list[HandMask]) -> HandMask | None:
    """Union both hands before blending so crossed fingers stay opaque only once."""
    if not masks:
        return None
    if len(masks) == 1:
        return masks[0]
    top, left = (min(m.area[i].start for m in masks) for i in range(2))
    bottom, right = (max(m.area[i].stop for m in masks) for i in range(2))
    opacity = np.zeros((bottom - top, right - left), np.float32)
    for mask in masks:
        y, x = mask.area
        dst = opacity[y.start - top : y.stop - top, x.start - left : x.stop - left]
        np.maximum(dst, mask.opacity, out=dst)
    return HandMask(np.s_[top:bottom, left:right], opacity, len(masks))


def _tip_radii(
    points: np.ndarray, shape: tuple[int, int], gray: np.ndarray, radii: np.ndarray,
) -> np.ndarray:
    """Trim excess coverage only when both sides of a digit have visible edges."""
    # Sample three cross sections per tip on the current detector view. One
    # remap reads all five digits, without filtering the actual camera image.
    tips = points[4::4].astype(np.float32)
    axes = tips - points[3::4]
    length = np.linalg.norm(axes, axis=1)
    axes /= np.maximum(length[:, None], 1.0)
    origins = tips[:, None, :] - axes[:, None, :] * radii[:, None, None] * _TIP_DEPTHS
    normals = np.column_stack((-axes[:, 1], axes[:, 0])) * radii[:, None]
    rays = origins[:, :, None, :] + normals[:, None, None, :] * _TIP_CROSS_SECTION
    size = np.float32(gray.shape[::-1])
    scale = size / np.float32(shape[::-1])
    coords = np.asarray((rays + 0.5) * scale - 0.5, np.float32)
    inside = ((coords >= 0) & (coords < size - 1)).all(axis=(1, 2, 3))
    usable = inside & (radii * scale.min() >= 5) & (length >= radii)
    if not usable.any():
        return radii
    lines = cv2.remap(gray, coords.reshape(-1, 29, 2), None, cv2.INTER_LINEAR)
    profile = np.median(lines.reshape(5, 3, 29), axis=1).astype(np.float32)
    sides = np.stack([profile[:, 14::-1], profile[:, 14:]], axis=1)
    outer = sides[:, :, 12:].mean(axis=2)
    contrast = sides[:, :, :4].mean(axis=2) - outer
    strength = np.abs(contrast).min(axis=1)
    usable &= (strength > 32) & (contrast[:, 0] * contrast[:, 1] > 0)
    # Integrate coverage in tenths of a radius, counting the centre only
    # once. Keep the wider side and a small margin for joint localisation.
    coverage = (sides - outer[:, :, None]) / np.where(usable[:, None], contrast, 1)[:, :, None]
    widths = (np.clip(coverage[:, :, :12], 0, 1).sum(axis=2) - 0.5) * 0.1
    usable &= widths.min(axis=1) >= 0.55
    # Fade in at the contrast threshold so exposure noise cannot toggle
    # between the nominal radius and the full correction on successive frames.
    confidence = np.clip((strength - 32) / 24, 0, 1)
    trim = np.clip(1 - widths.max(axis=1) - 0.065, 0, 0.20)
    return radii * np.where(usable, 1 - confidence * trim, 1)


def hand_mask(
    points: np.ndarray,
    shape: tuple[int, int],
    cfg: HandConfig,
    *,
    gray: np.ndarray | None = None,
) -> HandMask | None:
    """Fill the palm and separate tapered fingers, leaving open gaps untouched."""
    if points.shape != (21, 2) or not np.isfinite(points).all():
        return None
    h, w = shape
    span = max(
        float(np.linalg.norm(points[a] - points[b])) for a, b in ((0, 9), (5, 17))
    )
    if not cfg.min_palm_px <= span <= 2 * max(w, h) or np.abs(points).max() > 2 * max(
        w, h
    ):
        return None
    sigma = max(0.8, span * cfg.feather)
    palm_margin = max(2, round(span * max(0.0, float(cfg.palm_margin))))
    pad = int(np.ceil(span * max(cfg.finger_radii) + palm_margin + 3 * sigma)) + 2
    x, y, width, height = cv2.boundingRect(points.astype(np.float32))
    right, bottom = min(w, x + width + pad), min(h, y + height + pad)
    x, y = max(0, x - pad), max(0, y - pad)
    if right <= x or bottom <= y:
        return None
    # Bound the cost of rasterising a close hand. Only the mask is scaled.
    width, height = right - x, bottom - y
    scale = min(1.0, 160.0 / span)
    mask = np.zeros((max(1, round(height * scale)), max(1, round(width * scale))), np.uint8)
    xy = np.rint((points - (x, y)) * scale).astype(np.int32)
    palm_margin = max(1, round(palm_margin * scale))
    # A round stroke expands the hull without a large dilation kernel at 720p.
    hull = cv2.convexHull(xy[[0, 1, 2, 5, 9, 13, 17]])
    cv2.fillConvexPoly(mask, hull, 255)
    cv2.polylines(mask, [hull], True, 255, 2 * palm_margin)
    tips = None
    if gray is not None:
        radii = np.float32(cfg.finger_radii) * (span * cfg.tip_scale)
        radii[0] *= 0.88
        tips = _tip_radii(points, shape, gray, radii)
    for i, ratio in enumerate(cfg.finger_radii):
        chain = xy[1 + 4 * i : 5 + 4 * i]
        radius = span * ratio * scale
        # The thumb is wider at its base. Taper its last segment more so a
        # bent thumb doesn't uncover a strip of camera lips along its side.
        tip_scale = cfg.tip_scale * 0.88 if i == 0 else cfg.tip_scale
        for j, (a, b) in enumerate(itertools.pairwise(chain)):
            width_px = radius * (1 - (1 - tip_scale) * j / 2)
            if j == 2 and tips is not None:
                width_px = min(width_px, float(tips[i]) * scale)
            r = max(1, round(width_px))
            cv2.line(mask, a, b, 255, 2 * r)
    soft = cv2.GaussianBlur(mask, (0, 0), sigma * scale)
    opacity = cv2.LUT(soft, _HAND_ALPHA)
    if scale < 1.0:
        opacity = cv2.resize(opacity, (width, height))
    return HandMask(np.s_[y:bottom, x:right], opacity)


def _match_tip_cap(
    source: np.ndarray, target: np.ndarray, center: np.ndarray,
    expected: np.ndarray, radius: int,
) -> np.ndarray | None:
    """Find an unambiguous, high-contrast tip in a small detector-space window."""
    x, y = np.rint(center).astype(int)
    h, w = source.shape
    if min(x, y, w - 1 - x, h - 1 - y) < radius:
        return None
    area = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
    patch = source[area]
    if cv2.meanStdDev(patch)[1].item() < 12 or cv2.mean(cv2.absdiff(patch, target[area]))[0] < 6:
        return None
    a, b = np.rint(expected).astype(int)
    pad = 2 * radius
    left, top = max(0, a - pad), max(0, b - pad)
    search = target[top:b + pad + 1, left:a + pad + 1]
    if min(search.shape) < 2 * radius + 1:
        return None
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (px, py) = cv2.minMaxLoc(scores)
    if best < 0.84:
        return None
    # Adjacent shifts are the same peak. Reject a second plausible fingertip.
    cv2.circle(scores, (px, py), max(3, radius // 2), -1, -1)
    if cv2.minMaxLoc(scores)[1] >= best - 0.035:
        return None
    return np.float32([left + radius + px, top + radius + py])


def _recover_tip(
    before: np.ndarray, current: np.ndarray, joint: np.ndarray,
    tip: np.ndarray, predicted: np.ndarray, radius: int,
) -> np.ndarray | None:
    # Match the cap away from the moving knuckle and the neighbouring lip.
    axis = tip - joint
    length = np.linalg.norm(axis)
    if length < radius:
        return None
    offset = axis * (0.6 * radius / length)
    center = tip + offset
    hit = _match_tip_cap(before, current, center, predicted + offset, radius)
    if hit is None:
        return None
    back = _match_tip_cap(current, before, hit, center, radius)
    if back is None or np.linalg.norm(back - center) > 1.5:
        return None
    return hit - offset


def track_cached_hand(frame: np.ndarray, hand: HandMask) -> HandMask | None:
    """Re-locate fingers on this capture, always starting from the detector frame."""
    ref = hand.motion
    if ref is None:
        return hand
    if frame.shape[:2] != ref.shape:
        return None
    h, w = ref.shape
    size = ref.gray.shape[::-1]
    current = cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY)
    scale = np.float32(size) / np.float32([w, h])
    start = np.concatenate(ref.joints) * scale
    lk = {
        "winSize": (21, 21), "maxLevel": 2,
        "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 12, 0.03),
    }
    try:
        end, status, error = cv2.calcOpticalFlowPyrLK(ref.gray, current, start, None, **lk)
        valid = (status.ravel() > 0) & (error.ravel() <= 22.0)
        valid &= ((end >= 0) & (end < size) & (start >= 0) & (start < size)).all(axis=1)
        forward = valid.copy()
        if valid.any():
            back, reverse, _ = cv2.calcOpticalFlowPyrLK(current, ref.gray, end[valid], None, **lk)
            # Reject a tip that slid onto a lip edge or jumped to another finger.
            valid[valid] = (reverse.ravel() > 0) & (np.linalg.norm(back - start[valid], axis=1) <= 1.5)
    except cv2.error:
        return hand
    warped = []
    moved = False
    for i, points in enumerate(ref.joints):
        group = slice(21 * i, 21 * (i + 1))
        good = valid[group].copy()
        delta = (end[group] - start[group]) / scale
        span = max(np.linalg.norm(points[0] - points[9]), np.linalg.norm(points[5] - points[17]))
        good &= np.linalg.norm(delta, axis=1) <= 0.85 * span
        # Fast motion can lose a correctly located tip on the reverse pass.
        # Retry only failed tips with a plausible forward flow, never a lost hand.
        if good.any():
            for tip in (4, 8, 12, 16, 20):
                j = group.start + tip
                if good[tip] or not forward[j]:
                    continue
                if not 0.04 * span <= np.linalg.norm(delta[tip]) <= 0.85 * span:
                    continue
                width = span * scale.min() * ref.config.finger_radii[tip // 4 - 1]
                radius = round(float(np.clip(width * 0.72, 7, 18)))
                hit = _recover_tip(ref.gray, current, start[j - 1], start[j], end[j], radius)
                if hit is not None and ((hit >= 0) & (hit < size)).all():
                    delta[tip] = (hit - start[j]) / scale
                    good[tip] = np.linalg.norm(delta[tip]) <= 0.85 * span
        if not good.any():
            # A featureless but unchanged hand still needs protection. Drop a
            # lost track if the underlying camera pixels have clearly changed.
            samples = start[group].astype(np.int32)
            x, y = samples[((samples >= 0) & (samples < size)).all(axis=1)].T
            if len(x) and np.median(cv2.absdiff(ref.gray[y, x], current[y, x])) > 32:
                moved = True
                continue
            warped.append(points)
            continue
        # The wrist or a knuckle can be off screen. Fill those gaps from the
        # palm, but allow each visible fingertip to move independently.
        palm = good.copy()
        palm[[3, 4, 7, 8, 11, 12, 15, 16, 19, 20]] = False
        shift = np.median(delta[palm], axis=0) if palm.sum() >= 3 else np.zeros(2, np.float32)
        delta[~good] = shift
        for tip in (4, 8, 12, 16, 20):
            if good[tip] and not good[tip - 1]:
                delta[tip - 1] = (delta[tip] + delta[tip - 2]) * 0.5
            elif good[tip - 1] and not good[tip]:
                delta[tip] = delta[tip - 1]
        delta[np.linalg.norm(delta, axis=1) < 1.5] = 0
        moved |= bool(delta.any())
        warped.append(points + delta)
    if not moved:
        return hand
    return combine_hands([
        mask for pts in warped if (mask := hand_mask(pts, ref.shape, ref.config, gray=current))
    ])


def hand_overlaps_face(
    hand: HandMask | None,
    face_bbox: tuple[int, int, int, int] | None,
    *,
    min_pixels: int = 256,
    min_opacity: float = 0.25,
) -> bool:
    """True khi vùng bàn tay (mask thật) giao đủ lớn với hộp khuôn mặt hiện tại."""
    if hand is None or face_bbox is None:
        return False
    x, y, w, h = (int(v) for v in face_bbox)
    if w <= 0 or h <= 0:
        return False
    hy, hx = hand.area
    y0, y1 = max(hy.start, y), min(hy.stop, y + h)
    x0, x1 = max(hx.start, x), min(hx.stop, x + w)
    if y1 <= y0 or x1 <= x0:
        return False
    alpha = hand.opacity[y0 - hy.start : y1 - hy.start, x0 - hx.start : x1 - hx.start]
    if alpha.size == 0:
        return False
    return int(np.count_nonzero(alpha >= float(min_opacity))) >= int(min_pixels)


def preserve_hand(frame: np.ndarray, shown: np.ndarray, hand: HandMask) -> int:
    """Restore visible foreground on a private render buffer. Never edit capture."""
    if shown.shape != frame.shape or np.shares_memory(frame, shown):
        return 0
    raw, out = frame[hand.area], shown[hand.area]
    alpha = hand.opacity
    if alpha.shape != out.shape[:2]:
        return 0
    changed = cv2.cvtColor(cv2.absdiff(raw, out), cv2.COLOR_BGR2GRAY)
    count = int(np.count_nonzero((changed > 0) & (alpha > 0.01)))
    if count:
        cv2.blendLinear(raw, out, alpha, cv2.subtract(1.0, alpha), dst=out)
    return count


class LiveHands:
    """One inference in flight. The render owns only its own frame's future."""

    def __init__(self, config: HandConfig | None = None) -> None:
        self.config = config or HandConfig(
            enabled=os.getenv("IMAGEGUARD_LIVE_HANDS", "1") == "1"
        )
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LiveHands")
        self._engine: Any = None
        self._mp: Any = None
        self._last_ms = -1
        self._disabled = not self.config.enabled or not HAND_PATH.is_file()
        self._task: Future[tuple[HandMask | None, float]] | None = None
        self._state_lock = threading.Lock()
        self._latest_mask: HandMask | None = None
        self._latest_seq = 0
        self._harvested_task: Future[tuple[HandMask | None, float]] | None = None

    def _harvest_locked(self, task: Future[tuple[HandMask | None, float]]) -> None:
        """Ghi nhận kết quả future đã xong để khung sau không mất mask khi timeout."""
        if task is self._harvested_task or not task.done():
            return
        self._harvested_task = task
        try:
            hand, _ms = task.result(timeout=0.0)
        except Exception:  # noqa: BLE001 - fail-open, coi như khung đó không có tay
            hand = None
        self._latest_mask = hand
        self._latest_seq += 1

    def submit(self, frame: np.ndarray) -> Future[tuple[HandMask | None, float]] | None:
        """Called by the UI thread, as is close. Never queue behind a late frame."""
        with self._state_lock:
            if self._disabled or (self._task is not None and not self._task.done()):
                return None
            if self._task is not None:
                self._harvest_locked(self._task)
            self._task = self._pool.submit(self._detect, frame)
            return self._task

    def latest(self) -> tuple[HandMask | None, int]:
        """Mask mới nhất đã hoàn tất + số thứ tự (kể cả task trước vừa xong sau timeout)."""
        with self._state_lock:
            if self._task is not None:
                self._harvest_locked(self._task)
            return self._latest_mask, self._latest_seq

    def _open(self) -> None:
        import mediapipe as mp

        if cached_sha256_file(HAND_PATH) != HAND_SHA256:
            raise ValueError("Hand Landmarker checksum mismatch")
        vision = mp.tasks.vision
        self._mp = mp
        with _LANDMARKER_CREATE_LOCK:
            self._engine = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_PATH)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=self.config.max_hands,
                )
            )

    def _detect(self, frame: np.ndarray) -> tuple[HandMask | None, float]:
        start = time.perf_counter()
        result = None
        if self._engine is None:
            try:
                self._open()
            except Exception:
                # Thiếu/hỏng model hoặc lỗi khởi tạo mới tắt hẳn (fail-open).
                self._disabled = True
                logging.getLogger(__name__).warning(
                    "Hand tracking unavailable", exc_info=True
                )
                return None, (time.perf_counter() - start) * 1000
        try:
            h, w = frame.shape[:2]
            size = min(w, self.config.detector_width)
            small = cv2.resize(frame, (size, max(1, round(h * size / w))))
            image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB),
            )
            self._last_ms = max(self._last_ms + 1, time.monotonic_ns() // 1_000_000)
            hands = self._engine.detect_for_video(image, self._last_ms).hand_landmarks
            if not hands:
                return None, (time.perf_counter() - start) * 1000
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            masks = []
            joints = []
            for group in hands:
                points = np.array([(p.x * w, p.y * h) for p in group], np.float32)
                mask = hand_mask(points, (h, w), self.config, gray=gray)
                if mask is not None:
                    masks.append(mask)
                    joints.append(points)
            result = combine_hands(masks)
            if result is not None:
                motion = _HandMotion((h, w), gray, tuple(joints), self.config)
                result = replace(result, observed_at=start, motion=motion)
        except Exception:
            # Lỗi inference tạm thời ở một khung không được tắt bàn tay cả phiên.
            logging.getLogger(__name__).warning(
                "Hand tracking frame failed", exc_info=True
            )
        return result, (time.perf_counter() - start) * 1000

    def _release(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None

    def close(self) -> None:
        """Release on the owning worker after any current detection, without blocking Qt."""
        with self._state_lock:
            self._disabled = True
            task = self._task
            self._task = None
        if task is not None:
            self._pool.submit(self._release)
        self._pool.shutdown(wait=False)
