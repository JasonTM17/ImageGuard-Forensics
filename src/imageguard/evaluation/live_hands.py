"""Keep the current camera hand in front of a rendered face."""

from __future__ import annotations

import itertools
import logging
import os
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import model_root
from imageguard.evaluation.face_mesh import _LANDMARKER_CREATE_LOCK
from imageguard.forensics.ml.face_detect import cached_sha256_file

HAND_PATH = model_root() / "models" / "hand_landmarker.task"
HAND_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"


@dataclass(frozen=True, slots=True)
class HandConfig:
    """Radius and soft border are fractions of the palm size."""

    enabled: bool = True
    max_hands: int = 2
    detector_width: int = 384
    wait_s: float = 0.004
    finger_radii: tuple[float, ...] = (0.145, 0.13, 0.13, 0.12, 0.11)
    tip_scale: float = 0.86
    feather: float = 0.024
    # Bàn tay phủ ra ngoài các khớp xương; bù thêm biên để lòng bàn tay
    # không bị trong suốt ở mép (fake face không lộ qua viền tay).
    palm_margin: float = 0.06
    min_palm_px: float = 14.0


@dataclass(frozen=True, slots=True)
class HandMask:
    area: tuple[slice, slice]
    opacity: np.ndarray
    count: int = 1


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


def hand_mask(
    points: np.ndarray,
    shape: tuple[int, int],
    cfg: HandConfig,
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
    mask = np.zeros((bottom - y, right - x), np.uint8)
    xy = np.rint(points - (x, y)).astype(np.int32)
    palm = np.zeros_like(mask)
    cv2.fillConvexPoly(palm, cv2.convexHull(xy[[0, 1, 2, 5, 9, 13, 17]]), 255)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * palm_margin + 1, 2 * palm_margin + 1)
    )
    palm = cv2.dilate(palm, kernel)
    np.maximum(mask, palm, out=mask)
    for i, ratio in enumerate(cfg.finger_radii):
        chain = xy[1 + 4 * i : 5 + 4 * i]
        radius = span * ratio
        for j, (a, b) in enumerate(itertools.pairwise(chain)):
            r = max(1, round(radius * (1 - (1 - cfg.tip_scale) * j / 2)))
            cv2.line(mask, a, b, 255, 2 * r)
    soft = cv2.GaussianBlur(mask, (0, 0), sigma)
    # Truncate the weak Gaussian tails so neighbouring fingers stay separate.
    opacity = np.clip((soft.astype(np.float32) / 255.0 - 0.10) / 0.80, 0.0, 1.0)
    return HandMask(np.s_[y:bottom, x:right], opacity)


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
            masks = []
            for group in hands:
                points = np.array([(p.x * w, p.y * h) for p in group], np.float32)
                mask = hand_mask(points, (h, w), self.config)
                if mask is not None:
                    masks.append(mask)
            result = combine_hands(masks)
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
