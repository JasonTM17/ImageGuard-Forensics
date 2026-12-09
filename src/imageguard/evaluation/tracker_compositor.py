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

Chỉ dùng OpenCV (warpAffine ~1–3 ms), không suy luận thêm.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from imageguard.evaluation.neural_swap import (
    OneEuroLandmarkFilter,
    _warp_crop_roi_bounds,
    umeyama_similarity,
)


@dataclass
class _Patched:
    """Mặt đã swap + 5 mốc tại thời điểm swap (hỗ trợ cả crop sạch lẫn ảnh đã ghép)."""

    face_rgb: np.ndarray  # crop mặt đã swap (BGR)
    box: tuple[int, int, int, int]  # (x, y, w, h) trong ảnh gốc (chế độ legacy)
    pts: np.ndarray  # (5, 2) mốc trong hệ toạ độ face_rgb
    mask: np.ndarray | None = None  # mask ngữ nghĩa [0, 1] trong hệ toạ độ face_rgb
    rim: np.ndarray | None = None  # mask gọng kính [0, 1] trong hệ toạ độ face_rgb
    orig_pts: np.ndarray | None = None  # (5, 2) mốc hệ toạ độ khung gốc lúc swap
    is_clean_crop: bool = False  # True nếu face_rgb là crop sinh thuần (chưa pha nền)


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
    ) -> None:
        self._patched: _Patched | None = None
        self.max_jump = float(max_jump)  # tỷ lệ so với khoảng cách 2 mắt
        self.pad = float(pad)
        self._smooth = bool(smooth)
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
        self._lm_filter = (
            OneEuroLandmarkFilter(min_cutoff=4.5, beta=0.35, fps=24.0)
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
        self._last_pts = pts.copy()
        self._last_pts_ts = time.perf_counter()
        self._grace_left = self._hold_grace
        if self._patched is not None and self._patched.is_clean_crop:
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
                ).copy()
            r_clean: np.ndarray | None = None
            if (
                crop_rim is not None
                and crop_rim.shape[:2] == (ch, cw)
                and float(np.max(crop_rim)) > 0.05
            ):
                r_clean = np.clip(
                    np.asarray(crop_rim, dtype=np.float32), 0.0, 1.0
                ).copy()
            self._patched = _Patched(
                face_rgb=np.ascontiguousarray(face_crop).copy(),
                box=(0, 0, cw, ch),
                pts=pts_crop,
                mask=m_clean,
                rim=r_clean,
                orig_pts=pts.copy(),
                is_clean_crop=True,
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
            ).copy()
        self._patched = _Patched(
            face_rgb=swapped_bgr[y0:y1, x0:x1].copy(),
            box=(x0, y0, x1 - x0, y1 - y0),
            pts=pts - np.array([x0, y0], dtype=np.float32),
            mask=mask_crop,
            orig_pts=pts.copy(),
            is_clean_crop=False,
        )

    def composite(
        self, frame_bgr: np.ndarray, landmarks: np.ndarray | None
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
        # W5 (12/2026): feather rộng hơn một chút để mép dán chìm vào nền thay vì
        # để lộ đường viền cứng quanh mặt (nguồn than phiền "nhìn giả").
        sigma = max(2.0, eye * (0.06 if p.is_clean_crop else 0.045))
        pad = max(16, int(np.ceil(4.5 * sigma)) + 4)
        bounds = _warp_crop_roi_bounds(
            p.face_rgb.shape[0], p.face_rgb.shape[1], mat, (h, w), pad
        )
        if bounds is None:
            self.stats["held_back"] += 1
            return frame_bgr, "held"
        x0, y0, x1, y1 = bounds
        rw, rh = x1 - x0, y1 - y0
        mat_roi = mat.copy()
        mat_roi[0, 2] -= float(x0)
        mat_roi[1, 2] -= float(y0)
        warped_roi = cv2.warpAffine(
            p.face_rgb,
            mat_roi,
            (rw, rh),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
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
        m_roi = np.clip(
            cv2.warpAffine(m_src, mat_roi, (rw, rh), flags=cv2.INTER_LINEAR),
            0.0,
            1.0,
        )
        prev = self._prev_patched
        if (
            self.fade_s > 0.0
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
                    m_roi_p = np.clip(
                        cv2.warpAffine(
                            prev.mask, mat_p_roi, (rw, rh), flags=cv2.INTER_LINEAR
                        ),
                        0.0,
                        1.0,
                    )
                    warped_roi = np.clip(
                        (1.0 - alpha) * warp_p.astype(np.float32)
                        + alpha * warped_roi.astype(np.float32),
                        0,
                        255,
                    ).astype(np.uint8)
                    m_roi = np.clip(
                        (1.0 - alpha) * m_roi_p + alpha * m_roi, 0.0, 1.0
                    )
        eff_mask = np.clip(cv2.GaussianBlur(m_roi, (0, 0), sigma), 0.0, 1.0)
        if p.rim is not None and p.rim.shape[:2] == p.face_rgb.shape[:2]:
            k_sz = max(5, (min(p.rim.shape[:2]) // 36) | 1)
            rim_wide = cv2.dilate(
                p.rim, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
            )
            warped_rim = cv2.warpAffine(
                rim_wide, mat_roi, (rw, rh), flags=cv2.INTER_LINEAR
            )
            soft_rim = np.clip(cv2.GaussianBlur(warped_rim, (0, 0), 1.5), 0.0, 1.0)
            if float(np.max(soft_rim)) > 0.05:
                eff_mask = np.ascontiguousarray(
                    eff_mask * (1.0 - soft_rim), dtype=np.float32
                )
        roi_frame = frame_bgr[y0:y1, x0:x1]
        blended_roi = cv2.blendLinear(warped_roi, roi_frame, eff_mask, 1.0 - eff_mask)
        out = frame_bgr.copy()
        out[y0:y1, x0:x1] = blended_roi
        if recv is not None and not extrapolated_jump:
            self._update_velocity(recv, now)
            self._last_pts = recv.copy()
            self._grace_left = self._hold_grace
        self.stats["pasted"] += 1
        return out, "pasted"
