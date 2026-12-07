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

from dataclasses import dataclass

import cv2
import numpy as np

from imageguard.evaluation.neural_swap import (
    _warp_crop_roi_bounds,
    umeyama_similarity,
)


@dataclass
class _Patched:
    """Mặt đã swap ở hệ toạ độ ảnh gốc + 5 mốc tại thời điểm swap."""

    face_rgb: np.ndarray  # crop mặt đã swap (BGR), hệ ảnh gốc
    box: tuple[int, int, int, int]  # (x, y, w, h) của crop trong ảnh gốc
    pts: np.ndarray  # (5, 2) mốc lúc swap
    mask: np.ndarray | None = None  # mask ngữ nghĩa đã chuẩn hóa [0,1] của crop


class FaceTrackerCompositor:
    """Dán mặt đã swap (lần trước) lên khung camera mới theo mốc hiện tại."""

    def __init__(self, *, max_jump: float = 0.45, pad: float = 0.35) -> None:
        self._patched: _Patched | None = None
        self.max_jump = float(max_jump)  # tỷ lệ so với khoảng cách 2 mắt
        self.pad = float(pad)
        self.stats = {"frames": 0, "pasted": 0, "held_back": 0}

    def reset(self) -> None:
        self._patched = None
        self.stats = {"frames": 0, "pasted": 0, "held_back": 0}

    def update(
        self,
        swapped_bgr: np.ndarray,
        landmarks: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> None:
        """Ghi nhận kết quả swap mới: cắt vùng mặt quanh mốc để dùng lại."""
        pts = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
        cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        eye = float(np.linalg.norm(pts[1] - pts[0])) or 1.0
        r = eye * 1.9 + 1.0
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
        )

    def composite(
        self, frame_bgr: np.ndarray, landmarks: np.ndarray | None
    ) -> tuple[np.ndarray, str]:
        """Trả ``(khung hiển thị, trạng thái)``; trạng thái ∈ pasted/held/none."""
        self.stats["frames"] += 1
        p = self._patched
        if p is None or landmarks is None:
            return frame_bgr, "none"
        cur = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
        eye = float(np.linalg.norm(cur[1] - cur[0])) or 1.0
        prev_abs = p.pts + np.array([p.box[0], p.box[1]], dtype=np.float32)
        jump = float(np.mean(np.linalg.norm(cur - prev_abs, axis=1)))
        if jump > self.max_jump * eye:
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
        sigma = max(1.5, eye * 0.04)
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
        m_roi = cv2.GaussianBlur(m_roi, (0, 0), sigma)[:, :, None]
        roi_frame = frame_bgr[y0:y1, x0:x1].astype(np.float32)
        blended_roi = roi_frame * (1.0 - m_roi) + warped_roi.astype(np.float32) * m_roi
        out = frame_bgr.copy()
        out[y0:y1, x0:x1] = np.clip(np.rint(blended_roi), 0, 255).astype(np.uint8)
        self.stats["pasted"] += 1
        return out, "pasted"
