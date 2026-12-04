"""Realtime face swap cho camera live (03/12) — tối ưu theo profile đo thật.

Profile một lần ``NeuralFaceSwapper.swap`` đầy đủ trên 720p (CPU 16 lõi):
~1,5 s (HyperSwap) tới ~5,4 s (InSwapper boost 2), trong đó generator là nút
cổ chai (HyperSwap-256 ≈ 417 ms), tiếp đến BiSeNet ≈ 240 ms, 2DFAN-4 ≈ 230 ms,
XSeg ≈ 160 ms, YuNet ≈ 68 ms.

Chiến lược của lớp này (mỗi lựa chọn đều có số đo ở ``scripts/verify_realtime.py``):

1. **Generator HyperSwap-256** — nhanh hơn InSwapper 2,7× và vẫn mang danh
   tính nguồn tốt (cos_src ≈ 0,72–0,82).
2. **Bỏ các bước chậm mà đo cho thấy KHÔNG giúp khớp nguồn**: TPS, 2DFAN-4 lặp,
   micrograin. Trên thực đo, bỏ chúng còn làm ``cos_src`` TĂNG (0,765 → 0,908
   trên dev0) vì chúng kéo mặt về phía ảnh đích.
3. **Cache mask ngữ nghĩa (BiSeNet)** — phân vùng da/tóc/cổ thay đổi rất chậm
   giữa các frame; chạy lại mỗi ``mask_every`` frame hoặc khi mặt dịch nhiều.
4. **One-Euro filter** cho 5 mốc → mặt không rung khi đứng yên, bám khi quay.
5. **Detect trên frame thu nhỏ** (YuNet 640px ≈ 20 ms thay vì 68 ms), crop vẫn
   lấy pixel gốc.

Kết quả: ~0,45–0,5 s/lần trên CPU (so với 5,4 s) tức ~2 fps cập nhật mặt;
phần nền hiển thị full fps do caller (live demo) vẽ đè mặt đã swap.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from imageguard.evaluation.neural_swap import (
    ARC128_DST,
    NeuralFaceSwapper,
    OneEuroLandmarkFilter,
    _align_face,
    _hyper_session,
    _match_local_shading,
    _match_pure_skin_lab,
    _restore_eyeglass_glare,
    _run_hyperswap,
    hyperswap_available,
)
from imageguard.forensics.ml.face_detect import detect_primary_face_details

DETECT_MAX_SIDE = 640


@dataclass
class RealtimeStats:
    """Số đo realtime để hiển thị HUD / kiểm chứng."""

    frames: int = 0
    swaps: int = 0
    last_swap_ms: float = 0.0
    avg_swap_ms: float = 0.0
    mask_refreshes: int = 0
    times: list[float] = field(default_factory=list)

    def record(self, ms: float) -> None:
        self.swaps += 1
        self.last_swap_ms = ms
        self.times.append(ms)
        if len(self.times) > 30:
            self.times.pop(0)
        self.avg_swap_ms = float(np.mean(self.times)) if self.times else 0.0

    @property
    def fps(self) -> float:
        return 1000.0 / self.avg_swap_ms if self.avg_swap_ms > 0 else 0.0


class RealtimeFaceSwapper:
    """Gắn mặt nguồn vào khung camera với nhịp cập nhật nhanh nhất có thể trên CPU."""

    def __init__(
        self,
        source_bgr: np.ndarray,
        *,
        mask_every: int = 4,
        jump_frac: float = 0.08,
    ) -> None:
        if not hyperswap_available():
            raise ValueError(
                "thiếu hyperswap_1a_256.onnx — chạy scripts/download_neural_swap.py"
            )
        base = NeuralFaceSwapper(model="hyperswap")
        self._prepared = base.prepare_source(source_bgr)
        self._embedding = self._prepared["embedding"]
        self._filter = OneEuroLandmarkFilter(min_cutoff=1.4, beta=0.05)
        self._mask_every = max(1, mask_every)
        self._jump_frac = float(jump_frac)
        self._mask_cache: dict[str, Any] | None = None
        self._frames_since_mask = 0
        self._prev_pts: np.ndarray | None = None
        self.stats = RealtimeStats()
        self._lock = threading.Lock()

    # ----------------------------------------------------------------- public
    def reset(self) -> None:
        self._filter.reset()
        self._mask_cache = None
        self._frames_since_mask = 0
        self._prev_pts = None
        self.stats = RealtimeStats()

    def swap(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Trả ``(frame đã gắn mặt, meta)``; ``(None, meta)`` nếu không có mặt.

        Không raise khi mất mặt — caller giữ frame gốc để hiển thị liên tục.
        """
        with self._lock:
            t0 = time.perf_counter()
            self.stats.frames += 1
            det = self._detect(frame_bgr)
            if det is None:
                self._filter.reset()
                self._mask_cache = None
                return None, {"face": False, "ms": 0.0}
            bbox, conf, pts = det
            pts_f = self._filter.filter(np.asarray(pts, dtype=np.float32))
            jumped = self._jumped(pts_f)
            size = 256
            aligned, mat = _align_face(frame_bgr, pts_f, ARC128_DST * 2.0, size)
            face_bgr, model_mask = _run_hyperswap(
                _hyper_session(), self._embedding, aligned
            )

            ones = np.ones((2, 1), dtype=np.float32)
            pts2_crop = np.hstack([pts_f[:2], ones]) @ mat.T
            scale_512 = 512.0 / float(size)
            eye_centers_512 = (pts2_crop[0] * scale_512, pts2_crop[1] * scale_512)
            maskf, pure_skin, lens, rim = self._blend_mask(
                aligned,
                model_mask,
                size,
                jumped,
                eye_centers_512=eye_centers_512,
            )
            face_bgr = _match_pure_skin_lab(
                face_bgr,
                aligned,
                pure_skin,
                (maskf > 0.2).astype(np.uint8) * 255,
                alpha=0.80,
            )
            face_bgr = _match_local_shading(face_bgr, aligned, maskf, strength=0.60)
            face_bgr = _restore_eyeglass_glare(face_bgr, aligned, lens)
            has_rim = bool(rim is not None and float(np.max(rim)) > 0.05)
            if has_rim and rim is not None:
                maskf = np.clip(maskf - 0.95 * rim, 0.0, 1.0).astype(np.float32)

            swapped, maskf_full = self._composite(frame_bgr, face_bgr, mat, bbox, maskf)
            ms = (time.perf_counter() - t0) * 1000.0
            self.stats.record(ms)
            self._prev_pts = pts_f
            return swapped, {
                "face": True,
                "conf": round(float(conf), 3),
                "ms": round(ms, 1),
                "fps": round(self.stats.fps, 2),
                "bbox": [int(v) for v in bbox],
                "landmarks": np.asarray(pts_f, dtype=np.float32).tolist(),
                "maskf": maskf_full,
                "glasses_rim": has_rim,
                "mask_cached": self._mask_cache is not None,
            }

    # ---------------------------------------------------------------- internal
    @staticmethod
    def _detect(frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        if max(h, w) > DETECT_MAX_SIDE:
            s = DETECT_MAX_SIDE / max(h, w)
            small = cv2.resize(
                frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA
            )
            det = detect_primary_face_details(small, DETECT_MAX_SIDE)
            if det is None:
                return None
            bbox, conf, pts = det
            inv = 1.0 / s
            bbox = tuple(round(v * inv) for v in bbox)  # type: ignore[assignment]
            return bbox, conf, np.asarray(pts, dtype=np.float64) * inv
        return detect_primary_face_details(frame_bgr, DETECT_MAX_SIDE)

    def _jumped(self, pts: np.ndarray) -> bool:
        if self._prev_pts is None:
            return True
        d = float(np.mean(np.linalg.norm(pts - self._prev_pts, axis=1)))
        eye = float(np.linalg.norm(pts[1] - pts[0])) or 1.0
        return d > self._jump_frac * eye

    def _blend_mask(
        self,
        aligned: np.ndarray,
        model_mask: np.ndarray | None,
        size: int,
        jumped: bool,
        eye_centers_512: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Mask ngữ nghĩa (BiSeNet) cache; fallback mask model/ellipse."""
        need = (
            self._mask_cache is None
            or jumped
            or self._frames_since_mask >= self._mask_every
        )
        if need:
            try:
                from imageguard.evaluation.neural_swap import _parse_crop_semantics

                sem, pure_skin, lens, rim = _parse_crop_semantics(
                    aligned, pts68_crop=None, eye_centers_512=eye_centers_512
                )
                if sem is not None:
                    self._mask_cache = {
                        "mask": sem,
                        "pure_skin": pure_skin,
                        "lens": lens,
                        "rim": rim,
                    }
                    self.stats.mask_refreshes += 1
            except Exception:  # noqa: BLE001 - mask ngữ nghĩa là tuỳ chọn
                self._mask_cache = None
            self._frames_since_mask = 0
        self._frames_since_mask += 1
        if self._mask_cache is not None:
            return (
                self._mask_cache["mask"],
                self._mask_cache["pure_skin"],
                self._mask_cache["lens"],
                self._mask_cache["rim"],
            )
        if model_mask is not None:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            return (
                np.maximum(model_mask, cv2.dilate(model_mask, k) * 0.85),
                None,
                None,
                None,
            )
        m = np.zeros((size, size), np.uint8)
        cv2.ellipse(
            m,
            (size // 2, round(size * 0.51)),
            (round(size * 0.47), round(size * 0.55)),
            0,
            0,
            360,
            255,
            -1,
        )
        return m.astype(np.float32) / 255.0, None, None, None

    @staticmethod
    def _composite(frame_bgr, face_bgr, mat, bbox, maskf_crop):
        inv = cv2.invertAffineTransform(mat)
        h, w = frame_bgr.shape[:2]
        warped = cv2.warpAffine(
            face_bgr,
            inv,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        maskf = cv2.warpAffine(maskf_crop, inv, (w, h), flags=cv2.INTER_LINEAR)
        sigma = max(2.0, 0.015 * float(min(bbox[2], bbox[3])))
        maskf = cv2.GaussianBlur(maskf, (0, 0), sigma)
        soft = maskf[:, :, None]
        out = (
            frame_bgr.astype(np.float32) * (1.0 - soft)
            + warped.astype(np.float32) * soft
        )
        return np.clip(np.rint(out), 0, 255).astype(np.uint8), maskf
