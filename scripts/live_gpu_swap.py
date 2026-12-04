"""GPU realtime face swap (RTX 3060) — HyperSwap-256 / InSwapper-128 + BiSeNet CUDA.

Nâng cấp độ tự nhiên theo pipeline ghép mặt chuẩn của đồ án trên GPU CUDA:
- BiSeNet-19 chạy trên CUDA (``cache`` mỗi ``mask_every`` khung hoặc khi mặt
  nhảy >8% khoảng cách hai mắt) để cắt khít vùng mặt, trừ tóc mái/tai/cổ.
- Loại trừ hình học hai mắt khỏi mặt nạ gọng kính (``_eye_exclusion_mask_512``
  + ``_extract_glasses_rim_512``) giúp giữ nguyên gọng kính thật không lem màu.
- Khớp phân bố màu/sương mờ CIELab chỉ trên vùng da thuần (``_match_pure_skin_lab``),
  chiếu sáng tần số thấp (``_match_local_shading``), phản chiếu tròng kính
  (``_restore_eyeglass_glare``), hòa trộn Laplacian Pyramid 3 tầng trong ROI và
  chuyển vi hạt cảm biến từ khung camera thật (``_transfer_sensor_micrograin``).

Yêu cầu môi trường GPU riêng (PyTorch cu126 + onnxruntime-gpu, Python 3.13):
    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\live_gpu_swap.py --static
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from imageguard.evaluation.face_swap_demo import (
    laplacian_pyramid_blend,
)
from imageguard.evaluation.neural_swap import (
    ARC128_DST,
    ARC_DST,
    BISENET_MIN_BYTES,
    BISENET_PATH,
    HYPER_PATH,
    _align_face,
    _extract_glasses_rim_512,
    _eye_exclusion_mask_512,
    _load_emap,
    _match_local_shading,
    _match_pure_skin_lab,
    _restore_eyeglass_glare,
    _run_hyperswap,
    _run_inswapper,
    _transfer_sensor_micrograin,
    inswapper_path,
)
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
)

_BISENET_FACE_CLASSES = (1, 2, 3, 4, 5, 6, 10, 11, 12, 13)
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _gpu_session(model_path: Path):
    """Tạo session ONNX chạy CUDA; raise nếu CUDA không khả dụng."""
    import onnxruntime as ort

    ort.preload_dlls()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "CUDAExecutionProvider không khả dụng — kiểm tra driver/PyTorch"
        )
    return sess


def _read_bgr(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _write_png(path: Path, bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError(f"Không mã hóa được PNG: {path}")
    path.write_bytes(buf.tobytes())


class GpuRealtimeSwapper:
    """Gắn mặt nguồn tự nhiên trên GPU CUDA (HyperSwap-256 / InSwapper-128 + BiSeNet)."""

    def __init__(
        self,
        source_bgr: np.ndarray,
        *,
        model: str = "inswapper",
        mask_every: int = 6,
        boost: int = 2,
        detail_match: bool = True,
    ) -> None:
        """``mask_every=6``: mask ngữ nghĩa (BiSeNet 512px cố định, ~46 ms) đổi rất
        chậm giữa các khung; đo 04/12 trên chuỗi 12 khung có dịch/chuyển động nhẹ:
        3 → 6 tăng 8,8 → 10,6 fps mà cos_src không đổi (0,859 → 0,858).
        ``model='inswapper'`` mặc định: cos_src 0,84–0,87 và viền mượt hơn
        HyperSwap 0,79–0,80 (đo cùng lúc, cần emap — xem neural_swap_error).
        ``boost=2``: sinh mặt bằng strided sub-pixel tiling (chuẩn FaceFusion
        pixel-boost) ở ``base*boost`` px — inswapper 128→256, hyperswap 256→512.
        Lý do: mặt 128px phóng ~2,9 lần vào khung 720p trong khi nền giữ nguyên
        độ nét → mặt ghép trông "mềm/nhựa" rõ rệt (người dùng báo 04/12).
        ``detail_match=True``: sau khi blend, scale cao-tần da mặt ghép về đúng
        mức cao-tần da mặt THẬT của chính khung đó (đo trên ROI gốc, cùng không
        gian khung) — tự thích ứng theo camera/ánh sáng từng khung."""
        if model not in {"hyperswap", "inswapper"}:
            raise ValueError(f"model không hỗ trợ: {model!r}")
        if model == "inswapper":
            from imageguard.evaluation.neural_swap import neural_swap_error

            issue = neural_swap_error("inswapper")
            if issue is not None:
                raise ValueError(
                    f"inswapper không sẵn sàng ({issue}) — dùng model='hyperswap'"
                )
        self.model = model
        self._boost = max(1, min(int(boost), 4))
        base = 256 if model == "hyperswap" else 128
        self._size = base * self._boost
        self._dst_tpl = (
            ARC128_DST * (2.0 if model == "hyperswap" else 1.0) * self._boost
        )
        swap_path = HYPER_PATH if model == "hyperswap" else inswapper_path()
        self._swap = _gpu_session(swap_path)
        self._arc = _gpu_session(REPO / "models" / "w600k_r50.onnx")
        self._bisenet = (
            _gpu_session(BISENET_PATH)
            if BISENET_PATH.is_file()
            and BISENET_PATH.stat().st_size >= BISENET_MIN_BYTES
            else None
        )
        self._mask_every = max(1, int(mask_every))
        self.grain_strength = 0.45
        self.detail_match = bool(detail_match)
        self._detail_gain: float = 1.0
        self._detail_cache: tuple[int, int, np.ndarray, np.ndarray] | None = None
        self._mask_cache: (
            tuple[
                np.ndarray,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
            ]
            | None
        ) = None
        self._frames_since_mask = 0
        self._prev_pts: np.ndarray | None = None
        self._embedding = self._embed(source_bgr)
        self.stats: dict[str, Any] = {
            "frames": 0,
            "swapped": 0,
            "ms_swap": [],
            "ms_total": [],
        }

    def reset_cache(self) -> None:
        self._mask_cache = None
        self._frames_since_mask = 0
        self._prev_pts = None
        self._detail_gain = 1.0
        self._detail_cache = None

    def _embed(self, bgr: np.ndarray) -> np.ndarray:
        det = detect_primary_face_details(bgr, 640)
        if det is None:
            raise ValueError("Không phát hiện mặt trên ảnh nguồn.")
        aligned, _ = _align_face(bgr, det[2], ARC_DST, 112)
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5), swapRB=True, crop=False
        )
        name = self._arc.get_inputs()[0].name
        emb = np.asarray(
            self._arc.run(None, {name: blob})[0], dtype=np.float32
        ).reshape(1, -1)
        if self.model == "inswapper":
            emap = _load_emap()
            if emap is not None:
                norm = float(np.linalg.norm(emb)) + 1e-9
                return (emb.reshape(-1) @ emap).reshape(1, -1) / norm
        return emb / (np.linalg.norm(emb) + 1e-9)

    def _jumped(self, pts: np.ndarray) -> bool:
        if self._prev_pts is None or self._prev_pts.shape != pts.shape:
            return True
        drift = float(np.mean(np.linalg.norm(pts - self._prev_pts, axis=1)))
        eye_dist = max(12.0, float(np.linalg.norm(pts[1] - pts[0])))
        return drift > 0.08 * eye_dist

    def _parse_semantics_gpu(
        self,
        aligned_bgr: np.ndarray,
        eye_centers_512: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[
        np.ndarray,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
    ]:
        """Chạy BiSeNet-19 CUDA -> (face_mask, pure_skin, lens_mask, rim_mask)."""
        size = self._size
        if self._bisenet is None:
            m = np.zeros((size, size), np.uint8)
            cv2.ellipse(
                m,
                (size // 2, round(size * 0.51)),
                (round(size * 0.44), round(size * 0.50)),
                0,
                0,
                360,
                255,
                -1,
            )
            mf = cv2.GaussianBlur(
                m.astype(np.float32) / 255.0, (0, 0), max(1.5, size * 0.015)
            )
            return mf, None, None, None

        c512 = cv2.resize(aligned_bgr, (512, 512), interpolation=cv2.INTER_LINEAR)[
            :, :, ::-1
        ]
        inp = np.ascontiguousarray(
            (
                (c512.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
            ).transpose(2, 0, 1)[None]
        )
        in_name = self._bisenet.get_inputs()[0].name
        try:
            logits = np.asarray(self._bisenet.run(["output"], {in_name: inp})[0])[0]
        except Exception:  # noqa: BLE001 - một số bản export dùng tên output dạng số
            logits = np.asarray(self._bisenet.run(None, {in_name: inp})[0])[0]
        cls = logits.argmax(axis=0).astype(np.uint8)

        face_bi = np.isin(cls, _BISENET_FACE_CLASSES).astype(np.float32)
        skin_bi = (cls == 1).astype(np.float32)
        eye_excl = _eye_exclusion_mask_512(cls, size, eye_centers_512=eye_centers_512)
        lens_bi = ((cls == 6).astype(np.uint8) & (~eye_excl)).astype(np.float32)
        rim_mask = _extract_glasses_rim_512(cls, aligned_bgr, size, eye_excl=eye_excl)

        if size != 512:
            face_bi = cv2.resize(face_bi, (size, size), interpolation=cv2.INTER_LINEAR)
            skin_bi = cv2.resize(skin_bi, (size, size), interpolation=cv2.INTER_NEAREST)
            lens_bi = cv2.resize(lens_bi, (size, size), interpolation=cv2.INTER_LINEAR)

        face_bi = cv2.GaussianBlur(
            np.clip(face_bi, 0.0, 1.0), (0, 0), max(1.5, size * 0.014)
        )
        face_bi[:2, :] = 0.0
        face_bi[-2:, :] = 0.0
        face_bi[:, :2] = 0.0
        face_bi[:, -2:] = 0.0

        skin_ero = (
            cv2.erode(
                (skin_bi > 0.5).astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            )
            > 0
        )
        pure_skin = skin_ero if int(np.count_nonzero(skin_ero)) >= 128 else None
        lens_mask = (
            cv2.GaussianBlur(
                np.clip(lens_bi, 0.0, 1.0), (0, 0), max(1.0, size * 0.008)
            ).astype(np.float32)
            if float(np.max(lens_bi)) > 0.02
            else None
        )
        return (
            np.clip(face_bi, 0.0, 1.0).astype(np.float32),
            pure_skin,
            lens_mask,
            rim_mask,
        )

    def _generate(self, aligned: np.ndarray) -> np.ndarray:
        """Sinh mặt ở ``self._size`` px. ``boost>1``: strided sub-pixel tiling —
        mỗi tile ``aligned[ty::b, tx::b]`` đúng bằng kích thước gốc của generator
        (128 inswapper / 256 hyperswap) nhưng phủ vị trí sub-pixel khác nhau, ghép
        lại thành mặt ``base*boost`` px sắc nét hơn (chuẩn FaceFusion pixel-boost,
        cùng cơ chế ``NeuralFaceSwapper._run_generator``)."""
        b = self._boost
        is_hyper = self.model == "hyperswap"

        def _infer(tile: np.ndarray) -> np.ndarray:
            if is_hyper:
                out, _mask = _run_hyperswap(self._swap, self._embedding, tile)
                return out
            return _run_inswapper(self._swap, self._embedding, tile)

        if b == 1:
            return _infer(aligned)
        size = self._size
        face = np.zeros((size, size, 3), np.uint8)
        for ty in range(b):
            for tx in range(b):
                face[ty::b, tx::b] = _infer(aligned[ty::b, tx::b])
        return face

    def _detail_semantics(
        self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> tuple[int, int, np.ndarray, np.ndarray] | None:
        """Mask da mặt (cls 1) + da cổ (cls 14/15) trong ROI khung quanh mặt,
        sinh bởi BiSeNet GPU — CÙNG định nghĩa với chỉ số texture ratio dùng khi
        kiểm chứng (pad 0,9·max(bw,bh), erode 9×9). Cache theo nhịp mask_every
        như mask ngữ nghĩa; ROI dịch khi mặt nhảy (jumped → cache bị huỷ ở swap)."""
        if self._detail_cache is not None:
            return self._detail_cache
        if self._bisenet is None:
            return None
        fh, fw = frame_bgr.shape[:2]
        x, y, bw, bh = (int(v) for v in bbox)
        pad = int(0.9 * max(bw, bh))
        mx0, my0 = max(0, x - pad), max(0, y - pad)
        mx1, my1 = min(fw, x + bw + pad), min(fh, y + bh + pad)
        roi_m = frame_bgr[my0:my1, mx0:mx1]
        if roi_m.size == 0:
            return None
        c512 = cv2.resize(roi_m, (512, 512), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        inp = np.ascontiguousarray(
            (
                (c512.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
            ).transpose(2, 0, 1)[None]
        )
        in_name = self._bisenet.get_inputs()[0].name
        try:
            logits = np.asarray(self._bisenet.run(["output"], {in_name: inp})[0])[0]
        except Exception:  # noqa: BLE001 - một số bản export dùng tên output dạng số
            logits = np.asarray(self._bisenet.run(None, {in_name: inp})[0])[0]
        cls = logits.argmax(axis=0).astype(np.uint8)
        rh, rw = roi_m.shape[:2]
        if cls.shape[:2] != (rh, rw):
            cls = cv2.resize(
                cls.astype(np.float32), (rw, rh), interpolation=cv2.INTER_NEAREST
            ).astype(np.uint8)
        k = np.ones((9, 9), np.uint8)
        skin = cv2.erode((cls == 1).astype(np.uint8), k) > 0
        neck = cv2.erode(((cls == 14) | (cls == 15)).astype(np.uint8), k) > 0
        if int(skin.sum()) < 200 or int(neck.sum()) < 100:
            return None
        self._detail_cache = (mx0, my0, skin, neck)
        return self._detail_cache

    def _match_face_detail_frame(
        self, res: np.ndarray, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> np.ndarray:
        """Khớp TỈ LỆ cao-tần da-mặt/da-cổ của khung kết quả về đúng khung gốc,
        đo trong không gian khung với mask BiSeNet y hệt chỉ số kiểm chứng
        (texture ratio; chẩn đoán 04/12: IoU mask runtime↔chỉ số = 1,000).
        Lặp tối đa 3 lượt trong cùng khung để gain hội tụ (bù suy hao do feather
        mask + lượng tử hoá uint8); mỗi lượt kẹp [0,70; 1,40] để ổn định."""
        sem = self._detail_semantics(frame_bgr, bbox)
        if sem is None:
            return res
        mx0, my0, skin, neck = sem
        rh, rw = skin.shape
        roi_o = frame_bgr[my0 : my0 + rh, mx0 : mx0 + rw]
        go = cv2.cvtColor(roi_o, cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp_o = go - cv2.GaussianBlur(go, (0, 0), 2.0)
        tgt = float(hp_o[skin].std()) / (float(hp_o[neck].std()) + 1e-6)
        if tgt < 1e-4:
            return res
        w = cv2.GaussianBlur(skin.astype(np.float32), (0, 0), 3.0)[..., None]
        roi_r = res[my0 : my0 + rh, mx0 : mx0 + rw].astype(np.float32)
        total_gain = 1.0
        for _ in range(3):
            gr = cv2.cvtColor(roi_r, cv2.COLOR_BGR2GRAY)
            hp_r = gr - cv2.GaussianBlur(gr, (0, 0), 2.0)
            cur = float(hp_r[skin].std()) / (float(hp_r[neck].std()) + 1e-6)
            if cur < 1e-4:
                break
            g = float(np.clip(tgt / cur, 0.70, 1.40))
            if abs(g - 1.0) < 0.01:
                break
            roi_r = np.clip(roi_r + (g - 1.0) * hp_r[..., None] * w, 0.0, 255.0)
            total_gain *= g
        res[my0 : my0 + rh, mx0 : mx0 + rw] = roi_r.astype(np.uint8)
        self._detail_gain = total_gain
        return res

    def swap(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Trả ``(frame đã gắn tự nhiên, meta)``; ``(None, meta)`` nếu mất mặt."""
        t0 = time.perf_counter()
        self.stats["frames"] += 1
        det = detect_primary_face_details(frame_bgr, 640)
        if det is None:
            self.reset_cache()
            return None, {"face": False}
        bbox, conf, pts = det
        pts_arr = np.asarray(pts, dtype=np.float32)
        jumped = self._jumped(pts_arr)
        self._prev_pts = pts_arr

        size = self._size
        aligned, mat = _align_face(frame_bgr, pts_arr, self._dst_tpl, size)

        t1 = time.perf_counter()
        face = self._generate(aligned)
        self.stats["ms_swap"].append((time.perf_counter() - t1) * 1000.0)

        need_mask = (
            self._mask_cache is None
            or jumped
            or self._frames_since_mask >= self._mask_every
        )
        if need_mask:
            ones = np.ones((2, 1), dtype=np.float32)
            pts2_crop = np.hstack([pts_arr[:2], ones]) @ mat.T
            scale_512 = 512.0 / float(size)
            eye_centers_512 = (pts2_crop[0] * scale_512, pts2_crop[1] * scale_512)
            self._mask_cache = self._parse_semantics_gpu(aligned, eye_centers_512)
            self._frames_since_mask = 0
            self._detail_cache = (
                None  # mặt đã dịch/đến nhịp → mask ROI khung cũ hết hiệu lực
            )
        self._frames_since_mask += 1

        face_mask, pure_skin, lens_mask, rim_mask = self._mask_cache
        face_mask = face_mask.copy()

        # Đồng bộ tông da, độ mờ sương webcam, ánh sáng cục bộ và phản quang kính.
        face = _match_pure_skin_lab(
            face,
            aligned,
            pure_skin,
            (face_mask > 0.2).astype(np.uint8) * 255,
            alpha=0.80,
        )
        face = _match_local_shading(face, aligned, face_mask, strength=0.65)
        face = _restore_eyeglass_glare(face, aligned, lens_mask)
        if rim_mask is not None and float(np.max(rim_mask)) > 0.05:
            face_mask = np.clip(face_mask - 0.95 * rim_mask, 0.0, 1.0).astype(
                np.float32
            )

        fh, fw = frame_bgr.shape[:2]
        x, y, bw, bh = (int(v) for v in bbox)
        pad = int(0.40 * max(bw, bh)) + 16
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fw, x + bw + pad), min(fh, y + bh + pad)
        roi_w, roi_h = x1 - x0, y1 - y0
        roi = frame_bgr[y0:y1, x0:x1]

        inv = cv2.invertAffineTransform(mat)
        inv[0, 2] -= x0
        inv[1, 2] -= y0
        warped = cv2.warpAffine(
            face,
            inv,
            (roi_w, roi_h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mf = cv2.warpAffine(face_mask, inv, (roi_w, roi_h), flags=cv2.INTER_LINEAR)
        mf = cv2.GaussianBlur(
            np.clip(mf, 0.0, 1.0), (0, 0), max(1.5, 0.012 * min(bw, bh))
        )
        blended_roi = laplacian_pyramid_blend(roi, warped, mf, levels=3)
        blended_roi = _transfer_sensor_micrograin(
            blended_roi, roi, mf, strength=self.grain_strength
        )

        res = frame_bgr.copy()
        res[y0:y1, x0:x1] = blended_roi
        if self.detail_match:
            res = self._match_face_detail_frame(res, frame_bgr, bbox)
        self.stats["swapped"] += 1
        total_ms = (time.perf_counter() - t0) * 1000.0
        self.stats["ms_total"].append(total_ms)
        return res, {
            "face": True,
            "model": self.model,
            "conf": round(float(conf), 3),
            "glasses_rim": bool(
                rim_mask is not None and float(np.max(rim_mask)) > 0.05
            ),
            "ms": round(total_ms, 1),
        }


def _default_source_path() -> Path:
    preferred = REPO / "data" / "deepfake-coc-pilot" / "case-03.png"
    if preferred.is_file():
        return preferred
    return REPO / "data" / "demo_output" / "sources" / "portrait_02.jpg"


def _default_model() -> str:
    """InSwapper-128 nếu có emap (cos_src 0,84–0,87, nhanh hơn, viền mượt hơn
    HyperSwap 0,79–0,80 — đo 04/12 trên GPU); thiếu emap thì dùng HyperSwap."""

    from imageguard.evaluation.neural_swap import neural_swap_error

    return "inswapper" if neural_swap_error("inswapper") is None else "hyperswap"


def _run_static(sw: GpuRealtimeSwapper) -> int:
    samples = (
        (
            "dev0",
            REPO / "data" / "captures" / "camera_dev0_20261124T133733Z_bd08a084.png",
        ),
        ("dev1", REPO / "data" / "camera_demo" / "dev1" / "camera_orig_f00.png"),
    )
    out_dir = REPO / "data" / "demo_output"
    for tag, src_path in samples:
        frame = _read_bgr(src_path)
        if frame is None:
            print(f"[SKIP] thiếu ảnh mẫu: {src_path}")
            continue
        # Warmup 1 lần rồi đo ổn định lần 2 để phản ánh nhịp thực sau nạp CUDA.
        out, meta = sw.swap(frame)
        sw.reset_cache()
        out, meta = sw.swap(frame)
        if out is None:
            print(f"[WARN] không thấy mặt trong {src_path.name}")
            continue
        dest = out_dir / f"gpu_static_{tag}.png"
        _write_png(dest, out)
        print(
            f"static {tag:4s}: saved={dest.relative_to(REPO)} | "
            f"model={meta['model']} | total={meta['ms']:.1f} ms | "
            f"rim={meta['glasses_rim']}"
        )
    if sw.stats["ms_total"]:
        print(
            f"median_swap={np.median(sw.stats['ms_swap']):.1f} ms | "
            f"median_total={np.median(sw.stats['ms_total']):.1f} ms"
        )
    return 0


def _run_live(sw: GpuRealtimeSwapper) -> int:
    for idx, name in ((0, "laptop"), (1, "usb")):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(name, "không mở được")
            continue
        for _ in range(5):
            cap.read()
        sw.reset_cache()
        sw.stats = {"frames": 0, "swapped": 0, "ms_swap": [], "ms_total": []}
        t_end = time.time() + 8.0
        last = None
        while time.time() < t_end:
            ok, frame = cap.read()
            if not ok:
                continue
            out, _meta = sw.swap(frame)
            if out is not None:
                last = out
        cap.release()
        st = sw.stats
        med_swap = np.median(st["ms_swap"]) if st["ms_swap"] else 0.0
        med_tot = np.median(st["ms_total"]) if st["ms_total"] else 0.0
        print(
            f"{name:6s}: {st['frames']} khung / 8 s = {st['frames'] / 8:.1f} fps | "
            f"gắn {st['swapped']}/{st['frames']} | GPU swap {med_swap:.1f} ms | "
            f"tổng {med_tot:.1f} ms"
        )
        if last is not None:
            _write_png(REPO / f"data/demo_output/gpu_live_{name}.png", last)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="GPU realtime face-swap (CUDA).")
    parser.add_argument(
        "--source",
        type=Path,
        default=_default_source_path(),
        help="Đường dẫn ảnh khuôn mặt nguồn",
    )
    parser.add_argument(
        "--model",
        choices=("hyperswap", "inswapper"),
        default=_default_model(),
        help="Generator trên CUDA: inswapper (mặc định khi có emap) hoặc hyperswap",
    )
    parser.add_argument(
        "--boost",
        type=int,
        default=2,
        choices=(1, 2, 3, 4),
        help="Strided sub-pixel tiling: 1 = gốc generator (nhanh, mặt mềm), "
        "2 = inswapper 256px / hyperswap 512px (mặc định, nét hơn)",
    )
    parser.add_argument(
        "--no-detail-match",
        action="store_true",
        help="Tắt bước khớp cao-tần da mặt ghép theo da mặt thật của khung "
        "(mặc định: bật)",
    )
    parser.add_argument(
        "--static",
        action="store_true",
        help="Chạy trên ảnh camera tĩnh dev0/dev1 và xuất data/demo_output/gpu_static_*.png",
    )
    args = parser.parse_args(argv)
    donor = _read_bgr(args.source)
    if donor is None:
        print("thiếu ảnh nguồn", args.source)
        return 2
    sw = GpuRealtimeSwapper(
        donor,
        model=args.model,
        boost=args.boost,
        detail_match=not args.no_detail_match,
    )
    if args.static:
        return _run_static(sw)
    return _run_live(sw)


if __name__ == "__main__":
    raise SystemExit(main())
