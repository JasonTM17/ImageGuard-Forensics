"""GPU realtime face swap (RTX 3060, 04/12) — HyperSwap-256 qua onnxruntime CUDA.

Đo trên RTX 3060 Laptop (6 GB): HyperSwap-256 **22,8 ms/lần (44 fps)** trên GPU
so với **403,8 ms (2 fps)** trên CPU — nhanh hơn 17,7×.

Yêu cầu môi trường GPU riêng (PyTorch cu126 + onnxruntime-gpu 1.26, Python 3.13):
    C:\\ImageGuard_GPU\\venv\\Scripts\\python.exe scripts\\live_gpu_swap.py
`onnxruntime.preload_dlls()` nạp CUDA/cuDNN DLL từ thư mục lib của PyTorch.

Module Qt-free; dùng lại YuNet (CPU, ~8 ms ở 640 px) để tìm mặt.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def _gpu_session(model_path: Path):
    """Tạo session ONNX chạy CUDA; raise nếu CUDA không khả dụng."""
    import onnxruntime as ort

    ort.preload_dlls()
    sess = ort.InferenceSession(
        str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    if sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            "CUDAExecutionProvider không khả dụng — kiểm tra driver/PyTorch"
        )
    return sess


class GpuRealtimeSwapper:
    """Gắn mặt nguồn với HyperSwap-256 chạy trên GPU, bám từng khung camera."""

    def __init__(self, source_bgr: np.ndarray) -> None:
        from imageguard.evaluation.neural_swap import _align_face
        from imageguard.forensics.ml.face_detect import detect_primary_face_details

        self._align = staticmethod(_align_face)
        self._detect = staticmethod(detect_primary_face_details)
        self._swap = _gpu_session(REPO / "models" / "hyperswap_1a_256.onnx")
        self._arc = _gpu_session(REPO / "models" / "w600k_r50.onnx")
        self._embedding = self._embed(source_bgr)
        self.stats = {"frames": 0, "swapped": 0, "ms_swap": [], "ms_total": []}

    def _embed(self, bgr: np.ndarray) -> np.ndarray:
        det = self._detect(bgr, 640)
        if det is None:
            raise ValueError("Không phát hiện mặt trên ảnh nguồn.")
        arc_dst = np.array(
            [
                [38.2946, 51.6963],
                [73.5318, 51.5014],
                [56.0252, 71.7366],
                [41.5493, 92.3655],
                [70.7299, 92.2041],
            ],
            dtype=np.float32,
        )
        aligned, _ = self._align(bgr, det[2], arc_dst, 112)
        blob = cv2.dnn.blobFromImage(
            aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5), swapRB=True, crop=False
        )
        name = self._arc.get_inputs()[0].name
        e = np.asarray(self._arc.run(None, {name: blob})[0], dtype=np.float32).reshape(
            1, -1
        )
        return e / (np.linalg.norm(e) + 1e-9)

    def swap(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, dict]:
        """Trả ``(frame đã gắn, meta)``; ``(None, meta)`` nếu không có mặt."""
        t0 = time.perf_counter()
        self.stats["frames"] += 1
        det = self._detect(frame_bgr, 640)
        if det is None:
            return None, {"face": False}
        bbox, conf, pts = det
        arc128 = (
            np.array(
                [
                    [0.36167656, 0.40387734],
                    [0.63696719, 0.40235469],
                    [0.50019687, 0.56044219],
                    [0.38710391, 0.72160547],
                    [0.61507734, 0.73734470],
                ],
                dtype=np.float32,
            )
            * 256.0
        )

        aligned, mat = self._align(frame_bgr, np.asarray(pts, np.float32), arc128, 256)
        rgb = aligned[:, :, ::-1].astype(np.float32) / 255.0
        inp = np.ascontiguousarray(((rgb - 0.5) / 0.5).transpose(2, 0, 1)[None])
        t1 = time.perf_counter()
        out = np.asarray(
            self._swap.run(None, {"target": inp, "source": self._embedding})[0]
        )[0]
        self.stats["ms_swap"].append((time.perf_counter() - t1) * 1000)
        face = (np.clip(out.transpose(1, 2, 0) * 0.5 + 0.5, 0, 1) * 255).astype(
            np.uint8
        )[:, :, ::-1]

        # ---- composite: chỉ trong bbox mặt (+lề feather), không toàn khung ----
        fh, fw = frame_bgr.shape[:2]
        x, y, bw, bh = (int(v) for v in bbox)
        pad = int(0.35 * max(bw, bh)) + 8
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(fw, x + bw + pad), min(fh, y + bh + pad)
        roi_w, roi_h = x1 - x0, y1 - y0
        roi = frame_bgr[y0:y1, x0:x1]
        # affine về hệ ROI: trừ (x0, y0) ở cột translation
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
        m = np.zeros((256, 256), np.uint8)
        cv2.ellipse(m, (128, 131), (120, 141), 0, 0, 360, 255, -1)
        mf = cv2.warpAffine(m.astype(np.float32) / 255.0, inv, (roi_w, roi_h))
        mf = cv2.GaussianBlur(mf, (0, 0), max(2.0, 0.02 * min(bw, bh)))[:, :, None]
        blended = roi.astype(np.float32) * (1 - mf) + warped.astype(np.float32) * mf
        res = frame_bgr.copy()
        res[y0:y1, x0:x1] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        self.stats["swapped"] += 1
        self.stats["ms_total"].append((time.perf_counter() - t0) * 1000)
        return res, {
            "face": True,
            "conf": round(float(conf), 3),
            "ms": round(self.stats["ms_total"][-1], 1),
        }


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    donor_path = REPO / "data/demo_output/sources/portrait_02.jpg"
    donor = cv2.imread(str(donor_path))
    if donor is None:
        print("thiếu ảnh nguồn", donor_path)
        return 2
    sw = GpuRealtimeSwapper(donor)
    for idx, name in ((0, "laptop"), (1, "usb")):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(name, "không mở được")
            continue
        for _ in range(5):
            cap.read()
        sw.stats = {"frames": 0, "swapped": 0, "ms_swap": [], "ms_total": []}
        t_end = time.time() + 8
        last = None
        while time.time() < t_end:
            ok, f = cap.read()
            if not ok:
                continue
            out, _m = sw.swap(f)
            if out is not None:
                last = out
        cap.release()
        st = sw.stats
        print(
            f"{name:6s}: {st['frames']} khung / 8 s = {st['frames'] / 8:.1f} fps hiển thị | "
            f"gắn {st['swapped']}/{st['frames']} | GPU swap {np.median(st['ms_swap']) if st['ms_swap'] else 0:.1f} ms | "
            f"tổng {np.median(st['ms_total']) if st['ms_total'] else 0:.1f} ms"
        )
        if last is not None:
            cv2.imwrite(str(REPO / f"data/demo_output/gpu_live_{name}.png"), last)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
