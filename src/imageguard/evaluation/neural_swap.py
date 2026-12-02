"""Neural face-swap (InsightFace inswapper_128 + ArcFace w600k) — ONNX CPU.

Đây là "model native" đúng nghĩa cho face-swap chất lượng cao (cùng bộ model
mà roop/facefusion dùng), khác hẳn Poisson classical: mặt nguồn được mã hoá
thành embedding 512-D (ArcFace), rồi inswapper sinh khuôn mặt 128×128 căn
chỉnh theo 5 điểm mốc rồi dán ngược về khung với mask mềm.

Ràng buộc:
- Chạy OFFLINE, CPU qua onnxruntime — không tải lúc runtime.
- Trọng số KHÔNG commit (``models/``); tải 1 lần bằng
  ``scripts/download_neural_swap.py`` với pin SHA-256.
- Licence: InsightFace inswapper phát hành cho nghiên cứu phi thương mại
  (xem docs/third-party-models.md); model phục vụ TẠO KỊCH BẢN kiểm chứng
  trên chính người dùng đồng ý — không phục vụ mạo danh.

Pipeline (khớp chuẩn DeepfakeBench/facefusion):
1. ArcFace 5-point template 112×112 → affine align mặt nguồn → embedding
   ``(x−127.5)/127.5`` RGB CHW → w600k_r50 → ``(1,512)``.
2. inswapper template = ArcFace template ×128/112 → align mặt đích 128×128,
   ``/255`` RGB CHW → inswapper(source=embedding, target=frame) → 128×128.
3. Warp ngược về khung gốc bằng nghịch đảo affine; mask ellipse mềm.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.paths import model_root
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
    sha256_file,
)

INSWAPPER_PATH = model_root() / "models" / "inswapper_128.onnx"
ARCFACE_PATH = model_root() / "models" / "w600k_r50.onnx"
INSWAPPER_SIZE = 554_253_681  # byte — kiểm tra thô, sha pin ở script tải
ARCFACE_MIN_BYTES = 50 * 1024 * 1024  # file thật ~166MB; chặn file rác

# ArcFace 5-point template (112×112), thứ tự trái→phải theo trục x ảnh.
ARC_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
SWAP_SCALE = 128.0 / 112.0
SWAP_DST = ARC_DST * SWAP_SCALE

_session_lock = threading.Lock()
_swap_session: Any = None
_arc_session: Any = None


def neural_swap_error() -> str | None:
    """None nếu 2 model sẵn sàng; chuỗi lý do nếu thiếu/hỏng."""
    if not INSWAPPER_PATH.is_file():
        return "missing inswapper_128.onnx"
    if INSWAPPER_PATH.stat().st_size < 100 * 1024 * 1024:
        return "inswapper_128.onnx quá nhỏ (tải lỗi?)"
    if not ARCFACE_PATH.is_file():
        return "missing w600k_r50.onnx"
    if ARCFACE_PATH.stat().st_size < ARCFACE_MIN_BYTES:
        return "w600k_r50.onnx quá nhỏ (tải lỗi?)"
    return None


def _sessions() -> tuple[Any, Any]:
    global _swap_session, _arc_session
    import onnxruntime as ort

    with _session_lock:
        if _swap_session is None or _arc_session is None:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            _swap_session = ort.InferenceSession(
                str(INSWAPPER_PATH), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            _arc_session = ort.InferenceSession(
                str(ARCFACE_PATH), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
    return _swap_session, _arc_session


def _align_face(bgr: np.ndarray, pts: np.ndarray, dst: np.ndarray,
                size: int) -> tuple[np.ndarray, np.ndarray]:
    """Affine 5 điểm mốc → ảnh mặt căn chỉnh ``size×size`` + ma trận biến đổi."""
    src = np.asarray(pts, dtype=np.float32)
    mat, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if mat is None:
        raise ValueError("Không ước lượng được affine 5 điểm mốc.")
    aligned = cv2.warpAffine(
        bgr, mat, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, mat


def _embedding_from_aligned(aligned_112: np.ndarray) -> np.ndarray:
    _swap, arc = _sessions()
    blob = cv2.dnn.blobFromImage(
        aligned_112, 1.0 / 127.5, (112, 112), (127.5, 127.5),
        swapRB=True, crop=False,
    )
    input_name = arc.get_inputs()[0].name
    emb = arc.run(None, {input_name: blob})[0]
    emb = np.asarray(emb, dtype=np.float32).reshape(1, -1)
    # inswapper được train với embedding ĐÃ L2-normalize (self-swap PSNR
    # 24,7 dB vs 12 dB khi dùng raw — đo trên case-03): thiếu bước này output
    # loang màu như ảnh hỏng.
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    return emb


class NeuralFaceSwapper:
    """Bọc 2 session ONNX: chuẩn bị embedding nguồn MỘT lần, swap từng khung."""

    def __init__(self) -> None:
        issue = neural_swap_error()
        if issue is not None:
            raise ValueError(
                f"model neural swap chưa sẵn sàng ({issue}) — chạy "
                "scripts/download_neural_swap.py"
            )
        _sessions()  # load sớm để lỗi ONNX hiện ngay

    def prepare_source(self, source_bgr: np.ndarray) -> dict[str, Any]:
        det = detect_primary_face_details(source_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh nguồn.")
        _bbox, _conf, pts = det
        aligned, _mat = _align_face(source_bgr, pts, ARC_DST, 112)
        embedding = _embedding_from_aligned(aligned)
        return {"embedding": embedding}

    def swap(self, target_bgr: np.ndarray,
             source: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        det = detect_primary_face_details(target_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh đích.")
        bbox, _conf, pts = det
        aligned, mat = _align_face(target_bgr, pts, SWAP_DST, 128)

        swap_session, _arc = _sessions()
        # Chuỗi chuẩn (đo self-swap): input BGR /255, output BGR trực tiếp.
        target_chw = (aligned.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        input_names = {i.name for i in swap_session.get_inputs()}
        outputs = swap_session.run(None, {
            "source": np.asarray(source["embedding"], dtype=np.float32).reshape(1, -1),
            "target": np.ascontiguousarray(target_chw),
        } if "source" in input_names else {"target": np.ascontiguousarray(target_chw)})
        face = np.asarray(outputs[0])
        if face.ndim == 4:
            face = face[0]
        # Output chuẩn inswapper: CHW float [0,1] (self-swap hist 0,95).
        if face.shape[0] == 3:
            face = face.transpose(1, 2, 0)
        face = np.clip(face, 0.0, 1.0) * 255.0
        face_bgr = face.astype(np.uint8)

        # Dán ngược bằng nghịch đảo affine + mask ellipse mềm trong hệ 128.
        inv = cv2.invertAffineTransform(mat)
        h, w = target_bgr.shape[:2]
        warped = cv2.warpAffine(
            face_bgr, inv, (w, h), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        mask128 = np.zeros((128, 128), np.float32)
        cv2.ellipse(mask128, (64, 64), (58, 72), 0, 0, 360, 1.0, -1)
        mask = cv2.warpAffine(mask128, inv, (w, h), flags=cv2.INTER_LINEAR)
        mask = cv2.GaussianBlur(mask, (0, 0), 3.0)[:, :, None]
        out = (
            target_bgr.astype(np.float32) * (1.0 - mask)
            + warped.astype(np.float32) * mask
        )
        swapped = np.clip(np.rint(out), 0, 255).astype(np.uint8)
        meta = {
            "engine": "inswapper_128+arcface_w600k",
            "target_bbox": [int(v) for v in bbox],
            "mask_area_frac": round(float(np.mean(mask > 0.02)), 6),
        }
        return swapped, meta


def sha256_of(path: Path) -> str:
    """Helper cho script tải (delegate sang face_detect để một nguồn sự thật)."""
    return sha256_file(path)
