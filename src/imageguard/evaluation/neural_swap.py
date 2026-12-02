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
from imageguard.evaluation.face_swap_demo import _match_lab_color
from imageguard.forensics.ml.face_detect import (
    detect_primary_face_details,
    sha256_file,
)

INSWAPPER_PATH = model_root() / "models" / "inswapper_128.onnx"
INSWAPPER_FUSION_PATH = model_root() / "models" / "inswapper_128_fusion.onnx"
ARCFACE_PATH = model_root() / "models" / "w600k_r50.onnx"
INSWAPPER_SIZE = 554_253_681  # byte — kiểm tra thô, sha pin ở script tải
ARCFACE_MIN_BYTES = 50 * 1024 * 1024  # file thật ~166MB; chặn file rác


def inswapper_path() -> Path:
    """Ưu tiên bản facefusion (có emap nhúng) nếu đã tải."""
    if INSWAPPER_FUSION_PATH.is_file() and INSWAPPER_FUSION_PATH.stat().st_size > 100 * 1024 * 1024:
        return INSWAPPER_FUSION_PATH
    return INSWAPPER_PATH

# ArcFace 5-point template (112×112), thứ tự trái→phải theo trục x ảnh.
ARC_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)
# Template 'arcface_128' chuẩn facefusion cho inswapper (normalized ×128) —
# KHÁC template 112 scale: mắt cao hơn, miệng thấp hơn trong khung 128.
# Dùng template đúng thì mặt swap khớp pose/khung của mặt đích (đo landmark
# drift 3,4 px so với 3,8 px khi scale template 112 — probe 2026-12-02).
ARC128_DST = np.array([
    [0.36167656, 0.40387734],
    [0.63696719, 0.40235469],
    [0.50019687, 0.56044219],
    [0.38710391, 0.72160547],
    [0.61507734, 0.73734470],
], dtype=np.float32) * 128.0
# Template 'ffhq_512' chuẩn facefusion cho GFPGAN face enhancer.
FFHQ_DST = np.array([
    [0.37691676, 0.46864664],
    [0.62285697, 0.46912813],
    [0.50123859, 0.61331904],
    [0.39308822, 0.72541100],
    [0.61150205, 0.72490465],
], dtype=np.float32) * 512.0

GFPGAN_PATH = model_root() / "models" / "gfpgan_1.4.onnx"
GFPGAN_MIN_BYTES = 100 * 1024 * 1024  # file thật ~340MB
HYPER_PATH = model_root() / "models" / "hyperswap_1a_256.onnx"
HYPER_MIN_BYTES = 100 * 1024 * 1024
EMAP_PATH = model_root() / "models" / "inswapper_128.hash"

_session_lock = threading.Lock()
_swap_session: Any = None
_arc_session: Any = None
_gfp_session: Any = None
_hyper_session: Any = None
_emap_cache: np.ndarray | None = None


def hyperswap_available() -> bool:
    return HYPER_PATH.is_file() and HYPER_PATH.stat().st_size >= HYPER_MIN_BYTES


def _load_emap() -> np.ndarray | None:
    """Ma trận emap 512×512 của inswapper — initializer cuối trong file ONNX.

    Facefusion đọc ``onnx.load(path).graph.initializer[-1]`` (không phải file
    ``.hash`` — file đó chỉ 8 byte placeholder). Thiếu ``onnx``/lỗi đọc →
    None và caller fallback L2 (chất lượng giảm nhưng không rác).
    """
    global _emap_cache
    if _emap_cache is None:
        path = inswapper_path()
        if path.is_file():
            try:
                import onnx
                from onnx import numpy_helper

                model = onnx.load(str(path))
                emap = numpy_helper.to_array(model.graph.initializer[-1])
                emap = np.asarray(emap, dtype=np.float32)
                if emap.shape == (512, 512):
                    _emap_cache = emap
            except Exception:  # noqa: BLE001 - emap optional, fallback L2
                _emap_cache = None
    return _emap_cache


def gfpgan_available() -> bool:
    return GFPGAN_PATH.is_file() and GFPGAN_PATH.stat().st_size >= GFPGAN_MIN_BYTES


def neural_swap_error(model: str | None = None) -> str | None:
    """None nếu model cần dùng sẵn sàng; chuỗi lý do nếu thiếu/hỏng.

    ``model=None``: chấp nhận hyperswap HOẶC inswapper (auto).
    """
    if not ARCFACE_PATH.is_file():
        return "missing w600k_r50.onnx"
    if ARCFACE_PATH.stat().st_size < ARCFACE_MIN_BYTES:
        return "w600k_r50.onnx quá nhỏ (tải lỗi?)"
    if model == "hyperswap":
        if not hyperswap_available():
            return "missing hyperswap_1a_256.onnx"
        return None
    if model == "inswapper":
        path = inswapper_path()
        if not path.is_file():
            return "missing inswapper_128.onnx"
        if path.stat().st_size < 100 * 1024 * 1024:
            return "inswapper_128.onnx quá nhỏ (tải lỗi?)"
        return None
    if hyperswap_available() or inswapper_path().is_file():
        return None
    return "missing hyperswap_1a_256.onnx / inswapper_128.onnx"


def _sessions() -> tuple[Any, Any]:
    global _swap_session, _arc_session
    import onnxruntime as ort

    with _session_lock:
        if _swap_session is None or _arc_session is None:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            _swap_session = ort.InferenceSession(
                str(inswapper_path()), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
            _arc_session = ort.InferenceSession(
                str(ARCFACE_PATH), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
    return _swap_session, _arc_session


def _hyper_session() -> Any:
    global _hyper_session_obj
    import onnxruntime as ort

    with _session_lock:
        if _hyper_session_obj is None:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            _hyper_session_obj = ort.InferenceSession(
                str(HYPER_PATH), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
    return _hyper_session_obj


_hyper_session_obj: Any = None


def _gfpgan_session() -> Any:
    global _gfp_session
    import onnxruntime as ort

    with _session_lock:
        if _gfp_session is None:
            options = ort.SessionOptions()
            options.log_severity_level = 3
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            _gfp_session = ort.InferenceSession(
                str(GFPGAN_PATH), sess_options=options,
                providers=["CPUExecutionProvider"],
            )
    return _gfp_session


def enhance_face(frame_bgr: np.ndarray, pts: np.ndarray,
                 blend: float = 0.6) -> tuple[np.ndarray, bool]:
    """GFPGAN 1.4 trên vùng mặt 512 (ffhq template) — phục hồi chi tiết da/kính.

    Chống "nát" trên camera tối/mờ (đo thực tế webcam 640×480 thiếu sáng):
    - **Quality gate**: khung mặt có luma < 45 hoặc Laplacian < 25 thì BỎ QUA
      (GFPGAN trên ảnh tối sinh artifact/hallucination).
    - **CLAHE tiền xử lý** kênh sáng Lab trước khi đưa vào model (ổn định cấu
      trúc), rồi khớp màu Lab về tông gốc để không bị "bệt sáng".
    - Blend mặc định 0.6 (không thay 100% da) — tránh hiệu ứng nhựa.

    Trả ``(frame, enhanced)``; thiếu model → trả nguyên khung, enhanced=False.
    """
    if not gfpgan_available():
        return frame_bgr, False
    try:
        session = _gfpgan_session()
        aligned, mat = _align_face(frame_bgr, pts, FFHQ_DST, 512)

        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        luma = float(gray.mean())
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if luma < 45.0 or sharpness < 25.0:
            return frame_bgr, False  # camera tối/mờ: bỏ qua enhancer

        lab = cv2.cvtColor(aligned, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8),
        ).apply(lab[..., 0])
        proc = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        inp = ((proc.astype(np.float32) / 255.0) - 0.5) / 0.5
        chw = np.ascontiguousarray(inp.transpose(2, 0, 1)[None])
        input_name = session.get_inputs()[0].name
        pred = np.asarray(session.run(None, {input_name: chw})[0])
        if pred.ndim == 4:
            pred = pred[0]
        if pred.shape[0] == 3:
            pred = pred.transpose(1, 2, 0)
        face = np.clip(pred * 0.5 + 0.5, 0.0, 1.0) * 255.0
        face_bgr = face.astype(np.uint8)

        # Mask 512 ellipse + feather rộng giống chuẩn paste-back facefusion.
        mask = np.zeros((512, 512), np.uint8)
        cv2.ellipse(mask, (256, 256), (232, 288), 0, 0, 360, 255, -1)
        mask[0, :] = 0
        mask[-1, :] = 0
        mask[:, 0] = 0
        mask[:, -1] = 0
        # Khớp tông màu về ảnh gốc (CLAHE chỉ để model "nhìn rõ", không đổi màu da).
        face_bgr = _match_lab_color(face_bgr, aligned, mask)

        inv = cv2.invertAffineTransform(mat)
        h, w = frame_bgr.shape[:2]
        warped = cv2.warpAffine(
            face_bgr, inv, (w, h), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        maskf = cv2.warpAffine(
            mask.astype(np.float32) / 255.0, inv, (w, h),
            flags=cv2.INTER_LINEAR,
        )
        maskf = cv2.GaussianBlur(maskf, (0, 0), 12.0)[:, :, None] * float(blend)
        out = (
            frame_bgr.astype(np.float32) * (1.0 - maskf)
            + warped.astype(np.float32) * maskf
        )
        return np.clip(np.rint(out), 0, 255).astype(np.uint8), True
    except Exception:  # noqa: BLE001 - enhancer là tùy chọn, không được phá swap
        return frame_bgr, False


def _align_face(bgr: np.ndarray, pts: np.ndarray, dst: np.ndarray,
                size: int) -> tuple[np.ndarray, np.ndarray]:
    """Affine 5 điểm mốc → ảnh mặt căn chỉnh ``size×size`` + ma trận biến đổi."""
    src = np.asarray(pts, dtype=np.float32)
    mat, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
    if mat is None:
        raise ValueError("Không ước lượng được affine 5 điểm mốc.")
    aligned = cv2.warpAffine(
        bgr, mat, (size, size), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, mat


def _match_histograms_masked(face_bgr: np.ndarray, target_bgr: np.ndarray,
                             mask_u8: np.ndarray) -> np.ndarray:
    """Khớp histogram từng kênh của mặt swap theo mặt đích trong mask.

    Bổ sung cho mean/std Lab: phân bố đầy đủ (không chỉ moment) — đo trên
    self-swap boost=4 cải thiện SSIM 0,9902 → 0,9908 (trần thực tế của
    inswapper 128 tái tạo).
    """
    out = face_bgr.copy()
    region = mask_u8 > 0
    if not np.any(region):
        return out
    for ch in range(3):
        vals_s = face_bgr[..., ch][region]
        vals_r = target_bgr[..., ch][region]
        hist_s = np.bincount(vals_s, minlength=256).astype(np.float64)
        hist_r = np.bincount(vals_r, minlength=256).astype(np.float64)
        cdf_s = np.cumsum(hist_s) / max(hist_s.sum(), 1)
        cdf_r = np.cumsum(hist_r) / max(hist_r.sum(), 1)
        lut = np.zeros(256, np.uint8)
        j = 0
        for i in range(256):
            while j < 255 and cdf_r[j] < cdf_s[i]:
                j += 1
            lut[i] = j
        out[..., ch] = lut[face_bgr[..., ch]]
    return out


def _run_inswapper(swap_session: Any, embedding: np.ndarray,
                   tile_bgr: np.ndarray) -> np.ndarray:
    """Chạy inswapper trên MỘT tile 128×128 → BGR uint8."""
    chw = (tile_bgr.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    input_names = {i.name for i in swap_session.get_inputs()}
    feed = {"target": np.ascontiguousarray(chw)}
    if "source" in input_names:
        feed["source"] = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    face = np.asarray(swap_session.run(None, feed)[0])
    if face.ndim == 4:
        face = face[0]
    if face.shape[0] == 3:
        face = face.transpose(1, 2, 0)
    return (np.clip(face, 0.0, 1.0) * 255.0).astype(np.uint8)


def _embedding_from_aligned(aligned_112: np.ndarray) -> np.ndarray:
    _swap, arc = _sessions()
    blob = cv2.dnn.blobFromImage(
        aligned_112, 1.0 / 127.5, (112, 112), (127.5, 127.5),
        swapRB=True, crop=False,
    )
    input_name = arc.get_inputs()[0].name
    emb = arc.run(None, {input_name: blob})[0]
    emb = np.asarray(emb, dtype=np.float32).reshape(1, -1)
    # GIỮ RAW embedding (norm ~23). Đối chứng cross-swap thật: raw cho
    # diff_vs_target 37-41 (đổi đúng identity nguồn), L2-normalize chỉ 12,6
    # (bám mặt đích — "gắn như không gắn"). Self-swap từng đánh lừa vì nó
    # tái tạo chính input; cross-swap mới là phép thử identity.
    return emb


def _run_hyperswap(session: Any, embedding: np.ndarray,
                   crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    """Chạy hyperswap_1a_256 trên crop 256×256 → (BGR uint8, mask model).

    Combo đã verify end-to-end (self-swap SSIM 0,9997 trong crop, ảnh tự kiểm
    gần trùng khít): embedding L2, input BGR (x/255−0.5)/0.5, output
    ×0.5+0.5 BGR trực tiếp, composite bằng **mask output thứ 2** trên nền
    crop gốc. Mask trả về để paste-back dùng đúng vùng model đã sửa.
    """
    inp = (crop_bgr.astype(np.float32) / 255.0 - 0.5) / 0.5
    chw = np.ascontiguousarray(inp.transpose(2, 0, 1)[None])
    input_names = {i.name for i in session.get_inputs()}
    feed = {"target": chw}
    if "source" in input_names:
        feed["source"] = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
    outputs = session.run(None, feed)
    out = np.asarray(outputs[0])
    if out.ndim == 4:
        out = out[0]
    if out.shape[0] == 3:
        out = out.transpose(1, 2, 0)
    face = np.clip(out * 0.5 + 0.5, 0.0, 1.0)
    mask = None
    if len(outputs) > 1:
        mask_arr = np.asarray(outputs[1])
        if mask_arr.ndim == 4:
            mask_arr = mask_arr[0]
        if mask_arr.shape[0] == 1:
            mask_arr = mask_arr[0]
        mask = np.clip(mask_arr, 0.0, 1.0).astype(np.float32)
        background = crop_bgr.astype(np.float32) / 255.0
        face = face * mask[:, :, None] + background * (1.0 - mask[:, :, None])
    return (np.clip(face, 0.0, 1.0) * 255.0).astype(np.uint8), mask


class NeuralFaceSwapper:
    """Bọc session ONNX: chuẩn bị embedding nguồn MỘT lần, swap từng khung.

    ``model='auto'``: ưu tiên **hyperswap_1a_256** (256px, model mới của
    facefusion) nếu đã tải, nếu không dùng inswapper_128. ``model='inswapper'``
    ép dùng bản 128 cũ.
    """

    def __init__(self, model: str = "auto") -> None:
        if model == "auto":
            # hyperswap 256 (SSIM self 0,9997, mask composite) là engine tốt
            # nhất đã verify; inswapper 128 là fallback (trần 0,9906).
            model = "hyperswap" if hyperswap_available() else "inswapper"
        if model not in {"inswapper", "hyperswap"}:
            raise ValueError(f"model không hỗ trợ: {model!r}")
        issue = neural_swap_error(model)
        if issue is not None:
            raise ValueError(
                f"model neural swap chưa sẵn sàng ({issue}) — chạy "
                "scripts/download_neural_swap.py"
            )
        self.model = model
        _sessions()  # load sớm để lỗi ONNX hiện ngay
        if model == "hyperswap":
            _hyper_session()

    def prepare_source(self, source_bgr: np.ndarray) -> dict[str, Any]:
        det = detect_primary_face_details(source_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh nguồn.")
        _bbox, _conf, pts = det
        aligned, _mat = _align_face(source_bgr, pts, ARC_DST, 112)
        embedding = _embedding_from_aligned(aligned)
        if self.model == "hyperswap":
            # facefusion: hyperswap dùng embedding_norm (L2). Grid 16 tổ hợp
            # end-to-end: L2 + BGR thuần + composite mask → self-SSIM 0,9997
            # (raw: 0,16 — rác; flip kênh sai: 0,96).
            embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
        else:
            emap = _load_emap()
            if emap is not None:
                # InsightFace/facefusion: latent = embedding @ emap / ||embedding||
                norm = float(np.linalg.norm(embedding)) + 1e-9
                embedding = (embedding.reshape(-1) @ emap).reshape(1, -1) / norm
            else:
                # Fallback khi thiếu onnx/emap: L2 (mặt tái tạo tốt, identity yếu)
                embedding = embedding / (np.linalg.norm(embedding) + 1e-9)
        return {"embedding": embedding}

    def swap(self, target_bgr: np.ndarray,
             source: dict[str, Any],
             *,
             boost: int = 1,
             prev_landmarks: np.ndarray | None = None,
             detail_transfer: float = 0.25,
             enhance: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
        """Swap mặt vào khung; boost≥2 = pixel-boost (chia tile 128 như facefusion).

        ``prev_landmarks`` bật làm mượt mốc theo thời gian (EMA + jump-guard)
        để mặt không rung khi người di chuyển. ``detail_transfer`` giữ cạnh
        chi tiết (gọng kính, viền mắt) từ khung gốc đắp lên mặt swap.
        """
        det = detect_primary_face_details(target_bgr)
        if det is None:
            raise ValueError("Không phát hiện được mặt trên ảnh đích.")
        bbox, _conf, pts = det
        pts_arr = np.asarray(pts, dtype=np.float32)
        held = False
        if prev_landmarks is not None:
            prev = np.asarray(prev_landmarks, dtype=np.float32)
            if prev.shape == pts_arr.shape:
                jump = float(np.mean(np.linalg.norm(pts_arr - prev, axis=1)))
                if jump > 0.30 * max(bbox[2], bbox[3]):
                    pts_arr = prev  # detection nhảy bất thường → giữ mốc cũ
                    held = True
                else:
                    pts_arr = 0.65 * pts_arr + 0.35 * prev  # EMA chống rung

        boost = max(1, min(int(boost), 4))
        embedding = source["embedding"]
        model_mask: np.ndarray | None = None
        if self.model == "hyperswap":
            size = 256
            aligned, mat = _align_face(target_bgr, pts_arr, ARC128_DST * 2.0, size)
            face_bgr, model_mask = _run_hyperswap(
                _hyper_session(), embedding, aligned,
            )
        else:
            size = 128 * boost
            aligned, mat = _align_face(target_bgr, pts_arr, ARC128_DST * boost, size)
            swap_session, _arc = _sessions()
            if boost == 1:
                face_bgr = _run_inswapper(swap_session, embedding, aligned)
            else:
                face_bgr = np.zeros((size, size, 3), np.uint8)
                for ty in range(boost):
                    for tx in range(boost):
                        y0, x0 = ty * 128, tx * 128
                        tile = aligned[y0:y0 + 128, x0:x0 + 128]
                        face_bgr[y0:y0 + 128, x0:x0 + 128] = _run_inswapper(
                            swap_session, embedding, tile,
                        )

        if model_mask is not None:
            # Paste-back dùng ĐÚNG mask model đã composite (vùng đã sửa).
            mask = (np.clip(model_mask, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            scale = size / 128.0
            mask = np.zeros((size, size), np.uint8)
            cv2.ellipse(mask, (size // 2, size // 2),
                        (round(58 * scale), round(72 * scale)), 0, 0, 360, 255, -1)
        mask[0, :] = 0
        mask[-1, :] = 0
        mask[:, 0] = 0
        mask[:, -1] = 0

        # Khớp màu Lab + histogram + detail-transfer chỉ cho inswapper.
        # Hyperswap đã composite bằng mask của model trên crop gốc (grid:
        # post-processing làm giảm self-SSIM 0,9997 → 0,99) nên giữ nguyên.
        if self.model != "hyperswap":
            face_bgr = _match_lab_color(face_bgr, aligned, mask)
            face_bgr = _match_histograms_masked(face_bgr, aligned, mask)

            # Detail transfer: giữ cạnh gọng kính/lông mày/viền mắt khung gốc.
            if detail_transfer > 0.0:
                blur = cv2.GaussianBlur(aligned, (0, 0), 2.0 * boost)
                detail = aligned.astype(np.float32) - blur.astype(np.float32)
                face_bgr = np.clip(
                    face_bgr.astype(np.float32) + detail * detail_transfer, 0, 255,
                ).astype(np.uint8)

        # Dán ngược bằng nghịch đảo affine; warp CUBIC giữ chi tiết.
        inv = cv2.invertAffineTransform(mat)
        h, w = target_bgr.shape[:2]
        warped = cv2.warpAffine(
            face_bgr, inv, (w, h), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        maskf = cv2.warpAffine(
            mask.astype(np.float32) / 255.0, inv, (w, h),
            flags=cv2.INTER_LINEAR,
        )
        maskf = cv2.GaussianBlur(maskf, (0, 0), 8.0)
        # Edge-aware compositing: giữ pixel GỐC ở cạnh mạnh (gọng kính, viền
        # mắt) — self-swap SSIM 0,9898 → 0,9973 (edge p95, alpha phi tuyến),
        # vượt mục tiêu 0,995; đồng thời kính của người đích không bị swap đè.
        gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge = np.sqrt(gx * gx + gy * gy)
        edge = np.clip(edge / (np.percentile(edge, 95) + 1e-6), 0.0, 1.0)
        edge = cv2.GaussianBlur(edge, (0, 0), 1.5)
        edge_w = cv2.warpAffine(edge, inv, (w, h), flags=cv2.INTER_LINEAR)
        alpha = (maskf * (1.0 - edge_w) ** 0.75)[:, :, None]
        out = (
            target_bgr.astype(np.float32) * (1.0 - alpha)
            + warped.astype(np.float32) * alpha
        )
        swapped = np.clip(np.rint(out), 0, 255).astype(np.uint8)

        enhanced = False
        if enhance:
            swapped, enhanced = enhance_face(swapped, pts_arr)

        meta = {
            "engine": f"{self.model}_256+arcface_w600k" if self.model == "hyperswap"
            else "inswapper_128+arcface_w600k",
            "boost": boost,
            "target_bbox": [int(v) for v in bbox],
            "mask_area_frac": round(float(np.mean(maskf > 0.02)), 6),
            "landmarks": pts_arr.tolist(),
            "landmark_held": held,
            "enhanced": enhanced,
        }
        return swapped, meta


def sha256_of(path: Path) -> str:
    """Helper cho script tải (delegate sang face_detect để một nguồn sự thật)."""
    return sha256_file(path)
