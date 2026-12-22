"""Multi-Camera Cross-Sensor Forensics (``deepfake_multicam``) — CPU, offline.

Phát hiện Deepfake dựa trên **đối chiếu đồng bộ đa cảm biến độc lập**:
1. Tách 2 khung hình đồng bộ từ ảnh ``dual_side_by_side`` (hoặc Camera 0 / Camera 1).
2. Sàng lọc ĐỘC LẬP từng camera bằng ``DeepfakePhysics`` (Bayer CFA + SRM + 2D-FFT)
   và ``DeepfakeGenConViT`` (ML classifier).
3. Đo **Cross-Camera ArcFace Identity Cosine** (``w600k_r50``, Deng et al. CVPR 2019):
   bộ tráo mặt neural không thể đồng thời giữ nguyên danh tính thật trên hai luồng
   cảm biến khác góc nhìn trừ khi attacker đồng bộ thời gian thực mọi camera
   (``cos_id = 0.677`` khi 2 camera thật vs ``0.125`` khi tráo 1 camera).
4. Đo **đồng bộ biểu cảm & góc quay 68 điểm** (2DFAN-4, Bulat & Tzimiropoulos 2017):
   so sánh Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR) và độ lệch yaw.

Module thuần NumPy/OpenCV (Qt-free), chạy được trong CLI, Video/Camera control và GUI.
"""

from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard.core.config import ThresholdSet
from imageguard.core.enums import MethodName, Verdict
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.forensics.base import cancelled
from imageguard.forensics.ml.deepfake_genconvit import DeepfakeGenConViT
from imageguard.forensics.ml.deepfake_physics import DeepfakePhysics
from imageguard.forensics.ml.face_detect import (
    detect_faces_details,
    yunet_integrity_error,
)
from imageguard.forensics.ml.face_regions import box_iou, parse_rect
from imageguard.forensics.video.scan import MethodOutcome, _apply_physics_corroboration

SCORE_DEF = (
    "chỉ số bất đồng bộ đa camera kết hợp ArcFace Identity Cosine giữa 2 cảm biến, "
    "biểu cảm 68 điểm và sàng lọc vật lý/ML từng luồng [0,1]"
)


def _single_doc(bgr: np.ndarray, label: str) -> ImageDocument:
    h, w = bgr.shape[:2]
    return ImageDocument(
        array=bgr,
        width=w,
        height=h,
        channels=3 if bgr.ndim == 3 else 1,
        image_format="camera-frame",
        sha256="0" * 64,
        file_bytes=int(bgr.nbytes),
        file_name=f"{label}.png",
        exif={},
        capture_layout="single",
        capture_split_x=None,
    )


@lru_cache(maxsize=2)
def analysis_session(path: Path) -> Any:
    """Use the detector provider. Studio's TensorRT selection is for swapping only."""
    from imageguard.forensics.ml.ort_runtime import create_onnx_session

    return create_onnx_session(path)


def _extract_arcface_embedding(bgr: np.ndarray, pts5: np.ndarray) -> np.ndarray | None:
    """Trích vector ArcFace L2-normalized (512,) nếu w600k_r50.onnx sẵn sàng."""
    try:
        from imageguard.evaluation.neural_swap import (
            ARC_DST,
            ARCFACE_MIN_BYTES,
            ARCFACE_PATH,
            _align_face,
            _embedding_from_aligned,
        )

        if (
            not ARCFACE_PATH.is_file()
            or ARCFACE_PATH.stat().st_size < ARCFACE_MIN_BYTES
        ):
            return None
        aligned, _ = _align_face(
            bgr, np.asarray(pts5, dtype=np.float32).reshape(5, 2), ARC_DST, 112
        )
        emb = _embedding_from_aligned(
            aligned, session=analysis_session(ARCFACE_PATH)
        ).reshape(-1).astype(np.float32)
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8 or not np.isfinite(emb).all():
            return None
        return emb / norm
    except Exception:  # noqa: BLE001 - ArcFace tùy chọn nếu chưa tải weights
        return None


def _eye_aspect_ratio(eye: np.ndarray) -> float:
    a = float(np.linalg.norm(eye[1] - eye[5]))
    b = float(np.linalg.norm(eye[2] - eye[4]))
    c = float(np.linalg.norm(eye[0] - eye[3]))
    return (a + b) / max(2.0 * c, 1e-4)


def _mouth_aspect_ratio(mouth: np.ndarray) -> float:
    a = float(np.linalg.norm(mouth[2] - mouth[10]))
    b = float(np.linalg.norm(mouth[4] - mouth[8]))
    c = float(np.linalg.norm(mouth[0] - mouth[6]))
    return (a + b) / max(2.0 * c, 1e-4)


def _pose_expression_metrics(
    bgr: np.ndarray, bbox: tuple[int, int, int, int], pts5: np.ndarray
) -> dict[str, float] | None:
    """Đo EAR, MAR và đối xứng yaw từ 68 điểm 2DFAN-4 (nếu model có sẵn)."""
    try:
        from imageguard.evaluation.neural_swap import (
            FAN68_PATH,
            fan68_available,
            refine_landmarks_68,
        )

        if not fan68_available():
            return None
        _ref5, pts68 = refine_landmarks_68(
            bgr, bbox, pts5, session=analysis_session(FAN68_PATH)
        )
        if pts68 is None or pts68.shape[0] < 68:
            return None
        ear = 0.5 * (_eye_aspect_ratio(pts68[36:42]) + _eye_aspect_ratio(pts68[42:48]))
        mar = _mouth_aspect_ratio(pts68[48:60])
        nose_x = float(pts68[30, 0])
        left_d = abs(nose_x - float(pts68[2, 0]))
        right_d = abs(float(pts68[14, 0]) - nose_x)
        yaw_asym = (left_d - right_d) / max(left_d + right_d, 1e-4)
        return {
            "ear": round(ear, 4),
            "mar": round(mar, 4),
            "yaw_asym": round(yaw_asym, 4),
        }
    except Exception:  # noqa: BLE001
        return None


def _run_per_camera_screen(
    bgr: np.ndarray,
    label: str,
    cfg: ThresholdSet,
    cancel: threading.Event | None,
) -> dict[str, Any]:
    doc = _single_doc(bgr, label)
    physics_res = DeepfakePhysics().analyze(doc, cfg, cancel)
    ml_res = DeepfakeGenConViT().analyze(doc, cfg, cancel)
    faces = detect_faces_details(bgr, detect_max_side=640, max_faces=2)
    det = faces[0] if faces else None
    face_count = max(
        len(faces),
        len(physics_res.evidence.get("per_face_scores") or []),
        len(ml_res.evidence.get("per_face_scores") or []),
    )
    bbox = tuple(int(v) for v in det[0]) if det is not None else None
    conflict = False
    if bbox is not None and face_count == 1:
        for detector in (physics_res, ml_res):
            if detector.verdict in (Verdict.ERROR, Verdict.NOT_APPLICABLE):
                continue
            regions = detector.evidence.get("per_face_scores") or [detector.evidence]
            region = parse_rect(regions[0].get("roi_rect"))
            if region is None or box_iou(bbox, region) < 0.5:
                conflict = True
                break
    pts5 = det[2] if det is not None and face_count == 1 and not conflict else None
    emb = _extract_arcface_embedding(bgr, pts5) if pts5 is not None else None
    pose = (
        _pose_expression_metrics(bgr, bbox, pts5)
        if (bbox is not None and pts5 is not None)
        else None
    )

    phys_score = float(physics_res.score) if physics_res.score is not None else None
    ml_score = float(ml_res.score) if ml_res.score is not None else None
    raw_verdict = (
        Verdict.SUSPICIOUS_INDICATION
        if (
            physics_res.verdict is Verdict.SUSPICIOUS_INDICATION
            or ml_res.verdict is Verdict.SUSPICIOUS_INDICATION
        )
        else Verdict.NO_INDICATION
    )
    corroborated_verdict, _dem, _clr = _apply_physics_corroboration(
        [
            MethodOutcome(
                "deepfake_physics",
                physics_res.verdict,
                phys_score,
                evidence_summary={
                    "sensor_intact": bool(physics_res.evidence.get("sensor_intact")),
                    "chroma_420_detected": physics_res.evidence.get(
                        "chroma_420_detected"
                    ),
                },
            ),
            MethodOutcome("deepfake_ml", ml_res.verdict, ml_score),
        ],
        raw_verdict,
    )
    suspicious = corroborated_verdict is Verdict.SUSPICIOUS_INDICATION
    risk = max(
        [s for s in (phys_score, ml_score) if s is not None],
        default=0.0,
    )
    return {
        "label": label,
        "face_detected": det is not None,
        "face_count": face_count,
        "region_conflict": conflict,
        "bbox": list(bbox) if bbox is not None else None,
        "physics_verdict": physics_res.verdict.value,
        "physics_score": phys_score,
        "ml_verdict": ml_res.verdict.value,
        "ml_score": ml_score,
        "suspicious": suspicious,
        "risk": round(risk, 4),
        "embedding": emb,
        "pose": pose,
    }


def _physics_corroborated_suspicion(side: dict[str, Any]) -> bool:
    """Chỉ nghi vấn được vật lý (physics) xác nhận mới đủ căn cứ quy kết camera."""
    return bool(side.get("suspicious")) and (
        side.get("physics_verdict") == Verdict.SUSPICIOUS_INDICATION.value
    )


def analyze_dual_camera_pair(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    cfg: ThresholdSet,
    cancel: threading.Event | None = None,
    *,
    left_label: str = "Camera 0",
    right_label: str = "Camera 1",
    _screen_fn: Any = None,
) -> dict[str, Any]:
    """Đối chiếu chéo 2 khung camera đồng bộ: danh tính ArcFace + biểu cảm + ML."""
    screen = _screen_fn or _run_per_camera_screen
    left_res = screen(left_bgr, left_label, cfg, cancel)
    right_res = screen(right_bgr, right_label, cfg, cancel)

    lim: list[str] = [
        (
            "đối chiếu đa cảm biến độc lập: ArcFace w600k_r50 + "
            "sàng lọc từng camera (CFA/SRM & GenConViT)"
        ),
    ]

    if not left_res["face_detected"] or not right_res["face_detected"]:
        missing_side = (
            "cả 2 camera"
            if (not left_res["face_detected"] and not right_res["face_detected"])
            else (left_label if not left_res["face_detected"] else right_label)
        )
        lim.insert(
            0,
            f"chưa thấy mặt rõ trên {missing_side} — "
            "không thể đối chiếu danh tính chéo",
        )
        return {
            "verdict": Verdict.NOT_APPLICABLE,
            "score": None,
            "cos_id": None,
            "identity_status": "missing_face",
            "suspect_camera": "none",
            "left": {k: v for k, v in left_res.items() if k != "embedding"},
            "right": {k: v for k, v in right_res.items() if k != "embedding"},
            "pose_sync": None,
            "limitations": lim,
        }

    emb_l = left_res.get("embedding")
    emb_r = right_res.get("embedding")
    cos_id: float | None = None
    if emb_l is not None and emb_r is not None:
        cos_id = round(float(np.clip(np.dot(emb_l, emb_r), -1.0, 1.0)), 4)

    pose_sync: dict[str, Any] | None = None
    if left_res.get("pose") and right_res.get("pose"):
        pl, pr = left_res["pose"], right_res["pose"]
        ear_diff = abs(float(pl["ear"]) - float(pr["ear"]))
        mar_diff = abs(float(pl["mar"]) - float(pr["mar"]))
        pose_sync = {
            "ear_diff": round(ear_diff, 4),
            "mar_diff": round(mar_diff, 4),
            "ear_mismatch": ear_diff
            >= float(cfg.value("deepfake_multicam", "ear_diff_thresh")),
            "mar_mismatch": mar_diff
            >= float(cfg.value("deepfake_multicam", "mar_diff_thresh")),
        }

    mismatch_t = float(cfg.value("deepfake_multicam", "identity_mismatch_thresh"))
    match_t = float(cfg.value("deepfake_multicam", "identity_match_thresh"))

    def _attribute_suspect() -> str:
        # Identity mismatch is symmetric. A raw classifier maximum alone
        # cannot tell which of the two cameras was manipulated, and missing
        # physics evidence on the other side cannot be treated as clean.
        left_supported = _physics_corroborated_suspicion(left_res)
        right_supported = _physics_corroborated_suspicion(right_res)
        if (
            left_supported
            and not right_supported
            and right_res.get("physics_verdict") == Verdict.NO_INDICATION.value
        ):
            return "left"
        if (
            right_supported
            and not left_supported
            and left_res.get("physics_verdict") == Verdict.NO_INDICATION.value
        ):
            return "right"
        return "undetermined"

    def _undetermined_attribution_caveat() -> str:
        if _physics_corroborated_suspicion(left_res) and (
            _physics_corroborated_suspicion(right_res)
        ):
            return (
                "bằng chứng vật lý (physics) nghi vấn trên cả 2 camera — "
                "chưa đủ căn cứ quy kết một camera duy nhất"
            )
        return (
            "bằng chứng vật lý (physics) chưa đủ để quy kết camera — "
            "chưa phân tách rõ luồng nghi vấn"
        )

    suspect_camera = "none"
    identity_status = "no_arcface"
    if any(side.get("face_count", 1) > 1 for side in (left_res, right_res)):
        identity_status = "multiple_faces"
        verdict, score, cos_id, pose_sync = Verdict.INCONCLUSIVE, None, None, None
        lim.insert(0, "Nhiều mặt trong một nguồn. Chỉ để cùng một người trong mỗi camera.")
    elif left_res.get("region_conflict") or right_res.get("region_conflict"):
        identity_status = "region_conflict"
        verdict, score, cos_id, pose_sync = Verdict.INCONCLUSIVE, None, None, None
        lim.insert(0, "Các bộ dò chưa khớp cùng vùng mặt. Hãy căn lại hai camera.")
    elif np.array_equal(left_bgr, right_bgr) and np.any(left_bgr):
        identity_status = "duplicate_frame"
        verdict, score, cos_id, pose_sync = Verdict.INCONCLUSIVE, None, None, None
        lim.insert(0, "Hai khung giống hệt nhau. Hãy chọn hai nguồn camera độc lập.")
    elif cos_id is not None and cos_id < mismatch_t:
        identity_status = "identity_mismatch"
        verdict = Verdict.SUSPICIOUS_INDICATION
        score = round(
            float(np.clip(1.0 - max(0.0, cos_id) / max(0.65, match_t), 0.0, 1.0)), 4
        )
        suspect_camera = _attribute_suspect()
        suspect_vi = format_suspect_camera_vi(
            suspect_camera, left_label=left_label, right_label=right_label
        )
        suspect_clause = (
            "chưa phân tách rõ luồng nghi vấn"
            if suspect_camera == "undetermined"
            else f"nghi vấn luồng {suspect_vi}"
        )
        lim.insert(
            0,
            f"danh tính 2 camera KHÔNG KHỚP (ArcFace cos={cos_id:.3f} < "
            f"{mismatch_t:.2f}) — {suspect_clause}",
        )
    elif (
        cos_id is not None and cos_id >= match_t
        and (left_res["suspicious"] or right_res["suspicious"])
        and not any(
            _physics_corroborated_suspicion(side)
            and side.get("ml_verdict") == Verdict.SUSPICIOUS_INDICATION.value
            for side in (left_res, right_res)
        )
    ):
        identity_status = "sensor_conflict"
        verdict, score = Verdict.INCONCLUSIVE, None
        lim.insert(0, "Danh tính khớp. AI và dấu vết vật lý chưa cùng xác nhận trên một camera.")
    elif left_res["suspicious"] or right_res["suspicious"]:
        verdict = Verdict.SUSPICIOUS_INDICATION
        score = round(max(float(left_res["risk"]), float(right_res["risk"])), 4)
        suspect_camera = _attribute_suspect()
        suspect_vi = format_suspect_camera_vi(
            suspect_camera, left_label=left_label, right_label=right_label
        )
        identity_status = (
            "single_sensor_flag" if cos_id is None else "matched_identity_sensor_flag"
        )
        sensor_clause = (
            "có dấu hiệu bất thường đơn luồng (chưa phân tách rõ cảm biến)"
            if suspect_camera == "undetermined"
            else f"cảm biến {suspect_vi} có dấu hiệu bất thường đơn luồng"
        )
        lim.insert(0, f"{sensor_clause} (score={score:.3f})")
    elif cos_id is not None and cos_id >= match_t:
        identity_status = "identity_matched"
        both_clean = (
            left_res["physics_verdict"] == Verdict.NO_INDICATION.value
            and right_res["physics_verdict"] == Verdict.NO_INDICATION.value
            and left_res.get("ml_verdict") == Verdict.NO_INDICATION.value
            and right_res.get("ml_verdict") == Verdict.NO_INDICATION.value
        )
        verdict = Verdict.NO_INDICATION if both_clean else Verdict.INCONCLUSIVE
        score = round(float(np.clip((1.0 - cos_id) * 0.35, 0.0, 1.0)), 4)
    else:
        identity_status = "gray_zone" if cos_id is not None else "no_arcface"
        verdict = Verdict.INCONCLUSIVE
        score = round(max(float(left_res["risk"]), float(right_res["risk"]), 0.35), 4)

    if verdict is Verdict.SUSPICIOUS_INDICATION and suspect_camera == "undetermined":
        lim.insert(1, _undetermined_attribution_caveat())

    return {
        "verdict": verdict,
        "score": score,
        "cos_id": cos_id,
        "identity_status": identity_status,
        "suspect_camera": suspect_camera,
        "left": {k: v for k, v in left_res.items() if k != "embedding"},
        "right": {k: v for k, v in right_res.items() if k != "embedding"},
        "pose_sync": pose_sync,
        "limitations": lim,
    }


IDENTITY_STATUS_VI: dict[str, str] = {
    "multiple_faces": "Chưa ghép được từng người giữa hai camera",
    "region_conflict": "Các bộ dò chưa khớp vùng mặt",
    "duplicate_frame": "Hai khung trùng nhau",
    "sensor_conflict": "Khớp danh tính, cần kiểm tra thêm",
    "identity_matched": "Khớp danh tính 2 cảm biến",
    "identity_mismatch": "Lệch danh tính giữa 2 cảm biến",
    "single_sensor_flag": "Cảnh báo đơn cảm biến",
    "matched_identity_sensor_flag": "Khớp danh tính nhưng bất thường cảm biến",
    "gray_zone": "Vùng xám cần đối chiếu",
    "missing_face": "Chưa phát hiện đủ khuôn mặt",
    "no_arcface": "Chưa có ArcFace đối chiếu",
}


def format_suspect_camera_vi(
    suspect: str | None,
    *,
    left_label: str | None = None,
    right_label: str | None = None,
) -> str:
    """Quy đổi mã ``suspect_camera`` (left/right/none/undetermined) sang tiếng Việt."""
    key = (suspect or "none").strip()
    if key == "left":
        lbl = (left_label or "").strip()
        return lbl or "Camera trái"
    if key == "right":
        lbl = (right_label or "").strip()
        return lbl or "Camera phải"
    if key == "none":
        return "Không có"
    if key == "undetermined":
        return "Chưa phân tách rõ"
    return key


def _multicam_verdict_vi(val: str) -> str:
    return {
        "suspicious_indication": "Có dấu hiệu nghi vấn",
        "no_indication": "Không thấy dấu hiệu",
        "inconclusive": "Không đủ bằng chứng",
        "not_applicable": "Không áp dụng",
        "error": "Lỗi",
    }.get(val, val)


def _truncate_text_width(draw: Any, text: str, font: Any, max_w: int) -> str:
    if max_w <= 24 or draw.textlength(text, font=font) <= max_w:
        return text
    ell = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + ell, font=font) <= max_w:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ell


def _fit_multicam_panel(
    img: np.ndarray, bbox: list[int] | None, accent: tuple[int, int, int], th: int
) -> np.ndarray:
    canvas = img.copy()
    if bbox is not None and len(bbox) == 4:
        x, y, w, h = (int(v) for v in bbox)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), accent, 3, cv2.LINE_AA)
    tw = max(1, round(canvas.shape[1] * th / max(1, canvas.shape[0])))
    return cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_AREA)


def _paste_panel_centered(
    plate: np.ndarray, panel: np.ndarray, x0: int, y0: int, slot_w: int, slot_h: int
) -> None:
    if panel.shape[1] < slot_w:
        plate[y0 : y0 + slot_h, x0 : x0 + slot_w] = (42, 23, 15)  # BGR slate
    ox = x0 + max(0, (slot_w - panel.shape[1]) // 2)
    plate[y0 : y0 + panel.shape[0], ox : ox + panel.shape[1]] = panel


def _draw_multicam_column(
    draw: Any,
    info: dict[str, Any],
    *,
    x0: int,
    y_base: int,
    col_w: int,
    is_sus: bool,
    unresolved: bool,
    font_sub: Any,
    font_body: Any,
) -> None:
    if unresolved:
        tag, clr = " [CHƯA XÁC ĐỊNH]", (161, 98, 7)
    elif is_sus:
        tag, clr = " [NGHI VẤN]", (185, 28, 28)
    else:
        tag, clr = " [ĐỐI CHỨNG]", (21, 128, 61)
    hdr = _truncate_text_width(draw, f"{info['label']}{tag}", font_sub, col_w)
    draw.text((x0, y_base + 10), hdr, fill=clr, font=font_sub)
    ps, ms = info.get("physics_score"), info.get("ml_score")
    p_txt = "—" if ps is None else f"{ps:.3f}".replace(".", ",")
    m_txt = "—" if ms is None else f"{ms:.3f}".replace(".", ",")
    p_ver = _multicam_verdict_vi(str(info["physics_verdict"]))
    m_ver = _multicam_verdict_vi(str(info["ml_verdict"]))
    l1 = _truncate_text_width(
        draw, f"Physics CFA/SRM: {p_txt} ({p_ver})", font_body, col_w
    )
    l2 = _truncate_text_width(
        draw, f"GenConViT-ED ML: {m_txt} ({m_ver})", font_body, col_w
    )
    draw.text((x0, y_base + 36), l1, fill=(30, 41, 59), font=font_body)
    draw.text((x0, y_base + 60), l2, fill=(30, 41, 59), font=font_body)


def _load_multicam_font(size: int, *, bold: bool = False):
    from pathlib import Path

    from PIL import ImageFont

    names = (
        ("segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
        if bold
        else ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf")
    )
    dirs = (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu"))
    for d in dirs:
        for name in names:
            fp = d / name
            if fp.is_file():
                try:
                    return ImageFont.truetype(str(fp), size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def render_multicam_verification_plate(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    analysis: dict[str, Any],
    *,
    title: str = "ImageGuard — Đối chiếu Đa Camera (Cross-Sensor Identity & Physics)",
) -> np.ndarray:
    """Dựng ảnh đối chứng 2 camera cạnh nhau kèm cos_id, 68 điểm và từng luồng."""
    from PIL import Image, ImageDraw

    th = 360
    suspect = str(analysis.get("suspect_camera", "none"))
    left_info = analysis["left"]
    right_info = analysis["right"]
    suspect_vi = format_suspect_camera_vi(
        suspect,
        left_label=str(left_info.get("label") or ""),
        right_label=str(right_info.get("label") or ""),
    )
    verdict = analysis["verdict"]
    verdict_val = verdict.value if isinstance(verdict, Verdict) else str(verdict)
    verdict_vi = _multicam_verdict_vi(verdict_val)
    unresolved = suspect not in ("left", "right") and verdict_val != "no_indication"
    if unresolved:
        suspect_vi = "Chưa xác định"
    neutral = (40, 170, 230) if unresolved else (50, 175, 65)
    col_l = (30, 80, 220) if suspect == "left" else neutral
    col_r = (30, 80, 220) if suspect == "right" else neutral
    l_vis = _fit_multicam_panel(left_bgr, left_info.get("bbox"), col_l, th)
    r_vis = _fit_multicam_panel(right_bgr, right_info.get("bbox"), col_r, th)

    pad, gap, head_h, foot_h = 20, 18, 68, 120
    col_l_w = max(440, l_vis.shape[1])
    col_r_w = max(440, r_vis.shape[1])
    w_tot = pad * 2 + col_l_w + gap + col_r_w
    h_tot = head_h + th + foot_h
    plate = np.full((h_tot, w_tot, 3), 248, dtype=np.uint8)
    _paste_panel_centered(plate, l_vis, pad, head_h, col_l_w, th)
    rx = pad + col_l_w + gap
    _paste_panel_centered(plate, r_vis, rx, head_h, col_r_w, th)

    pil = Image.fromarray(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font_title = _load_multicam_font(18, bold=True)
    font_sub = _load_multicam_font(15, bold=True)
    font_body = _load_multicam_font(14, bold=False)
    font_small = _load_multicam_font(12, bold=False)

    draw.rectangle([0, 0, w_tot, head_h], fill=(15, 23, 42))
    cos_val = analysis.get("cos_id")
    cos_txt = "—" if cos_val is None else f"{cos_val:.3f}".replace(".", ",")
    badge_clr = (
        (248, 113, 113)
        if verdict_val == "suspicious_indication"
        else ((74, 222, 128) if verdict_val == "no_indication" else (251, 191, 36))
    )
    full_w = w_tot - pad * 2
    draw.text(
        (pad, 12),
        _truncate_text_width(draw, title, font_title, full_w),
        fill=(248, 250, 252),
        font=font_title,
    )
    summary_hdr = (
        f"ArcFace Cosine = {cos_txt}   ·   Dấu hiệu: {verdict_vi}"
        f"   ·   Luồng nghi vấn: {suspect_vi}"
    )
    draw.text(
        (pad, 40),
        _truncate_text_width(draw, summary_hdr, font_sub, full_w),
        fill=badge_clr,
        font=font_sub,
    )

    y_foot = head_h + th
    _draw_multicam_column(
        draw,
        left_info,
        x0=pad,
        y_base=y_foot,
        col_w=col_l_w,
        is_sus=suspect == "left",
        unresolved=unresolved,
        font_sub=font_sub,
        font_body=font_body,
    )
    _draw_multicam_column(
        draw,
        right_info,
        x0=rx,
        y_base=y_foot,
        col_w=col_r_w,
        is_sus=suspect == "right",
        unresolved=unresolved,
        font_sub=font_sub,
        font_body=font_body,
    )

    pose = analysis.get("pose_sync")
    if isinstance(pose, dict):
        ear_s = f"{float(pose.get('ear_diff', 0.0)):.3f}".replace(".", ",")
        mar_s = f"{float(pose.get('mar_diff', 0.0)):.3f}".replace(".", ",")
        pose_txt = _truncate_text_width(
            draw,
            f"Đồng bộ biểu cảm 68 điểm (2DFAN-4): ΔEAR = {ear_s} · ΔMAR = {mar_s}",
            font_small,
            full_w,
        )
        draw.text((pad, y_foot + 92), pose_txt, fill=(51, 65, 85), font=font_small)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _paint_clamped_bbox(
    mask: np.ndarray, bbox: list[int] | None, *, x_offset: int, x_max: int
) -> None:
    if not bbox or len(bbox) != 4:
        return
    x, y, w, h = (int(v) for v in bbox)
    y0, y1 = max(0, y), min(mask.shape[0], y + h)
    x0, x1 = max(x_offset, x_offset + x), min(x_max, x_offset + x + w)
    if y1 > y0 and x1 > x0:
        mask[y0:y1, x0:x1] = 255


class DeepfakeMultiCam:
    """Method registry entry — ``deepfake_multicam`` cho ảnh 2 camera cạnh nhau."""

    name = "deepfake_multicam"

    def analyze(
        self,
        doc: ImageDocument,
        cfg: ThresholdSet,
        cancel: threading.Event | None = None,
    ) -> AlgorithmResult:
        t0 = time.perf_counter()
        if doc.capture_layout != "dual_side_by_side":
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_MULTICAM,
                verdict=Verdict.NOT_APPLICABLE,
                score=None,
                score_definition=SCORE_DEF,
                evidence={"unavailable_reason": "single_camera_image"},
                limitations=[
                    "deepfake_multicam chỉ chạy trên ảnh dual_side_by_side từ 2 camera"
                ],
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
        if cancelled(cancel):
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_MULTICAM,
                verdict=Verdict.INCONCLUSIVE,
                score=None,
                score_definition=SCORE_DEF,
                evidence={"unavailable_reason": "cancelled"},
                limitations=["cancelled"],
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
        yunet_err = yunet_integrity_error()
        if yunet_err is not None:
            verdict = (
                Verdict.NOT_APPLICABLE if yunet_err == "missing" else Verdict.ERROR
            )
            return AlgorithmResult(
                method=MethodName.DEEPFAKE_MULTICAM,
                verdict=verdict,
                score=None,
                score_definition=SCORE_DEF,
                evidence={"unavailable_reason": f"yunet_{yunet_err}"},
                limitations=[f"YuNet chưa sẵn sàng ({yunet_err})"],
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )

        split_x = (
            doc.capture_split_x if doc.capture_split_x is not None else doc.width // 2
        )
        left_bgr = doc.array[:, :split_x]
        right_bgr = doc.array[:, split_x:]
        out = analyze_dual_camera_pair(left_bgr, right_bgr, cfg, cancel)

        mask = None
        if out["verdict"] in {Verdict.SUSPICIOUS_INDICATION, Verdict.INCONCLUSIVE}:
            mask = np.zeros(doc.array.shape[:2], dtype=np.uint8)
            suspect = out["suspect_camera"]
            if suspect in {"left", "undetermined"}:
                _paint_clamped_bbox(
                    mask, out["left"].get("bbox"), x_offset=0, x_max=split_x
                )
            if suspect in {"right", "undetermined"}:
                _paint_clamped_bbox(
                    mask,
                    out["right"].get("bbox"),
                    x_offset=split_x,
                    x_max=doc.array.shape[1],
                )

        return AlgorithmResult(
            method=MethodName.DEEPFAKE_MULTICAM,
            verdict=out["verdict"],
            score=out["score"],
            score_definition=SCORE_DEF,
            mask=mask,
            evidence={
                "variant": "dual_camera_cross_sensor_v1",
                "split_x": int(split_x),
                "cos_id": out["cos_id"],
                "identity_status": out["identity_status"],
                "suspect_camera": out["suspect_camera"],
                "left": out["left"],
                "right": out["right"],
                "pose_sync": out["pose_sync"],
            },
            limitations=out["limitations"],
            params_hash=cfg.snapshot_hash(),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
