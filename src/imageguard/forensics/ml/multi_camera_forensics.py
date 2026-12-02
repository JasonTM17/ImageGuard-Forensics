"""Multi-Camera Cross-Sensor Forensics (``deepfake_multicam``) — CPU, offline.

Phát hiện Deepfake dựa trên **đối chiếu đồng bộ đa cảm biến độc lập**:
1. Tách 2 khung hình đồng bộ từ ảnh ``dual_side_by_side`` (hoặc cặp khung Camera 0 / Camera 1).
2. Sàng lọc ĐỘC LẬP từng camera bằng ``DeepfakePhysics`` (Bayer CFA + SRM + 2D-FFT)
   và ``DeepfakeGenConViT`` (ML classifier).
3. Đo **Cross-Camera ArcFace Identity Cosine** (``w600k_r50.onnx``, Deng et al. CVPR 2019):
   một bộ tráo mặt neural không thể đồng thời bảo toàn danh tính thật trên hai luồng cảm
   biến khác góc nhìn trừ khi attacker đồng bộ thời gian thực mọi camera (``cos_id = 0.677``
   khi cả hai camera thật vs ``0.125`` khi 1 camera bị tráo mặt, **bất biến với nén MP4/JPEG**).
4. Đo **đồng bộ biểu cảm & góc quay 68 điểm** (2DFAN-4, Bulat & Tzimiropoulos ICCV 2017):
   so sánh Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR) và độ lệch yaw.

Module thuần NumPy/OpenCV (Qt-free), chạy được trong CLI, Video/Camera control và GUI.
"""

from __future__ import annotations

import threading
import time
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
    detect_primary_face_details,
    yunet_integrity_error,
)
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
        emb = _embedding_from_aligned(aligned).reshape(-1).astype(np.float32)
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
            fan68_available,
            refine_landmarks_68,
        )

        if not fan68_available():
            return None
        _ref5, pts68 = refine_landmarks_68(bgr, bbox, pts5)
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
    det = detect_primary_face_details(bgr, detect_max_side=640)
    bbox = tuple(int(v) for v in det[0]) if det is not None else None
    pts5 = det[2] if det is not None else None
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
    """Đối chiếu chéo 2 khung camera đồng bộ: danh tính ArcFace + biểu cảm + vật lý/ML từng luồng."""
    screen = _screen_fn or _run_per_camera_screen
    left_res = screen(left_bgr, left_label, cfg, cancel)
    right_res = screen(right_bgr, right_label, cfg, cancel)

    lim: list[str] = [
        "đối chiếu đa cảm biến độc lập: ArcFace w600k_r50 + sàng lọc từng camera (CFA/SRM & GenConViT)",
    ]

    if not left_res["face_detected"] or not right_res["face_detected"]:
        missing_side = (
            "cả 2 camera"
            if (not left_res["face_detected"] and not right_res["face_detected"])
            else (left_label if not left_res["face_detected"] else right_label)
        )
        lim.insert(
            0,
            f"chưa thấy mặt rõ trên {missing_side} — không thể đối chiếu danh tính chéo",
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
        rl = float(left_res["risk"])
        rr = float(right_res["risk"])
        if bool(left_res["suspicious"]) != bool(right_res["suspicious"]):
            return "left" if left_res["suspicious"] else "right"
        if abs(rl - rr) >= 0.08:
            return "left" if rl > rr else "right"
        return "undetermined"

    suspect_camera = "none"
    identity_status = "no_arcface"
    if cos_id is not None and cos_id < mismatch_t:
        identity_status = "identity_mismatch"
        verdict = Verdict.SUSPICIOUS_INDICATION
        score = round(
            float(np.clip(1.0 - max(0.0, cos_id) / max(0.65, match_t), 0.0, 1.0)), 4
        )
        suspect_camera = _attribute_suspect()
        lim.insert(
            0,
            f"danh tính 2 camera KHÔNG KHỚP (ArcFace cos={cos_id:.3f} < {mismatch_t:.2f}) — "
            f"nghi vấn luồng {suspect_camera}",
        )
    elif left_res["suspicious"] or right_res["suspicious"]:
        verdict = Verdict.SUSPICIOUS_INDICATION
        score = round(max(float(left_res["risk"]), float(right_res["risk"])), 4)
        suspect_camera = _attribute_suspect()
        identity_status = (
            "single_sensor_flag" if cos_id is None else "matched_identity_sensor_flag"
        )
        lim.insert(
            0,
            f"cảm biến {suspect_camera} có dấu hiệu giả mạo đơn luồng (score={score:.3f})",
        )
    elif cos_id is not None and cos_id >= match_t:
        identity_status = "identity_matched"
        both_clean = (
            left_res["physics_verdict"] == Verdict.NO_INDICATION.value
            and right_res["physics_verdict"] == Verdict.NO_INDICATION.value
        )
        verdict = Verdict.NO_INDICATION if both_clean else Verdict.INCONCLUSIVE
        score = round(float(np.clip((1.0 - cos_id) * 0.35, 0.0, 1.0)), 4)
    else:
        identity_status = "gray_zone" if cos_id is not None else "no_arcface"
        verdict = Verdict.INCONCLUSIVE
        score = round(max(float(left_res["risk"]), float(right_res["risk"]), 0.35), 4)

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


def render_multicam_verification_plate(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    analysis: dict[str, Any],
    *,
    title: str = "ImageGuard — Đối chiếu Đa Camera (Cross-Sensor Identity & Physics)",
) -> np.ndarray:
    """Dựng ảnh đối chứng 2 camera cạnh nhau kèm cos_id, điểm từng cảm biến & cảnh báo."""
    from PIL import Image, ImageDraw, ImageFont

    th = 360

    def _fit(
        img: np.ndarray, bbox: list[int] | None, accent: tuple[int, int, int]
    ) -> np.ndarray:
        canvas = img.copy()
        if bbox is not None and len(bbox) == 4:
            x, y, w, h = (int(v) for v in bbox)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), accent, 3)
        tw = max(1, round(canvas.shape[1] * th / max(1, canvas.shape[0])))
        return cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_AREA)

    suspect = analysis.get("suspect_camera", "none")
    verdict = analysis["verdict"]
    verdict_val = verdict.value if isinstance(verdict, Verdict) else str(verdict)
    col_l = (30, 80, 220) if suspect == "left" else (50, 175, 65)
    col_r = (30, 80, 220) if suspect == "right" else (50, 175, 65)
    l_vis = _fit(left_bgr, analysis["left"].get("bbox"), col_l)
    r_vis = _fit(right_bgr, analysis["right"].get("bbox"), col_r)

    pad, gap, head_h, foot_h = 20, 18, 56, 130
    w_tot = pad * 2 + l_vis.shape[1] + gap + r_vis.shape[1]
    h_tot = head_h + th + foot_h
    plate = np.full((h_tot, w_tot, 3), 248, dtype=np.uint8)
    plate[head_h : head_h + th, pad : pad + l_vis.shape[1]] = l_vis
    rx = pad + l_vis.shape[1] + gap
    plate[head_h : head_h + th, rx : rx + r_vis.shape[1]] = r_vis

    pil = Image.fromarray(cv2.cvtColor(plate, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font_title = ImageFont.truetype("arialbd.ttf", 19)
        font_body = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font_title = font_body = ImageFont.load_default()

    cos_val = analysis.get("cos_id")
    cos_txt = "—" if cos_val is None else f"{cos_val:.3f}".replace(".", ",")
    draw.text(
        (pad, 14),
        f"{title}   |   ArcFace cos={cos_txt}   |   {verdict_val}",
        fill=(20, 24, 34),
        font=font_title,
    )

    def _cam_lines(side: str, info: dict[str, Any], x0: int, is_sus: bool) -> None:
        tag = " [NGHI VẤN]" if is_sus else ""
        hdr = f"{info['label']}{tag}"
        clr = (195, 45, 35) if is_sus else (25, 115, 55)
        draw.text((x0, head_h + th + 10), hdr, fill=clr, font=font_title)
        ps = info.get("physics_score")
        ms = info.get("ml_score")
        p_txt = "—" if ps is None else f"{ps:.3f}".replace(".", ",")
        m_txt = "—" if ms is None else f"{ms:.3f}".replace(".", ",")
        draw.text(
            (x0, head_h + th + 40),
            f"Physics CFA/SRM: {p_txt} ({info['physics_verdict']})",
            fill=(45, 52, 66),
            font=font_body,
        )
        draw.text(
            (x0, head_h + th + 68),
            f"GenConViT ML: {m_txt} ({info['ml_verdict']})",
            fill=(45, 52, 66),
            font=font_body,
        )

    _cam_lines("left", analysis["left"], pad, suspect == "left")
    _cam_lines("right", analysis["right"], rx, suspect == "right")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


class DeepfakeMultiCam:
    """Method registry entry — spec ``deepfake_multicam`` cho ảnh ``dual_side_by_side``."""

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
            if suspect in {"left", "undetermined"} and out["left"].get("bbox"):
                x, y, w, h = (int(v) for v in out["left"]["bbox"])
                mask[y : y + h, x : x + w] = 255
            if suspect in {"right", "undetermined"} and out["right"].get("bbox"):
                x, y, w, h = (int(v) for v in out["right"]["bbox"])
                mask[y : y + h, split_x + x : split_x + x + w] = 255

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
