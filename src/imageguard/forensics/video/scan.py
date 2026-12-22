"""Quét Deepfake trên file video — bắt từng khung, chấm dấu hiệu, cảnh báo.

Engine Qt-free (chạy headless/CLI lẫn GUI-worker). Luồng:

  1. ``cv2.VideoCapture`` mở file video (mp4/avi/mkv/webp-sequence…);
     fail-fast trả ``ErrorResult`` đúng mã như ``safe_open``.
  2. Lấy danh sách khung cần quét: chia đều toàn thời lượng (mặc định tối đa
     ``max_frames`` khung) — không ưu tiên đầu/cuối video.
  3. Với TỪNG khung: dựng ``ImageDocument`` in-memory (BGR, không ghi đĩa),
     định vị mặt (YuNet) cho thống kê phủ sóng, rồi chạy từng method dò
     deepfake qua registry (cues / GenConViT / CoC / ensemble…).
  4. Mỗi khung có danh sách CẢNH BÁO (verdict SUSPICIOUS của method kết
     luận được) và verdict khung.
  5. Tổng hợp: số/tỉ lệ khung nghi vấn, mốc thời gian, điểm cao nhất từng
     method và verdict sàng lọc THẬN TRỌNG cho cả video.

Verdict tổng video chỉ 3 trạng thái: ``NO_INDICATION`` (mọi khung sạch),
``INCONCLUSIVE`` (có khung không kết luận được / lỗi), ``SUSPICIOUS_INDICATION``
(≥1 khung có method kết luận đẩy SUSPICIOUS). Video KHÔNG có mặt nào và mọi
method trả NOT_APPLICABLE → ``NOT_APPLICABLE``. Đây là sàng lọc dấu hiệu,
KHÔNG phải phán quyết "video chứa deepfake" — xem disclaimer trong report.

Bộ đếm khung dùng ``grab()`` tuần tự thay vì ``CAP_PROP_POS_FRAMES`` vì
một số codec (đặc biệt mp4v/avc1 trên Windows) seek không chính xác.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from imageguard import __version__
from imageguard.core import limits
from imageguard.core.config import ThresholdSet, load_thresholds
from imageguard.core.enums import Verdict
from imageguard.core.errors import ErrorCode, ErrorResult
from imageguard.core.models import AlgorithmResult, ImageDocument
from imageguard.forensics.base import cancelled
from imageguard.forensics.ml.face_detect import (
    detect_faces_details,
    detect_primary_face_details,
)
from imageguard.forensics.registry import METHOD_SPECS, load_method

DEFAULT_VIDEO_METHODS: tuple[str, ...] = (
    "deepfake_physics",
    "deepfake",
    "deepfake_ml",
    "deepfake_effort",
    "deepfake_screen",
)
MAX_FRAMES_DEFAULT = 48
MIN_FRAMES_SAMPLING = 1
MAX_FRAMES_CAP = 600
# Cạnh khung tối thiểu để một khung được đem đi phân tích (trùng min_side default).
_PROGRESS_BASE = 0.05
_PROGRESS_SPAN = 0.93

VIDEO_DISCLAIMER = (
    "Sàng lọc deepfake trên video là đo dấu hiệu từng khung — không khẳng định "
    "video chứa deepfake, cũng không chứng minh video nguyên bản. Khung được "
    "lấy mẫu chia đều thời lượng, không phải toàn bộ khung của video."
)

ProgressCB = Callable[[float, str], None] | None


@dataclass(slots=True)
class MethodOutcome:
    """Kết quả một method trên một khung (bản rút gọn serialize-friendly)."""

    spec: str
    verdict: Verdict
    score: float | None = None
    score_definition: str = ""
    limitations: list[str] = field(default_factory=list)
    evidence_summary: dict[str, Any] = field(default_factory=dict)
    duration_ms: int = 0
    error: str | None = None


@dataclass(slots=True)
class FrameScanResult:
    """Kết quả sàng lọc MỘT khung video."""

    frame_index: int
    timestamp_s: float
    frame_sha256: str
    width: int
    height: int
    face_count: int
    face_boxes: list[tuple[int, int, int, int]]
    outcomes: list[MethodOutcome] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    verdict: Verdict = Verdict.INCONCLUSIVE
    sharpness: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": round(self.timestamp_s, 3),
            "frame_sha256": self.frame_sha256,
            "width": self.width,
            "height": self.height,
            "face_count": self.face_count,
            "face_boxes": [list(map(int, box)) for box in self.face_boxes],
            "verdict": self.verdict.value,
            "sharpness": round(self.sharpness, 2),
            "warnings": list(self.warnings),
            "methods": [
                {
                    "spec": o.spec,
                    "verdict": o.verdict.value,
                    "score": None if o.score is None else round(o.score, 4),
                    "score_definition": o.score_definition,
                    "limitations": list(o.limitations),
                    "duration_ms": o.duration_ms,
                    "error": o.error,
                }
                for o in self.outcomes
            ],
        }


@dataclass(slots=True)
class VideoScanReport:
    """Hồ sơ sàng lọc deepfake toàn video."""

    report_id: str
    video_name: str
    video_bytes: int
    width: int
    height: int
    fps: float
    total_frames: int
    duration_s: float
    sampled_frames: int
    methods: list[str]
    frame_results: list[FrameScanResult] = field(default_factory=list)
    suspicious_frame_indices: list[int] = field(default_factory=list)
    face_coverage: float = 0.0  # tỉ lệ khung có ≥1 mặt trong các khung lấy mẫu
    cancelled: bool = False
    overall_screening: Verdict = Verdict.INCONCLUSIVE
    limitations: list[str] = field(default_factory=list)
    disclaimer: str = VIDEO_DISCLAIMER
    temporal_summary: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    tool_version: str = __version__
    thresholds_hash: str = ""
    wall_ms: int = 0

    def per_method_summary(self) -> dict[str, dict[str, Any]]:
        """Thống kê nhanh từng method trên các khung đã quét."""
        summary: dict[str, dict[str, Any]] = {}
        for spec in self.methods:
            scores = [
                o.score
                for fr in self.frame_results
                for o in fr.outcomes
                if o.spec == spec and o.score is not None
            ]
            verdicts = [
                o.verdict
                for fr in self.frame_results
                for o in fr.outcomes
                if o.spec == spec
            ]
            summary[spec] = {
                "n": len(verdicts),
                "scored": len(scores),
                "max_score": round(max(scores), 4) if scores else None,
                "mean_score": round(float(np.mean(scores)), 4) if scores else None,
                "suspicious_frames": sum(
                    1 for v in verdicts if v is Verdict.SUSPICIOUS_INDICATION
                ),
                "inconclusive_frames": sum(
                    1 for v in verdicts if v is Verdict.INCONCLUSIVE
                ),
                "errors": sum(1 for v in verdicts if v is Verdict.ERROR),
            }
        return summary

    def to_dict(self) -> dict[str, Any]:
        """Payload JSON cho CLI / GUI export — contract tương tự analyze."""
        n_susp = len(self.suspicious_frame_indices)
        return {
            "kind": "video_deepfake_scan",
            "report_id": self.report_id,
            "video_name": self.video_name,
            "video_bytes": self.video_bytes,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "total_frames": self.total_frames,
            "duration_s": round(self.duration_s, 3),
            "sampled_frames": self.sampled_frames,
            "methods": list(self.methods),
            "overall_screening": self.overall_screening.value,
            "suspicious_frames": n_susp,
            "suspicious_ratio": round(n_susp / self.sampled_frames, 4)
            if self.sampled_frames
            else 0.0,
            "suspicious_timestamps_s": [
                round(fr.timestamp_s, 3)
                for fr in self.frame_results
                if fr.verdict is Verdict.SUSPICIOUS_INDICATION
            ],
            "face_coverage": round(self.face_coverage, 4),
            "cancelled": self.cancelled,
            "limitations": list(self.limitations),
            "disclaimer": self.disclaimer,
            "created_at": self.created_at,
            "tool_version": self.tool_version,
            "thresholds_hash": self.thresholds_hash,
            "wall_ms": self.wall_ms,
            "per_method": self.per_method_summary(),
            "temporal": dict(self.temporal_summary),
            "frame_results": [fr.to_dict() for fr in self.frame_results],
        }


def _err(code: ErrorCode, message: str, **detail: object) -> ErrorResult:
    return ErrorResult(code=code, message=message, detail=detail)


_ONNX_AVAILABILITY = {
    "deepfake_ml": "imageguard.forensics.ml.deepfake_genconvit",
    "deepfake_screen": "imageguard.forensics.ml.deepfake_screen_coc",
    "deepfake_effort": "imageguard.forensics.ml.deepfake_effort",
    "deepfake_sbi": "imageguard.forensics.ml.deepfake_sbi",
    "splicing_trufor": "imageguard.forensics.ml.splicing_trufor",
}


def _spec_availability(spec: str) -> tuple[bool, str]:
    """``(available, reason)`` — method ONNX thiếu/hỏng model thì bỏ khỏi quét.

    ``deepfake_ml`` / ``deepfake_screen`` cần file ONNX pin sha256; thiếu thì
    auto-degrade thay vì ERROR trên mọi khung. ``deepfake_physics`` cần YuNet ONNX.
    """
    if spec == "deepfake_physics":
        from imageguard.forensics.ml.face_detect import yunet_integrity_error

        issue = yunet_integrity_error()
        return (True, "") if issue is None else (False, str(issue))
    module = _ONNX_AVAILABILITY.get(spec)
    if module is None:
        return True, ""
    import importlib

    integrity = importlib.import_module(module).model_integrity_error
    issue = integrity()
    if issue is None:
        return True, ""
    return False, str(issue)


def _frame_indices(total: int, max_frames: int) -> list[int]:
    """Chọn index khung chia đều [0, total-1]; luôn gồm khung đầu & cuối."""
    if total <= 0:
        return []
    max_frames = max(MIN_FRAMES_SAMPLING, min(max_frames, MAX_FRAMES_CAP))
    if total <= max_frames:
        return list(range(total))
    n = max_frames
    idx = np.linspace(0, total - 1, n)
    seen: dict[int, None] = {}
    for raw in idx:
        seen.setdefault(round(float(raw)), None)
    return sorted(seen)


def _frame_document(frame: np.ndarray, index: int, video_name: str) -> ImageDocument:
    """Dựng ImageDocument in-memory cho một khung — không ghi đĩa."""
    h, w = frame.shape[:2]
    digest = hashlib.sha256(np.ascontiguousarray(frame)).hexdigest()
    return ImageDocument(
        array=frame,
        width=w,
        height=h,
        channels=int(frame.shape[2]) if frame.ndim == 3 else 1,
        image_format="video-frame",
        sha256=digest,
        file_bytes=int(frame.nbytes),
        file_name=f"{video_name}#frame{index}",
        exif={},
    )


def _outcome_from_result(spec: str, res: AlgorithmResult) -> MethodOutcome:
    return MethodOutcome(
        spec=spec,
        verdict=res.verdict,
        score=None if res.score is None else float(res.score),
        score_definition=res.score_definition,
        limitations=list(res.limitations),
        evidence_summary={
            k: res.evidence[k]
            for k in (
                "cue_unavailable",
                "fake_prob",
                "ensemble_score",
                "reason",
                "flags",
                "spectral_peaks",
                "chroma_420_detected",
                "sensor_intact",
                "per_face_scores",
                "suspicious_face_count",
                "faces_evaluated",
                "faces_suspicious",
                "face_detected",
            )
            if k in res.evidence
        },
        duration_ms=res.duration_ms,
    )


def _outcome_from_exception(spec: str, exc: Exception) -> MethodOutcome:
    return MethodOutcome(
        spec=spec,
        verdict=Verdict.ERROR,
        error=f"{type(exc).__name__}",
        limitations=["method lỗi trên khung này — không tính vào verdict khung"],
    )


def _frame_sharpness(bgr: np.ndarray) -> float:
    """Laplacian variance của khung — thước đo độ nét (thấp = mờ)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


_CLASSIFIER_SPECS = frozenset({"deepfake_ml", "deepfake_sbi"})


def _apply_physics_corroboration(
    outcomes: list[MethodOutcome],
    frame_verdict: Verdict,
) -> tuple[Verdict, list[tuple[str, float | None]], bool]:
    """Hậu kiểm cảnh báo/nhiễu của classifier ngoài phân phối bằng deepfake_physics.

    - Luật B (Intact-Sensor Clearance): khi ``deepfake_physics`` trả ``NO_INDICATION``
      với ``sensor_intact=True`` và ``score <= 0.10``, đồng thời mọi method chưa sạch
      còn lại chỉ là ``deepfake_ml`` với điểm ``< 0.90``, trả ``NO_INDICATION`` để không
      biến nhiễu vùng xám OOD thành khung ``INCONCLUSIVE``.
    - Luật A (Corroboration Gate): khi ``deepfake_physics`` trả ``NO_INDICATION`` hoặc
      ``INCONCLUSIVE`` và khung đang ``SUSPICIOUS_INDICATION`` chỉ do ``deepfake_ml``,
      hạ khung xuống ``INCONCLUSIVE``.
    Không tác động khi thiếu ``deepfake_physics`` hoặc khi không áp dụng/lỗi.
    """
    phys = next((o for o in outcomes if o.spec == "deepfake_physics"), None)
    if phys is None or phys.verdict not in {
        Verdict.NO_INDICATION,
        Verdict.INCONCLUSIVE,
    }:
        return frame_verdict, [], False

    # Media nén 4:2:0 làm mất vi nhiễu CFA → không dùng physics phủ quyết 4:2:0.
    if bool(phys.evidence_summary.get("chroma_420_detected")):
        return frame_verdict, [], False

    if (
        phys.verdict is Verdict.NO_INDICATION
        and bool(phys.evidence_summary.get("sensor_intact"))
        and phys.score is not None
        and phys.score <= 0.10
    ):
        unresolved = [
            o
            for o in outcomes
            if o.verdict not in {Verdict.NO_INDICATION, Verdict.NOT_APPLICABLE}
        ]
        if unresolved and all(
            o.spec in _CLASSIFIER_SPECS and (o.score is None or o.score < 0.90)
            for o in unresolved
        ):
            demoted = [
                (o.spec, o.score)
                for o in unresolved
                if o.verdict is Verdict.SUSPICIOUS_INDICATION
            ]
            return Verdict.NO_INDICATION, demoted, True

    if frame_verdict is not Verdict.SUSPICIOUS_INDICATION:
        return frame_verdict, [], False
    susp = [o for o in outcomes if o.verdict is Verdict.SUSPICIOUS_INDICATION]
    if not susp or not all(o.spec in _CLASSIFIER_SPECS for o in susp):
        return frame_verdict, [], False
    return Verdict.INCONCLUSIVE, [(o.spec, o.score) for o in susp], False


def _read_leading_frames(video_path: Path, max_consec: int) -> list[np.ndarray]:
    """Đọc tối đa ``max_consec`` khung đầu liên tiếp từ file video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: list[np.ndarray] = []
    try:
        while len(frames) < max_consec:
            ok, f = cap.read()
            if not ok or f is None or f.size == 0:
                break
            frames.append(f)
    finally:
        cap.release()
    return frames


def _compute_video_pulse_jitter(video_path: Path, max_consec: int = 45) -> float | None:
    """Đo dao động nhịp màu Lab bậc 2 giữa má và nền tĩnh (FakeCatcher TPAMI 2020)."""
    frames = _read_leading_frames(video_path, max_consec)
    if len(frames) < 24:
        return None
    det = detect_primary_face_details(frames[len(frames) // 2], detect_max_side=640)
    if det is None:
        return None
    bx, by, bw, bh = det[0]
    fh, fw = frames[0].shape[:2]
    cy0, cy1 = max(0, by + int(0.45 * bh)), min(fh, by + int(0.72 * bh))
    cx0, cx1 = max(0, bx + int(0.22 * bw)), min(fw, bx + int(0.78 * bw))
    by0, by1 = 10, min(120, max(18, fh // 3))
    bx0, bx1 = 10, min(160, max(18, fw // 4))
    if cy1 - cy0 < 8 or cx1 - cx0 < 8 or by1 - by0 < 8 or bx1 - bx0 < 8:
        return None

    cheek_ts: list[np.ndarray] = []
    bg_ts: list[np.ndarray] = []
    for f in frames:
        if f.shape[:2] != (fh, fw):
            continue
        ch = f[cy0:cy1, cx0:cx1]
        bg = f[by0:by1, bx0:bx1]
        cheek_ts.append(
            cv2.cvtColor(ch, cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1))
        )
        bg_ts.append(
            cv2.cvtColor(bg, cv2.COLOR_BGR2LAB).astype(np.float32).mean(axis=(0, 1))
        )
    if len(cheek_ts) < 24:
        return None
    c_arr = np.asarray(cheek_ts, dtype=np.float32)
    b_arr = np.asarray(bg_ts, dtype=np.float32)
    sb = np.std(b_arr[2:] - 2.0 * b_arr[1:-1] + b_arr[:-2], axis=0)
    if float(np.mean(sb)) < 0.03:
        return None
    sc = np.std(c_arr[2:] - 2.0 * c_arr[1:-1] + c_arr[:-2], axis=0)
    return float(np.mean(sc / (sb + 0.02)))


def _triplet_shimmer_420(
    f_m1: np.ndarray,
    f_0: np.ndarray,
    f_p1: np.ndarray,
    *,
    detect_max_side: int = 640,
) -> tuple[float, float] | None:
    """Đo dao động vi cấu trúc bậc 2 theo tọa độ đầu giữa 3 khung ``(t-1, t, t+1)``."""
    if f_m1.shape != f_0.shape or f_p1.shape != f_0.shape:
        return None
    det = detect_primary_face_details(f_0, detect_max_side=detect_max_side)
    if det is None:
        return None
    from imageguard.evaluation.neural_swap import (
        ARC128_DST,
        bisenet_available,
        predict_bisenet_classes,
        umeyama_similarity,
    )

    pts5 = np.asarray(det[2], dtype=np.float32).reshape(5, 2)
    try:
        mat = umeyama_similarity(pts5, ARC128_DST * 2.0)
    except ValueError:
        return None
    c_m1 = cv2.warpAffine(
        f_m1, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    c_0 = cv2.warpAffine(
        f_0, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    c_p1 = cv2.warpAffine(
        f_p1, mat, (256, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )

    inner: np.ndarray | None = None
    outer_head: np.ndarray | None = None
    if bisenet_available():
        try:
            cls512 = predict_bisenet_classes(c_0)
            cls256 = cv2.resize(cls512, (256, 256), interpolation=cv2.INTER_NEAREST)
            in_cand = cls256 == 1
            out_cand = np.isin(cls256, (7, 8, 9, 14, 15, 17))
            if (
                int(np.count_nonzero(in_cand)) >= 200
                and int(np.count_nonzero(out_cand)) >= 100
            ):
                inner, outer_head = in_cand, out_cand
        except Exception:  # noqa: BLE001
            inner = outer_head = None
    if inner is None or outer_head is None:
        u8 = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(u8, (128, 132), (68, 86), 0, 0, 360, 255, -1)
        inner = u8 > 0
        outer_head = ~inner

    l_m1 = cv2.cvtColor(c_m1, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    l_0 = cv2.cvtColor(c_0, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)
    l_p1 = cv2.cvtColor(c_p1, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)

    hp_m1 = l_m1 - cv2.GaussianBlur(l_m1, (0, 0), 2.5)
    hp_0 = l_0 - cv2.GaussianBlur(l_0, (0, 0), 2.5)
    hp_p1 = l_p1 - cv2.GaussianBlur(l_p1, (0, 0), 2.5)
    d2_hp = np.abs(hp_p1 - 2.0 * hp_0 + hp_m1)
    out_hp = float(d2_hp[outer_head].mean())
    d2_y = np.abs(l_p1 - 2.0 * l_0 + l_m1)
    out_y = float(d2_y[outer_head].mean())
    if out_hp < 0.15 or out_y < 0.20:
        return None
    hp_ratio = float(d2_hp[inner].mean()) / (out_hp + 0.05)
    aly_ratio = float(d2_y[inner].mean()) / (out_y + 0.05)
    return hp_ratio, aly_ratio


def _advance_triplet_capture(
    cap_adj: Any,
    buf: dict[int, np.ndarray],
    adj_cur: int,
    target_idx: int,
) -> tuple[int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Đọc tuần tự tới ``target_idx + 1`` (không seek), giữ buffer 3 khung kề."""
    need_start = max(0, target_idx - 1)
    while adj_cur < need_start:
        if not cap_adj.grab():
            return adj_cur, None, None, None
        adj_cur += 1
    while adj_cur <= target_idx + 1:
        ok, fr = cap_adj.read()
        if not ok or fr is None or fr.size == 0:
            break
        buf[adj_cur] = fr
        for k in list(buf):
            if k < need_start - 1:
                del buf[k]
        adj_cur += 1
    return (
        adj_cur,
        buf.get(target_idx - 1),
        buf.get(target_idx),
        buf.get(target_idx + 1),
    )


def _validate_specs(
    chosen: list[str] | tuple[str, ...] | None,
) -> tuple[list[str], list[str]] | ErrorResult:
    """Chuẩn hóa danh sách method và auto-degrade model ONNX chưa sẵn sàng."""
    methods_seq = DEFAULT_VIDEO_METHODS if chosen is None else chosen
    specs = [s for s in methods_seq if s]
    unknown = [s for s in specs if s not in METHOD_SPECS]
    if not specs:
        return _err(
            ErrorCode.UNSUPPORTED_FORMAT,
            "danh sách method rỗng — cần ít nhất một method để quét",
        )
    if unknown:
        valid = ", ".join(sorted(METHOD_SPECS))
        return _err(
            ErrorCode.UNSUPPORTED_FORMAT,
            f"method không hợp lệ: {', '.join(unknown)}; hợp lệ: {valid}",
        )
    if len(set(specs)) != len(specs):
        return _err(
            ErrorCode.UNSUPPORTED_FORMAT,
            "method trùng lặp — mỗi method chỉ quét một lần",
        )

    # Auto-degrade: bỏ method ONNX chưa cài/hỏng model, ghi limitation rõ ràng.
    degraded: list[str] = []
    for spec in specs:
        available, reason = _spec_availability(spec)
        if not available:
            degraded.append(f"{spec}: {reason}")
    if degraded:
        dropped = {d.split(":", 1)[0] for d in degraded}
        specs = [s for s in specs if s not in dropped]
    if not specs:
        return _err(
            ErrorCode.UNSUPPORTED_FORMAT,
            "mọi method chọn đều cần model chưa cài — "
            "chạy scripts/download_models.py rồi quét lại",
            skipped=degraded,
        )
    return specs, degraded


def _validate_scan_request(
    p: Path,
    chosen: list[str] | tuple[str, ...] | None,
    cfg: ThresholdSet,
) -> tuple[list[str], list[str]] | ErrorResult:
    """Kiểm tra file video hợp lệ, danh sách method và khả năng tải model ONNX."""
    if not p.is_file():
        return _err(ErrorCode.PATH_INVALID, f"Không phải file tồn tại: {p.name}")
    max_bytes = cfg.limit("max_file_bytes", limits.MAX_FILE_BYTES)
    if p.stat().st_size > max_bytes:
        return _err(
            ErrorCode.FILE_TOO_LARGE,
            f"Video vượt giới hạn {max_bytes} bytes: {p.name}",
            limit=max_bytes,
        )
    return _validate_specs(chosen)


def _pick_sharpest_candidate(
    cap: Any,
    cur: int,
    best_s: float,
    best_f: np.ndarray,
    best_i: int,
    retry_budget: int,
    min_sharpness: float,
) -> tuple[int, np.ndarray, float, int]:
    """Đọc tối đa ``retry_budget`` khung kế và giữ lại khung nét nhất."""
    for _ in range(retry_budget):
        ok2, cand = cap.read()
        if not ok2 or cand is None or not isinstance(cand, np.ndarray):
            break
        cand_index = cur
        cur += 1
        s2 = _frame_sharpness(cand)
        if s2 > best_s:
            best_s, best_f, best_i = s2, cand, cand_index
        if best_s >= min_sharpness:
            break
    return cur, best_f, best_s, best_i


def _read_sharp_target_frame(
    cap: Any,
    cur: int,
    target: int,
    next_target: int,
    min_sharpness: float,
    sharp_retries: int,
    report: VideoScanReport,
) -> tuple[bool, int, np.ndarray | None, float, int]:
    """Đọc tuần tự tới ``target`` và chọn khung nét nhất trong cửa sổ retry."""
    while cur < target:
        if not cap.grab():
            report.limitations.append(
                f"không đọc/decode được khung mục tiêu {target} — dừng quét sớm"
            )
            return False, cur, None, 0.0, target
        cur += 1
    ok, frame = cap.read()
    cur += 1
    if not ok or frame is None or frame.size == 0:
        report.limitations.append(
            f"không đọc/decode được khung mục tiêu {target} — dừng quét sớm"
        )
        return False, cur, None, 0.0, target

    picked_index = target
    sharpness = _frame_sharpness(frame)
    retry_budget = max(0, min(sharp_retries, next_target - target - 1))
    if min_sharpness > 0.0 and sharpness < min_sharpness:
        cur, frame, sharpness, picked_index = _pick_sharpest_candidate(
            cap, cur, sharpness, frame, target, retry_budget, min_sharpness
        )
        if sharpness < min_sharpness:
            report.limitations.append(
                f"khung ~{picked_index} còn mờ (sharpness={sharpness:.0f} "
                f"< {min_sharpness:.0f}) — điểm khung này kém tin cậy"
            )
    return True, cur, frame, sharpness, picked_index


_VIDEO_MEMBER_CACHE_KEY: dict[str, str] = {
    "deepfake": "deepfake_cues",
    "deepfake_cues": "deepfake_cues",
    "deepfake_ml": "deepfake_ml",
    "deepfake_screen": "deepfake_screen",
    "deepfake_physics": "deepfake_physics",
    "deepfake_effort": "deepfake_effort",
    "deepfake_sbi": "deepfake_sbi",
}


def _evaluate_single_method_on_frame(
    spec: str,
    method: Any,
    doc: ImageDocument,
    picked_index: int,
    ts_str: str,
    cfg: ThresholdSet,
    cancel: threading.Event | None,
    *,
    member_cache: dict[str, AlgorithmResult] | None = None,
    run_member: Callable[[str, Any], AlgorithmResult] | None = None,
) -> tuple[MethodOutcome, str | None, Verdict]:
    """Chạy 1 bộ dò trên khung; cô lập lỗi, chia sẻ cache thành viên cho ensemble và chuẩn hóa warning."""
    try:
        if spec == "deepfake_ensemble" and run_member is not None:
            res = method.analyze(doc, cfg, cancel, run_member=run_member)
        else:
            cache_key = _VIDEO_MEMBER_CACHE_KEY.get(spec)
            if member_cache is not None and cache_key is not None and cache_key in member_cache:
                res = member_cache[cache_key]
            else:
                res = method.analyze(doc, cfg, cancel)
                if member_cache is not None and cache_key is not None:
                    member_cache[cache_key] = res
    except Exception as exc:  # noqa: BLE001 - cô lập lỗi theo method
        return _outcome_from_exception(spec, exc), None, Verdict.INCONCLUSIVE

    outcome = _outcome_from_result(spec, res)
    if res.verdict is Verdict.SUSPICIOUS_INDICATION:
        score_txt = f"điểm {res.score:.2f}" if res.score is not None else "không điểm"
        warn = (
            f"{spec}: {score_txt} — dấu hiệu nghi vấn trên khung "
            f"{picked_index} ({ts_str}s)"
        )
        return outcome, warn, Verdict.SUSPICIOUS_INDICATION
    if res.verdict in {Verdict.INCONCLUSIVE, Verdict.ERROR}:
        return outcome, None, Verdict.INCONCLUSIVE
    return outcome, None, Verdict.NO_INDICATION


def _corroboration_warnings(
    demoted: list[tuple[str, float | None]],
    picked_index: int,
) -> list[str]:
    out: list[str] = []
    for spec, score in demoted:
        score_part = f"điểm {score:.2f} — " if score is not None else ""
        out.append(
            f"{spec}: {score_part}classifier ngoài phân phối, "
            f"chưa được vật lý cảm biến xác nhận (khung {picked_index})"
        )
    return out


def _evaluate_frame_methods(
    doc: ImageDocument,
    picked_index: int,
    ts_str: str,
    method_instances: list[tuple[str, Any]],
    cfg: ThresholdSet,
    cancel: threading.Event | None,
) -> tuple[list[MethodOutcome], list[str], Verdict, bool, bool, bool, bool]:
    """Chạy toàn bộ bộ dò trên 1 khung (tái dùng cache thành viên cho ensemble) và hậu kiểm cùng ``deepfake_physics``."""
    outcomes: list[MethodOutcome] = []
    warnings: list[str] = []
    frame_verdict = Verdict.NO_INDICATION
    saw_cancel = False
    member_cache: dict[str, AlgorithmResult] = {}

    def _run_member(member_spec: str, member_obj: Any) -> AlgorithmResult:
        ck = _VIDEO_MEMBER_CACHE_KEY.get(member_spec)
        if ck is not None and ck in member_cache:
            return member_cache[ck]
        res_m = member_obj.analyze(doc, cfg, cancel)
        if ck is not None:
            member_cache[ck] = res_m
        return res_m

    for spec, method in method_instances:
        if cancelled(cancel):
            saw_cancel = True
            break
        outcome, warn, m_verdict = _evaluate_single_method_on_frame(
            spec,
            method,
            doc,
            picked_index,
            ts_str,
            cfg,
            cancel,
            member_cache=member_cache,
            run_member=_run_member,
        )
        outcomes.append(outcome)
        if warn is not None:
            warnings.append(warn)
        if m_verdict is Verdict.SUSPICIOUS_INDICATION:
            frame_verdict = Verdict.SUSPICIOUS_INDICATION
        elif (
            m_verdict is Verdict.INCONCLUSIVE
            and frame_verdict is not Verdict.SUSPICIOUS_INDICATION
        ):
            frame_verdict = Verdict.INCONCLUSIVE

    saw_cancel = saw_cancel or cancelled(cancel)
    if saw_cancel and not outcomes:
        return outcomes, warnings, frame_verdict, False, False, True, True

    frame_verdict, demoted, cleared_intact = _apply_physics_corroboration(
        outcomes, frame_verdict
    )
    if demoted:
        warnings = _corroboration_warnings(demoted, picked_index)
    elif cleared_intact:
        warnings = []
    return (
        outcomes,
        warnings,
        frame_verdict,
        bool(demoted),
        cleared_intact,
        saw_cancel,
        False,
    )


def _track_interframe_flicker(
    frame: np.ndarray,
    face_boxes: list[tuple[int, int, int, int]],
    prev_hp_y: np.ndarray | None,
    prev_box: tuple[int, int, int, int] | None,
    flicker_ratios: list[float],
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    """Cập nhật tỷ lệ dao động high-pass vùng mặt / nền giữa 2 khung lấy mẫu kề."""
    if not face_boxes:
        return None, None
    fh, fw = frame.shape[:2]
    cur_y = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    cur_hp = cur_y - cv2.GaussianBlur(cur_y, (5, 5), 0.0)
    cur_box = face_boxes[0]
    if (
        prev_hp_y is not None
        and prev_box is not None
        and prev_hp_y.shape == cur_hp.shape
    ):
        bx, by, bw, bh = cur_box
        x0, y0 = max(0, bx), max(0, by)
        x1, y1 = min(fw, bx + bw), min(fh, by + bh)
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            face_mask_t = np.zeros((fh, fw), dtype=bool)
            face_mask_t[y0:y1, x0:x1] = True
            delta_hp = np.abs(cur_hp - prev_hp_y)
            r_face = float(np.mean(delta_hp[face_mask_t]))
            bg_mask_t = ~face_mask_t
            if np.any(bg_mask_t):
                r_bg = float(np.mean(delta_hp[bg_mask_t]))
                flicker_ratios.append(r_face / max(r_bg, 0.25))
    return cur_hp, cur_box


def _vs_band(
    cfg: ThresholdSet,
    vs_raw: dict[str, Any],
    lo_key: str,
    hi_key: str,
    default_lo: float,
    default_hi: float,
) -> tuple[float, float]:
    lo = float(cfg.value("video_scan", lo_key)) if lo_key in vs_raw else default_lo
    hi_val = float(cfg.value("video_scan", hi_key)) if hi_key in vs_raw else default_hi
    return lo, max(lo + 1e-4, hi_val)


def _promote_c420_temporal_frames(
    report: VideoScanReport,
    c420_triplets: dict[int, tuple[float, float]],
    mean_hp: float | None,
    mean_aly: float | None,
    s_pulse: float,
    hp_band: tuple[float, float],
    aly_band: tuple[float, float],
    t_prom: float,
) -> None:
    """Nâng điểm ``deepfake_physics`` trên các khung 4:2:0 có rung vi cấu trúc."""
    hp_lo, hp_hi = hp_band
    aly_lo, aly_hi = aly_band
    promoted_420 = False
    for pos, fr_item in enumerate(report.frame_results):
        po = next((o for o in fr_item.outcomes if o.spec == "deepfake_physics"), None)
        if po is None or po.score is None:
            continue
        trip = c420_triplets.get(pos)
        hp_val = trip[0] if trip is not None else mean_hp
        aly_val = trip[1] if trip is not None else mean_aly
        s_hp_i = (
            float(np.clip((hp_val - hp_lo) / (hp_hi - hp_lo), 0.0, 1.0))
            if hp_val is not None
            else 0.0
        )
        s_aly_i = (
            float(np.clip((aly_val - aly_lo) / (aly_hi - aly_lo), 0.0, 1.0))
            if aly_val is not None
            else 0.0
        )
        t_comb = max(
            float(po.score),
            float(np.clip(0.55 * s_hp_i + 0.25 * s_aly_i + 0.20 * s_pulse, 0.0, 1.0)),
            0.85 * s_pulse if (mean_hp is None or mean_hp < hp_lo) else 0.0,
        )
        po.score = round(t_comb, 4)
        po.evidence_summary["c420_temporal_score"] = po.score
        if trip is not None:
            po.evidence_summary["hp_shimmer"] = round(trip[0], 4)
            po.evidence_summary["aly_shimmer"] = round(trip[1], 4)
        if t_comb >= t_prom:
            po.verdict = Verdict.SUSPICIOUS_INDICATION
            fr_item.verdict = Verdict.SUSPICIOUS_INDICATION
            fr_item.warnings.append(
                f"deepfake_physics (temporal 4:2:0): điểm {t_comb:.2f} — "
                "rung vi cấu trúc/nhịp màu liên khung trên video nén 4:2:0 "
                f"(khung {fr_item.frame_index})"
            )
            promoted_420 = True
    if promoted_420:
        report.limitations.append(
            "trên video nén 4:2:0 đã phát hiện bất thường rung vi cấu trúc ổn định "
            "đầu và/hoặc nhịp màu liên khung (temporal 4:2:0 physics)"
        )


def _clear_c420_mild_gray(report: VideoScanReport, real_t: float) -> None:
    """Phủ quyết vùng xám nhẹ của ``deepfake_ml`` khi quang-thời gian 4:2:0 sạch."""
    all_phys_real = all(
        (po.score is not None and po.score <= real_t)
        for fr_item in report.frame_results
        for po in fr_item.outcomes
        if po.spec == "deepfake_physics"
    )
    if not all_phys_real:
        return
    cleared_420 = False
    for fr_item in report.frame_results:
        unres = [
            o
            for o in fr_item.outcomes
            if o.verdict not in {Verdict.NO_INDICATION, Verdict.NOT_APPLICABLE}
        ]
        if unres and all(
            o.spec == "deepfake_ml"
            and o.verdict is Verdict.INCONCLUSIVE
            and (o.score is None or o.score < 0.70)
            for o in unres
        ):
            fr_item.verdict = Verdict.NO_INDICATION
            cleared_420 = True
    if cleared_420:
        report.limitations.append(
            "tính liên tục quang-thời gian liên khung ổn định trên video 4:2:0 "
            "phủ quyết vùng xám nhẹ của deepfake_ml"
        )


def _evaluate_c420_temporal_video(
    video_path: Path,
    report: VideoScanReport,
    cfg: ThresholdSet,
    c420_triplets: dict[int, tuple[float, float]],
) -> dict[str, Any]:
    """Đánh giá shimmer & pulse jitter liên khung cho video nén 4:2:0."""
    vs_raw = cfg.raw.get("video_scan", {})
    hp_lo, hp_hi = _vs_band(
        cfg, vs_raw, "temporal_hp_shimmer_low", "temporal_hp_shimmer_high", 1.45, 1.90
    )
    aly_lo, aly_hi = _vs_band(
        cfg, vs_raw, "temporal_aly_shimmer_low", "temporal_aly_shimmer_high", 1.62, 2.15
    )
    pulse_lo, pulse_hi = _vs_band(
        cfg,
        vs_raw,
        "temporal_pulse_jitter_low",
        "temporal_pulse_jitter_high",
        1.54,
        1.86,
    )
    t_prom = (
        float(cfg.value("video_scan", "temporal_promote_thresh"))
        if "temporal_promote_thresh" in vs_raw
        else 0.60
    )
    real_t = float(cfg.value("deepfake_physics", "real_thresh"))

    pulse_jit = _compute_video_pulse_jitter(video_path)
    hp_vals = [v[0] for v in c420_triplets.values()]
    aly_vals = [v[1] for v in c420_triplets.values()]
    mean_hp = float(np.mean(hp_vals)) if hp_vals else None
    mean_aly = float(np.mean(aly_vals)) if aly_vals else None
    s_pulse = (
        float(np.clip((pulse_jit - pulse_lo) / (pulse_hi - pulse_lo), 0.0, 1.0))
        if pulse_jit is not None
        else 0.0
    )
    meta = {
        "c420_temporal_active": True,
        "hp_shimmer_mean": round(mean_hp, 4) if mean_hp is not None else None,
        "aly_shimmer_mean": round(mean_aly, 4) if mean_aly is not None else None,
        "pulse_jitter": round(pulse_jit, 4) if pulse_jit is not None else None,
    }

    strong_hp = mean_hp is not None and mean_hp >= hp_lo + 0.12
    strong_pulse = pulse_jit is not None and pulse_jit >= pulse_lo + 0.10
    # Nếu deepfake_effort (CLIP ViT-L/14 SVD, Video AUC=1,0000) cùng chạy và xác
    # nhận toàn bộ khung sạch (<= real_thresh), phủ quyết tín hiệu pulse-only
    # đơn lẻ (nhiễu phơi sáng/đèn huỳnh quang của webcam giá rẻ khi không có
    # shimmer không gian mạnh) để tránh báo nhầm trên video thật.
    eff_scores = [
        float(o.score)
        for fr_item in report.frame_results
        for o in fr_item.outcomes
        if o.spec == "deepfake_effort"
        and o.score is not None
        and o.verdict not in {Verdict.ERROR, Verdict.NOT_APPLICABLE}
    ]
    eff_real_t = (
        float(cfg.value("deepfake_effort", "real_thresh"))
        if "deepfake_effort" in cfg.raw
        else 0.55
    )
    eff_fake_t = (
        float(cfg.value("deepfake_effort", "fake_thresh"))
        if "deepfake_effort" in cfg.raw
        else 0.78
    )
    effort_all_clean = (
        bool(eff_scores)
        and float(np.mean(eff_scores)) <= eff_real_t
        and max(eff_scores) < eff_fake_t
    )
    if strong_pulse and not strong_hp and effort_all_clean:
        strong_pulse = False
        meta["c420_pulse_vetoed_by_effort"] = True

    if strong_hp or strong_pulse:
        _promote_c420_temporal_frames(
            report,
            c420_triplets,
            mean_hp,
            mean_aly,
            s_pulse,
            (hp_lo, hp_hi),
            (aly_lo, aly_hi),
            t_prom,
        )
    elif (
        len(c420_triplets) >= 4
        and mean_hp is not None
        and mean_hp <= hp_lo - 0.12
        and pulse_jit is not None
        and pulse_jit <= pulse_lo - 0.06
    ):
        _clear_c420_mild_gray(report, real_t)
    return meta


def _build_temporal_summary(
    flicker_ratios: list[float],
    phys_scores: list[float],
    c420_temporal_meta: dict[str, Any],
) -> dict[str, Any]:
    """Tạo từ điển ``temporal_summary`` từ các dãy theo khung đã quét."""
    if len(phys_scores) >= 2:
        phys_std: float | None = round(float(np.std(phys_scores)), 4)
        phys_iqr: float | None = round(
            float(np.percentile(phys_scores, 75) - np.percentile(phys_scores, 25)),
            4,
        )
    else:
        phys_std = None
        phys_iqr = None
    return {
        "pairs": len(flicker_ratios),
        "temporal_flicker_ratio": (
            round(float(np.mean(flicker_ratios)), 4) if flicker_ratios else None
        ),
        "physics_std": phys_std,
        "physics_iqr": phys_iqr,
        **c420_temporal_meta,
    }


class VideoDeepfakeScanner:
    """Scanner deepfake trên file video — headless, cooperative cancel."""

    def __init__(self, cfg: ThresholdSet | None = None) -> None:
        self.cfg = cfg or load_thresholds()

    def scan(
        self,
        path: str | Path,
        methods: list[str] | tuple[str, ...] = DEFAULT_VIDEO_METHODS,
        max_frames: int = MAX_FRAMES_DEFAULT,
        progress_cb: ProgressCB = None,
        cancel: threading.Event | None = None,
        frame_cb: Callable[[FrameScanResult, np.ndarray], None] | None = None,
    ) -> VideoScanReport | ErrorResult:
        """Quét video; trả ``VideoScanReport`` hoặc ``ErrorResult``."""
        t0 = time.perf_counter()
        p = Path(path)
        validated = _validate_scan_request(p, methods, self.cfg)
        if isinstance(validated, ErrorResult):
            return validated
        specs, degraded = validated

        cap = cv2.VideoCapture(str(p))
        cap_adj: Any = None
        try:
            if not cap.isOpened():
                return _err(
                    ErrorCode.DECODE_FAILED,
                    f"OpenCV không mở được video: {p.name}",
                    hint="codec có thể chưa được hỗ trợ trên build này",
                )
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            if total <= 0 or width <= 0 or height <= 0:
                return _err(
                    ErrorCode.DECODE_FAILED,
                    "metadata video không đọc được "
                    f"({total}/{width}/{height}): {p.name}",
                )
            fps = max(0.0, fps)
            report = self._init_report(p, specs, degraded, width, height, fps, total)
            method_instances = [(spec, load_method(spec)) for spec in specs]
            indices = _frame_indices(total, max_frames)
            min_side = self.cfg.limit("min_side", limits.MIN_SIDE)
            min_sharpness, sharp_retries = self._sharpness_cfg()

            real_physics_active = (
                "deepfake_physics" in specs
                and type(dict(method_instances).get("deepfake_physics")).__name__
                == "DeepfakePhysics"
            )
            state = self._run_scan_loop(
                p,
                cap,
                total,
                fps,
                min_side,
                min_sharpness,
                sharp_retries,
                indices,
                method_instances,
                real_physics_active,
                report,
                progress_cb,
                cancel,
                frame_cb,
            )
            cap_adj = state.pop("cap_adj")
            c420_meta: dict[str, Any] = {}
            if state["any_c420"] and real_physics_active and not state["was_cancelled"]:
                c420_meta = _evaluate_c420_temporal_video(
                    p, report, self.cfg, state["c420_triplets"]
                )
            self._finalize_report(report, p, t0, len(indices), state, c420_meta)
            if progress_cb is not None and not report.cancelled:
                progress_cb(1.0, "done")
            return report
        finally:
            if cap_adj is not None:
                cap_adj.release()
            cap.release()

    # ---------------------------------------------------------------- helpers

    def _init_report(
        self,
        p: Path,
        specs: list[str],
        degraded: list[str],
        width: int,
        height: int,
        fps: float,
        total: int,
    ) -> VideoScanReport:
        report = VideoScanReport(
            report_id="",
            video_name=p.name,
            video_bytes=p.stat().st_size,
            width=width,
            height=height,
            fps=fps,
            total_frames=total,
            duration_s=(total / fps if fps > 0 else 0.0),
            sampled_frames=0,
            methods=list(specs),
            thresholds_hash=self.cfg.snapshot_hash(),
        )
        for entry in degraded:
            report.limitations.append(
                f"bỏ method chưa sẵn sàng — {entry}; cài model theo "
                "docs/third-party-models.md để bật lại"
            )
        report.limitations.append(
            "khung lấy mẫu chia đều thời lượng — không phải mọi khung đều được quét"
        )
        if fps <= 0.0:
            report.limitations.append(
                "FPS đọc bằng 0 — timestamp hiển thị theo số khung, không theo giây"
            )
        return report

    def _sharpness_cfg(self) -> tuple[float, int]:
        try:
            return (
                float(self.cfg.value("video_scan", "min_sharpness")),
                int(self.cfg.value("video_scan", "sharpness_retries")),
            )
        except KeyError:
            return 35.0, 4

    def _detect_faces_safe(
        self, frame: np.ndarray, report: VideoScanReport, yunet_limited: bool
    ) -> tuple[list[tuple[int, int, int, int]], bool]:
        try:
            faces = detect_faces_details(
                frame, detect_max_side=self._detect_max_side(), max_faces=4
            )
            return [box for box, _conf, _pts in faces], yunet_limited
        except Exception:  # noqa: BLE001 - thiếu YuNet: quét vẫn chạy
            if not yunet_limited:
                report.limitations.append(
                    "YuNet không khả dụng — không đếm được số mặt trên từng khung"
                )
            return [], True

    def _capture_c420_triplet(
        self,
        p: Path,
        cap_adj: Any,
        adj_buf: dict[int, np.ndarray],
        adj_cur: int,
        picked_index: int,
        total: int,
        frame_pos: int,
        c420_triplets: dict[int, tuple[float, float]],
    ) -> tuple[Any, int]:
        if not 1 <= picked_index < total - 1:
            return cap_adj, adj_cur
        if cap_adj is None:
            cap_adj = cv2.VideoCapture(str(p))
        if not cap_adj.isOpened():
            return cap_adj, adj_cur
        adj_cur, f_m1, f_0, f_p1 = _advance_triplet_capture(
            cap_adj, adj_buf, adj_cur, picked_index
        )
        if f_m1 is not None and f_0 is not None and f_p1 is not None:
            trip = _triplet_shimmer_420(
                f_m1,
                f_0,
                f_p1,
                detect_max_side=self._detect_max_side(),
            )
            if trip is not None:
                c420_triplets[frame_pos] = trip
        return cap_adj, adj_cur

    def _process_sampled_frame(
        self,
        frame: np.ndarray,
        picked_index: int,
        p: Path,
        fps: float,
        method_instances: list[tuple[str, Any]],
        cancel: threading.Event | None,
        report: VideoScanReport,
        state: dict[str, Any],
    ) -> tuple[FrameScanResult | None, Any | None, bool, bool]:
        """Phân tích một khung hợp lệ; trả ``(fr, phys_o, saw_cancel, aborted)``."""
        fh, fw = frame.shape[:2]
        doc = _frame_document(frame, picked_index, p.name)
        face_boxes, state["yunet_limited"] = self._detect_faces_safe(
            frame, report, state["yunet_limited"]
        )
        if face_boxes:
            state["frames_with_face"] += 1

        outcomes, warnings, frame_verdict, dem, clr, saw_c, aborted = (
            _evaluate_frame_methods(
                doc,
                picked_index,
                self._ts(picked_index, fps),
                method_instances,
                self.cfg,
                cancel,
            )
        )
        if aborted:
            return None, None, True, True
        state["demoted_any"] = state["demoted_any"] or dem
        state["cleared_any"] = state["cleared_any"] or clr

        phys_o = next((o for o in outcomes if o.spec == "deepfake_physics"), None)
        if phys_o is not None and phys_o.score is not None:
            state["phys_scores"].append(float(phys_o.score))

        state["prev_hp_y"], state["prev_box"] = _track_interframe_flicker(
            frame,
            face_boxes,
            state["prev_hp_y"],
            state["prev_box"],
            state["flicker_ratios"],
        )
        fr = FrameScanResult(
            frame_index=picked_index,
            timestamp_s=self._ts_value(picked_index, fps),
            frame_sha256=doc.sha256,
            width=fw,
            height=fh,
            face_count=len(face_boxes),
            face_boxes=face_boxes,
            outcomes=outcomes,
            warnings=warnings,
            verdict=frame_verdict,
            sharpness=state["cur_sharpness"],
        )
        return fr, phys_o, saw_c, False

    def _run_scan_loop(
        self,
        p: Path,
        cap: Any,
        total: int,
        fps: float,
        min_side: int,
        min_sharpness: float,
        sharp_retries: int,
        indices: list[int],
        method_instances: list[tuple[str, Any]],
        real_physics_active: bool,
        report: VideoScanReport,
        progress_cb: ProgressCB,
        cancel: threading.Event | None,
        frame_cb: Callable[[FrameScanResult, np.ndarray], None] | None,
    ) -> dict[str, Any]:
        cur = adj_cur = 0
        cap_adj: Any = None
        adj_buf: dict[int, np.ndarray] = {}
        state: dict[str, Any] = {
            "frames_with_face": 0,
            "was_cancelled": False,
            "yunet_limited": False,
            "demoted_any": False,
            "cleared_any": False,
            "any_c420": False,
            "prev_hp_y": None,
            "prev_box": None,
            "flicker_ratios": [],
            "phys_scores": [],
            "c420_triplets": {},
            "cur_sharpness": 0.0,
        }

        for i, target in enumerate(indices):
            if cancelled(cancel):
                state["was_cancelled"] = True
                break
            next_target = indices[i + 1] if i + 1 < len(indices) else total
            ok, cur, frame, sharpness, picked_index = _read_sharp_target_frame(
                cap, cur, target, next_target, min_sharpness, sharp_retries, report
            )
            if not ok or frame is None:
                break
            if progress_cb is not None:
                stage = f"khung {i + 1}/{len(indices)} ({self._ts(picked_index, fps)}s)"
                progress_cb(
                    _PROGRESS_BASE + _PROGRESS_SPAN * (i + 1) / len(indices), stage
                )

            fh, fw = frame.shape[:2]
            if min(fw, fh) < min_side:
                report.limitations.append(
                    f"khung {picked_index} cạnh {min(fw, fh)}px < "
                    f"min_side={min_side}px — bỏ qua"
                )
                continue

            state["cur_sharpness"] = sharpness
            fr, phys_o, saw_c, aborted = self._process_sampled_frame(
                frame,
                picked_index,
                p,
                fps,
                method_instances,
                cancel,
                report,
                state,
            )
            if saw_c:
                state["was_cancelled"] = True
            if aborted or fr is None:
                break

            report.frame_results.append(fr)
            report.sampled_frames = len(report.frame_results)
            if (
                real_physics_active
                and phys_o is not None
                and bool(phys_o.evidence_summary.get("chroma_420_detected"))
            ):
                state["any_c420"] = True
                cap_adj, adj_cur = self._capture_c420_triplet(
                    p,
                    cap_adj,
                    adj_buf,
                    adj_cur,
                    picked_index,
                    total,
                    len(report.frame_results) - 1,
                    state["c420_triplets"],
                )
            if frame_cb is not None:
                frame_cb(fr, frame)

        state["cap_adj"] = cap_adj
        return state

    def _finalize_report(
        self,
        report: VideoScanReport,
        p: Path,
        t0: float,
        target_count: int,
        state: dict[str, Any],
        c420_meta: dict[str, Any],
    ) -> None:
        if state["was_cancelled"]:
            report.cancelled = True
            report.limitations.append(
                f"quét bị huỷ sau {report.sampled_frames}/{target_count} khung"
            )
        if state["demoted_any"]:
            report.limitations.append(
                "cảnh báo đơn lẻ của classifier (deepfake_ml/deepfake_screen) chưa "
                "được deepfake_physics xác nhận trên một số khung — hạ inconclusive"
            )
        if state["cleared_any"]:
            report.limitations.append(
                "vật lý cảm biến nguyên bản (CFA/chroma lattice intact, score≤0.10) "
                "phủ quyết nhiễu vùng xám ngoài phân phối của deepfake_ml"
            )
        report.temporal_summary = _build_temporal_summary(
            state["flicker_ratios"], state["phys_scores"], c420_meta
        )
        sampled = max(len(report.frame_results), 1)
        report.face_coverage = state["frames_with_face"] / sampled
        report.overall_screening = self._aggregate(report)
        digest = hashlib.sha256(p.name.encode()).hexdigest()[:12]
        report.report_id = f"video-{digest}-{int(time.time())}"
        report.created_at = datetime.now(UTC).isoformat(timespec="seconds")
        report.wall_ms = int((time.perf_counter() - t0) * 1000)

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _ts_value(index: int, fps: float) -> float:
        return index / fps if fps > 0 else float(index)

    @classmethod
    def _ts(cls, index: int, fps: float) -> str:
        return f"{cls._ts_value(index, fps):.1f}".replace(".", ",")

    def _aggregate(self, report: VideoScanReport) -> Verdict:
        """Verdict tổng thận trọng k-of-N (ADR-016) — xét toàn bộ khung đã quét."""
        frames = report.frame_results
        if not frames:
            return Verdict.INCONCLUSIVE
        susp_indices = [
            fr.frame_index
            for fr in frames
            if fr.verdict is Verdict.SUSPICIOUS_INDICATION
        ]
        report.suspicious_frame_indices = susp_indices
        try:
            min_susp = max(1, int(self.cfg.value("video_scan", "min_suspicious_frames")))
        except KeyError:
            min_susp = 2
        try:
            min_n = max(1, int(self.cfg.value("video_scan", "min_frames_for_k_of_n")))
        except KeyError:
            min_n = 6
        required_k = min_susp if len(frames) >= min_n else 1
        if len(susp_indices) >= required_k:
            return Verdict.SUSPICIOUS_INDICATION
        if susp_indices:
            report.limitations.append(
                f"chỉ có {len(susp_indices)}/{len(frames)} khung vượt ngưỡng "
                f"(cần tối thiểu {required_k} khung theo k-of-N ADR-016) — giữ kết luận ở mức chưa đủ cơ sở"
            )
            return Verdict.INCONCLUSIVE
        all_na = report.face_coverage == 0.0 and all(
            fr.outcomes
            and all(o.verdict is Verdict.NOT_APPLICABLE for o in fr.outcomes)
            for fr in frames
        )
        if all_na:
            report.limitations.append(
                "không có mặt nào trên các khung lấy mẫu — bộ dò vùng mặt không áp dụng"
            )
            return Verdict.NOT_APPLICABLE
        any_inconclusive = any(fr.verdict is Verdict.INCONCLUSIVE for fr in frames)
        if any_inconclusive or report.cancelled:
            return Verdict.INCONCLUSIVE
        return Verdict.NO_INDICATION

    def _detect_max_side(self) -> int:
        """Cap cạnh cho YuNet — đọc deepfake_ml.detect_max_side nếu có."""
        try:
            return int(self.cfg.value("deepfake_ml", "detect_max_side"))
        except KeyError:
            return 1280


class FrameAnalyzer:
    """Chấm một khung BGR đơn lẻ bằng cùng pipeline bộ dò của video — Qt-free.

    Dùng cho ảnh chụp màn hình cuộc họp, khung camera hoặc ảnh tĩnh. Instance giữ
    method đã nạp và tái dùng qua nhiều khung; không ghi đĩa, không phụ thuộc Qt.
    """

    def __init__(
        self,
        methods: list[str] | tuple[str, ...] | None = None,
        cfg: ThresholdSet | None = None,
    ) -> None:
        self.cfg = cfg or load_thresholds()
        validated = _validate_specs(methods)
        if isinstance(validated, ErrorResult):
            # Lỗi cấu hình method/model, không phải kiểu dữ liệu đầu vào.
            raise RuntimeError(validated.message)  # noqa: TRY004
        self.methods, self.degraded = validated
        self._instances: list[tuple[str, Any]] = [
            (spec, load_method(spec)) for spec in self.methods
        ]

    def analyze(
        self,
        frame: np.ndarray,
        *,
        frame_index: int = 0,
        timestamp_s: float = 0.0,
        source_name: str = "frame",
        cancel: threading.Event | None = None,
    ) -> FrameScanResult:
        """Phân tích một khung; trả ``FrameScanResult`` hoặc raise ``ValueError``."""
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.size == 0
        ):
            raise ValueError("khung không hợp lệ — cần ndarray BGR HxWx3")

        doc = _frame_document(frame, frame_index, source_name)
        warnings: list[str] = []
        try:
            faces = detect_faces_details(
                frame,
                detect_max_side=self._detect_max_side(),
                max_faces=4,
                upscale_retry=True,
            )
            face_boxes = [box for box, _conf, _pts in faces]
        except Exception:  # noqa: BLE001 - thiếu YuNet: vẫn chấm bằng method khác
            face_boxes = []
            warnings.append("YuNet không khả dụng — không đếm được mặt trên khung")
        if not face_boxes and not warnings:
            # Gợi ý hành động thay vì im lặng "0 mặt" — người dùng họp trực
            # tuyến thường gặp khi ô video quá nhỏ hoặc chọn nhầm cửa sổ.
            warnings.append(
                "không thấy mặt nào trên khung — ghim/phóng to ô video hoặc "
                "kiểm tra đúng cửa sổ/nguồn cuộc họp"
            )

        outcomes, method_warnings, verdict, _d, _c, _cancelled, _aborted = (
            _evaluate_frame_methods(
                doc,
                frame_index,
                self._ts(timestamp_s),
                self._instances,
                self.cfg,
                cancel,
            )
        )
        if not face_boxes and all(
            o.verdict in {Verdict.NOT_APPLICABLE, Verdict.ERROR} for o in outcomes
        ):
            verdict = Verdict.NOT_APPLICABLE
        h, w = frame.shape[:2]
        return FrameScanResult(
            frame_index=frame_index,
            timestamp_s=timestamp_s,
            frame_sha256=doc.sha256,
            width=w,
            height=h,
            face_count=len(face_boxes),
            face_boxes=face_boxes,
            outcomes=outcomes,
            warnings=warnings + method_warnings,
            verdict=verdict,
            sharpness=_frame_sharpness(frame),
        )

    def _detect_max_side(self) -> int:
        try:
            return int(self.cfg.value("deepfake_ml", "detect_max_side"))
        except KeyError:
            return 1280

    @staticmethod
    def _ts(timestamp_s: float) -> str:
        return f"{timestamp_s:.1f}".replace(".", ",")


def video_scan_report_to_dict(report: VideoScanReport) -> dict[str, Any]:
    """Alias serialize cho CLI/GUI — cùng payload với ``report.to_dict``."""
    return report.to_dict()
