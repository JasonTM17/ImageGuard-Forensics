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
from imageguard.forensics.ml.face_detect import detect_faces_details
from imageguard.forensics.registry import METHOD_SPECS, load_method

DEFAULT_VIDEO_METHODS: tuple[str, ...] = (
    "deepfake",
    "deepfake_ml",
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
    created_at: str = ""
    tool_version: str = __version__
    thresholds_hash: str = ""
    wall_ms: int = 0

    def per_method_summary(self) -> dict[str, dict[str, Any]]:
        """Thống kê nhanh từng method trên các khung đã quét."""
        summary: dict[str, dict[str, Any]] = {}
        for spec in self.methods:
            scores = [
                o.score for fr in self.frame_results for o in fr.outcomes
                if o.spec == spec and o.score is not None
            ]
            verdicts = [
                o.verdict for fr in self.frame_results for o in fr.outcomes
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
                "errors": sum(
                    1 for v in verdicts if v is Verdict.ERROR
                ),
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
            "suspicious_ratio": round(
                n_susp / self.sampled_frames, 4
            ) if self.sampled_frames else 0.0,
            "suspicious_timestamps_s": [
                round(
                    fr.timestamp_s, 3
                ) for fr in self.frame_results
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
            "frame_results": [fr.to_dict() for fr in self.frame_results],
        }


def _err(code: ErrorCode, message: str, **detail: object) -> ErrorResult:
    return ErrorResult(code=code, message=message, detail=detail)


_ONNX_AVAILABILITY = {
    "deepfake_ml": "imageguard.forensics.ml.deepfake_genconvit",
    "deepfake_screen": "imageguard.forensics.ml.deepfake_screen_coc",
}


def _spec_availability(spec: str) -> tuple[bool, str]:
    """``(available, reason)`` — method ONNX thiếu/hỏng model thì bỏ khỏi quét.

    ``deepfake_ml`` / ``deepfake_screen`` cần file ONNX pin sha256; thiếu thì
    auto-degrade thay vì ERROR trên mọi khung. Method khác luôn available.
    """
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
            k: res.evidence[k] for k in (
                "cue_unavailable", "fake_prob", "ensemble_score", "reason",
                "flags", "spectral_peaks",
            ) if k in res.evidence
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
        """Quét video; trả ``VideoScanReport`` hoặc ``ErrorResult``.

        Không raise với input xấu (đúng ranh giới engine); cancel là cooperative
        — trả report một phần với ``cancelled=True``. ``frame_cb`` nhận
        ``(FrameScanResult, bgr)`` ngay sau khi phân tích xong một khung —
        dùng cho preview + bảng cảnh báo trực tiếp của GUI.
        """
        t0 = time.perf_counter()
        p = Path(path)

        # --- Validate đầu vào như safe_open: tồn tại → size → mở được ---
        if not p.is_file():
            return _err(ErrorCode.PATH_INVALID, f"Không phải file tồn tại: {p.name}")
        max_bytes = self.cfg.limit("max_file_bytes", limits.MAX_FILE_BYTES)
        if p.stat().st_size > max_bytes:
            return _err(
                ErrorCode.FILE_TOO_LARGE,
                f"Video vượt giới hạn {max_bytes} bytes: {p.name}",
                limit=max_bytes,
            )

        chosen = DEFAULT_VIDEO_METHODS if methods is None else methods
        specs = [s for s in chosen if s]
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
            specs = [s for s in specs if s not in {
                d.split(":", 1)[0] for d in degraded
            }]
        if not specs:
            return _err(
                ErrorCode.UNSUPPORTED_FORMAT,
                "mọi method chọn đều cần model chưa cài — "
                "chạy scripts/download_models.py rồi quét lại",
                skipped=degraded,
            )

        cap = cv2.VideoCapture(str(p))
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
                    f"metadata video không đọc được (frames/w/h = {total}/{width}/{height}): {p.name}",
                )
            fps = max(0.0, fps)  # giữ 0; timestamp fallback theo index
            duration = total / fps if fps > 0 else 0.0

            report = VideoScanReport(
                report_id="",  # điền cuối hàm
                video_name=p.name,
                video_bytes=p.stat().st_size,
                width=width,
                height=height,
                fps=fps,
                total_frames=total,
                duration_s=duration,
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

            method_instances = [(spec, load_method(spec)) for spec in specs]
            indices = _frame_indices(total, max_frames)
            min_side = self.cfg.limit("min_side", limits.MIN_SIDE)
            try:
                min_sharpness = float(self.cfg.value("video_scan", "min_sharpness"))
                sharp_retries = int(self.cfg.value("video_scan", "sharpness_retries"))
            except KeyError:
                min_sharpness, sharp_retries = 35.0, 4
            cur = 0
            frames_with_face = 0
            was_cancelled = False
            yunet_limited = False

            for i, target in enumerate(indices):
                if cancelled(cancel):
                    was_cancelled = True
                    break
                # grab tuần tự tới TRƯỚC khung đích (seek theo codec không tin
                # được); read() consume chính khung đích (grab+retrieve) và
                # tự tăng con trỏ — KHÔNG tăng thêm lần nữa (lệch khung).
                # grab lỗi giữa chừng = decoder gãy → dừng quét sớm.
                reached = True
                while cur < target:
                    if not cap.grab():
                        reached = False
                        break
                    cur += 1
                ok, frame = (False, None)
                if reached:
                    ok, frame = cap.read()
                    cur += 1
                if not ok or frame is None or frame.size == 0:
                    report.limitations.append(
                        f"không đọc/decode được khung mục tiêu {target} — dừng quét sớm"
                    )
                    break

                # Sharpness-aware sampling: khung mờ làm detector chấm sai cả
                # hai phía — đọc thêm tối đa `sharp_retries` khung kế và chọn
                # khung nét nhất; vẫn mờ thì ghi limitation để đọc điểm đúng.
                sharpness = _frame_sharpness(frame)
                if min_sharpness > 0.0 and sharpness < min_sharpness and sharp_retries > 0:
                    best_s, best_f = sharpness, frame
                    for _ in range(sharp_retries):
                        ok2, cand = cap.read()
                        if not ok2 or cand is None or not isinstance(cand, np.ndarray):
                            break
                        cur += 1
                        s2 = _frame_sharpness(cand)
                        if s2 > best_s:
                            best_s, best_f = s2, cand
                        if best_s >= min_sharpness:
                            break
                    sharpness, frame = best_s, best_f
                    if sharpness < min_sharpness:
                        report.limitations.append(
                            f"khung ~{target} còn mờ (sharpness={sharpness:.0f} "
                            f"< {min_sharpness:.0f}) — điểm khung này kém tin cậy"
                        )

                if progress_cb is not None:
                    stage = (
                        f"khung {i + 1}/{len(indices)} "
                        f"({self._ts(target, fps)}s)"
                    )
                    progress_cb(
                        _PROGRESS_BASE + _PROGRESS_SPAN * (i + 1) / len(indices),
                        stage,
                    )

                fh, fw = frame.shape[:2]
                if min(fw, fh) < min_side:
                    report.limitations.append(
                        f"khung {target} cạnh {min(fw, fh)}px < min_side={min_side}px — bỏ qua"
                    )
                    continue

                doc = _frame_document(frame, target, p.name)
                try:
                    faces = detect_faces_details(
                        frame,
                        detect_max_side=self._detect_max_side(),
                        max_faces=4,
                    )
                except Exception:  # noqa: BLE001 - thiếu/thèque hỏng YuNet: quét vẫn chạy, mất thống kê phủ sóng mặt
                    faces = []
                    if not yunet_limited:
                        yunet_limited = True
                        report.limitations.append(
                            "YuNet không khả dụng — không đếm được số mặt trên từng khung"
                        )
                face_boxes = [box for box, _conf, _pts in faces]
                if faces:
                    frames_with_face += 1

                outcomes: list[MethodOutcome] = []
                warnings: list[str] = []
                frame_verdict = Verdict.NO_INDICATION
                for spec, method in method_instances:
                    if cancelled(cancel):
                        was_cancelled = True
                        break
                    try:
                        res = method.analyze(doc, self.cfg, cancel)
                    except Exception as exc:  # noqa: BLE001 - method isolation: lỗi một method không huỷ cả khung
                        outcome = _outcome_from_exception(spec, exc)
                        outcomes.append(outcome)
                        frame_verdict = Verdict.INCONCLUSIVE
                        continue
                    outcome = _outcome_from_result(spec, res)
                    outcomes.append(outcome)
                    if res.verdict is Verdict.SUSPICIOUS_INDICATION:
                        score_txt = (
                            f"điểm {res.score:.2f}" if res.score is not None else "không điểm"
                        )
                        warnings.append(
                            f"{spec}: {score_txt} — dấu hiệu nghi vấn trên khung "
                            f"{target} ({self._ts(target, fps)}s)"
                        )
                        frame_verdict = Verdict.SUSPICIOUS_INDICATION
                    elif res.verdict is Verdict.INCONCLUSIVE or res.verdict is Verdict.ERROR and frame_verdict is not Verdict.SUSPICIOUS_INDICATION:
                        frame_verdict = Verdict.INCONCLUSIVE
                if cancelled(cancel) and not outcomes:
                    was_cancelled = True
                    break

                fr = FrameScanResult(
                    frame_index=target,
                    timestamp_s=self._ts_value(target, fps),
                    frame_sha256=doc.sha256,
                    width=fw,
                    height=fh,
                    face_count=len(face_boxes),
                    face_boxes=face_boxes,
                    outcomes=outcomes,
                    warnings=warnings,
                    verdict=frame_verdict,
                    sharpness=sharpness,
                )
                report.frame_results.append(fr)
                report.sampled_frames = len(report.frame_results)
                if frame_cb is not None:
                    frame_cb(fr, frame)

            if was_cancelled:
                report.cancelled = True
                report.limitations.append(
                    f"quét bị huỷ sau {report.sampled_frames}/{len(indices)} khung"
                )

            sampled = max(len(report.frame_results), 1)
            report.face_coverage = frames_with_face / sampled
            report.overall_screening = self._aggregate(report)
            report.report_id = f"video-{hashlib.sha256(p.name.encode()).hexdigest()[:12]}-{int(time.time())}"
            report.created_at = datetime.now(UTC).isoformat(timespec="seconds")
            report.wall_ms = int((time.perf_counter() - t0) * 1000)
            if progress_cb is not None and not report.cancelled:
                progress_cb(1.0, "done")
            return report
        finally:
            cap.release()

    # ---------------------------------------------------------------- helpers

    @staticmethod
    def _ts_value(index: int, fps: float) -> float:
        return index / fps if fps > 0 else float(index)

    @classmethod
    def _ts(cls, index: int, fps: float) -> str:
        return f"{cls._ts_value(index, fps):.1f}".replace(".", ",")

    def _aggregate(self, report: VideoScanReport) -> Verdict:
        """Verdict tổng thận trọng — xét toàn bộ khung đã quét."""
        frames = report.frame_results
        if not frames:
            return Verdict.INCONCLUSIVE
        any_susp = any(fr.verdict is Verdict.SUSPICIOUS_INDICATION for fr in frames)
        if any_susp:
            report.suspicious_frame_indices = [
                fr.frame_index for fr in frames
                if fr.verdict is Verdict.SUSPICIOUS_INDICATION
            ]
            return Verdict.SUSPICIOUS_INDICATION
        all_na = report.face_coverage == 0.0 and all(
            fr.outcomes and all(
                o.verdict is Verdict.NOT_APPLICABLE for o in fr.outcomes
            )
            for fr in frames
        )
        if all_na:
            report.limitations.append(
                "không có mặt nào trên các khung lấy mẫu — bộ dò vùng mặt không áp dụng"
            )
            return Verdict.NOT_APPLICABLE
        any_inconclusive = any(
            fr.verdict is Verdict.INCONCLUSIVE for fr in frames
        )
        if any_inconclusive or report.cancelled:
            return Verdict.INCONCLUSIVE
        return Verdict.NO_INDICATION

    def _detect_max_side(self) -> int:
        """Cap cạnh cho YuNet — đọc deepfake_ml.detect_max_side nếu có."""
        try:
            return int(self.cfg.value("deepfake_ml", "detect_max_side"))
        except KeyError:
            return 1280



def video_scan_report_to_dict(report: VideoScanReport) -> dict[str, Any]:
    """Alias serialize cho CLI/GUI — cùng payload với ``report.to_dict``."""
    return report.to_dict()
