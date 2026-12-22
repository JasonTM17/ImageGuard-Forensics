"""LiveDemoStudioDialog — phòng trình diễn Camera USB & đối chứng Deepfake khép kín."""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import secrets
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import (
    QEvent,
    QObject,
    QRunnable,
    QSignalBlocker,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QImage, QKeySequence, QPixmap, QShortcut, QShowEvent
from PySide6.QtWidgets import (
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from imageguard.core.errors import ErrorResult
from imageguard.core.io import _capture_layout
from imageguard.core.models import AlgorithmResult, ForensicReport
from imageguard.core.paths import data_root
from imageguard.evaluation.face_mesh import (
    FaceBox,
    FaceViewDirection,
    can_seed_foreground,
    matches_foreground_box,
)
from imageguard.evaluation.face_swap_demo import (
    PreparedSourceFace,
    list_demo_source_faces,
    prepare_source_face,
    render_before_after_comparison_plate,
    synthesize_face_swap_file,
    synthesize_face_swap_prepared,
)
from imageguard.evaluation.live_hands import (
    HandMask,
    LiveHands,
    hand_overlaps_face,
    preserve_hand,
    track_cached_hand,
)
from imageguard.evaluation.live_metric_pose import (
    LiveMetricPose,
    matched_pose,
    metric_pose_enabled,
)
from imageguard.evaluation.live_swap_process import (
    LiveModelProcessError,
    LiveSwapProcess,
    acquire_shared_live_process,
    live_process_priority,
    release_shared_live_process,
    replace_shared_live_process,
)
from imageguard.evaluation.live_tamper_demo import synthesize_live_copymove_file
from imageguard.evaluation.vcam_self_check import (
    VcamCheckCancelled,
    _vcam_aggregate_results,
    _vcam_check_frame_count,
    _vcam_effort_thresholds,
    _vcam_verdict_str,
    run_vcam_self_check_process,
)
from imageguard.evaluation.virtual_camera import (
    LatestVirtualCameraPublisher,
    VirtualCameraError,
    capture_obs_readback,
    capture_obs_readback_frames,
)
from imageguard.forensics.localize.heatmap import overlay_mask, render_heatmap
from imageguard.forensics.ml.multi_camera_forensics import (
    IDENTITY_STATUS_VI,
    format_suspect_camera_vi,
)
from imageguard.ingest.camera import (
    _is_valid_bgr_frame,
    _open_capture,
    _read_frame_from_device,
    capture_dual_device_frames,
    has_camera_signal,
    probe_camera_details,
)
from imageguard.services.analysis_service import AnalysisRequest, AnalysisService
from imageguard.ui import strings
from imageguard.ui.a11y import apply_a11y
from imageguard.ui.curtain import curtain_composite
from imageguard.ui.error_redaction import (
    redact_paths_in_message,
    sanitize_exception_text,
)
from imageguard.ui.method_presets import CAMERA_AI_METHODS, DEMO_COPYMOVE_METHODS
from imageguard.ui.results_folder import open_results_directory
from imageguard.ui.widgets.camera_dialog import analyze_camera_frame_ipkit
from imageguard.ui.widgets.camera_utils import (
    draw_live_hud,
    format_camera_label,
    load_live_pipeline_preference,
    load_preferred_camera,
    load_swap_eyes_preference,
    resolve_camera_index,
    save_live_pipeline_preference,
    save_preferred_camera,
    save_swap_eyes_preference,
)
from imageguard.ui.widgets.camera_utils import (
    studio_camera_names as friendly_camera_names,
)
from imageguard.ui.widgets.fitted_image import FittedImage
from imageguard.ui.widgets.image_canvas import ndarray_to_qimage, ndarray_to_qpixmap

_DEMO_COMPARE_METHODS = [
    "deepfake_physics",
    "deepfake",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_effort",
    "deepfake_ensemble",
]

_DEMO_SCREEN_METHODS = [
    "freq",
    "deepfake_physics",
    "deepfake",
    "deepfake_ml",
    "deepfake_screen",
    "deepfake_effort",
    "deepfake_ensemble",
]
_DEMO_COPYMOVE_METHODS = ["keypoint", "block", "ela"]
_CAMERA_RELEASE_WAIT_S = 1.5
_BLACK_WARMUP_FRAMES = 10
_BLACK_LOSS_FRAMES = 4
_LIVE_MESH_WAIT_S = 0.024
# Khi detector publish chậm, chấp nhận mesh exact tối đa ~0.18s tuổi để render
# đúng 3D thay vì warp stale; vẫn fail-closed theo tuổi/seq.
_LIVE_MESH_MAX_AGE_S = 0.180
_LIVE_SYNC_MAX_MS = 22.0
_LIVE_SYNC_MAX_CAPTURE_S = 0.038
# Chờ mesh exact ngay trong tick (cap cố định) và trì hoãn render stale có
# kiểm soát khi detector đang xử lý gần xong (không vượt ngân sách trễ này).
_LIVE_MESH_WAIT_CAP_S = 0.038
_LIVE_EXACT_WAIT_BUDGET_S = 0.220
_LIVE_EXACT_WAIT_MAX_REMAINING_S = 0.120
# W6 (18/12/2026): dưới tải CPU cao detector có thể trễ vài khung; trước đây
# model worker bỏ qua inference khi trễ >1 khung nên texture đứng yên, rơi vào
# chuỗi held stale_profile và không bao giờ thoát. Chấp nhận trễ tới 5 khung
# (cùng ngưỡng renderer còn hiệu chỉnh pose), tránh raw-flash/state none khi tải cao.
_LIVE_MAX_DET_LAG_FRAMES = 5
# Chỉ re-seed foreground sau chuỗi khung KHÔNG có mặt nào (rời khung/che camera);
# khi vẫn thấy mặt lạ nhưng không khớp foreground cũ thì giữ nguyên để không đổi
# mục tiêu swap sang người/vật khác trong khung.
_LIVE_FOREGROUND_LOST_FRAMES = 12
_LIVE_MESH_ERROR_LIMIT = 5
_LIVE_FROZEN_HOLD_MAX_S = 0.25
_VCAM_SMOOTH_HOLD_MAX_S = 1.5
_TRACKING_DELAY = "Đang cập nhật khuôn mặt theo khung hình mới…"
_TRACKING_TURN = "Tạm dừng ghép. Hãy quay mặt về phía camera."
_TRACKING_ALIGN = "Đang căn mặt theo camera…"
_TRACKING_POSE = "Đang căn lại mặt theo góc quay mới…"
_TRACKING_MESH = "Đang căn khuôn mặt 3D…"
_TRACKING_LENSES = "Tạm dừng ghép. Hãy để camera thấy rõ khuôn mặt."
_TRACKING_EXTREME = "Tạm dừng ghép khi quay nghiêng quá xa."
_TRACKING_VISIBILITY = "Hãy nhìn thẳng hơn và giữ mặt đủ sáng để gắn mặt ổn định."
_TRACKING_ACTIONS = frozenset({
    _TRACKING_TURN, _TRACKING_LENSES, _TRACKING_EXTREME, _TRACKING_VISIBILITY,
})
_TRACKING_MESSAGES = frozenset({
    _TRACKING_DELAY, _TRACKING_ALIGN, _TRACKING_POSE, _TRACKING_MESH,
    *_TRACKING_ACTIONS,
})
_TRACKING_NOTICE_S = 0.75
_LIVE_WORKER_IDLE_S = 1.0

_COPYMOVE_SHORT = (
    ("copy_move_keypoint", "Copy-Move SIFT (cặp)"),
    ("copy_move_block", "Copy-Move Block-DCT"),
    ("ela", "ELA (Nén lại JPEG)"),
)
_SCREEN_SHORT = (
    ("deepfake_screen_coc", "CoC Xception (Màn hình)"),
    ("deepfake_physics", "Physics CFA/SRM & FFT"),
    ("deepfake_ml", "GenConViT-ED (ML)"),
    ("deepfake_effort", "Effort CLIP ViT-L/14"),
    ("frequency_analysis", "Phân tích 2D FFT"),
    ("deepfake_cues", "DeepfakeCues (6 trụ cột)"),
    ("deepfake_ensemble", "Ensemble hợp nhất"),
)


def _texture_origin(meta: dict[str, Any]) -> float | None:
    """Use the timestamp of the camera frame that entered the generator."""
    finished = meta.get("inference_finished_at")
    captured = meta.get("source_captured_at")
    if (
        isinstance(captured, (int, float)) and math.isfinite(captured) and captured > 0.0
        and (not isinstance(finished, (int, float)) or captured <= finished)
    ):
        return captured
    # Older packets without an acquisition timestamp only provide a lower bound.
    return finished if isinstance(finished, (int, float)) and math.isfinite(finished) else None


def _refresh_texture_age(decision: dict[str, Any], now: float) -> None:
    """A queued preview owns its clock even after the next crop is installed."""
    origin = decision.get("texture_origin")
    if isinstance(origin, (int, float)):
        decision["texture_age_ms"] = round((now - origin) * 1000.0, 1)


def _complete_live_3d_crop(meta: dict[str, Any]) -> bool:
    """Reject incomplete source or generated geometry before replacing the live patch."""
    from imageguard.evaluation.tracker_compositor import LIVE_MOTION_SIZE

    if metric_pose_enabled() and meta.get("alignment_method") != "3d_metric":
        return False
    crop = meta.get("face_crop")
    mesh = meta.get("mesh_landmarks")
    if (
        not isinstance(crop, np.ndarray) or crop.ndim != 3 or not crop.size
        or crop.shape[0] != crop.shape[1] or crop.shape[2] != 3
        or not isinstance(mesh, np.ndarray) or mesh.shape not in ((468, 2), (478, 2))
    ):
        return False
    view = meta.get("mesh_view")
    if view is None or np.shape(view) != (3,) or not np.isfinite(view).all():
        return False
    for name, shape in (
        ("mesh_depth", (len(mesh),)), ("generated_mesh", mesh.shape),
        ("crop_mat", (2, 3)), ("crop_mask", crop.shape[:2]),
        ("motion_ref", (LIVE_MOTION_SIZE, LIVE_MOTION_SIZE)),
        ("crop_fit_offsets", (*crop.shape[:2], 2)),
    ):
        field = meta.get(name)
        if not isinstance(field, np.ndarray) or field.shape != shape or not np.isfinite(field).all():
            return False
    return (
        meta["motion_ref"].dtype == np.uint8 and meta["crop_fit_offsets"].dtype == np.float32
        and bool(np.isfinite(mesh).all())
    )


@dataclass(slots=True)
class _LiveFrameRates:
    """GUI-thread counters. Render wakeups and frozen sends are not new images."""

    capture_fps: float = 0.0
    paste_fps: float = 0.0
    _start: float | None = None
    _first_seq: int = -1
    _last_paste: int = -1
    _pastes: int = 0

    def pasted(self, seq: int) -> None:
        if seq > self._last_paste:
            self._last_paste = seq
            self._pastes += 1

    def sample(self, now: float, seq: int) -> None:
        if self._start is None or seq < self._first_seq or now < self._start:
            self.capture_fps = self.paste_fps = 0.0
            self._last_paste = -1
        else:
            duration = now - self._start
            if duration < 1.0:
                return
            self.capture_fps = (seq - self._first_seq) / duration
            self.paste_fps = self._pastes / duration
        self._start, self._first_seq, self._pastes = now, seq, 0


@dataclass(slots=True)
class _LiveTrackingNotice:
    """Debounce tracking hints on the GUI thread, never the output or error gates."""

    candidate: str = ""
    since: float = 0.0
    visible: str = ""
    first_good: float | None = None

    def update(self, message: str, ready: bool, now: float) -> str:
        if message and message not in _TRACKING_MESSAGES:
            self.candidate = self.visible = ""
            self.first_good = None
            return message
        # A brief change in yaw must not toggle between a direction and a
        # timing hint. Only give the direction after a sustained measured turn.
        # The generator can reject new inputs while a previous valid texture
        # is still being fitted. Keep that advice if the rejections persist.
        candidate = "" if ready and message != _TRACKING_VISIBILITY else message
        if candidate != self.candidate:
            self.candidate, self.since = candidate, now
        elif now - self.since >= _TRACKING_NOTICE_S:
            self.visible = candidate
            self.first_good = None
        if ready and not candidate and self.visible:
            # Intermittent short holds are normal between successful frames.
            if self.first_good is None:
                self.first_good = now
            elif now - self.first_good >= _TRACKING_NOTICE_S:
                self.visible = ""
                self.first_good = None
        return self.visible


@dataclass(frozen=True, slots=True)
class _LiveProfileGuard:
    """Retire stale profile or untracked 3D crops, allowing short detector gaps."""

    enabled: bool
    min_yaw_deg: float = 45.0
    max_reuse_s: float = 0.250
    max_untracked_frames: int = 7  # about a quarter second on the 30 Hz camera
    use_late_mesh: bool = True
    guard_extreme_turn: bool = True
    hard_max_age_s: float = 1.0

    def expired_in_queue(self, decision: dict[str, Any], now: float) -> bool:
        origin = decision.get("texture_origin")
        return self.enabled and origin is not None and now - origin >= self.hard_max_age_s

    def extreme_turn(self, points: np.ndarray) -> bool:
        """A profile can lose 3D tracking before the normal crop timeout."""
        if not self.enabled or not self.guard_extreme_turn:
            return False
        pts = np.asarray(points, dtype=np.float32)
        if pts.size != 10:
            return False
        left, right, nose = pts.reshape(5, 2)[:3]
        axis = right - left
        span_sq = float(axis @ axis)
        if not math.isfinite(span_sq) or span_sq <= 0:
            return False
        # Project along the rolled eye line. Only reject a nose beyond
        # either eye by more than a quarter of the observed eye spacing.
        position = float((nose - left) @ axis) / span_sq
        return math.isfinite(position) and (position < -0.25 or position > 1.25)

    def expired(
        self, view: tuple[float, float, float] | None, age_s: float,
        *, depth_crop: bool, frame_gap: int | None,
    ) -> bool:
        if not self.enabled:
            return False
        if age_s >= self.hard_max_age_s:
            # Never keep pasting a multi-second stale texture, even frontal
            # (e.g. model worker paused or GPU hung): fail-closed instead.
            return True
        if view is None:
            return depth_crop and frame_gap is not None and frame_gap > self.max_untracked_frames
        if age_s < self.max_reuse_s:
            return False
        x, _, z = view
        return (
            math.isfinite(x) and math.isfinite(z)
            and math.degrees(math.atan2(abs(x), z)) >= self.min_yaw_deg
        )


@dataclass(frozen=True, slots=True)
class _LivePreview:
    image: QImage | None
    telemetry: tuple[float, float, float, str] | None = None
    telemetry_ms: float = 0.0
    image_ms: float = 0.0
    decision: dict[str, Any] | None = None
    plain_view: tuple[tuple[int, int], float] | None = None


@dataclass(frozen=True, slots=True)
class _LiveRenderResult:
    raw: np.ndarray
    output: tuple[np.ndarray, str, bool]
    decision: dict[str, Any]
    started_at: float
    swap_ms: float
    frame_seq: int = -1


class _StudioSignals(QObject):
    progress = Signal(int, str)
    completed = Signal(str, object, str)


class _StudioWorker(QRunnable):
    """Chạy tác vụ camera/Face-Swap/phân tích trên nền để không đơ giao diện."""

    def __init__(
        self,
        op: str,
        task: Callable[[Callable[[int, str], None], threading.Event], object],
        *,
        signals: _StudioSignals | None = None,
    ) -> None:
        super().__init__()
        # Để Qt tự xoá QRunnable sau khi run() xong. setAutoDelete(False) làm
        # QThreadPool/PySide giữ wrapper + closure (raw/output frame ~5 MB) mỗi
        # khung → rò rỉ ~5 MB/khung, phình GB sau vài phút live và OOM camera.
        self.setAutoDelete(True)
        self._op = op
        self._task: Callable[..., object] | None = task
        self.cancelled = threading.Event()
        self.signals = signals if signals is not None else _StudioSignals()

    def _emit_progress(self, pct: int, msg: str) -> None:
        if not self.cancelled.is_set():
            self.signals.progress.emit(int(pct), str(msg))

    def run(self) -> None:
        value, error = None, ""
        try:
            if self._task is not None and not self.cancelled.is_set():
                value = self._task(self._emit_progress, self.cancelled)
        except Exception as exc:  # noqa: BLE001 - khoanh lỗi thiết bị/mô hình gọn cho UI
            error = sanitize_exception_text(exc)
        finally:
            # A Qt pool can retain the Python wrapper after auto-deleting
            # the native job. Drop its captured frames on every exit path.
            # The completion event separately owns the result until delivery.
            self._task = None
            self.signals.completed.emit(self._op, value, error)


def _method_map(report: ForensicReport) -> dict[str, AlgorithmResult]:
    return {m.method.value: m for m in report.methods}


def _fmt_score(res: AlgorithmResult | None) -> str:
    if res is None:
        return "—"
    if res.score is None:
        return (
            f"null ({strings.VERDICT_LABEL.get(res.verdict.value, res.verdict.value)})"
        )
    return f"{res.score:.4f}".replace(".", ",")


def _result_label(report: ForensicReport) -> str:
    verdict = report.overall_verdict.value
    return strings.VERDICT_LABEL.get(verdict, verdict)


def _face_report_flags(report: ForensicReport) -> list[str]:
    return [
        strings.METHOD_LABEL.get(method.method.value, method.method.value)
        for method in report.methods
        if method.verdict.value == "suspicious_indication"
    ]


def _score_lines(report: ForensicReport, mode: str) -> list[str]:
    if mode == "faceswap":
        return [_result_label(report), *_face_report_flags(report)]
    by_m = _method_map(report)
    lines = [f"Tổng thể: {_result_label(report)}"]
    items = _COPYMOVE_SHORT if mode == "copymove" else _SCREEN_SHORT
    for key, label in items:
        lines.append(f"{label}: {_fmt_score(by_m.get(key))}")
    return lines


def _json_ready(value: Any) -> Any:
    """Đưa số numpy về kiểu JSON. Bỏ mảng ảnh."""
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return None
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def _brief_report(report: ForensicReport) -> dict[str, Any]:
    return {
        "verdict": report.overall_verdict.value,
        "image_name": report.image_name,
        "methods": [
            {
                "method": item.method.value,
                "verdict": item.verdict.value,
                "score": item.score,
            }
            for item in report.methods
        ],
    }


def _extract_primary_mask(
    report: ForensicReport, mode: str = "faceswap"
) -> np.ndarray | None:
    by_m = _method_map(report)
    keys = (
        ("copy_move_keypoint", "copy_move_block", "ela")
        if mode == "copymove"
        else (
            "deepfake_physics",
            "deepfake_effort",
            "deepfake_ensemble",
            "deepfake_screen_coc",
            "deepfake_ml",
            "deepfake_cues",
        )
    )
    for key in keys:
        res = by_m.get(key)
        if (
            res is not None
            and res.verdict.value == "suspicious_indication"
            and res.mask is not None
            and bool(np.any(res.mask))
        ):
            return res.mask
    for key in keys:
        res = by_m.get(key)
        if res is not None and res.mask is not None and bool(np.any(res.mask)):
            return res.mask
    return None


class _VcamCheckSignals(QObject):
    progress = Signal(str)
    finished = Signal(object)
    failed = Signal(str)


_VCAM_SHORT_VERDICT = {
    "suspicious_indication": "nghi vấn",
    "no_indication": "sạch",
    "inconclusive": "chưa đủ cơ sở",
    "not_applicable": "không áp dụng",
    "error": "lỗi",
}
_VCAM_SHORT_SPEC = {"deepfake_effort": "Effort", "deepfake_physics": "Physics"}


def _live_hand_cache_limit_s() -> float:
    try:
        value = float(os.getenv("IMAGEGUARD_LIVE_HANDS_MAX_AGE_MS", "250"))
    except ValueError:
        value = 250.0
    return max(50.0, min(2000.0, value)) / 1000.0


def _live_yunet_stride() -> int:
    """Chu kỳ chạy YuNet đầy đủ; khung giữa theo dõi anchor YuNet bằng optical flow."""
    try:
        value = int(os.getenv("IMAGEGUARD_LIVE_YUNET_EVERY", "3"))
    except ValueError:
        value = 3
    return max(1, min(4, value))


_CAMERA_LABEL_ROLE = Qt.ItemDataRole.UserRole + 1


def _is_virtual_camera_name(name: str) -> bool:
    lower = str(name or "").strip().lower()
    return ("obs" in lower and "virtual" in lower) or "virtual camera" in lower


def _pair_timing(path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        with Image.open(path) as image:
            info = json.loads(image.info["ImageGuard.PairInfo"])
        gap = int(info["completion_gap_ms"])
        mode = {"parallel": "song song", "sequential": "tuần tự"}[info["mode"]]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    return f"Thu {mode} · Hai lượt đọc hoàn tất cách nhau {gap} ms trên máy. "


def _physical_camera_count() -> int:
    return sum(
        1 for name in friendly_camera_names() if not _is_virtual_camera_name(name)
    )


def _live_cv_threads() -> int:
    """OpenCV threads cho tiến trình UI (YuNet chạy nhanh hơn rõ rệt ở 4 thread)."""
    try:
        value = int(os.getenv("IMAGEGUARD_LIVE_CV_THREADS", "4"))
    except ValueError:
        value = 4
    return max(1, min(8, value))


def _live_detect_side() -> int:
    """Cạnh dài ảnh đưa vào YuNet (mặc định 640; hạ thấp để đổi tốc độ/độ chính xác)."""
    try:
        value = int(os.getenv("IMAGEGUARD_LIVE_DETECT_SIDE", "640"))
    except ValueError:
        value = 640
    return max(320, min(1280, value))


def _live_hand_pause_max_s() -> float:
    """Không cho bàn tay che mặt khóa sinh texture quá lâu (giây)."""
    try:
        value = float(os.getenv("IMAGEGUARD_LIVE_HAND_PAUSE_MAX_S", "0.8"))
    except ValueError:
        value = 0.8
    return max(0.0, min(5.0, value))


def _live_hand_blocks_model(hand: Any, det: Any) -> bool:
    """Chỉ tạm dừng model khi bàn tay che phần đáng kể hộp mặt (>=35% diện tích)."""
    if hand is None or det is None:
        return False
    try:
        box = det[0]
        width, height = int(box[2]), int(box[3])
    except (TypeError, ValueError, IndexError):
        return False
    if width <= 0 or height <= 0:
        return False
    return hand_overlaps_face(
        hand, box, min_pixels=max(512, int(0.35 * width * height)), min_opacity=0.35,
    )


def _shifted_det_box(bbox: tuple[int, int, int, int], mat: np.ndarray) -> tuple[int, int, int, int]:
    x, y, width, height = bbox
    corners = np.array(
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        dtype=np.float32,
    )
    moved = cv2.transform(corners[None], mat)[0]
    bx0, bx1 = float(moved[:, 0].min()), float(moved[:, 0].max())
    by0, by1 = float(moved[:, 1].min()), float(moved[:, 1].max())
    return (
        round(bx0),
        round(by0),
        max(1, round(bx1 - bx0)),
        max(1, round(by1 - by0)),
    )


class _VcamCheckWorker(QRunnable):
    """Chấm khung đọc lại từ OBS Virtual Camera (fallback khung gửi trước OBS)."""

    def __init__(
        self,
        frame: np.ndarray,
        cfg: Any,
        analyzer: Any = None,
        *,
        readback: bool = False,
        readback_start_index: int = 2,
        readback_skip_index: int | None = None,
        preferred_readback_index: int | None = None,
        sample_frames: int = 3,
        cancel: threading.Event | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._frame = frame.copy()
        self._cfg = cfg
        self._analyzer = analyzer
        self._readback = bool(readback)
        self._readback_start_index = int(readback_start_index)
        self._readback_skip_index = readback_skip_index
        self._preferred_readback_index = preferred_readback_index
        self._sample_frames = max(1, int(sample_frames))
        self._cancel = cancel
        self._runner = runner
        self.signals = _VcamCheckSignals()

    def _cancelled(self) -> bool:
        return self._cancel is not None and self._cancel.is_set()

    def run(self) -> None:
        if self._analyzer is None:
            # Production: chạy toàn bộ readback + model trong tiến trình con
            # ngắn hạn để giải phóng RAM/CUDA/ORT khỏi tiến trình UI khi xong.
            runner = self._runner or run_vcam_self_check_process
            try:
                result, source, readback_index = runner(
                    self._frame,
                    self._cfg,
                    readback=self._readback,
                    readback_start_index=self._readback_start_index,
                    readback_skip_index=self._readback_skip_index,
                    preferred_readback_index=self._preferred_readback_index,
                    sample_frames=self._sample_frames,
                    cancel=self._cancel,
                    progress=self.signals.progress.emit,
                )
            except VcamCheckCancelled:
                return
            except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
                self.signals.failed.emit(sanitize_exception_text(exc))
                return
            if self._cancelled():
                return
            self.signals.finished.emit((result, None, source, readback_index))
            return
        source = "submitted"
        readback_index: int | None = None
        readback_detail = ""
        fallback_from_readback = False
        frames: list[np.ndarray] = [self._frame]
        if self._readback:
            self.signals.progress.emit("Đang đọc lại OBS Virtual Camera…")
            try:
                if self._sample_frames <= 1:
                    single, idx, detail = capture_obs_readback(
                        self._frame,
                        start_index=self._readback_start_index,
                        skip_index=self._readback_skip_index,
                        preferred_index=self._preferred_readback_index,
                    )
                    captured = [single] if single is not None and idx is not None else []
                else:
                    captured, idx, detail = capture_obs_readback_frames(
                        self._frame,
                        frames=self._sample_frames,
                        start_index=self._readback_start_index,
                        skip_index=self._readback_skip_index,
                        preferred_index=self._preferred_readback_index,
                    )
            except Exception:  # noqa: BLE001 - đọc lại OBS lỗi -> fallback khung gửi
                captured, idx, detail = [], None, "obs_readback_exception"
            if self._cancelled():
                return
            if captured and idx is not None:
                frames = list(captured)
                source = "obs_readback"
                readback_index = int(idx)
            else:
                readback_detail = str(detail or "")
                fallback_from_readback = True
        if self._cancelled():
            return
        try:
            results: list[Any] = []
            total = len(frames)
            for i, frame in enumerate(frames):
                if self._cancelled():
                    return
                self.signals.progress.emit(
                    f"Đang chấm khung {i + 1}/{total} bằng model…"
                )
                analyze_kwargs: dict[str, Any] = {
                    "source_name": (
                        "obs-virtual-camera-readback"
                        if source == "obs_readback"
                        else "virtual-camera-submitted"
                    ),
                }
                if self._cancel is not None:
                    analyze_kwargs["cancel"] = self._cancel
                results.append(self._analyzer.analyze(frame, **analyze_kwargs))
        except Exception as exc:  # noqa: BLE001 - báo lỗi gọn cho UI
            self.signals.failed.emit(sanitize_exception_text(exc))
            return
        if self._cancelled():
            return
        result = _vcam_aggregate_results(
            results,
            degraded=tuple(getattr(self._analyzer, "degraded", ()) or ()),
            readback_detail=readback_detail,
            fallback_from_readback=fallback_from_readback,
            effort_thresholds=_vcam_effort_thresholds(self._cfg),
        )
        self.signals.finished.emit((result, self._analyzer, source, readback_index))


_LIVE_WARN_STYLE_AMBER = (
    "background:#fef3c7; color:#92400e; border:1px solid #f59e0b; "
    "padding:5px; border-radius:4px;"
)
_LIVE_TRACKING_STYLE = (
    "background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; "
    "padding:5px; border-radius:4px;"
)
_LIVE_WARN_STYLE_RED = (
    "background:#fee2e2; color:#991b1b; border:1px solid #ef4444; "
    "font-weight:600; padding:5px; border-radius:4px;"
)
_EP_STYLE_IDLE = (
    "background:#f1f5f9; color:#334155; border:1px solid #cbd5e1; "
    "padding:2px 8px; border-radius:4px; font-size:12px;"
)
_EP_STYLE_ERROR = (
    "background:#fee2e2; color:#991b1b; border:1px solid #ef4444; "
    "font-weight:600; padding:2px 8px; border-radius:4px; font-size:12px;"
)
_EP_STYLE_ACTIVE = (
    "background:#dcfce7; color:#166534; border:1px solid #22c55e; "
    "font-weight:600; padding:2px 8px; border-radius:4px; font-size:12px;"
)
_EP_STYLE_WARMING = (
    "background:#fef3c7; color:#92400e; border:1px solid #f59e0b; "
    "padding:2px 8px; border-radius:4px; font-size:12px;"
)
_EP_STYLE_OFF = (
    "background:#f1f5f9; color:#64748b; border:1px solid #cbd5e1; "
    "padding:2px 8px; border-radius:4px; font-size:12px;"
)
_GPU_PREFETCH_PROVIDERS = frozenset(
    {"auto", "cuda", "tensorrt", "trt", "dml", "directml", "coreml"}
)


def _set_ep_style(label: QLabel, style: str) -> None:
    # Reapplying even identical CSS makes Qt restyle the label and request
    # another layout on every preview. The latency text can change independently.
    if label.styleSheet() != style:
        label.setStyleSheet(style)


def _is_fatal_provider_error(message: str) -> bool:
    """True nếu lỗi xuất phát từ cấu hình/đăng ký Execution Provider fail-closed."""
    lower = message.lower()
    return (
        "không tự hạ xuống cpu" in lower
        or "không có trong bản onnxruntime" in lower
        or "imageguard_swap_provider" in lower
        or "provider yêu cầu" in lower
    )


def _swap_runs_on_gpu() -> bool:
    """True nếu pipeline face-swap đang cấu hình dùng GPU (CUDA/DirectML/TRT/CoreML)."""
    import os

    choice = os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "cpu").strip().lower()
    if choice == "cpu":
        return False
    try:
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
    except Exception:  # noqa: BLE001
        return False
    return bool(
        avail
        & {
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "TensorrtExecutionProvider",
            "CoreMLExecutionProvider",
        }
    )


def _vcam_waiting_frame(width: int, height: int) -> np.ndarray:
    """Màn hình chờ đối xứng cho OBS Virtual Camera (tránh chữ bị Meet lật gương)."""
    frame = np.full((height, width, 3), (22, 24, 28), dtype=np.uint8)
    if min(width, height) < 64:
        return frame
    cx, cy = width // 2, height // 2
    r_outer = max(14, round(min(width, height) * 0.085))
    r_inner = max(6, round(r_outer * 0.42))
    ring_t = max(2, round(r_outer * 0.11))
    # Outer subtle halo + symmetric aperture ring so mirror flip looks identical.
    cv2.circle(frame, (cx, cy), r_outer + ring_t * 2, (48, 56, 68), max(1, ring_t // 2), cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r_outer, (168, 184, 204), ring_t, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), r_inner, (218, 186, 98), max(1, ring_t - 1), cv2.LINE_AA)
    dot_r = max(2, round(r_inner * 0.35))
    cv2.circle(frame, (cx, cy), dot_r, (218, 186, 98), -1, cv2.LINE_AA)
    return frame


class _SwapCheckBox(QCheckBox):
    """Accept clicks across the full cell when the options row stretches."""

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)


class LiveDemoStudioDialog(QDialog):
    """Phòng trình diễn khép kín: Camera trực tiếp -> Gắn Deepfake -> Đối chứng."""

    _live_cam_opened = Signal(int)
    _live_cam_failed = Signal(int, str)
    _live_cam_released = Signal()
    _live_cam_frame_ready = Signal(int)
    _live_cam_black = Signal(int, int, int)
    _live_det_ready = Signal(int)
    _live_warm_ready = Signal(dict)

    def __init__(
        self,
        analysis_service: AnalysisService,
        parent=None,
        *,
        out_dir: Path | None = None,
        capture_fn: Callable[[int], np.ndarray] | None = None,
    ) -> None:
        super().__init__(parent)
        self._svc = analysis_service
        self._demo_svc = AnalysisService(cfg=analysis_service.cfg)
        self._out_dir = (
            Path(out_dir) if out_dir is not None else data_root() / "demo_samples"
        )
        self._capture_fn = capture_fn
        self._worker: _StudioWorker | None = None
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._vcam_pool = QThreadPool(self)
        self._vcam_pool.setMaxThreadCount(1)
        self._live_render_pool = QThreadPool(self)
        self._live_render_pool.setMaxThreadCount(1)
        # Preview (HUD + QImage) chạy ở pool riêng để chồng lấp với lần compose kế;
        # HUD/QImage vẫn ngoài GUI thread (test kích hoạt chờ preview yêu cầu điều này).
        self._live_preview_pool = QThreadPool(self)
        self._live_preview_pool.setMaxThreadCount(1)
        self._live_hands: LiveHands | None = None
        self._live_hand_frame = 0
        self._live_last_hand: HandMask | None = None
        self._live_last_hand_at = 0.0
        self._live_hand_covers_face = False
        self._live_hand_blocks_model = False
        self._live_hand_serial = -1
        self._live_hand_idle_frames = 0
        self._live_render_signals = _StudioSignals(self)
        self._live_render_signals.completed.connect(
            self._on_live_render_done, Qt.ConnectionType.QueuedConnection,
        )
        self._live_preview_signals = _StudioSignals(self)
        self._live_preview_signals.completed.connect(
            self._on_live_preview_done, Qt.ConnectionType.QueuedConnection,
        )
        self._live_render_job: tuple[_StudioWorker, int, np.ndarray, float] | None = None
        self._live_preview_job: tuple[_StudioWorker, int, int] | None = None
        self._live_preview_pending: tuple[int, _LiveRenderResult, dict[str, Any]] | None = None
        self._live_plain_preview: tuple[
            weakref.ReferenceType[np.ndarray], tuple[tuple[int, int], float], int,
        ] | None = None
        self._live_preview_seq = 0
        self._live_render_input_seq = -1
        self._closed = False
        self._shutting_down = False
        self._live_running = threading.Event()
        self._live_priority = contextlib.ExitStack()
        self._live_opening = False
        self._live_open_gen = 0

        self._live_timer = QTimer(self)
        # Poll the latest frame at display cadence so a 30 FPS camera need not
        # wait another whole camera period when it just misses a timer tick.
        self._live_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._live_timer.setInterval(16)
        self._live_timer.timeout.connect(self._on_live_tick)
        self._first_frame_timer = QTimer(self)
        self._first_frame_timer.setSingleShot(True)
        self._first_frame_timer.setInterval(10000)
        self._first_frame_timer.timeout.connect(self._on_first_frame_timeout)
        self._sync_timer = QTimer(self)
        self._sync_timer.setSingleShot(True)
        self._sync_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._sync_timer.timeout.connect(self._on_live_tick)
        self._sync_until = 0.0
        self._sync_target_seq = -1
        self._cam_reader_thread: threading.Thread | None = None
        self._pending_camera_index: int | None = None
        self._cam_frame_lock = threading.Lock()
        self._cam_frame_cond = threading.Condition(self._cam_frame_lock)
        self._cam_latest_frame: np.ndarray | None = None
        self._cam_lost_through = -1
        self._cam_reseed_through = -1
        self._live_black_warning = False
        self._cam_latest_at = 0.0
        self._vcam: LatestVirtualCameraPublisher | None = None
        self._retiring_vcam: LatestVirtualCameraPublisher | None = None
        self._vcam_retire_timer = QTimer(self)
        self._vcam_retire_timer.setInterval(50)
        self._vcam_retire_timer.timeout.connect(self._poll_retiring_virtual_camera)
        self._vcam_status_text = ""
        self._vcam_wait_requested = False
        self._vcam_wait_cache: dict[tuple[int, int], np.ndarray] = {}
        self._last_vcam_frame: np.ndarray | None = None
        self._live_vcam_early_sent: list[np.ndarray] = []
        self._live_telemetry_vals: tuple[float, float, float, str] = (0.0, 0.0, 0.0, "")
        self._vcam_check_worker: Any = None
        self._vcam_check_cancel: threading.Event | None = None
        self._vcam_check_analyzer: Any = None
        self._obs_readback_index: int | None = None
        self._live_tick_count = 0
        self._live_rates = _LiveFrameRates()
        self._live_fps = 0.0
        self._live_face: tuple[tuple[int, int, int, int], np.ndarray] | None = None
        self._last_raw_frame: np.ndarray | None = None
        self._donor_cache: dict[tuple[str, int], PreparedSourceFace] = {}
        self._neural_cache_lock = threading.Lock()
        self._neural_swappers: dict[str, Any] = {}
        self._neural_donor_cache: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._live_neural_lock = threading.Lock()
        self._live_neural_wakeup = threading.Condition(self._live_neural_lock)
        self._live_neural_busy = False
        self._live_neural_pending: Callable[[], None] | None = None
        self._live_neural_last_input: np.ndarray | None = None
        self._live_skipped_pose_seq = -1
        self._live_gap_before_pending = -1
        self._live_neural_source_ref: weakref.ReferenceType[np.ndarray] | None = None
        self._live_neural_thread: threading.Thread | None = None
        self._live_neural_result: np.ndarray | None = None
        self._live_neural_mask: np.ndarray | None = None
        self._live_neural_prev_pts: np.ndarray | None = None
        self._live_neural_meta: dict[str, Any] = {}
        self._live_effective_engine: str | None = None
        self._live_preparing_model = False
        self._live_neural_error = ""
        self._live_model_failure = ""
        self._live_model_process, self._live_model_shared = acquire_shared_live_process()
        self._idle_model_timer = QTimer(self)
        self._idle_model_timer.setSingleShot(True)
        self._idle_model_timer.timeout.connect(self._preload_idle_model)
        self._trt_progress_timer = QTimer(self)
        self._trt_progress_timer.setInterval(2000)
        self._trt_progress_timer.timeout.connect(self._refresh_ep_pill_from_cache)
        self._live_comp: Any = None
        self._live_comp_texture: tuple[int, int | None, float | None] = (-1, None, None)
        self._live_fit_generation = -1
        self._live_gap_generation = -1
        self._live_comp_has_depth = False
        self._live_comp_has_mesh = False
        self._live_comp_view: FaceViewDirection | None = None
        self._last_lens_mesh: tuple[int, int] | None = None
        self._lens_hold: tuple[int, int] | None = None
        self._profile_guard = _LiveProfileGuard(
            enabled=os.getenv("IMAGEGUARD_LIVE_PROFILE_GUARD", "1") == "1",
            use_late_mesh=os.getenv("IMAGEGUARD_LIVE_LATE_MESH", "1") == "1",
            guard_extreme_turn=os.getenv("IMAGEGUARD_LIVE_EXTREME_TURN", "1") == "1",
        )
        self._profile_hold: tuple[int, int] | None = None
        # W5 (12/2026): luồng dò mặt riêng để luồng UI không gánh YuNet mỗi tick.
        self._det_thread: Any = None
        self._det_lock = threading.Lock()
        self._det_latest: Any = None
        self._live_mesh_requested = False
        self._live_mesh_latest: tuple[int, np.ndarray, np.ndarray] | None = None
        self._live_mesh_view: FaceViewDirection | None = None
        self._live_metric_pose: LiveMetricPose | None = None
        self._live_mesh_depth: np.ndarray | None = None
        self._live_mesh_captured_at = 0.0
        self._live_mesh_wait_until = 0.0
        self._live_last_preview_at = 0.0
        self._live_preview_ewma_ms = 0.0
        self._live_apply_ewma_ms = 0.0
        self._last_pasted_frame: np.ndarray | None = None
        self._last_pasted_at = 0.0
        self._last_pasted_texture_origin: float | None = None
        self._last_pasted_gen = -1
        self._last_pasted_seq = -1
        self._det_active_seq = -1
        self._det_active_started = 0.0
        self._det_active_yunet = False
        self._det_last_track_frame_ms = 0.0
        self._det_last_yunet_frame_ms = 0.0
        self._live_det_wakeup_pending = False
        # Prewarm mesh landmarker ngay khi mở dialog: native creation bị starvation/
        # deadlock nếu lazy-construct trong worker thread giữa lúc pipeline saturated
        # (e2e faulthandler: LiveFaceDetector kẹt vĩnh viễn trong create_from_options).
        self._mesh_prewarm_lock = threading.Lock()
        self._mesh_prewarmed_video: Any = None
        self._mesh_prewarm_failed = False
        self._mesh_prewarm_thread: threading.Thread | None = None
        self._cam_frame_seq = 0
        self._live_processed_seq = 0
        self._live_last_submit_at = 0.0
        # Perf breakdown per-tick trong UI thread (observability invariant): user report
        # app đứng khi bật swap — cần đo chính xác đoạn nào ngốn thay vì đoán.
        self._live_perf: dict[str, list] = {}
        self._live_rendered_det_seq = -1
        self._live_swap_fresh = False
        self._live_swap_ready = False
        self._live_swap_gen = 0
        # Render worker: correction + composite chạy ngoài UI thread. Evidence perf
        # (reports/perf-720b): tick_total mean 43.7ms @720p vs ngân sách 33ms của 30fps
        # khiến event loop không bao giờ idle → app đứng khi bật deepfake. UI thread
        # chỉ còn display output mới nhất; renderer tự skip frame khi chậm (latest-only).
        self._render_cfg_lock = threading.Lock()
        self._render_cfg: dict[str, Any] = {}
        self._render_out_lock = threading.Lock()
        self._render_out: dict[str, Any] | None = None
        self._render_out_seq = 0
        self._render_thread: threading.Thread | None = None
        self._render_worker_errors = 0
        self._live_displayed_seq = 0
        self._comp_lock = threading.Lock()
        self._live_cam_opened.connect(self._on_live_cam_opened)
        self._live_cam_black.connect(self._on_live_cam_black, Qt.ConnectionType.QueuedConnection)
        self._live_cam_failed.connect(self._on_live_cam_failed)
        self._live_cam_released.connect(self._on_live_cam_released)
        self._live_cam_frame_ready.connect(
            self._on_live_cam_frame_ready, Qt.ConnectionType.QueuedConnection,
        )
        self._live_det_ready.connect(
            self._on_live_det_ready, Qt.ConnectionType.QueuedConnection
        )
        self._live_warm_ready.connect(self._on_live_warm_ready)
        if self._live_model_process.warm_status().get("state") == "warming":
            self._live_model_process.subscribe_warm_done(self._emit_live_warm_ready)

        self._compare_result: dict[str, Any] | None = None
        self._compare_mode: str = "faceswap"
        self._dual_result_path: Path | None = None
        self._cross_result: dict[str, Any] | None = None
        self._burst_paths: dict[str, Path] | None = None
        self._results_dir: Path | None = None
        self._curtain_frames: dict[str, np.ndarray] | None = None
        self._curtain_heat_cache: tuple[
            np.ndarray, np.ndarray, ForensicReport | None, np.ndarray | None
        ] | None = None
        self._temp_paths: set[Path] = set()
        self._temp_lock = threading.Lock()
        self._swap_error_msg: str = ""
        self._tracking_notice = _LiveTrackingNotice()
        from imageguard.evaluation.tracker_compositor import PoseDeltaGate

        self._live_pose_gate = PoseDeltaGate.from_env()

        self.selected_path: Path | None = None
        self.can_send_image: Callable[[bool], bool] = lambda _enhance: True
        self.recommended_methods: list[str] = []
        self.send_to_enhance: bool = False

        self.setWindowTitle(strings.LIVE_DEMO_TITLE)
        self.setWindowFlags(
            Qt.WindowType.Window
            | Qt.WindowType.WindowMaximizeButtonHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.WindowCloseButtonHint
        )
        self.setMinimumSize(960, 600)
        self.setSizeGripEnabled(True)
        self.resize(1280, 800)
        self._build()
        init_warning = getattr(self, "_init_camera_warning", "")
        if init_warning and hasattr(self, "lbl_err"):
            self._show_error(init_warning)

    @staticmethod
    def _shrink_ctrl(widget: QWidget) -> None:
        widget.setMinimumWidth(0)
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        if isinstance(widget, QComboBox):
            widget.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            widget.setMinimumContentsLength(10)
        elif not widget.toolTip() and hasattr(widget, "text"):
            txt = widget.text().strip()
            if txt:
                widget.setToolTip(txt)

    def _build(self) -> None:
        root = QVBoxLayout(self)

        # Hàng 1: chọn camera + live + dual camera
        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Camera chính"))
        self.cmb_camera = QComboBox()
        self.cmb_camera.setToolTip(
            "Chọn webcam, USB hoặc OBS Virtual Camera. Chọn OBS để xem nguồn "
            "do ứng dụng khác phát, rồi bấm F8. Không thể phát ngược vào OBS."
        )
        self._populate_initial_cameras()
        self.cmb_camera.currentIndexChanged.connect(self._on_camera_changed)
        self._shrink_ctrl(self.cmb_camera)
        cam_row.addWidget(self.cmb_camera, 2)

        self.btn_refresh_cams = QPushButton("Dò thiết bị")
        self.btn_refresh_cams.clicked.connect(self.refresh_cameras)
        self._shrink_ctrl(self.btn_refresh_cams)
        cam_row.addWidget(self.btn_refresh_cams, 1)

        self.btn_live = QPushButton(strings.LIVE_DEMO_START)
        self.btn_live.setToolTip("Phím tắt: F8")
        self.btn_live.clicked.connect(self._toggle_live)
        self._shrink_ctrl(self.btn_live)
        cam_row.addWidget(self.btn_live, 1)
        from PySide6.QtWidgets import QMenu

        self.btn_comparison = QPushButton("Trình diễn gốc / ghép")
        self.btn_comparison.setStyleSheet(
            "QPushButton {background:#174873;color:white;font-weight:600;"
            "border-radius:6px;padding:7px 22px 7px 12px;} QPushButton:hover{background:#226298;}"
        )
        menu = QMenu(self.btn_comparison)
        self.act_compare_pair = menu.addAction("Hai camera  ·  USB gốc + laptop ghép mặt")
        self.act_compare_pair.triggered.connect(self._on_compare_pair_action)
        self.act_compare_single = menu.addAction("Một camera  ·  USB gốc + bản ghép cùng khung")
        self.act_compare_single.triggered.connect(self._on_compare_single_action)
        self.btn_comparison.setMenu(menu)
        self._shrink_ctrl(self.btn_comparison)
        cam_row.addWidget(self.btn_comparison, 1)
        root.addLayout(cam_row)

        pair_row = QHBoxLayout()
        pair_row.addWidget(QLabel("Camera phụ"))
        self.cmb_secondary = QComboBox()
        self.cmb_secondary.setAccessibleName("Camera phụ để đối chiếu")
        self.cmb_secondary.setToolTip(
            "Chọn nguồn thứ hai cho ảnh bên phải. F10 chỉ thay mặt trên ảnh này. "
            "Nếu vừa cắm USB, nhấn Dò thiết bị."
        )
        self._shrink_ctrl(self.cmb_secondary)
        pair_row.addWidget(self.cmb_secondary, 2)

        self.btn_dual_demo = QPushButton(strings.LIVE_DEMO_DUAL_BTN)
        self.btn_dual_demo.setToolTip(
            "Hướng webcam và camera USB về cùng một người. Mỗi lần bấm sẽ chụp "
            "một cặp ảnh và đối chiếu danh tính, biểu cảm cùng dấu hiệu từng nguồn. "
            "Không cần chọn ảnh ghép. Chớp mắt hoặc lệch thời điểm thu có thể làm "
            "thay đổi EAR và MAR. ArcFace đo độ giống khuôn mặt, không phải điểm xác suất deepfake."
        )
        self.btn_dual_demo.clicked.connect(self.run_dual_camera_capture)
        self._shrink_ctrl(self.btn_dual_demo)
        pair_row.addWidget(self.btn_dual_demo, 1)

        self._pair_monitor = None
        self._pending_pair_switch: str | None = None
        self.btn_pair_live = QPushButton("Quét liên tục 2 camera")
        self.btn_pair_live.setToolTip(
            "Mở 2 camera quét liên tục. Trong cửa sổ có sẵn nút 'Gắn Deepfake Camera phụ' "
            "để bật/tắt Deepfake trực tiếp đối chiếu gốc ↔ giả ngay trên màn hình."
        )
        self.btn_pair_live.clicked.connect(self._open_pair_monitor)
        self._shrink_ctrl(self.btn_pair_live)
        pair_row.addWidget(self.btn_pair_live, 1)

        self.btn_cross_cam_demo = QPushButton(strings.LIVE_DEMO_CROSS_CAM_BTN)
        self.btn_cross_cam_demo.setToolTip(
            "Phím tắt: F10 — chụp hai nguồn, tráo mặt Camera phụ rồi "
            "đối chiếu danh tính ArcFace + Physics CFA/SRM."
        )
        self.btn_cross_cam_demo.clicked.connect(self.run_cross_camera_tamper_demo)
        self._shrink_ctrl(self.btn_cross_cam_demo)
        pair_row.addWidget(self.btn_cross_cam_demo, 1)
        root.addLayout(pair_row)
        self._refresh_secondary()

        # Hàng 2: cấu hình Face-Swap trực tiếp + preview mặt nguồn
        swap_row = QHBoxLayout()
        self.chk_live_swap = _SwapCheckBox(strings.LIVE_DEMO_SWAP_CHK)
        self._shrink_ctrl(self.chk_live_swap)
        swap_row.addWidget(self.chk_live_swap, 1)
        self.chk_live_fast = QCheckBox("Nhanh")
        self.chk_live_fast.setChecked(True)
        self.chk_live_fast.setToolTip(
            "Dùng HyperSwap-256 và làm nét trực tiếp. Với 3D v2 và Giữ gọng kính, "
            "hòa trộn trực tiếp, giảm hiệu ứng ánh sáng và bỏ hạt ảnh để tăng tốc. "
            "Tắt để dùng pipeline đầy đủ. Ảnh chụp F5/F9 luôn dùng pipeline đầy đủ."
        )
        swap_row.addWidget(self.chk_live_fast)

        self.chk_live_restore = QCheckBox("Phục hồi mặt")
        self.chk_live_restore.setChecked(False)
        self.chk_live_restore.setToolTip(
            "Khi ghép trực tiếp bằng Neural AI, tăng nét cục bộ trên từng khuôn mặt mới. "
            "Khi đối chứng tráo mặt 2 camera bằng Neural AI, dùng GFPGAN nếu có."
        )
        self.chk_live_restore.toggled.connect(self._on_donor_or_engine_changed)
        swap_row.addWidget(self.chk_live_restore)

        self.lbl_donor_thumb = QLabel("Nguồn")
        self.lbl_donor_thumb.setFixedSize(44, 44)
        self.lbl_donor_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_donor_thumb.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lbl_donor_thumb.setToolTip("Bấm để phóng to ảnh khuôn mặt nguồn")
        self.lbl_donor_thumb.installEventFilter(self)
        self.lbl_donor_thumb.setStyleSheet(
            "background:#f8fafc; color:#64748b; border:1px solid #cbd5e1; "
            "border-radius:4px; font-size:10px;"
        )
        swap_row.addWidget(self.lbl_donor_thumb)

        self.cmb_donor = QComboBox()
        self.cmb_donor.setAccessibleName("Khuôn mặt nguồn")
        self._shrink_ctrl(self.cmb_donor)
        for label, path in list_demo_source_faces():
            self.cmb_donor.addItem(label, str(path))
        self.cmb_donor.setPlaceholderText("Chưa chọn ảnh nguồn")
        self.cmb_donor.currentIndexChanged.connect(self._on_donor_or_engine_changed)
        swap_row.addWidget(self.cmb_donor, 2)

        self.btn_browse_donor = QPushButton("Chọn ảnh nguồn…")
        self.btn_browse_donor.clicked.connect(self._browse_donor_file)
        self._shrink_ctrl(self.btn_browse_donor)
        swap_row.addWidget(self.btn_browse_donor, 1)
        root.addLayout(swap_row)
        self._refresh_donor_thumb()

        # Hàng 2b: hòa trộn + HUD + tăng tốc GPU + pipeline
        rt_row = QHBoxLayout()
        rt_row.addWidget(QLabel("Hòa trộn:"))
        self.cmb_blend = QComboBox()
        self.cmb_blend.addItem("Poisson + Làm mịn da", ("poisson", True))
        self.cmb_blend.addItem("Poisson chuẩn", ("poisson", False))
        self.cmb_blend.addItem("Pha biên mềm (Feather)", ("feather", False))
        self._shrink_ctrl(self.cmb_blend)
        rt_row.addWidget(self.cmb_blend, 1)

        self.chk_hud = QCheckBox(strings.LIVE_DEMO_HUD_CHK)
        self.chk_hud.setToolTip("Hiện 5 mốc YuNet và chẩn đoán ánh sáng")
        self.chk_hud.setChecked(True)
        rt_row.addWidget(self.chk_hud)

        rt_row.addWidget(QLabel("GPU:"))
        self.cmb_swap_provider = QComboBox()
        self.cmb_swap_provider.addItem("Tự động GPU (Auto)", "auto")
        self.cmb_swap_provider.addItem("CUDA bắt buộc (fail-closed)", "cuda")
        from imageguard.evaluation.neural_swap import tensorrt_runtime_available

        self.cmb_swap_provider.addItem("TensorRT FP16", "tensorrt")
        if not tensorrt_runtime_available():
            self._disable_unavailable_trt()
        self.cmb_swap_provider.addItem("CPU (chậm — đối chứng)", "cpu")
        cur_prov = os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "auto").strip().lower()
        if cur_prov == "trt":
            cur_prov = "tensorrt"
        prov_idx = self.cmb_swap_provider.findData(cur_prov)
        self.cmb_swap_provider.setCurrentIndex(max(prov_idx, 0))
        self._selected_provider_index = self.cmb_swap_provider.currentIndex()
        if not os.environ.get("IMAGEGUARD_SWAP_PROVIDER", "").strip():
            os.environ["IMAGEGUARD_SWAP_PROVIDER"] = str(
                self.cmb_swap_provider.currentData() or "auto"
            ).strip().lower()
        self.cmb_swap_provider.setToolTip(
            "Chọn Execution Provider cho Face-Swap trực tiếp. "
            "TensorRT tăng tốc ghép mặt. Mốc mặt và danh tính ảnh nguồn dùng CUDA nếu có. "
            "Lần đầu có thể cần vài phút để tối ưu. "
            "Trong lúc chờ, bạn vẫn có thể dừng camera hoặc chuyển sang Tự động GPU. "
            "'CUDA bắt buộc' sẽ báo lỗi rõ thay vì âm thầm chạy CPU (~7× chậm hơn)."
        )
        apply_a11y(
            self.cmb_swap_provider,
            "Chọn chế độ tăng tốc GPU/CPU cho pipeline Face-Swap trực tiếp",
        )
        self.cmb_swap_provider.currentIndexChanged.connect(self._on_swap_provider_changed)
        self._shrink_ctrl(self.cmb_swap_provider)
        rt_row.addWidget(self.cmb_swap_provider, 1)

        rt_row.addWidget(QLabel("Pipeline:"))
        self.cmb_live_pipeline = QComboBox()
        self.cmb_live_pipeline.addItem("3D Toàn Mặt (v2)", "v2")
        self.cmb_live_pipeline.addItem("Cổ điển (v1)", "v1")
        env_pipe = os.environ.get("IMAGEGUARD_LIVE_3D_PIPELINE", "").strip().lower()
        if env_pipe in ("v1", "v2"):
            cur_pipe = env_pipe
        else:
            cur_pipe = load_live_pipeline_preference(default="v1")
            if cur_pipe == "v2":
                os.environ["IMAGEGUARD_LIVE_3D_PIPELINE"] = "v2"
        pipe_idx = self.cmb_live_pipeline.findData(cur_pipe)
        self.cmb_live_pipeline.setCurrentIndex(max(pipe_idx, 0))
        self.cmb_live_pipeline.setToolTip(
            "3D Toàn Mặt (v2): render close-up gốc 1:1, ánh sáng SH 3D, vi hạt cảm biến "
            "và đồng bộ biểu cảm. Cổ điển (v1): đường tương thích cũ."
        )
        apply_a11y(
            self.cmb_live_pipeline,
            "Chọn pipeline ghép mặt trực tiếp (3D Toàn Mặt v2 hoặc Cổ điển v1)",
        )
        self.cmb_live_pipeline.activated.connect(self._on_live_pipeline_activated)
        self.cmb_live_pipeline.currentIndexChanged.connect(self._on_live_pipeline_changed)
        self._shrink_ctrl(self.cmb_live_pipeline)
        rt_row.addWidget(self.cmb_live_pipeline, 1)
        root.addLayout(rt_row)

        rt_flags_row = QHBoxLayout()
        self.chk_pose_delta_gate = QCheckBox("Chống lệch khi quay")
        self.chk_pose_delta_gate.setChecked(self._live_pose_gate.enabled)
        self.chk_pose_delta_gate.setToolTip(
            f"Cổng lệch góc nhìn (PoseDeltaGate, ngưỡng {self._live_pose_gate.max_delta_deg:.0f}°): "
            "tạm giữ khung thay vì warp méo khi quay đầu rất nhanh và texture chưa kịp cập nhật. "
            "Mặc định tắt vì có thể lộ khung gốc thoáng qua khi quay mạnh."
        )
        apply_a11y(
            self.chk_pose_delta_gate,
            "Bật cổng chống lệch góc nhìn PoseDeltaGate khi quay đầu nhanh",
        )
        self.chk_pose_delta_gate.toggled.connect(self._on_pose_delta_gate_toggled)
        rt_flags_row.addWidget(self.chk_pose_delta_gate)

        self.chk_swap_eyes = QCheckBox("Giữ gọng kính")
        # A launch override must not silently overwrite the user's lens choice.
        eye_override = os.environ.get("IMAGEGUARD_LIVE_SWAP_EYES")
        self._live_swap_eyes = (
            eye_override == "1" if eye_override in ("0", "1") else load_swap_eyes_preference()
        )
        self.chk_swap_eyes.setChecked(self._live_swap_eyes)
        self.chk_swap_eyes.setToolTip(
            "Tắt (mặc định): ghép toàn mặt kể cả kính, danh tính nguồn rõ hơn. "
            "Bật: giữ viền gọng thật. Với 3D v2, khi quay nghiêng và nhận ra kính, "
            "giữ cả mắt từ cùng khung camera để tránh lệch gọng."
        )
        apply_a11y(self.chk_swap_eyes, "Giữ gọng kính thật từ camera khi ghép mắt sinh sau kính trong")
        self.chk_swap_eyes.toggled.connect(self._on_swap_eyes_toggled)
        self.chk_swap_eyes.clicked.connect(save_swap_eyes_preference)
        rt_flags_row.addWidget(self.chk_swap_eyes)

        self.lbl_rt_ep = QLabel("EP: sẵn sàng")
        _set_ep_style(self.lbl_rt_ep, _EP_STYLE_IDLE)
        self._refresh_ep_pill_from_cache()
        rt_flags_row.addWidget(self.lbl_rt_ep)
        rt_flags_row.addStretch(1)
        root.addLayout(rt_flags_row)

        vcam_row = QHBoxLayout()
        self.chk_virtual_cam = QCheckBox("Phát lên Virtual Camera cho Meet")
        self.chk_virtual_cam.setToolTip(
            "Bật Camera trực tiếp + Gắn Deepfake, rồi bật mục này. Trong Google "
            "Meet → Settings → Video → chọn OBS Virtual Camera."
        )
        apply_a11y(
            self.chk_virtual_cam,
            "Phát khung hình đã gắn Deepfake lên OBS Virtual Camera cho Meet",
        )
        self.chk_virtual_cam.toggled.connect(self._on_virtual_cam_toggled)
        self._shrink_ctrl(self.chk_virtual_cam)
        vcam_row.addWidget(self.chk_virtual_cam, 1)
        self.lbl_virtual_cam = QLabel("Virtual camera: chưa bật")
        # Switching between a new and a held paste must not move the check
        # button or resize the preview. Keep the full status in the tooltip.
        self.lbl_virtual_cam.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.lbl_virtual_cam.setStyleSheet("color: #475569; font-size: 12px;")
        vcam_row.addWidget(self.lbl_virtual_cam, 1)
        self.btn_meet_cam = QPushButton("Bật Deepfake Camera cho Meet")
        self.btn_meet_cam.setToolTip(
            "Tự bật Gắn Deepfake + Virtual Camera + Camera trực tiếp. Sau đó "
            "trong Meet chọn OBS Virtual Camera."
        )
        apply_a11y(
            self.btn_meet_cam,
            "Bật camera deepfake và phát lên OBS Virtual Camera cho Meet",
        )
        self.btn_meet_cam.clicked.connect(self._start_meet_camera)
        self._shrink_ctrl(self.btn_meet_cam)
        vcam_row.addWidget(self.btn_meet_cam, 1)
        root.addLayout(vcam_row)

        vcam_check_row = QHBoxLayout()
        self.btn_vcam_check = QPushButton("Kiểm tra Deepfake bằng model")
        self.btn_vcam_check.setToolTip(
            "Đọc tối đa 3 khung từ OBS Virtual Camera (đúng thứ Meet nhận), chấm "
            "mặt chính bằng deepfake_effort (quyết định) + deepfake_physics (tham "
            "khảo), tổng hợp median/đa số khung; nếu không đọc lại được sẽ chấm "
            "khung gửi trước OBS và ghi rõ trên nhãn."
        )
        apply_a11y(
            self.btn_vcam_check,
            "Chạy model kiểm tra khung đọc lại từ OBS Virtual Camera",
        )
        self.btn_vcam_check.clicked.connect(self._run_vcam_self_check)
        self.btn_vcam_check.setEnabled(False)
        self._shrink_ctrl(self.btn_vcam_check)
        vcam_check_row.addWidget(self.btn_vcam_check, 1)
        self.lbl_vcam_check = QLabel("")
        self.lbl_vcam_check.setWordWrap(True)
        vcam_check_row.addWidget(self.lbl_vcam_check, 1)
        root.addLayout(vcam_check_row)

        # Thân chính chia đôi: Trái = Viewfinder + Telemetry | Phải = Đối chứng Khép kín
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left = QWidget()
        ll = QVBoxLayout(left)
        self.lbl_live = QLabel("Chưa có hình")
        self.lbl_live.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_live.setMinimumSize(300, 200)
        self.lbl_live.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.lbl_live.setStyleSheet(
            "background:#0f172a; color:#cbd5e1; border:1px solid #334155; "
            "border-radius:4px;"
        )
        ll.addWidget(self.lbl_live, 1)

        self.lbl_telemetry = QLabel(strings.CAMERA_LIVE_IDLE)
        self.lbl_telemetry.setWordWrap(True)
        self.lbl_telemetry.setStyleSheet(
            "background:#f1f5f9; color:#1e3a8a; font-size:12px; padding:4px 6px; "
            "border-radius:4px;"
        )
        # Fit details come and go on consecutive frames. Allow the two
        # telemetry rows and one wrap on narrower panels without clipping.
        self.lbl_telemetry.ensurePolished()
        line = self.lbl_telemetry.fontMetrics()
        self.lbl_telemetry.setMinimumHeight(line.height() + 2 * line.lineSpacing() + 8)
        ll.addWidget(self.lbl_telemetry)

        self.lbl_warning = QLabel("")
        self.lbl_warning.setWordWrap(True)
        self.lbl_warning.setStyleSheet(_LIVE_WARN_STYLE_AMBER)
        # Reserve one row even between transient messages. Otherwise each
        # hold changes the preview bounds and forces a different image scale.
        warning_policy = self.lbl_warning.sizePolicy()
        warning_policy.setRetainSizeWhenHidden(True)
        self.lbl_warning.setSizePolicy(warning_policy)
        self.lbl_warning.setMinimumHeight(self.lbl_warning.fontMetrics().height() + 12)
        self.lbl_warning.hide()
        ll.addWidget(self.lbl_warning)

        self.lbl_err = QLabel("")
        self.lbl_err.setWordWrap(True)
        self.lbl_err.setStyleSheet("background:#fef2f2; color:#991b1b; padding:6px;")
        self.lbl_err.hide()
        root.addWidget(self.lbl_err)
        splitter.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)

        self.btn_compare = QPushButton(strings.LIVE_DEMO_COMPARE_BTN)
        self.btn_compare.setToolTip("F5 · Chụp và đối chứng khép kín ảnh gốc với ảnh ghép")
        self.btn_compare.setStyleSheet(
            "font-weight:bold; padding:8px; background:#1d4ed8; color:white; "
            "border-radius:4px;"
        )
        self.btn_compare.clicked.connect(self._on_btn_compare)
        self._shrink_ctrl(self.btn_compare)
        rl.addWidget(self.btn_compare)

        self.btn_screen_recap = QPushButton(strings.LIVE_DEMO_SCREEN_BTN)
        self.btn_screen_recap.setToolTip("F6 · Kiểm tra quay màn hình bằng CoC và FFT")
        self.btn_screen_recap.clicked.connect(self._on_btn_screen_recap)
        self._shrink_ctrl(self.btn_screen_recap)
        self.btn_live_copymove = QPushButton(strings.LIVE_DEMO_COPYMOVE_BTN)
        self.btn_live_copymove.setToolTip("Phím tắt: F7")
        self.btn_live_copymove.clicked.connect(self._on_btn_live_copymove)
        self._shrink_ctrl(self.btn_live_copymove)
        rl.addWidget(self.btn_screen_recap)
        rl.addWidget(self.btn_live_copymove)

        burst_row = QHBoxLayout()
        self.btn_burst_control = QPushButton(strings.LIVE_DEMO_BURST_BTN)
        self.btn_burst_control.setToolTip(
            "Phím tắt: F9 — mọi camera đang mở được đều chạy một vòng burst "
            "gắn Deepfake rồi dò lại từng khung; evidence lưu data/camera_demo."
        )
        apply_a11y(self.btn_burst_control, strings.A11Y_LIVE_DEMO_BURST)
        self.btn_burst_control.clicked.connect(self.run_burst_multi_camera_control)
        self._shrink_ctrl(self.btn_burst_control)
        burst_row.addWidget(self.btn_burst_control, 1)
        burst_row.addWidget(QLabel("Số khung"))
        self.spin_burst_frames = QSpinBox()
        self.spin_burst_frames.setRange(3, 12)
        self.spin_burst_frames.setValue(5)
        apply_a11y(self.spin_burst_frames, strings.LIVE_DEMO_BURST_FRAMES_LBL)
        burst_row.addWidget(self.spin_burst_frames)
        burst_engine_row = QHBoxLayout()
        burst_engine_row.addWidget(QLabel("Engine:"))
        self.cmb_burst_engine = QComboBox()
        self.cmb_burst_engine.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_burst_engine.setMinimumContentsLength(16)
        self.cmb_burst_engine.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.cmb_burst_engine.installEventFilter(self)
        from imageguard.evaluation.neural_swap import (
            facedancer_available,
            ghost_available,
            hififace_available,
            reswapper_available,
        )

        self.cmb_burst_engine.addItem(
            "Neural AI — Khớp mặt tối đa (InSwapper-128)", "neural"
        )
        self.cmb_burst_engine.addItem(
            "Neural AI — Tái tạo nét cao (HyperSwap-256)", "neural_hyperswap"
        )
        if facedancer_available():
            self.cmb_burst_engine.addItem(
                "Neural AI — Giữ biểu cảm & biên mượt (FaceDancer-256)",
                "neural_facedancer",
            )
        if hififace_available():
            self.cmb_burst_engine.addItem(
                "Neural AI — Khớp hình dạng 3D (HifiFace-256)", "neural_3d_shape"
            )
        if ghost_available():
            self.cmb_burst_engine.addItem(
                "Neural AI — Giữ ánh nhìn & chớp mắt (GHOST-256)",
                "neural_live_expression",
            )
        if reswapper_available():
            self.cmb_burst_engine.addItem(
                "Neural AI — Danh tính 256px (ReSwapper-256)",
                "neural_max_identity",
            )
        self.cmb_burst_engine.addItem("Classical (Laplacian + Giữ kính)", "poisson")

        # Classical blending is opt-in, including when AI weights are missing.
        self.cmb_burst_engine.setCurrentIndex(0)
        self.cmb_burst_engine.setToolTip(
            "Dùng cho Live Viewfinder, F5 Face-Swap, F9 Burst và F10 Đa Camera. "
            "InSwapper-128 (boost=2) khớp danh tính mặt nguồn cao nhất (cos_src "
            "0,72–0,76) kèm giữ nguyên gọng kính BiSeNet/XSeg."
        )
        self.cmb_burst_engine.currentIndexChanged.connect(
            self._on_donor_or_engine_changed
        )
        burst_engine_row.addWidget(self.cmb_burst_engine, 1)
        rl.addLayout(burst_row)
        rl.addLayout(burst_engine_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        rl.addWidget(self.progress)

        self.lbl_compare_status = QLabel()
        self.lbl_compare_status.setWordWrap(True)
        self.lbl_compare_status.setTextFormat(Qt.TextFormat.PlainText)
        rl.addWidget(self.lbl_compare_status)

        cards_row = QHBoxLayout()
        (
            self.card_orig,
            self.lbl_orig_head,
            self.lbl_orig_thumb,
            self.lbl_orig_verdict,
            self.lbl_orig_scores,
        ) = self._make_compare_card("1. Ảnh gốc từ Camera")
        (
            self.card_fake,
            self.lbl_fake_head,
            self.lbl_fake_thumb,
            self.lbl_fake_verdict,
            self.lbl_fake_scores,
        ) = self._make_compare_card("2. Ảnh sau gắn Deepfake")
        cards_row.addWidget(self.card_orig, 1)
        cards_row.addWidget(self.card_fake, 1)
        rl.addLayout(cards_row, 1)

        self.chk_show_mask = QCheckBox(
            "Hiện lớp phủ nghi vấn"
        )
        self.chk_show_mask.setChecked(True)
        self.chk_show_mask.toggled.connect(self._refresh_compare_views)
        self._shrink_ctrl(self.chk_show_mask)
        rl.addWidget(self.chk_show_mask)
        vis_row = QHBoxLayout()
        self.cmb_overlay_mode = QComboBox()
        self.cmb_overlay_mode.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_overlay_mode.setMinimumContentsLength(14)
        self.cmb_overlay_mode.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.cmb_overlay_mode.addItem("Lớp phủ đỏ (Mask)", "mask")
        self.cmb_overlay_mode.addItem("Bản đồ nhiệt CFA/SRM", "heatmap")
        self.cmb_overlay_mode.addItem("Sai khác vùng mặt (Zone Diff)", "diff")
        self.cmb_overlay_mode.currentIndexChanged.connect(self._refresh_compare_views)
        vis_row.addWidget(self.cmb_overlay_mode, 1)
        rl.addLayout(vis_row)

        curtain_row = QHBoxLayout()
        self.cmb_curtain = QComboBox()
        self.cmb_curtain.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.cmb_curtain.setMinimumContentsLength(12)
        self.cmb_curtain.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.cmb_curtain.addItem("Gốc | Deepfake", "orig_fake")
        self.cmb_curtain.addItem("Gốc | CFA/SRM", "orig_heat")
        self.cmb_curtain.addItem("Deepfake | CFA/SRM", "fake_heat")
        self.cmb_curtain.currentIndexChanged.connect(self._update_curtain)
        curtain_row.addWidget(self.cmb_curtain, 1)
        self.slider_curtain = QSlider(Qt.Orientation.Horizontal)
        self.slider_curtain.setRange(0, 1000)
        self.slider_curtain.setValue(500)
        self.slider_curtain.setSingleStep(10)
        apply_a11y(self.slider_curtain, "Kéo rèm so sánh trước và sau")
        self.slider_curtain.valueChanged.connect(self._update_curtain)
        curtain_row.addWidget(self.slider_curtain, 1)
        rl.addLayout(curtain_row)
        self.lbl_curtain = FittedImage("Trước   |   Sau")
        self.lbl_curtain.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.lbl_curtain.setFixedHeight(180)
        self.lbl_curtain.setStyleSheet(
            "background:#0f172a; color:#e2e8f0; border:1px solid #334155;"
        )
        self.lbl_curtain.setCursor(Qt.CursorShape.SizeHorCursor)
        self.lbl_curtain.setToolTip("Kéo ngang trực tiếp trên ảnh để so sánh trước/sau")
        self.lbl_curtain.installEventFilter(self)
        rl.addWidget(self.lbl_curtain)

        self.lbl_delta = QLabel("")
        self.lbl_delta.setWordWrap(True)
        self.lbl_delta.setStyleSheet(
            "background:#f3f4f6; color:#111827; padding:6px; border:1px solid "
            "#d1d5db; border-radius:4px;"
        )
        self.lbl_delta.hide()
        rl.addWidget(self.lbl_delta)

        action_row = QHBoxLayout()
        self.btn_open_orig = QPushButton(strings.LIVE_DEMO_OPEN_ORIG)
        self.btn_open_orig.setEnabled(False)
        self.btn_open_orig.clicked.connect(self._accept_orig)

        self.btn_open_fake = QPushButton(strings.LIVE_DEMO_OPEN_FAKE)
        self.btn_open_fake.setEnabled(False)
        self.btn_open_fake.clicked.connect(self._accept_fake)

        self.btn_open_enhance = QPushButton("Hiệu chuẩn camera")
        self.btn_open_enhance.setVisible(False)
        self.btn_open_enhance.clicked.connect(self._accept_dual_enhance)

        self.btn_save_plate = QPushButton(strings.LIVE_DEMO_SAVE_PLATE)
        self.btn_save_plate.setEnabled(False)
        self.btn_save_plate.clicked.connect(self._save_comparison_plate)

        self.btn_open_results = QPushButton("Mở thư mục kết quả")
        self.btn_open_results.setEnabled(False)
        apply_a11y(
            self.btn_open_results,
            "Mở thư mục chứa Plate, Markdown và JSON của lượt vừa chạy",
        )
        self.btn_open_results.clicked.connect(self._open_results_folder)

        self.btn_close = QPushButton("Đóng")
        self.btn_close.clicked.connect(self.reject)

        action_row.addWidget(self.btn_open_orig, 1)
        action_row.addWidget(self.btn_open_fake, 1)
        action_row.addWidget(self.btn_open_enhance)
        action_row2 = QHBoxLayout()
        action_row2.addWidget(self.btn_save_plate, 1)
        action_row2.addWidget(self.btn_open_results, 1)
        action_row2.addWidget(self.btn_close)
        for btn in (
            self.btn_open_orig,
            self.btn_open_fake,
            self.btn_open_enhance,
            self.btn_save_plate,
            self.btn_open_results,
            self.btn_close,
        ):
            btn.setStyleSheet("padding: 5px 8px;")
            self._shrink_ctrl(btn)
        rl.addLayout(action_row)
        rl.addLayout(action_row2)

        rl.setContentsMargins(4, 4, 8, 6)
        self._compare_rows = (burst_row, action_row, action_row2)
        panel = QWidget()
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        self.btn_expand_compare = QPushButton("Mở rộng đối chứng")
        self.btn_expand_compare.setCheckable(True)
        self.btn_expand_compare.toggled.connect(left.setHidden)
        self.btn_expand_compare.toggled.connect(self._on_expand_compare_toggled)
        panel_layout.addWidget(self.btn_expand_compare)
        right_scroll = QScrollArea()
        self._compare_scroll = right_scroll
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        right_scroll.setMinimumWidth(460)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setWidget(right)
        panel_layout.addWidget(right_scroll, 1)
        right_scroll.viewport().installEventFilter(self)
        right.installEventFilter(self)
        splitter.addWidget(panel)
        # Giữ viewfinder trái đủ rộng để ảnh 720p rõ nét, đồng thời bảo đảm cột phải
        # chứa trọn 2 thẻ đối chứng, dropdown và nút hành động mà không cắt ngang.
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([1090, 480])
        root.addWidget(splitter, 1)
        apply_a11y(self, strings.LIVE_DEMO_TITLE)
        self.chk_live_swap.toggled.connect(self._on_live_swap_toggled)
        self.chk_live_fast.toggled.connect(self._reset_live_swap)
        self.chk_live_fast.toggled.connect(self._sync_idle_model)
        self.cmb_burst_engine.currentIndexChanged.connect(self._sync_idle_model)
        self.cmb_blend.currentIndexChanged.connect(self._reset_live_swap)
        self._init_shortcuts()

    def _fit_compare_panel(self) -> None:
        area = self._compare_scroll
        margins = area.widget().layout().contentsMargins()
        width = area.viewport().width() - margins.left() - margins.right()
        for row in self._compare_rows:
            controls = [row.itemAt(i).widget() for i in range(row.count())]
            visible = [control for control in controls if not control.isHidden()]
            needed = sum(control.minimumSizeHint().width() for control in visible)
            needed += max(0, len(visible) - 1) * row.spacing()
            direction = (
                QBoxLayout.Direction.TopToBottom if needed > width
                else QBoxLayout.Direction.LeftToRight
            )
            if row.direction() != direction:
                row.setDirection(direction)
        # Reserve a 16:9 viewport per card, independent of the last pixmap.
        height = max(126, min(480, (width // 2 - 22) * 9 // 16))
        for thumb in (self.lbl_orig_thumb, self.lbl_fake_thumb):
            thumb.setFixedHeight(height)
        self.lbl_curtain.setFixedHeight(max(160, min(420, width * 9 // 16)))

    def _on_compare_pair_action(self, _checked: bool = False) -> None:
        self._open_pair_monitor(demo="pair")

    def _on_compare_single_action(self, _checked: bool = False) -> None:
        self._open_pair_monitor(demo="single")

    def _on_live_pipeline_activated(self, _idx: int = 0) -> None:
        save_live_pipeline_preference(
            str(self.cmb_live_pipeline.currentData() or "v1")
        )

    def _on_btn_compare(self, _checked: bool = False) -> None:
        self.run_closed_loop_comparison()

    def _on_btn_screen_recap(self, _checked: bool = False) -> None:
        self.run_screen_recapture_check()

    def _on_btn_live_copymove(self, _checked: bool = False) -> None:
        self.run_live_copymove_comparison()

    def _on_expand_compare_toggled(self, expanded: bool) -> None:
        self.btn_expand_compare.setText(
            "Hiện lại camera" if expanded else "Mở rộng đối chứng"
        )

    def _on_sc_compare(self) -> None:
        if self.btn_compare.isEnabled():
            self.run_closed_loop_comparison()

    def _on_sc_screen(self) -> None:
        if self.btn_screen_recap.isEnabled():
            self.run_screen_recapture_check()

    def _on_sc_copymove(self) -> None:
        if self.btn_live_copymove.isEnabled():
            self.run_live_copymove_comparison()

    def _on_sc_live(self) -> None:
        if self.btn_live.isEnabled():
            self._toggle_live()

    def _on_sc_burst(self) -> None:
        if self.btn_burst_control.isEnabled():
            self.run_burst_multi_camera_control()

    def _on_sc_cross(self) -> None:
        if self.btn_cross_cam_demo.isEnabled():
            self.run_cross_camera_tamper_demo()

    def _init_shortcuts(self) -> None:
        self._sc_compare = QShortcut(QKeySequence("F5"), self)
        self._sc_compare.activated.connect(self._on_sc_compare)
        self._sc_screen = QShortcut(QKeySequence("F6"), self)
        self._sc_screen.activated.connect(self._on_sc_screen)
        self._sc_copymove = QShortcut(QKeySequence("F7"), self)
        self._sc_copymove.activated.connect(self._on_sc_copymove)
        self._sc_live = QShortcut(QKeySequence("F8"), self)
        self._sc_live.activated.connect(self._on_sc_live)
        self._sc_burst = QShortcut(QKeySequence("F9"), self)
        self._sc_burst.activated.connect(self._on_sc_burst)
        self._sc_cross = QShortcut(QKeySequence("F10"), self)
        self._sc_cross.activated.connect(self._on_sc_cross)

    def _make_compare_card(
        self, title: str
    ) -> tuple[QFrame, QLabel, QLabel, QLabel, QLabel]:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet(
            "QFrame { background:#ffffff; border:1px solid #d1d5db; "
            "border-radius:4px; }"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(8, 8, 8, 8)
        head = QLabel(f"<b>{title}</b>")
        head.setWordWrap(True)
        head.setStyleSheet("border:none; color:#172033;")
        lay.addWidget(head)

        thumb = FittedImage("Chưa có ảnh")
        thumb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        thumb.setFixedHeight(126)
        thumb.setStyleSheet(
            "background:#f8fafc; color:#64748b; border:1px solid #e2e8f0;"
        )
        lay.addWidget(thumb)

        verdict = QLabel("—")
        verdict.setAlignment(Qt.AlignmentFlag.AlignCenter)
        verdict.setWordWrap(True)
        verdict.setStyleSheet("border:none; color:#475569; font-weight:bold; padding:4px;")
        lay.addWidget(verdict)

        scores = QLabel("")
        scores.setWordWrap(True)
        scores.setStyleSheet("border:none; color:#1f2937; font-size:12px;")
        lay.addWidget(scores, 1)
        return frame, head, thumb, verdict, scores

    def _populate_initial_cameras(self) -> None:
        self.cmb_camera.clear()
        names = friendly_camera_names()
        indices = list(range(len(names) or 2))
        for idx in indices:
            self.cmb_camera.addItem(format_camera_label(idx, names), idx)
        # Khôi phục lựa chọn đã lưu; fallback tử tế nếu thiết bị vắng mặt.
        preferred = load_preferred_camera(0)
        chosen, fell_back = resolve_camera_index(preferred, indices)
        pos = self.cmb_camera.findData(chosen)
        if pos >= 0:
            self.cmb_camera.setCurrentIndex(pos)
        if fell_back:
            message = (
                f"Camera đã lưu (index={preferred}) không còn khả dụng; "
                f"tạm dùng index={chosen}. Cắm lại thiết bị hoặc chọn nguồn khác."
            )
            if hasattr(self, "lbl_err"):
                self._show_error(message)
            else:
                # _populate_initial_cameras chạy trước khi lbl_err được tạo.
                self._init_camera_warning = message

    def _current_camera_index(self) -> int:
        data = self.cmb_camera.currentData()
        return int(data) if isinstance(data, int) else 0

    def _refresh_secondary(self, *, no_devices: bool = False) -> None:
        previous = self.cmb_secondary.currentData()
        self.cmb_secondary.clear()
        main = self.cmb_camera
        label = main.currentData(_CAMERA_LABEL_ROLE) or main.currentText()
        if no_devices:
            hint = "Chưa mở được camera. Kiểm tra kết nối rồi dò lại."
        elif _is_virtual_camera_name(label):
            hint = "Chọn camera chính vật lý để đối chiếu."
        else:
            hint = "Cắm thêm camera USB rồi nhấn Dò thiết bị."
            for pos in range(main.count()):
                idx = main.itemData(pos)
                name = main.itemData(pos, _CAMERA_LABEL_ROLE) or main.itemText(pos)
                if idx != main.currentData() and not _is_virtual_camera_name(name):
                    self.cmb_secondary.addItem(name, idx)
        if not self.cmb_secondary.count():
            self.cmb_secondary.addItem(hint, None)
        elif previous is not None:
            self.cmb_secondary.setCurrentIndex(max(0, self.cmb_secondary.findData(previous)))
        self._enable_pair_controls(self._worker is None)

    def _enable_pair_controls(self, idle: bool) -> None:
        enabled = idle and self.cmb_secondary.currentData() is not None
        self.btn_comparison.setEnabled(idle)
        self.act_compare_pair.setEnabled(enabled)
        for control in (
            self.cmb_secondary, self.btn_dual_demo, self.btn_pair_live, self.btn_cross_cam_demo
        ):
            control.setEnabled(enabled)

    def _selected_pair(self) -> tuple[int, int] | None:
        primary = self._current_camera_index()
        secondary = self.cmb_secondary.currentData()
        if not isinstance(secondary, int) or secondary == primary:
            self._show_error("Cần hai camera khác nhau. Cắm camera USB và nhấn Dò thiết bị.")
            return None
        names = friendly_camera_names()
        main_label = self.cmb_camera.currentData(_CAMERA_LABEL_ROLE) or self.cmb_camera.currentText()
        for idx, label in ((primary, main_label), (secondary, self.cmb_secondary.currentText())):
            if (names and idx >= len(names)) or label != format_camera_label(idx, names):
                self._show_error("Danh sách camera đã thay đổi. Nhấn Dò thiết bị và chọn lại.")
                return None
        return primary, secondary

    def _on_camera_changed(self, *_args) -> None:
        self._refresh_secondary()
        idx = self._current_camera_index()
        virtual = _is_virtual_camera_name(self.cmb_camera.currentText())
        if not virtual:
            save_preferred_camera(idx)
        resume = self._live_running.is_set() or self._pending_camera_index is not None
        self.stop_live_preview()
        if virtual:
            self.chk_virtual_cam.setChecked(False)
            self._set_vcam_status("Nguồn OBS · Bật Virtual Camera trong OBS rồi bấm F8 để xem.")
        if not resume or self._closed or self._worker is not None:
            return
        # The reader releases its own capture. Rapid selections replace this
        # request rather than opening two devices or retaining the old texture.
        self._pending_camera_index = idx
        self.lbl_telemetry.setText(f"Đang chuyển sang {self.cmb_camera.currentText()}…")
        if self._cam_reader_thread is None:
            self._resume_camera_switch()
        else:
            self.btn_live.setText("Hủy chuyển camera")
            self.btn_live.setEnabled(True)

    def _resume_camera_switch(self) -> None:
        idx, self._pending_camera_index = self._pending_camera_index, None
        if (
            idx is None or self._closed or self._worker is not None
            or idx != self._current_camera_index()
        ):
            return
        if self._check_physical_camera(switching=True):
            self.start_live_preview()
        else:
            self.lbl_telemetry.setText(strings.CAMERA_LIVE_IDLE)

    def _check_physical_camera(self, *, switching: bool = False) -> bool:
        idx = self._current_camera_index()
        label = self.cmb_camera.currentData(_CAMERA_LABEL_ROLE) or self.cmb_camera.currentText()
        names = friendly_camera_names()
        name = names[idx].strip() if 0 <= idx < len(names) else ""
        if _is_virtual_camera_name(label) or _is_virtual_camera_name(name):
            self._show_error(
                "Không phát ngược vào OBS Virtual Camera vì sẽ tự quay vòng. "
                "Để xem nguồn này, bật Virtual Camera trong OBS rồi bấm F8."
            )
            return False
        # Compare the original label, without probe annotations. Parentheses
        # can be part of the actual device name, e.g. USB Camera (A).
        expected = format_camera_label(idx, names)
        if (not name and (switching or idx != 0)) or label != expected:
            self._show_error(
                f"Không xác nhận được index camera [{idx}]. Hãy bấm Dò thiết bị "
                "rồi chọn lại webcam tích hợp hoặc camera USB."
            )
            return False
        return True

    def _on_donor_or_engine_changed(self, *_args) -> None:
        self._refresh_donor_thumb()
        self._reset_live_swap()

    def _emit_live_warm_ready(self, snapshot: dict) -> None:
        if not self._closed:
            try:
                self._live_warm_ready.emit(snapshot)
            except RuntimeError:
                pass

    @Slot(dict)
    def _on_live_warm_ready(self, _snapshot: dict) -> None:
        if self._closed or self._live_running.is_set():
            return
        self._refresh_ep_pill_from_cache()

    def _disable_unavailable_trt(self) -> None:
        picker = self.cmb_swap_provider
        index = picker.findData("tensorrt")
        item = picker.model().item(index)
        item.setText("TensorRT FP16 (chưa khả dụng)")
        item.setToolTip("Cần TensorRT EP và thư viện nvinfer. Có thể dùng CUDA nếu máy hỗ trợ.")
        item.setEnabled(False)

    def _on_swap_provider_changed(self, *_args) -> None:
        mode = str(self.cmb_swap_provider.currentData() or "auto").strip().lower()
        if mode == "tensorrt":
            from imageguard.evaluation.neural_swap import tensorrt_runtime_available

            # Recheck before retiring the working model. Qt can also select
            # a disabled item when restoring an index programmatically.
            if not tensorrt_runtime_available():
                with QSignalBlocker(self.cmb_swap_provider):
                    self.cmb_swap_provider.setCurrentIndex(self._selected_provider_index)
                    self._disable_unavailable_trt()
                return
        self._selected_provider_index = self.cmb_swap_provider.currentIndex()
        self._trt_progress_timer.stop()
        os.environ["IMAGEGUARD_SWAP_PROVIDER"] = mode
        if getattr(self, "_live_model_shared", False):
            self._live_model_process = replace_shared_live_process(self._live_model_process)
        else:
            self._retire_live_model()
        self._reset_live_swap()
        self._sync_idle_model()
        if hasattr(self, "lbl_rt_ep"):
            self.lbl_rt_ep.setText(f"EP: chờ ({mode.upper()})")
            _set_ep_style(self.lbl_rt_ep, _EP_STYLE_IDLE)

    def _on_live_pipeline_changed(self, *_args) -> None:
        mode = str(self.cmb_live_pipeline.currentData() or "v1").strip().lower()
        if mode not in ("v1", "v2"):
            mode = "v1"
        os.environ["IMAGEGUARD_LIVE_3D_PIPELINE"] = mode
        if getattr(self, "_live_model_shared", False):
            self._live_model_process = replace_shared_live_process(self._live_model_process)
        else:
            self._retire_live_model()
        with self._comp_lock:
            if self._live_comp is not None:
                with contextlib.suppress(Exception):
                    self._live_comp.reset()
                self._live_comp = None
        with self._det_lock:
            # A pose from the previous pipeline must not be reused while the
            # detector is still running across the mode switch.
            self._live_metric_pose = None
        self._reset_live_swap()
        if (
            mode == "v2"
            and (self._live_running.is_set() or self._live_timer.isActive())
            and not self._live_mesh_requested
            and self.chk_live_swap.isChecked()
            and self._requested_engine() == "neural"
        ):
            self._live_mesh_requested = True
            self._kick_mesh_prewarm()
        self._sync_idle_model()

    def _on_swap_eyes_toggled(self, checked: bool) -> None:
        self._live_swap_eyes = checked
        # Old lens masks and already scheduled frames belong to the prior mode.
        self._reset_live_swap()

    def _on_pose_delta_gate_toggled(self, checked: bool) -> None:
        from imageguard.evaluation.tracker_compositor import PoseDeltaGate

        deg = self._live_pose_gate.max_delta_deg
        gate = PoseDeltaGate(enabled=bool(checked), max_delta_deg=deg)
        self._live_pose_gate = gate
        with self._comp_lock:
            if self._live_comp is not None:
                self._live_comp.set_pose_gate(gate)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_idle_model()

    def _sync_idle_model(self, *_args: object) -> None:
        self._idle_model_timer.stop()
        if self._closed or self._live_running.is_set() or not self.isVisible():
            return
        if (
            self.chk_live_swap.isChecked() and self._live_realtime_fast()
            and self._requested_engine() == "neural"
            and self._selected_swap_goal() in ("identity", "reconstruction")
        ):
            # Immediate capture cancels this full idle warmup. It may still
            # load weights while the device opens, leaving inference for later.
            if not self._live_model_process.warmup_started:
                self._idle_model_timer.start(350)
        elif (
            self._live_model_process.warmup_started
            and not getattr(self, "_live_model_shared", False)
        ):
            self._retire_live_model()

    def _preload_idle_model(self) -> None:
        if not self._closed and self.isVisible() and not self._live_running.is_set():
            trt = self.cmb_swap_provider.currentData() == "tensorrt"
            donor = self.cmb_donor.currentData()
            if (trt and self.chk_live_swap.isChecked() and self._live_realtime_fast()
                    and not self._live_restore_enabled() and isinstance(donor, str) and donor
                    and self._selected_swap_goal() in ("identity", "reconstruction")
                    and self._requested_engine() == "neural"):
                # The model child verifies the file and keys its cache by source.
                self._live_model_process.warmup_hyperswap(donor_path=Path(donor))
            else:
                self._live_model_process.warmup_hyperswap()
            if trt:
                self._refresh_ep_pill_from_cache()

    def _refresh_ep_pill_from_cache(self) -> None:
        ep_pill = getattr(self, "lbl_rt_ep", None)
        if ep_pill is None:
            return
        snap = self._live_model_process.warm_status()
        state = snap.get("state")
        compiling = snap.get("stage") == "trt_compile"
        if (
            not self._live_running.is_set()
            and (compiling or (state == "warming" and snap.get("provider_choice") in ("trt", "tensorrt")))
        ):
            if not self._trt_progress_timer.isActive():
                self._trt_progress_timer.start()
        else:
            self._trt_progress_timer.stop()
        if state == "failed" and not compiling:
            ep_pill.setText("EP: lỗi nạp trước · kiểm tra ảnh nguồn và GPU")
            _set_ep_style(ep_pill, _EP_STYLE_ERROR)
        elif state == "ready" and not compiling:
            from imageguard.evaluation.neural_swap import provider_label

            ep = provider_label(snap.get("providers"), "hyperswap") or str(
                snap.get("provider_choice", "")
            ).upper()
            if ep == "CPU":
                ep_pill.setText("EP: CPU (CHẬM · đã cache)")
                _set_ep_style(ep_pill, _EP_STYLE_ERROR)
            else:
                ep_pill.setText(f"EP: {ep} (đã cache)")
                _set_ep_style(ep_pill, _EP_STYLE_ACTIVE)
        elif state == "warming" or compiling:
            if compiling:
                elapsed = int(snap.get("startup_ms", snap.get("elapsed_ms", 0)) / 1000)
                request = snap.get("trt_request", "")
                if request.startswith("prepare_"):
                    step = "chuẩn bị nguồn"
                elif request.startswith("swap_"):
                    step = "ghép khung đầu"
                else:
                    step = "nạp mô hình"
                ep_pill.setText(f"EP: TensorRT · {elapsed} s · {step}")
            else:
                ep_pill.setText("EP: đang nạp bộ đệm…")
            _set_ep_style(ep_pill, _EP_STYLE_WARMING)
        else:
            ep_pill.setText("EP: sẵn sàng")
            _set_ep_style(ep_pill, _EP_STYLE_IDLE)

    def _retire_live_model(self) -> None:
        retired = self._live_model_process
        was_shared = getattr(self, "_live_model_shared", False)
        self._live_model_process = LiveSwapProcess()
        self._live_model_shared = False
        if was_shared:
            release_shared_live_process(retired, keep_warm=False)
        else:
            retired.close()

    def _on_live_swap_toggled(self, checked: bool) -> None:
        self._reset_live_swap()
        if checked:
            self._show_pending_provider()
            self._kick_mesh_prewarm()
        else:
            self._trt_progress_timer.stop()
            self.lbl_rt_ep.setText("EP: tắt ghép mặt")
            _set_ep_style(self.lbl_rt_ep, _EP_STYLE_OFF)
        self._sync_idle_model()
        if not checked and self.chk_virtual_cam.isChecked():
            self._close_virtual_camera()
            self.btn_meet_cam.setEnabled(True)

    def _show_pending_provider(self) -> None:
        mode = self.cmb_swap_provider.currentData()
        pending = "Chờ TensorRT FP16" if mode == "tensorrt" else "Chờ ghép mặt"
        self.lbl_rt_ep.setText(f"EP: {pending}")
        _set_ep_style(self.lbl_rt_ep, _EP_STYLE_WARMING)

    def _reset_live_swap(self) -> None:
        self._clear_live_swap(preserve_failure=False)

    def _clear_live_swap(self, *, preserve_failure: bool) -> None:
        if self._live_hands is not None:
            self._live_hands.close()
            self._live_hands = None
        self._live_hand_frame = 0
        self._live_last_hand = None
        self._live_last_hand_at = 0.0
        self._live_hand_covers_face = False
        self._live_hand_blocks_model = False
        self._live_hand_serial = -1
        self._live_hand_idle_frames = 0
        if self._live_render_job is not None:
            self._live_render_job[0].cancelled.set()
        if self._live_preview_job is not None:
            # Giữ tham chiếu tới QRunnable (setAutoDelete(False)) tới khi slot
            # completion chạy; chỉ bật cờ cancelled để bỏ kết quả cũ.
            self._live_preview_job[0].cancelled.set()
        self._live_preview_pending = None
        self._live_plain_preview = None
        self._live_render_input_seq = -1
        self._sync_timer.stop()
        self._sync_until = 0.0
        self._sync_target_seq = -1
        self._live_last_preview_at = 0.0
        self._live_preview_ewma_ms = 0.0
        self._live_apply_ewma_ms = 0.0
        self._last_pasted_frame = None
        self._last_pasted_at = 0.0
        self._last_pasted_texture_origin = None
        self._last_pasted_gen = -1
        self._last_pasted_seq = -1
        self._live_rates = _LiveFrameRates()
        self._tracking_notice = _LiveTrackingNotice()
        self._swap_error_msg = ""
        self._live_fps = 0.0
        self._live_mesh_wait_until = 0.0
        self._det_active_seq = -1
        self._det_active_started = 0.0
        self._det_active_yunet = False
        self._det_last_track_frame_ms = 0.0
        self._det_last_yunet_frame_ms = 0.0
        with self._live_neural_lock:
            self._live_swap_gen += 1
            self._live_neural_pending = None
            self._live_neural_wakeup.notify()
            self._live_neural_last_input = None
            self._live_skipped_pose_seq = -1
            self._live_gap_before_pending = -1
            self._live_neural_source_ref = None
            self._live_neural_result = None
            self._live_neural_mask = None
            self._live_neural_prev_pts = None
            self._live_neural_meta = {}
            self._live_effective_engine = None
            self._live_rt_engine_info: dict[str, object] = {}
            self._live_preparing_model = False
            self._live_neural_error = ""
            if not preserve_failure:
                self._live_model_failure = ""
            self._live_swap_fresh = False
            self._live_swap_ready = False
        # A detector that published just before the reset may have cached
        # anchors from the previous provider. Do not erase a newer result.
        with self._det_lock:
            if getattr(self, "_det_worker_stats", {}).get("swap_generation") != self._live_swap_gen:
                self._det_latest = None
                self._live_mesh_latest = None
                self._live_metric_pose = None
                self._live_mesh_depth = None
                self._live_mesh_view = None
                self._live_mesh_captured_at = 0.0
                self._live_det_wakeup_pending = False
        # The in-flight render keeps its own compositor until it finishes.
        self._live_comp = None
        self._live_comp_view = None
        self._live_comp_has_depth = False
        self._live_comp_has_mesh = False
        self._live_fit_debug = {"compositor_state": "none"}
        if self._vcam is not None:
            self._vcam.clear_pending()
        self._vcam_wait_requested = False
        self._last_vcam_frame = None
        self._live_vcam_early_sent.clear()
        self._obs_readback_index = None
        if hasattr(self, "btn_vcam_check"):
            self.btn_vcam_check.setEnabled(False)

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Ô ảnh nguồn: bấm để phóng to; rèm so sánh: kéo trực tiếp trên ảnh."""
        if event.type() in (QEvent.Type.Resize, QEvent.Type.LayoutRequest):
            area = getattr(self, "_compare_scroll", None)
            if area is not None and obj in (area.viewport(), area.widget()):
                self._fit_compare_panel()
        if obj is getattr(self, "cmb_burst_engine", None) and event.type() == QEvent.Type.Wheel:
            # Scrolling the camera panel must not silently switch to a flat paste.
            event.ignore()
            return True
        if obj is getattr(self, "lbl_donor_thumb", None) and event.type() == (
            QEvent.Type.MouseButtonPress
        ):
            self._show_donor_zoom()
            return True
        if obj is getattr(self, "lbl_curtain", None) and event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseMove,
        ):
            press = event.type() == QEvent.Type.MouseButtonPress
            dragging = bool(event.buttons() & Qt.MouseButton.LeftButton)
            if press or dragging:
                self._curtain_drag_to(event.position().x())
                return True
        return super().eventFilter(obj, event)

    def _curtain_drag_to(self, x_px: float) -> None:
        """Đặt vị trí rèm từ toạ độ con trỏ trên ảnh rèm (đồng bộ slider)."""
        pm = self.lbl_curtain.pixmap()
        if pm is None or pm.isNull():
            return
        lw = max(1, self.lbl_curtain.width())
        lh = max(1, self.lbl_curtain.height())
        scale = min(lw / pm.width(), lh / pm.height())
        if scale <= 0:
            return
        disp_w = pm.width() * scale
        x0 = (lw - disp_w) / 2.0
        ratio = (float(x_px) - x0) / disp_w
        value = round(min(1.0, max(0.0, ratio)) * 1000)
        if value != self.slider_curtain.value():
            self.slider_curtain.setValue(value)

    def _show_donor_zoom(self) -> None:
        """Mở cửa sổ phóng to ảnh khuôn mặt nguồn đang chọn (chưa có thì mời chọn)."""
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not Path(donor_str).is_file():
            self._browse_donor_file()
            return
        raw = np.fromfile(donor_str, dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return
        zoom = QDialog(self)
        zoom.setWindowTitle("Ảnh khuôn mặt nguồn")
        lay = QVBoxLayout(zoom)
        lbl = QLabel()
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(lbl)
        self._set_pixmap_fit(lbl, bgr, 480, 480)
        zoom.resize(520, 560)
        zoom.exec()

    def _refresh_donor_thumb(self) -> None:
        if not hasattr(self, "lbl_donor_thumb"):
            return
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not Path(donor_str).is_file():
            self.lbl_donor_thumb.clear()
            self.lbl_donor_thumb.setText("Nguồn")
            return
        try:
            raw = np.fromfile(donor_str, dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                self._set_pixmap_fit(self.lbl_donor_thumb, bgr, 42, 42)
                return
        except OSError:
            pass
        self.lbl_donor_thumb.clear()
        self.lbl_donor_thumb.setText("Nguồn")

    @staticmethod
    def _default_donor_start_dir() -> str:
        from imageguard.core.paths import data_root

        root = data_root()
        for candidate in (
            root / "bo_mau_chuan" / "07_anh_goc_chan_dung",
            root / "demo_output" / "sources",
        ):
            if candidate.is_dir():
                return str(candidate.resolve())
        return ""

    def _browse_donor_file(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh khuôn mặt nguồn (Face-Swap)",
            self._default_donor_start_dir(),
            "Ảnh (*.png *.jpg *.jpeg *.bmp *.webp)",
        )
        if selected:
            p = Path(selected)
            label = f"Tệp đã chọn ({p.name})"
            self.cmb_donor.addItem(label, str(p))
            self.cmb_donor.setCurrentIndex(self.cmb_donor.count() - 1)
            self._refresh_donor_thumb()

    def _get_prepared_donor(
        self, path: Path | None = None, *, label: str = ""
    ) -> PreparedSourceFace | None:
        if path is None:
            donor_str = self.cmb_donor.currentData()
            if not isinstance(donor_str, str) or not donor_str:
                return None
            path = Path(donor_str)
            label = self.cmb_donor.currentText()
        if not path.is_file():
            return None
        key = (str(path.resolve()), int(path.stat().st_mtime_ns))
        cached = self._donor_cache.get(key)
        if cached is not None:
            return cached
        raw = np.fromfile(str(path), dtype=np.uint8)
        bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        prep = prepare_source_face(bgr, label=label)
        self._donor_cache[key] = prep
        return prep

    def _selected_swap_goal(self) -> str:
        val = str(self.cmb_burst_engine.currentData() or "poisson")
        return {
            "neural_hyperswap": "reconstruction",
            "neural_facedancer": "expression",
            "neural_3d_shape": "3d_shape",
            "neural_live_expression": "live_expression",
            "neural_max_identity": "max_identity",
        }.get(val, "identity")

    def _requested_engine(self) -> str:
        val = str(self.cmb_burst_engine.currentData() or "poisson")
        return "neural" if val in (
            "neural",
            "neural_hyperswap",
            "neural_facedancer",
            "neural_3d_shape",
            "neural_live_expression",
            "neural_max_identity",
        ) else "poisson"

    def _selected_engine(self) -> str:
        if self._requested_engine() == "neural":
            from imageguard.evaluation.neural_swap import neural_swap_error

            model_check = {
                "expression": "facedancer",
                "3d_shape": "hififace",
                "live_expression": "ghost",
                "max_identity": "reswapper",
            }.get(self._selected_swap_goal())
            if neural_swap_error(model_check) is None:
                return "neural"
        return "poisson"

    def _get_neural_swapper_and_source(
        self, source_path: Path, *, goal: str | None = None
    ) -> tuple[Any, dict[str, Any], int]:
        from imageguard.evaluation.swap_goals import build_swapper

        eff_goal = goal or self._selected_swap_goal()
        with self._neural_cache_lock:
            entry = self._neural_swappers.get(eff_goal)
            if entry is None:
                swapper, default_boost = build_swapper(eff_goal, allow_fallback=True)
                self._neural_swappers[eff_goal] = (swapper, default_boost)
            else:
                swapper, default_boost = entry
            key = (
                swapper.model,
                str(source_path.resolve()),
                int(source_path.stat().st_mtime_ns),
            )
            prepared = self._neural_donor_cache.get(key)
            if prepared is None:
                raw = np.fromfile(str(source_path), dtype=np.uint8)
                bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("Không giải mã được tệp ảnh mặt nguồn.")
                prepared = swapper.prepare_source(bgr)
                self._neural_donor_cache[key] = prepared
        return swapper, prepared, default_boost

    # --- Live Viewfinder ---
    def _set_vcam_status(self, text: str) -> None:
        if text != self._vcam_status_text:
            self._vcam_status_text = text
            if hasattr(self, "lbl_virtual_cam"):
                self.lbl_virtual_cam.setText(text)
                self.lbl_virtual_cam.setToolTip(text)

    def _on_virtual_cam_toggled(self, checked: bool) -> None:
        if checked:
            if (
                self._live_running.is_set() or _is_virtual_camera_name(self.cmb_camera.currentText())
            ) and not self._check_physical_camera():
                self.chk_virtual_cam.setChecked(False)
                return
            self._set_vcam_status(
                "Virtual camera: bật Camera trực tiếp để phát lên OBS"
            )
        else:
            self._close_virtual_camera()
            if hasattr(self, "btn_meet_cam") and not self._closed:
                self.btn_meet_cam.setEnabled(True)

    def _waiting_board(self, width: int, height: int) -> np.ndarray:
        board = self._vcam_wait_cache.get((width, height))
        if board is None:
            board = self._vcam_wait_cache[(width, height)] = _vcam_waiting_frame(width, height)
        return board

    def _virtual_frame_deadline(self, frame: np.ndarray) -> float:
        now = time.perf_counter()
        expires = now + _VCAM_SMOOTH_HOLD_MAX_S
        if frame is self._last_pasted_frame:
            expires = min(expires, self._last_pasted_at + _VCAM_SMOOTH_HOLD_MAX_S)
        return expires

    def _send_virtual_camera(
        self, frame_bgr: np.ndarray, *, allow_frozen: bool = False,
    ) -> None:
        """Đưa khung cho worker OBS; các khung sau có thể thay khung còn chờ.

        ``allow_frozen`` chỉ dùng cho khung đã ghép đang giữ ngắn hạn khi
        detector trễ: OBS tiếp tục thấy khung đó thay vì chớp bảng chờ đen.
        """
        if self._closed or not self.chk_virtual_cam.isChecked():
            return
        if not self.chk_live_swap.isChecked():
            self._set_vcam_status(
                "Virtual camera: cần bật 'Gắn Deepfake trực tiếp' trước."
            )
            return
        if self._retiring_vcam is not None:
            self._set_vcam_status("Virtual camera: đang đợi phiên trước dừng")
            return
        h, w = frame_bgr.shape[:2]
        out_frame = frame_bgr
        is_waiting = False
        # A queued preview can outlive its source or its hold budget. Recheck
        # the exact cached paste at publication, even when the caller set a flag.
        publishable = self._live_swap_ready
        if allow_frozen:
            now = time.perf_counter()
            publishable = (
                frame_bgr is self._frozen_live_frame(
                    self._live_swap_gen, self._live_processed_seq, allow_guard_holds=True,
                )
                or (
                    not self._live_black_warning
                    and self._last_pasted_frame is not None
                    and frame_bgr is self._last_pasted_frame
                    and self._last_pasted_gen == self._live_swap_gen
                    and 0.0 <= now - self._last_pasted_at <= _VCAM_SMOOTH_HOLD_MAX_S
                )
            )
        if not publishable:
            # Chờ khi chưa có khung ghép mặt hợp lệ hoặc mất dấu quá ngưỡng giữ mượt.
            out_frame = self._waiting_board(w, h)
            is_waiting = True
            self._last_vcam_frame = None
            self.btn_vcam_check.setEnabled(False)
        try:
            if self._vcam is None:
                self._vcam = LatestVirtualCameraPublisher(
                    fps=30, standby=_vcam_waiting_frame, frame_deadline=self._virtual_frame_deadline
                )
            with self._live_neural_lock:
                if self._live_model_failure and not is_waiting:
                    return
                if is_waiting and not self._vcam_wait_requested:
                    # Retire any unread or in-flight paste from before loss
                    # even if recovery replaces the board before the next poll.
                    self._vcam.clear_pending()
                self._vcam.submit(out_frame, waiting=is_waiting)
                self._vcam_wait_requested = is_waiting
        except VirtualCameraError as exc:
            self._virtual_camera_failed(exc)

    def _poll_virtual_camera(self) -> None:
        if self._vcam is None:
            return
        try:
            published = self._vcam.poll()
        except VirtualCameraError as exc:
            self._virtual_camera_failed(exc)
            return
        if published is None:
            return
        # A previous paste may finish sending after a waiting board was
        # requested. It must not re-enable analysis during tracking loss.
        if published.waiting or self._vcam_wait_requested:
            self._last_vcam_frame = None
            self.btn_vcam_check.setEnabled(False)
            waiting_for_face = (
                self._live_face is None and not self._live_neural_busy and self._live_tick_count > 10
            )
            message = "chưa thấy mặt trước camera" if waiting_for_face else "đang chờ khung ghép mặt…"
            self._set_vcam_status(f"Virtual camera: {published.device} · {message}")
            return
        h, w = published.frame.shape[:2]
        self._last_vcam_frame = published.frame
        # Both a new paste and a short hold are valid OBS output. Readiness
        # describes the next render, not the frame confirmed by the sender.
        self.btn_vcam_check.setEnabled(self._vcam_check_worker is None)
        if not self._live_swap_ready:
            # Khung frozen thật đã gửi thành công (waiting=False) nhưng guard
            # đang tạm giữ trạng thái chưa-ready: không báo nhầm là bảng chờ.
            self._set_vcam_status(
                f"Virtual camera: {published.device} ({published.backend}) · "
                f"{w}×{h} · đang giữ khung ghép gần nhất · chọn OBS Virtual Camera trong Meet"
            )
            return
        self._set_vcam_status(
            f"Virtual camera: {published.device} ({published.backend}) · "
            f"{w}×{h} · chọn OBS Virtual Camera trong Meet"
        )

    def _virtual_camera_failed(self, error: VirtualCameraError) -> None:
        self.chk_virtual_cam.setChecked(False)
        self._set_vcam_status(f"Virtual camera lỗi: {sanitize_exception_text(error)}")
        self._show_error(
            "Không phát được Virtual Camera. Kiểm tra driver và ứng dụng đang dùng OBS Virtual Camera."
        )

    def _close_virtual_camera(self) -> None:
        vcam = self._vcam
        self._vcam = None
        self._vcam_wait_requested = False
        self._last_vcam_frame = None
        if hasattr(self, "btn_vcam_check"):
            self.btn_vcam_check.setEnabled(False)
        if vcam is not None and not vcam.close(timeout=0.0):
            self._retiring_vcam = vcam
            self._vcam_retire_timer.start()
        status = "đang giải phóng thiết bị" if self._retiring_vcam is not None else "đã dừng"
        self._set_vcam_status(f"Virtual camera: {status}")

    def _poll_retiring_virtual_camera(self) -> None:
        if self._retiring_vcam is not None and not self._retiring_vcam.close(timeout=0.0):
            return
        self._retiring_vcam = None
        self._vcam_retire_timer.stop()
        self._set_vcam_status("Virtual camera: đã dừng")

    def _start_meet_camera(self) -> None:
        """Một nút: gắn Deepfake + phát Virtual Camera + mở camera chính."""
        if self._closed or self._worker is not None or (
            self._cam_reader_thread is not None and not self._live_running.is_set()
        ):
            return
        donor = self.cmb_donor.currentData()
        if not isinstance(donor, str) or not Path(donor).is_file():
            self._show_error(
                "Chọn ảnh khuôn mặt nguồn trước khi bật Deepfake Camera cho Meet."
            )
            return
        if not self._check_physical_camera():
            return
        if not self.chk_live_swap.isChecked():
            self.chk_live_swap.setChecked(True)
        if not self.chk_virtual_cam.isChecked():
            self.chk_virtual_cam.setChecked(True)
        if not self.chk_virtual_cam.isChecked():
            return
        if not self._live_timer.isActive() and not self._live_opening:
            self.start_live_preview()
        if self._live_timer.isActive() or self._live_opening:
            self.btn_meet_cam.setEnabled(False)
            self._set_vcam_status(
                "Virtual camera: đang chuẩn bị phát · trong Meet chọn OBS Virtual Camera"
            )

    def _run_vcam_self_check(self) -> None:
        if self._vcam_check_worker is not None:
            return
        frame = self._last_vcam_frame
        if frame is None:
            self.lbl_vcam_check.setText(
                "Chờ khung đã gắn mặt sẵn sàng rồi bấm Kiểm tra lại."
            )
            return
        warming = bool(
            self._live_preparing_model
            or (
                self.chk_live_swap.isChecked()
                and self._live_running.is_set()
                and self._live_model_process.warm_status().get("state") == "warming"
            )
        )
        if warming:
            self.lbl_vcam_check.setStyleSheet("")
            self.lbl_vcam_check.setToolTip("")
            self.lbl_vcam_check.setText(
                "Đang chuẩn bị mô hình gắn mặt — chờ xong rồi bấm kiểm tra lại."
            )
            return
        self.btn_vcam_check.setEnabled(False)
        use_readback = bool(self.chk_virtual_cam.isChecked() and self._vcam is not None)
        sample_frames = _vcam_check_frame_count() if use_readback else 1
        self.lbl_vcam_check.setStyleSheet("")
        self.lbl_vcam_check.setToolTip("")
        self.lbl_vcam_check.setText(
            f"Đang đọc lại OBS Virtual Camera và chấm tối đa {sample_frames} khung "
            "bằng model…"
            if use_readback
            else "Đang chấm khung bằng model…"
        )
        physical_count = _physical_camera_count()
        cancel = threading.Event()
        self._vcam_check_cancel = cancel
        worker = _VcamCheckWorker(
            frame,
            self._svc.cfg,
            None,
            readback=use_readback,
            readback_start_index=physical_count if physical_count > 0 else 2,
            readback_skip_index=self._current_camera_index(),
            preferred_readback_index=self._obs_readback_index,
            sample_frames=sample_frames,
            cancel=cancel,
        )
        progress_signal = getattr(worker.signals, "progress", None)
        if progress_signal is not None:
            progress_signal.connect(self._on_vcam_check_progress)
        worker.signals.finished.connect(self._on_vcam_check_done)
        worker.signals.failed.connect(self._on_vcam_check_failed)
        self._vcam_check_worker = worker
        self._vcam_pool.start(worker)

    def _on_vcam_check_progress(self, message: str) -> None:
        if self._closed or self._vcam_check_worker is None:
            return
        self.lbl_vcam_check.setText(message)

    def _on_vcam_check_done(self, payload: object) -> None:
        if self._closed:
            return
        self._vcam_check_worker = None
        self._vcam_check_cancel = None
        source = "submitted"
        readback_index: int | None = None
        if isinstance(payload, tuple) and len(payload) == 2:
            result, _analyzer = payload
        elif isinstance(payload, tuple) and len(payload) >= 4:
            result, _analyzer, source, readback_index = payload[:4]
        else:
            result = payload
        # Không cache analyzer/session model vào tiến trình UI (tránh giữ
        # 1,2–1,8 GB RSS sau lần tự kiểm tra).
        self._vcam_check_analyzer = None
        if readback_index is not None:
            self._obs_readback_index = int(readback_index)
        self.btn_vcam_check.setEnabled(self._last_vcam_frame is not None)
        verdict = getattr(result, "verdict", None)
        key = getattr(verdict, "value", verdict) if verdict is not None else "inconclusive"
        label = strings.VERDICT_LABEL.get(key, key)
        outcomes = list(getattr(result, "outcomes", []) or [])
        scores: list[str] = []
        for outcome in outcomes:
            score = getattr(outcome, "score", None)
            spec = getattr(outcome, "spec", "")
            if score is None:
                continue
            text = f"{_VCAM_SHORT_SPEC.get(spec, spec)}={score:.2f}".replace(".", ",")
            if hasattr(outcome, "verdict"):
                short = _VCAM_SHORT_VERDICT.get(
                    _vcam_verdict_str(getattr(outcome, "verdict", None)), ""
                )
                if short:
                    text += f" ({short})"
            scores.append(text)
        source_label = "khung OBS" if source == "obs_readback" else "trước OBS"
        used = getattr(result, "frames_used", None)
        analyzed = getattr(result, "frames_analyzed", None)
        count_txt = ""
        if (
            isinstance(analyzed, int)
            and analyzed > 1
            and isinstance(used, int)
        ):
            count_txt = f" · {used}/{analyzed} khung"
        notes = [str(note) for note in (getattr(result, "notes", None) or ()) if note]
        self.lbl_vcam_check.setText(
            f"Tự kiểm tra ({source_label}{count_txt}): {label}"
            + (" · " + " · ".join(scores) if scores else "")
            + (" · " + " · ".join(notes) if notes else "")
        )
        tip_lines = [
            "Nguồn: "
            + (
                "OBS Virtual Camera readback"
                if source == "obs_readback"
                else "khung gửi trước OBS (fallback)"
            )
        ]
        if isinstance(used, int) and isinstance(analyzed, int):
            tip_lines.append(f"Khung hợp lệ: {used}/{analyzed}")
        for outcome in outcomes:
            spec = getattr(outcome, "spec", "")
            o_key = _vcam_verdict_str(getattr(outcome, "verdict", None))
            o_label = strings.VERDICT_LABEL.get(o_key, o_key or "không rõ")
            score = getattr(outcome, "score", None)
            score_txt = (
                f" = {score:.2f}".replace(".", ",") if score is not None else ""
            )
            tip_lines.append(f"{spec}: {o_label}{score_txt}")
        degraded = list(getattr(result, "degraded", None) or ())
        if degraded:
            tip_lines.append("Model degraded: " + ", ".join(str(d) for d in degraded))
        detail = str(getattr(result, "readback_detail", "") or "")
        if getattr(result, "fallback_from_readback", False):
            tip_lines.append(
                "Không đọc lại được OBS — kết quả chỉ từ khung gửi trước OBS"
            )
            if detail:
                tip_lines.append(f"Chi tiết đọc OBS: {detail}")
        self.lbl_vcam_check.setToolTip("\n".join(tip_lines))
        color = strings.VERDICT_COLOR.get(key)
        if color:
            self.lbl_vcam_check.setStyleSheet(
                f"color: {color}; font-weight: 600;"
            )

    def _on_vcam_check_failed(self, message: str) -> None:
        if self._closed:
            return
        self._vcam_check_worker = None
        self._vcam_check_cancel = None
        self.btn_vcam_check.setEnabled(self._last_vcam_frame is not None)
        self.lbl_vcam_check.setStyleSheet("")
        self.lbl_vcam_check.setToolTip("")
        self.lbl_vcam_check.setText(f"Tự kiểm tra lỗi: {message}")

    def _toggle_live(self) -> None:
        if self._live_timer.isActive() or self._live_opening or self._pending_camera_index is not None:
            self.stop_live_preview()
        else:
            self.start_live_preview()

    def _kick_mesh_prewarm(self) -> None:
        """Dựng sẵn video-mode FaceMeshTracker ở thread nền lúc chưa có tải.

        Native creation của mediapipe cần CPU/GIL không bị tranh chấp; nếu để
        detection worker tự dựng giữa lúc inference+composite đang saturated thì
        creation không bao giờ hoàn thành (starvation) — detection chết, compositor
        paste đóng băng theo texture. Prewarm chạy lúc dialog mở / live stop,
        khi pipeline chưa hoặc không còn tải.
        """
        if os.getenv("IMAGEGUARD_DISABLE_MESH_PREWARM") == "1":
            return
        with self._mesh_prewarm_lock:
            if self._closed or self._mesh_prewarmed_video is not None:
                return
            if self._mesh_prewarm_thread is not None and self._mesh_prewarm_thread.is_alive():
                return
            self._mesh_prewarm_failed = False

        def _work() -> None:
            tracker = None
            try:
                from imageguard.evaluation.face_mesh import FaceMeshTracker

                tracker = FaceMeshTracker(track_view=True)
            except Exception:
                logging.getLogger(__name__).debug("Mesh prewarm unavailable", exc_info=True)
            with self._mesh_prewarm_lock:
                self._mesh_prewarm_failed = tracker is None
                self._mesh_prewarm_done_at = time.perf_counter()
                if not self._closed and self._mesh_prewarmed_video is None:
                    self._mesh_prewarmed_video = tracker
                elif tracker is not None:
                    with contextlib.suppress(Exception):
                        tracker.close()

        th = threading.Thread(target=_work, daemon=True, name="MeshPrewarm")
        with self._mesh_prewarm_lock:
            self._mesh_prewarm_thread = th
        th.start()

    def start_live_preview(self) -> None:
        if (
            self._worker is not None
            or self._closed
            or self._cam_reader_thread is not None
            or self._live_timer.isActive()
            or self._live_opening
        ):
            return
        self.btn_expand_compare.setChecked(False)
        self.lbl_err.hide()
        if self.chk_virtual_cam.isChecked() and not self._check_physical_camera():
            return
        idx = self._current_camera_index()
        label = self.cmb_camera.currentData(_CAMERA_LABEL_ROLE) or self.cmb_camera.currentText()
        virtual_input = _is_virtual_camera_name(label)
        if virtual_input:
            names = friendly_camera_names()
            if not 0 <= idx < len(names) or label != format_camera_label(idx, names):
                self._show_error("Nguồn camera đã thay đổi. Bấm Dò thiết bị rồi chọn lại.")
                return
            if self._retiring_vcam is not None:
                self._show_error("Studio đang nhả OBS Virtual Camera. Bấm F8 khi đã dừng phát.")
                return
        self._idle_model_timer.stop()
        self._live_opening = True
        self._trt_progress_timer.stop()
        # The detector can consume the first frame before Qt's first preview tick.
        self._live_mesh_requested = (
            self.chk_live_swap.isChecked() and self._live_realtime_fast()
            and self._requested_engine() == "neural"
        )
        if self._live_mesh_requested:
            self._kick_mesh_prewarm()
        self._live_open_gen += 1
        gen = self._live_open_gen
        self._live_running.set()
        try:
            target_threads = _live_cv_threads()
            prev_threads = int(cv2.getNumThreads())
            if prev_threads > target_threads:
                cv2.setNumThreads(target_threads)
                self._live_prev_cv_threads = prev_threads
            else:
                self._live_prev_cv_threads = None
        except Exception:  # noqa: BLE001 - tối ưu CPU tùy chọn, fail-open
            self._live_prev_cv_threads = None
        with self._cam_frame_lock:
            self._cam_latest_frame = None
            self._cam_latest_at = 0.0
            self._cam_frame_seq = 0
            self._cam_lost_through = -1
            self._cam_reseed_through = -1
        self._live_black_warning = False
        self._live_processed_seq = 0
        self._live_rendered_det_seq = -1
        self._last_pasted_seq = -1
        self._live_last_submit_at = 0.0
        with self._det_lock:
            self._det_worker_stats = {}
            self._det_latest = None
            self._live_mesh_latest = None
            self._live_metric_pose = None
            self._live_mesh_view = None
            self._live_mesh_depth = None
            self._live_det_wakeup_pending = False
        self._live_swap_ready = False
        self._last_vcam_frame = None
        self.btn_live.setText(strings.LIVE_DEMO_STOP)
        self.lbl_live.setText("Đang chờ hình từ camera…")
        self.lbl_telemetry.setText(f"Đang mở camera [{idx}]…")
        self._first_frame_timer.start()

        fast_usb = (
            sys.platform == "win32" and not virtual_input and self._live_mesh_requested
            and self.cmb_swap_provider.currentData() == "cuda"
        )

        def _cam_worker() -> None:
            cap = None
            controls = contextlib.ExitStack()
            try:
                # A virtual DirectShow index may identify a physical webcam
                # in Media Foundation. Never fall back across backends here.
                cap = (
                    cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    if virtual_input and sys.platform == "win32" else _open_capture(idx)
                )
                if self._closed or gen != self._live_open_gen:
                    return
                if not cap.isOpened():
                    self._live_cam_failed.emit(
                        gen,
                        f"Không mở được camera index={idx}. Kiểm tra xem Google Meet "
                        "hoặc ứng dụng khác có đang giữ webcam không (trong Meet hãy "
                        "chuyển sang OBS Virtual Camera trước).",
                    )
                    return
                if (
                    self._closed
                    or not self._live_running.is_set()
                    or gen != self._live_open_gen
                ):
                    return
                if fast_usb:
                    from imageguard.ingest.live_exposure import fast_usb_exposure

                    controls.enter_context(fast_usb_exposure(cap, idx))
                self._live_cam_opened.emit(gen)
                consec_fail = 0
                dark_count = 0
                dark_since = 0.0
                reported = False
                while (
                    self._live_running.is_set()
                    and not self._closed
                    and gen == self._live_open_gen
                ):
                    ok, frame = cap.read()
                    if self._closed or gen != self._live_open_gen:
                        break
                    if ok and _is_valid_bgr_frame(frame):
                        consec_fail = 0
                        captured = time.perf_counter()
                        if not has_camera_signal(frame):
                            # Some drivers return full-rate black BGR behind a
                            # closed shutter. Never schedule detection on it.
                            if not dark_count:
                                dark_since = captured
                            dark_count += 1
                            limit = _BLACK_LOSS_FRAMES if self._cam_frame_seq else _BLACK_WARMUP_FRAMES
                            if not reported and (
                                dark_count >= limit or (dark_count >= 2 and captured - dark_since >= 0.5)
                            ):
                                with self._cam_frame_lock:
                                    if gen != self._live_open_gen or not self._live_running.is_set():
                                        break
                                    self._cam_lost_through = self._cam_frame_seq
                                    self._cam_latest_frame = None
                                    self._cam_latest_at = 0.0
                                reported = True
                                self._live_cam_black.emit(gen, frame.shape[1], frame.shape[0])
                            if dark_count == _LIVE_FOREGROUND_LOST_FRAMES:
                                # These missing observations never enter the
                                # detector, so preserve its reseed threshold here.
                                with self._cam_frame_lock:
                                    if gen != self._live_open_gen or not self._live_running.is_set():
                                        break
                                    self._cam_reseed_through = self._cam_frame_seq
                            continue
                        dark_count = 0
                        reported = False
                        with self._cam_frame_lock:
                            if gen != self._live_open_gen:
                                break
                            self._cam_latest_frame = frame
                            self._cam_latest_at = captured
                            self._cam_frame_seq += 1
                            self._cam_frame_cond.notify_all()
                        # Wake the UI on the camera's own cadence instead of
                        # waiting for the next 16 ms poll tick (phase jitter).
                        self._live_cam_frame_ready.emit(gen)
                    else:
                        consec_fail += 1
                        if consec_fail >= 45:
                            self._live_cam_failed.emit(
                                gen,
                                f"Camera index={idx} ngừng trả khung hình (đang bị ứng "
                                "dụng khác chiếm hoặc đã ngắt kết nối).",
                            )
                            break
                        time.sleep(0.03)
            except Exception as exc:  # noqa: BLE001 - thiết bị lỗi hiển thị gọn
                if not self._closed and gen == self._live_open_gen:
                    with contextlib.suppress(RuntimeError):
                        self._live_cam_failed.emit(
                            gen,
                            f"Lỗi camera index={idx}: {sanitize_exception_text(exc)}",
                        )
            finally:
                # VideoCapture is opened, read and released by the same thread.
                controls.close()
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        logging.getLogger(__name__).debug("Camera release failed", exc_info=True)
                if not self._closed:
                    with contextlib.suppress(RuntimeError):  # Qt may be closing the dialog
                        self._live_cam_released.emit()

        try:
            t = threading.Thread(target=_cam_worker, name="LiveCameraReader", daemon=True)
            t.start()
            self._cam_reader_thread = t
            det_t = threading.Thread(
                target=self._det_worker, args=(gen,), name="LiveFaceDetector", daemon=True
            )
            det_t.start()
            self._det_thread = det_t
        except (OSError, RuntimeError):
            # A started reader releases its own capture. An unstarted one
            # will never signal release, so only publish it after start().
            self._det_thread = None
            self.stop_live_preview()
            self._show_error("Không thể khởi động luồng camera hoặc dò mặt. Hãy thử mở lại camera.")
            return
        self._live_priority.enter_context(live_process_priority())
        # Only a previously warmed session may prepare the donor during open.
        if self._live_mesh_requested and self._selected_swap_goal() != "expression":
            donor = self.cmb_donor.currentData()
            if isinstance(donor, str) and donor:
                if self._live_model_process.warmup_started:
                    self._schedule_live_neural_swap(Path(donor), prepare_only=True)
                elif (
                    not self._live_restore_enabled()
                    and os.getenv("IMAGEGUARD_SWAP_PROVIDER", "cpu").strip().lower()
                    in _GPU_PREFETCH_PROVIDERS
                    and os.getenv("IMAGEGUARD_LIVE_WEIGHT_PREFETCH", "1") == "1"
                ):
                    self._live_model_process.prefetch_weights()

    @Slot()
    def _on_first_frame_timeout(self) -> None:
        if self._closed or not self._live_running.is_set() or self._cam_frame_seq:
            return
        idx = self._current_camera_index()
        self.stop_live_preview()
        self._show_error(
            f"Camera [{idx}] chưa trả hình sau 10 giây. Kiểm tra quyền camera, "
            "đóng ứng dụng đang dùng webcam rồi thử lại khi thiết bị đã được nhả."
        )

    @Slot(int, int, int)
    def _on_live_cam_black(self, gen: int, width: int, height: int) -> None:
        if self._closed or gen != self._live_open_gen or not self._live_running.is_set():
            return
        self._first_frame_timer.stop()
        # Discard pre-loss work, including queued render/preview completions.
        # Keep the device open for automatic recovery and retain provider errors.
        self._clear_live_swap(preserve_failure=True)
        self._live_face = None
        self._last_raw_frame = None
        self._live_rates = _LiveFrameRates()
        self._live_fps = 0.0
        self._live_tick_count = 0
        self._live_black_warning = True
        self._live_telemetry_vals = (0.0, 0.0, 0.0, "")
        self.lbl_warning.hide()
        self.lbl_live.setText("Đang chờ tín hiệu camera…")
        self.lbl_telemetry.setText("Camera trả ảnh đen. Kiểm tra nắp che và ánh sáng.")
        if self.chk_virtual_cam.isChecked() and self.chk_live_swap.isChecked():
            self._send_virtual_camera(self._waiting_board(width, height))

    @Slot(int)
    def _on_live_cam_frame_ready(self, gen: int) -> None:
        if gen == self._live_open_gen and self._first_frame_timer.isActive():
            self._first_frame_timer.stop()
        if (
            self._closed
            or gen != self._live_open_gen
            or not self._live_timer.isActive()
            or not self._live_running.is_set()
            or self._live_render_job is not None
        ):
            return
        with self._cam_frame_lock:
            seq = self._cam_frame_seq
        if seq == self._live_processed_seq:
            return
        self._on_live_tick()

    @Slot(int)
    def _on_live_cam_opened(self, gen: int) -> None:
        if (
            self._closed
            or not self._live_running.is_set()
            or gen != self._live_open_gen
        ):
            return
        self._live_opening = False
        self._live_tick_count = 0
        self._live_rates = _LiveFrameRates()
        self._live_fps = 0.0
        self._live_face = None
        self._live_timer.start()

    @Slot(int, str)
    def _on_live_cam_failed(self, gen: int, message: str) -> None:
        if gen != self._live_open_gen or self._closed:
            return
        self.stop_live_preview()
        self._show_error(message)

    @Slot()
    def _on_live_cam_released(self) -> None:
        self._cam_reader_thread = None
        if self._closed:
            return
        if self.lbl_live.text() == strings.LIVE_DEMO_PREVIEW_STOPPING:
            self.lbl_live.setText(strings.LIVE_DEMO_PREVIEW_STOPPED)
        self.btn_live.setText(strings.LIVE_DEMO_START)
        self.btn_live.setEnabled(self._worker is None)
        self.btn_meet_cam.setEnabled(True)
        self._resume_camera_switch()

    def stop_live_preview(self) -> None:
        self._first_frame_timer.stop()
        if self._pending_camera_index is not None:
            self.lbl_telemetry.setText(strings.CAMERA_LIVE_IDLE)
        self._pending_camera_index = None
        self._idle_model_timer.stop()
        was_live = (
            self._live_running.is_set() or self._live_timer.isActive() or self._live_opening
        )
        model_failed = bool(self._live_model_failure)
        self._live_running.clear()
        self._live_priority.close()
        prev_threads = getattr(self, "_live_prev_cv_threads", None)
        if prev_threads is not None:
            with contextlib.suppress(Exception):
                cv2.setNumThreads(int(prev_threads))
            self._live_prev_cv_threads = None
        self._live_mesh_requested = False
        self._live_opening = False
        self._live_open_gen += 1
        with self._cam_frame_lock:
            self._cam_latest_frame = None
            self._cam_latest_at = 0.0
            self._cam_frame_cond.notify_all()
        self._live_timer.stop()
        self._sync_timer.stop()
        self._last_raw_frame = None
        self._live_rendered_det_seq = -1
        self._live_last_submit_at = 0.0
        with self._det_lock:
            self._det_latest = None
            self._live_mesh_latest = None
            self._live_metric_pose = None
            self._live_mesh_view = None
            self._live_mesh_depth = None
            self._live_det_wakeup_pending = False
        self._live_face = None
        self._reset_live_swap()
        if was_live and not self._closed:
            # Giữ tiến trình bộ đệm dùng chung còn khỏe để bật lại camera tức thì
            # (kể cả khi một khung ~50 ms đang chạy dở sẽ xong ngay sau đó); chỉ hủy
            # nếu tiến trình lỗi hoặc thuộc phiên độc lập.
            keep_cached = (
                getattr(self, "_live_model_shared", False)
                and self._live_model_process.is_healthy()
                and not model_failed
            )
            if not keep_cached:
                self._retire_live_model()
        releasing = self._cam_reader_thread is not None
        if was_live:
            self._live_telemetry_vals = (0.0, 0.0, 0.0, "")
            self.lbl_live.setText(
                strings.LIVE_DEMO_PREVIEW_STOPPING if releasing else strings.LIVE_DEMO_PREVIEW_STOPPED
            )
            self.lbl_telemetry.setText(strings.CAMERA_LIVE_IDLE)
            self.lbl_warning.clear()
            self.lbl_warning.hide()
            self.lbl_warning.setStyleSheet(_LIVE_WARN_STYLE_AMBER)
            self._refresh_ep_pill_from_cache()
        self.btn_meet_cam.setEnabled(not releasing)
        self.btn_live.setText(strings.LIVE_DEMO_START)
        self.btn_live.setEnabled(not releasing and self._worker is None)
        self._close_virtual_camera()
        if not self._closed and self.chk_live_swap.isChecked():
            self._kick_mesh_prewarm()

    def _live_hand_pause_active_locked(self) -> bool:
        """Keep the last clean texture briefly while a hand covers the face."""
        if not self._live_hand_blocks_model or self._live_neural_result is None:
            return False
        # A rejected reply must not restart the pause for an older face.
        texture_gen, _, origin = self._live_comp_texture
        if texture_gen != self._live_swap_gen:
            origin = _texture_origin(self._live_neural_meta)
        return (
            origin is not None
            and time.perf_counter() - origin < _live_hand_pause_max_s()
        )

    def _schedule_live_neural_swap(
        self, source_path: Path, engine_mode: str = "neural", *, prepare_only: bool = False,
    ) -> None:
        # Camera ticks can advance several times per detection. Do not start
        # another thread and prepare the donor over IPC for a consumed image.
        candidate = None
        if self._live_mesh_requested and not prepare_only:
            with self._det_lock:
                candidate = self._det_latest
        with self._live_neural_lock:
            if self._closed or self._live_model_failure or not self._live_running.is_set():
                return
            if candidate is not None and candidate[1] is self._live_neural_last_input:
                return
            if not prepare_only and self._live_hand_pause_active_locked():
                return
            gen_now = self._live_swap_gen
            model_process = self._live_model_process

        # Snapshot widget options here on the GUI thread before starting work.
        swap_goal = self._selected_swap_goal()
        use_rt = self._live_realtime_fast()
        restore = self._live_restore_enabled()
        donor_label = self.cmb_donor.currentText()
        blend_mode, smooth_skin = self.cmb_blend.currentData()

        def _run() -> None:
            err_msg = ""
            swapped_out: np.ndarray | None = None
            new_pts: np.ndarray | None = None
            new_mask: np.ndarray | None = None
            meta_out: dict[str, Any] = {}
            process_failed = False
            did_model_call = False
            skipped_pose_seq = -1
            try:
                with self._live_neural_lock:
                    if self._closed or gen_now != self._live_swap_gen:
                        return
                    engine = self._live_effective_engine
                    last_input = self._live_neural_last_input
                if not source_path.is_file():
                    err_msg = "Chưa chọn ảnh khuôn mặt nguồn hợp lệ."
                    return
                if engine is None:
                    engine = engine_mode
                    if engine == "neural":
                        from imageguard.evaluation.neural_swap import neural_swap_error

                        model_check = "facedancer" if swap_goal == "expression" else None
                        if neural_swap_error(model_check) is not None:
                            # A flat paste is an explicit mode, never an AI fallback.
                            err_msg = "Chưa có mô hình AI phù hợp. Hãy kiểm tra mô hình hoặc chọn lại."
                            process_failed = True
                            return
                    with self._live_neural_lock:
                        if self._closed or gen_now != self._live_swap_gen:
                            return
                        self._live_effective_engine = engine
                if prepare_only:
                    if engine != "neural" or not use_rt:
                        return
                else:
                    with self._det_lock:
                        if self._det_latest is None or self._det_latest[2] is None:
                            return
                        # A preceding job can select this very observation
                        # after its own preparation, while this job is queued.
                        if self._det_latest[1] is last_input:
                            return
                did_model_call = True
                if engine == "poisson":
                    prep = self._get_prepared_donor(source_path, label=donor_label)
                    if prep is None:
                        return
                elif use_rt:
                    rt = self._get_realtime_swapper(
                        source_path, goal=swap_goal, fast=use_rt, restore=restore,
                        generation=gen_now, model_process=model_process,
                        prepare_only=prepare_only,
                    )
                    if prepare_only:
                        return
                else:
                    model_process.prepare_full(source_path, swap_goal, gen_now)
                # Render every engine against the same confirmed target. If the
                # foreground is lost, another detector pass on the full image
                # could turn an unrelated face into the swap target.
                # Preparation can take seconds. Select the camera frame after it returns.
                with self._cam_frame_lock:
                    newest_seq = self._cam_frame_seq
                with self._det_lock:
                    selected = self._det_latest
                    observation = self._live_mesh_latest
                    view = self._live_mesh_view
                    depth = self._live_mesh_depth
                    metric_pose = self._live_metric_pose
                    mesh_captured_at = self._live_mesh_captured_at
                if selected is None or selected[2] is None or not 0 <= newest_seq - selected[0] <= _LIVE_MAX_DET_LAG_FRAMES:
                    return
                snap_seq, snap, face_detection = selected
                mesh = (
                    observation[2]
                    if observation is not None and observation[0] == snap_seq and observation[1] is snap
                    else None
                )
                with self._live_neural_lock:
                    if (
                        self._closed or not self._live_running.is_set()
                        or gen_now != self._live_swap_gen or snap is self._live_neural_last_input
                        # The newest frame may be covered since preparation began.
                        or self._live_hand_pause_active_locked()
                    ):
                        return
                    self._live_neural_last_input = snap
                if engine == "poisson":
                    swapped_out, meta_out = synthesize_face_swap_prepared(
                        snap,
                        prep,
                        blend_mode=blend_mode,
                        smooth_skin=smooth_skin,
                        detect_max_side=640,
                        preserve_glasses=True,
                        glasses_mode="full",
                        face_detection=face_detection,
                    )
                    new_pts = np.asarray(face_detection[2], dtype=np.float32)
                elif use_rt:
                    if (
                        mesh is not None and metric_pose is not None and mesh_captured_at > 0.0
                        and not 0.0 <= time.perf_counter() - mesh_captured_at <= _LIVE_MESH_MAX_AGE_S
                    ):
                        # Preparation can outlast the pose even if camera
                        # capture stalls and the sequence gap stays small.
                        skipped_pose_seq = snap_seq
                        return
                    if (
                        self._live_mesh_requested and metric_pose_enabled()
                        and not getattr(self, "_det_worker_stats", {}).get("mesh_failed")
                        and (mesh is None or metric_pose is None or depth is None or view is None)
                    ):
                        # The compositor cannot use a 2D result in metric mode.
                        # Leave any pending fitted result intact and skip inference.
                        skipped_pose_seq = snap_seq
                        return
                    # The live compositor already renders the aligned crop on
                    # a newer camera frame, so it doesn't need a first RGB paste.
                    # Pair the time with this mesh, not the newest camera image.
                    fit_args: dict[str, Any] = {}
                    if mesh is not None:
                        if metric_pose is not None:
                            fit_args["metric_pose"] = metric_pose
                        if mesh_captured_at > 0.0 and math.isfinite(mesh_captured_at):
                            fit_args["captured_at"] = mesh_captured_at
                    started = time.perf_counter()
                    swapped_out, meta_out = rt.swap(
                        snap, crop_only=True, mesh_landmarks=mesh, face_detection=face_detection,
                        **fit_args,
                    )
                    if swapped_out is not None and mesh is not None:
                        if metric_pose is not None:
                            meta_out["model_round_trip_ms"] = (time.perf_counter() - started) * 1000.0
                        # The detector and compositor share the same anchor set.
                        meta_out["mesh_landmarks"] = mesh
                        if view is not None:
                            meta_out["mesh_view"] = view
                        if depth is not None:
                            meta_out["mesh_depth"] = depth
                    if swapped_out is None:
                        gate_r = meta_out.get("gate_reason")
                        if gate_r == "invalid_metric_pose":
                            skipped_pose_seq = snap_seq
                        if gate_r and gate_r not in ("ok", "no_mask"):
                            err_msg = (
                                _TRACKING_VISIBILITY
                                if gate_r in ("yaw", "yaw+occlusion", "small_face")
                                else ""
                            )
                elif restore:
                    swapped_out, meta_out = model_process.swap_full(snap, face_detection, restore=True)
                else:
                    swapped_out, meta_out = model_process.swap_full(snap, face_detection)
                if swapped_out is not None:
                    meta_out["source_seq"] = snap_seq
                    # The selected detection and timestamp were published together
                    # under _det_lock. The camera can advance during the swap.
                    meta_out["source_captured_at"] = mesh_captured_at
                    meta_out["inference_finished_at"] = time.perf_counter()
                if swapped_out is not None and new_pts is None and meta_out.get("landmarks"):
                    new_pts = np.asarray(meta_out["landmarks"], dtype=np.float32)
                raw_m = meta_out.get("maskf") if swapped_out is not None else None
                if isinstance(raw_m, np.ndarray) and raw_m.shape[:2] == snap.shape[:2]:
                    new_mask = raw_m
            except LiveModelProcessError as exc:
                err_msg = str(exc)
                process_failed = True
            except Exception as exc:  # noqa: BLE001 - không làm đơ luồng live
                err_msg = sanitize_exception_text(exc)
                if _is_fatal_provider_error(err_msg):
                    process_failed = True
            finally:
                with self._live_neural_lock:
                    if (
                        not self._closed
                        and self._live_running.is_set()
                        and gen_now == self._live_swap_gen
                    ):
                        if skipped_pose_seq >= 0 and self._live_skipped_pose_seq < 0:
                            self._live_skipped_pose_seq = skipped_pose_seq
                        if swapped_out is not None:
                            # Render can trail the worker. Keep the first missed
                            # pose on each side of the pending result until it
                            # becomes eligible for the displayed capture.
                            if self._live_gap_before_pending < 0:
                                self._live_gap_before_pending = self._live_skipped_pose_seq
                            self._live_skipped_pose_seq = -1
                            trip = meta_out.get("model_round_trip_ms")
                            if trip is not None:
                                last = self._live_neural_meta.get("model_round_trip_ewma_ms", trip)
                                meta_out["model_round_trip_ewma_ms"] = 0.75 * last + 0.25 * trip
                            self._live_neural_source_ref = weakref.ref(snap) if trip is not None else None
                            self._live_neural_result = swapped_out
                            self._live_neural_mask = new_mask
                            self._live_neural_prev_pts = new_pts
                            self._live_neural_meta = meta_out
                            self._live_swap_fresh = True
                            self._live_preparing_model = False
                            if meta_out.get("model_round_trip_ewma_ms", math.inf) <= _LIVE_SYNC_MAX_MS:
                                # Queued to the UI thread. A ready crop should
                                # not have to wait for the next 16 ms poll.
                                self._live_det_ready.emit(self._live_open_gen)
                        elif did_model_call or err_msg or process_failed:
                            self._live_preparing_model = False
                        self._live_neural_error = err_msg
                        if process_failed:
                            self._live_model_failure = err_msg
                            self._live_neural_result = None
                            self._live_swap_fresh = False
                            publisher = self._vcam
                            if publisher is not None:
                                publisher.clear_pending()

        with self._live_neural_lock:
            if self._closed or gen_now != self._live_swap_gen or not self._live_running.is_set():
                return
            if (
                self._live_neural_result is None
                and not self._live_neural_error
                and not self._live_model_failure
            ):
                self._live_preparing_model = engine_mode == "neural"
            self._live_neural_pending = _run
            if self._live_neural_busy:
                return
            self._live_neural_busy = True
            if self._live_neural_thread is not None and self._live_neural_thread.is_alive():
                self._live_neural_wakeup.notify()
                return
            self._live_neural_thread = threading.Thread(
                target=self._run_live_neural_worker, name="LiveNeuralSwapWorker", daemon=True
            )
            self._live_neural_thread.start()

    def _run_live_neural_worker(self) -> None:
        while True:
            with self._live_neural_wakeup:
                if (
                    self._live_neural_pending is None and not self._closed
                    and not self._live_model_failure and self._live_running.is_set()
                ):
                    # The slot remains latest-only. Idle time is not model work.
                    self._live_neural_busy = False
                    self._live_preparing_model = False
                    self._live_neural_wakeup.wait(timeout=_LIVE_WORKER_IDLE_S)
                pending = self._live_neural_pending
                self._live_neural_pending = None
                if (
                    pending is None or self._closed or self._live_model_failure
                    or not self._live_running.is_set()
                ):
                    self._live_neural_busy = False
                    # Retire under the submit lock, before another request can
                    # observe this thread as alive after its final dequeue.
                    self._live_neural_thread = None
                    return
            pending()
            del pending

    def _live_realtime_fast(self) -> bool:
        """Chế độ 'Nhanh' cho live viewfinder: HyperSwap-256 + mask XSeg + pha Laplacian
        (~2 fps cập nhật mặt trên CPU thay vì ~0,2 fps của pipeline đầy đủ). Mặc định bật;
        tắt để dùng pipeline đầy đủ khi cần chất lượng tối đa (F5/F9 luôn dùng pipeline đầy đủ)."""
        cb = getattr(self, "chk_live_fast", None)
        return bool(cb.isChecked()) if cb is not None else True

    def _live_restore_enabled(self) -> bool:
        """Lấy lựa chọn phục hồi mặt trên luồng giao diện."""
        cb = getattr(self, "chk_live_restore", None)
        return bool(cb.isChecked()) if cb is not None else False

    def _live_compositor(self):
        if self._live_comp is None:
            from imageguard.evaluation.tracker_compositor import (
                FaceTrackerCompositor,
            )

            self._live_comp = FaceTrackerCompositor(
                max_jump=1.15,
                smooth=True,
                max_missed_frames=2,
                hold_grace=6,
                # Adjacent model outputs can have different lip and glasses
                # positions even after a rigid alignment. Use one texture live.
                fade_seconds=0.0,
                live_relight=True,
                parallel_lenses=True,
                pose_gate=self._live_pose_gate,
                # The metric tracker and two-band blend remain opt-in.
                full_face=True,
                model_eyes=metric_pose_enabled(),
                coherent_3d_mode=metric_pose_enabled(),
                # The UI already snapshots Fast + Neural into the mesh request.
                fast_preview=getattr(self, "_live_mesh_requested", False) and self._live_swap_eyes,
            )
            if getattr(self, "_live_swap_eyes", False):
                self._live_comp.eyewear = replace(self._live_comp.eyewear, rim_only=True)
            else:
                # Default: use the generated glasses/lens with the full donor
                # face (real webcam VN 01: cos_src 0.65-0.69 vs 0.42 with
                # camera lenses preserved) while the forehead/hair stays from
                # camera. Rim/lens overlay remains opt-in for motion drift.
                self._live_comp.eyewear = replace(
                    self._live_comp.eyewear,
                    keep_lenses=False,
                    rim_only=False,
                    protect_rims=False,
                )
        return self._live_comp

    def _get_realtime_swapper(
        self,
        source_path: Path,
        *,
        goal: str | None = None,
        fast: bool | None = None,
        restore: bool | None = None,
        generation: int | None = None,
        model_process: LiveSwapProcess | None = None,
        prepare_only: bool = False,
    ) -> LiveSwapProcess:
        from imageguard.evaluation.neural_swap import (
            hyperswap_available,
            neural_swap_error,
        )

        eff_goal = goal or self._selected_swap_goal()
        # Ở luồng live nhanh trên CPU, HyperSwap-1c-256 nhanh hơn InSwapper 3x và cho
        # độ phân giải mặt 256x256 sắc nét hơn; chỉ giữ FaceDancer nếu user chọn riêng.
        fast_on = self._live_realtime_fast() if fast is None else fast
        goal_map = {
            "identity": "inswapper",
            "reconstruction": "hyperswap",
            "expression": "facedancer",
            "3d_shape": "hififace",
            "live_expression": "ghost",
            "max_identity": "reswapper",
        }
        requested_model = goal_map.get(eff_goal, "hyperswap")
        coercion = ""
        if fast_on and eff_goal in ("identity", "reconstruction"):
            want_model = "hyperswap" if hyperswap_available() else "inswapper"
            if want_model != requested_model:
                coercion = "fast_mode"
        else:
            want_model = requested_model
        if neural_swap_error(want_model) is not None:
            prev = want_model
            want_model = "hyperswap" if want_model != "hyperswap" else "inswapper"
            if want_model != prev:
                coercion = coercion or f"fallback:{prev}_missing"
        restore_on = self._live_restore_enabled() if restore is None else restore
        client = self._live_model_process if model_process is None else model_process
        gen = self._live_swap_gen if generation is None else generation
        client.prepare_realtime(source_path, want_model, restore_on, gen)
        # Only a successfully prepared, current frame job can label the HUD.
        if not prepare_only:
            with self._live_neural_lock:
                if gen == self._live_swap_gen and not self._closed:
                    self._live_rt_engine_info = {
                        "effective": want_model,
                        "requested": requested_model,
                        "fast": bool(fast_on),
                        "coercion": coercion,
                    }
        return client

    def _prepare_live_compositor(self, frame_seq: int, sync_seq: int = -1) -> tuple[Any, str]:
        if not self.chk_live_swap.isChecked():
            return None, ""
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not donor_str:
            return None, "Chưa chọn ảnh khuôn mặt nguồn hợp lệ."
        if frame_seq < 0 or frame_seq > self._live_render_input_seq or sync_seq > self._sync_target_seq:
            if sync_seq >= 0:
                self._sync_target_seq = sync_seq
            self._live_render_input_seq = frame_seq
            # Still advance the capture marker. A late detection can then
            # dispatch this same capture via _on_live_det_ready, without
            # waking the model or flashing its startup notice on empty frames.
            if self._live_mesh_requested:
                with self._det_lock:
                    missing_target = self._det_latest is None or self._det_latest[2] is None
                if missing_target:
                    return self._live_compositor(), ""
            self._schedule_live_neural_swap(
                Path(donor_str), engine_mode=self._requested_engine(),
            )
        return self._live_compositor(), ""

    def _apply_live_swap(
        self,
        frame: np.ndarray,
        det: tuple[Any, float, np.ndarray] | None = None,
        mesh: np.ndarray | None = None,
        mesh_current: bool = False,
        frame_seq: int = -1,
    ) -> tuple[np.ndarray, str, bool]:
        comp, error = self._prepare_live_compositor(frame_seq)
        if comp is None:
            return frame, error, False
        result = self._compose_live_frame(
            comp, self._live_swap_gen, frame, det, mesh, mesh_current, frame_seq,
        )
        if result is None:
            return frame, "", False
        output, self._live_fit_debug = result
        return output

    def _compose_live_frame(
        self,
        comp: Any,
        generation: int,
        frame: np.ndarray,
        det: tuple[Any, float, np.ndarray] | None,
        mesh: np.ndarray | None,
        mesh_current: bool,
        frame_seq: int,
        mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None,
        hand_covering_face: bool = False,
    ) -> tuple[tuple[np.ndarray, str, bool], dict[str, Any]] | None:
        with self._live_neural_lock:
            if generation != self._live_swap_gen:
                return None
            fresh = self._live_swap_fresh
            pts_new = self._live_neural_prev_pts
            mask_new = self._live_neural_mask
            swapped = self._live_neural_result
            meta = self._live_neural_meta
            src_seq = meta.get("source_seq")
            source_ref = self._live_neural_source_ref
            skipped_pose_seq = self._live_skipped_pose_seq
            if isinstance(src_seq, int) and 0 <= frame_seq < src_seq:
                # An exact mesh may render a frame just behind the latest capture.
                fresh = False
                skipped_pose_seq = self._live_gap_before_pending
            else:
                self._live_swap_fresh = False
                self._live_gap_before_pending = -1
            err = self._live_neural_error
            require_3d = (
                self._live_mesh_requested and self._live_effective_engine == "neural"
                and not getattr(self, "_det_worker_stats", {}).get("mesh_failed")
            )
        # comp_lock: compositor thuộc render worker; _reset_live_swap từ UI thread
        # phải chờ section này thay vì race với composite/update đang chạy.
        with self._comp_lock:
            direct = False
            hold = self._profile_hold
            waiting = hold is not None and hold[0] == generation
            if fresh and waiting and hold is not None:
                # A result can predate the turn, or sit pending through a long
                # tracking gap. A frontal mesh at recovery cannot date the crop.
                origin = _texture_origin(meta)
                if not isinstance(src_seq, int) or src_seq < hold[1] or (
                    mesh_current and mesh is not None and meta.get("mesh_depth") is not None
                    and frame_seq - src_seq > self._profile_guard.max_untracked_frames
                    and origin is not None
                    and time.perf_counter() - origin >= self._profile_guard.max_reuse_s
                ):
                    fresh = False
            if fresh and require_3d and not _complete_live_3d_crop(meta):
                # A five-point crop or a failed fit would displace the last usable
                # surface. Consume this result without renewing the displayed age.
                self._live_gap_generation = generation
                fresh = False
            if fresh and swapped is not None and pts_new is not None:
                # The first inference can start before the mesh tracker is
                # ready. Once geometry is available, do not seed the tracker
                # with a much older, untracked face from a different pose.
                if (
                    self._profile_guard.enabled and self._live_mesh_requested
                    and self._live_comp_texture[0] != generation
                    and mesh_current and mesh is not None and mesh_depth is not None
                    and meta.get("mesh_landmarks") is None and isinstance(src_seq, int)
                    and 0 <= src_seq < frame_seq - self._profile_guard.max_untracked_frames
                ):
                    return (frame, _TRACKING_ALIGN, False), {
                        "compositor_state": "held", "reason": "stale_startup",
                        "seq_gap": frame_seq - src_seq,
                    }
                comp.update(
                    swapped,
                    pts_new,
                    mask=mask_new,
                    face_crop=meta.get("face_crop"),
                    crop_mat=meta.get("crop_mat"),
                    crop_mask=meta.get("crop_mask"),
                    crop_rim=meta.get("crop_rim"),
                    motion_ref=meta.get("motion_ref"),
                    mesh_landmarks=meta.get("mesh_landmarks"),
                    crop_fit_offsets=meta.get("crop_fit_offsets"),
                    generated_lip_opening=meta.get("generated_lip_opening"),
                    generated_anchors=meta.get("generated_anchors"),
                    generated_mesh=meta.get("generated_mesh"),
                    mesh_view=meta.get("mesh_view"),
                    mesh_depth=meta.get("mesh_depth"),
                )
                self._live_comp_texture = generation, src_seq, _texture_origin(meta)
                self._live_gap_generation = -1
                direct = (
                    src_seq == frame_seq and frame_seq >= 0 and mesh_current and not hand_covering_face
                    and source_ref is not None and source_ref() is frame
                    and mesh is not None and mesh is meta.get("mesh_landmarks")
                    and mesh_depth is not None and mesh_depth is meta.get("mesh_depth")
                    and mesh_view is not None and mesh_view is meta.get("mesh_view")
                    and meta.get("model_round_trip_ewma_ms", math.inf) <= _LIVE_SYNC_MAX_MS
                )
                self._live_comp_has_depth = meta.get("mesh_depth") is not None
                self._live_comp_has_mesh = meta.get("mesh_landmarks") is not None
                self._live_comp_view = meta.get("mesh_view")
                self._profile_hold = None
                waiting = False
            # Retire the actual displayed crop, not an inference result that
            # belongs to a future camera frame. Re-enter only after comp.update.
            texture_generation, src_seq, origin = self._live_comp_texture
            gap = require_3d and (
                self._live_gap_generation == generation
                or (
                    0 <= skipped_pose_seq <= frame_seq
                    and (texture_generation != generation or src_seq is None or src_seq < skipped_pose_seq)
                )
            )
            if gap and texture_generation != generation:
                return (frame, _TRACKING_MESH, False), {
                    "compositor_state": "held", "reason": "waiting_3d",
                }
            # A new five-point detection on an object can put generated eyes
            # above the real glasses. A new texture alone cannot restore tracking.
            lenses = self._last_lens_mesh
            if (
                self._profile_guard.enabled and self._live_mesh_requested
                and lenses is not None and lenses[0] == generation
                and not getattr(self, "_det_worker_stats", {}).get("mesh_failed")
            ):
                tracked = mesh_current and mesh is not None
                # Detector lag can hand us a corrected stale mesh (mesh is not
                # None, mesh_current False) for several frames while the face and
                # glasses are still fully visible. That is not an obstruction:
                # holding here flashed the waiting frame onto OBS/Meet. Only arm
                # the lens guard when tracking actually produced no mesh at all.
                if (
                    not tracked and mesh is None
                    and frame_seq - lenses[1] > self._profile_guard.max_untracked_frames
                    and (self._lens_hold is None or self._lens_hold[0] != generation)
                ):
                    self._lens_hold = generation, frame_seq
                # The mesh can recover before the model worker. Check the
                # actual installed crop, including results arriving out of order.
                if self._lens_hold is not None and self._lens_hold[0] == generation:
                    recovered = (
                        tracked and texture_generation == generation and self._live_comp_has_mesh
                        and isinstance(src_seq, int) and self._lens_hold[1] <= src_seq <= frame_seq
                    )
                    if recovered:
                        self._lens_hold = None
                    elif not hand_covering_face:
                        return (frame, _TRACKING_LENSES, False), {
                            "compositor_state": "held", "reason": "lost_lenses",
                            "frames_since_lenses": frame_seq - lenses[1],
                        }
                    # Bàn tay che kính/mặt: không drop cả khung về camera raw nhòe;
                    # tiếp tục ghép texture sạch bằng 5 điểm + preserve_hand phủ tay.
            if texture_generation == generation and origin is not None:
                age = time.perf_counter() - origin
                frame_gap = frame_seq - src_seq if isinstance(src_seq, int) and frame_seq >= 0 else None
                # After an obstruction the current view can be frontal again
                # while the active texture still predates mesh recovery.
                stale_unpaired = (
                    self._profile_guard.enabled and self._live_mesh_requested
                    and mesh_current and mesh is not None and mesh_depth is not None
                    and not self._live_comp_has_mesh and frame_gap is not None
                    and isinstance(src_seq, int) and src_seq >= 0
                    and frame_gap > self._profile_guard.max_untracked_frames
                )
                # Keep a clean face through brief hand coverage, but never revive
                # a retired crop or bypass the hard age limit.
                if not hand_covering_face or waiting or age >= self._profile_guard.hard_max_age_s:
                    # Với texture đủ 3D (có mesh + depth + hướng nhìn nguồn), khi
                    # det lag làm mesh_current=False vẫn dùng tuổi texture + yaw
                    # của chính texture thay vì kẹt frame_gap>7 (hold tự dời
                    # anchor mỗi lần cài fresh → treo stale_profile).
                    guard_view = (
                        mesh_view
                        if mesh_current and mesh is not None
                        else (
                            self._live_comp_view
                            if self._live_comp_has_mesh and self._live_comp_has_depth
                            else None
                        )
                    )
                    expired_guard = (
                        waiting
                        or stale_unpaired
                        or (gap and self._profile_guard.enabled and age >= self._profile_guard.max_reuse_s)
                        or self._profile_guard.expired(
                            guard_view,
                            age,
                            depth_crop=self._live_comp_has_depth,
                            frame_gap=frame_gap,
                        )
                    )
                    if expired_guard:
                        if not waiting:
                            self._profile_hold = generation, frame_seq
                        held: dict[str, Any] = {
                            "compositor_state": "held", "reason": "stale_profile",
                            "texture_age_ms": round(age * 1000.0, 1),
                        }
                        if frame_gap is not None:
                            held["seq_gap"] = frame_gap
                        # A slow model or a missing pose isn't evidence of a turn.
                        turned = (
                            mesh_current and mesh is not None and mesh_view is not None
                            and math.degrees(math.atan2(abs(mesh_view[0]), mesh_view[2]))
                            >= self._profile_guard.min_yaw_deg
                        )
                        message = _TRACKING_TURN if turned else _TRACKING_DELAY
                        return (frame, message, False), held
            try:
                points = None if det is None else det[2]
                if (
                    self._live_mesh_requested and (not mesh_current or mesh is None)
                    and texture_generation == generation and self._live_comp_has_depth
                    and points is not None and self._profile_guard.extreme_turn(points)
                ):
                    # Skip only this capture. The next reliable mesh can
                    # render immediately without waiting for another crop.
                    return (frame, _TRACKING_EXTREME, False), {
                        "compositor_state": "held", "reason": "extreme_untracked_turn",
                    }
                shown, state = (
                    comp.composite(
                        frame, points, mesh_landmarks=mesh, mesh_current=mesh_current,
                        mesh_view=mesh_view, mesh_depth=mesh_depth,
                        **({"frame_sync": True} if direct else {}),
                    )
                    if mesh is not None
                    else comp.composite(frame, points)
                )
            except Exception:  # noqa: BLE001 - tracker là tuỳ chọn, không làm đơ live
                shown, state = frame, "none"
            if state == "held" and str(
                (getattr(comp, "last_decision", None) or {}).get("reason")
            ) == "pose_delta":
                # W6: gate lệch góc nhìn nguồn–hiện tại từ chối warp méo; báo
                # rõ lý do thay vì để khung held không giải thích.
                err = _TRACKING_POSE
            if state == "pasted" and require_3d:
                # Installing a crop does not prove it ever matched a target mesh.
                if comp.last_decision.get("fit_3d"):
                    self._live_fit_generation = generation
                elif self._live_fit_generation != generation:
                    return (frame, _TRACKING_MESH, False), {
                        "compositor_state": "held", "reason": "waiting_3d",
                    }
            if state == "pasted" and mesh_current and mesh is not None and frame_seq >= 0:
                has_lenses = (getattr(comp, "last_decision", {}) or {}).get("camera_lenses")
                self._last_lens_mesh = (generation, frame_seq) if has_lenses else None
            # Snapshot before releasing the compositor to the next frame.
            decision = dict(getattr(comp, "last_decision", {}) or {})
        # Frame versioning: seq_gap/texture_age là dữ liệu bắt buộc giải thích quyết
        # định composite (plan invariant 2), không phải debug đoán sau.
        decision["compositor_state"] = state
        if src_seq == meta.get("source_seq") and texture_generation == generation:
            for key in ("model_round_trip_ms", "model_round_trip_ewma_ms", "yaw_deg", "gap_ms"):
                if isinstance(meta.get(key), (int, float)):
                    decision[key] = round(meta[key], 2)
        if texture_generation == generation:
            if isinstance(src_seq, int) and frame_seq >= 0:
                decision["seq_gap"] = frame_seq - src_seq
            if origin is not None:
                decision["texture_origin"] = origin
                _refresh_texture_age(decision, time.perf_counter())
        return (shown, err, state == "pasted"), decision

    def _submit_live_render(
        self,
        comp: Any,
        frame: np.ndarray,
        det: tuple[Any, float, np.ndarray] | None,
        mesh: np.ndarray | None,
        mesh_current: bool,
        seq: int,
        started_at: float,
        *,
        waiting_message: str,
        mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None,
    ) -> None:
        generation = self._live_swap_gen
        hand_task = None
        hand_submit_attempted = False
        if comp is not None and det is not None:
            if self._live_hands is None:
                self._live_hands = LiveHands()
            # Khi tay che mặt, thử dò mọi khung. LiveHands chỉ nhận một tác vụ
            # tại một thời điểm. Khung xen kẽ bám theo chuyển động từng ngón.
            self._live_hand_frame += 1
            active_hand = (
                self._live_hand_covers_face
                and time.perf_counter() - self._live_last_hand_at <= _live_hand_cache_limit_s()
            )
            default_every = 1 if active_hand else 2
            try:
                hand_every = max(1, int(os.getenv("IMAGEGUARD_LIVE_HANDS_EVERY", str(default_every))))
            except ValueError:
                hand_every = default_every
            # At low render rates, four frames can exceed the entire tracking
            # window. Keep the normal cadence so a returning hand is seen sooner.
            if (
                getattr(self, "_live_last_hand", None) is None
                and int(getattr(self, "_live_hand_idle_frames", 0)) >= 20
                and self._live_fps * _live_hand_cache_limit_s() >= 4
            ):
                hand_every = max(hand_every, 4)
            if (self._live_hand_frame - 1) % hand_every == 0:
                hand_submit_attempted = True
                hand_task = self._live_hands.submit(frame)
        hands = self._live_hands

        def render(
            _progress: Callable[[int, str], None], cancel: threading.Event,
        ) -> _LiveRenderResult | None:
            before = time.perf_counter()
            hand_max_age = _live_hand_cache_limit_s()
            if cancel.is_set() or generation != self._live_swap_gen:
                return None

            def cache_hand(mask: HandMask | None) -> None:
                self._live_last_hand = mask
                # Late results retain the time of the detector input.
                self._live_last_hand_at = (mask.observed_at or time.perf_counter()) if mask else 0.0

            def remember(mask: HandMask | None, serial: int | None = None) -> None:
                # A completed future is also returned by latest() on the next
                # render. Claim its serial here so one miss only counts once.
                if serial is None and hands is not None:
                    _, serial = hands.latest()
                if serial:
                    if serial == self._live_hand_serial:
                        return
                    self._live_hand_serial = serial
                self._live_hand_idle_frames = 0 if mask is not None else self._live_hand_idle_frames + 1
                cache_hand(mask)

            def update_coverage(mask: HandMask | None) -> None:
                self._live_hand_covers_face = hand_overlaps_face(
                    mask, det[0] if det is not None else None,
                )
                self._live_hand_blocks_model = _live_hand_blocks_model(mask, det)

            # Resolve occlusion before evaluating lens loss and pose holds.
            # Only the original observation is cached, never an extrapolated hand.
            elapsed_ms = None
            if hand_task is not None and hand_task.done():
                hand, elapsed_ms = hand_task.result(timeout=0.0)
                remember(hand)
            else:
                if hands is not None:
                    latest, serial = hands.latest()
                    if serial > 0:
                        remember(latest, serial)
                hand = self._live_last_hand
                if hand is not None:
                    stamp = self._live_last_hand_at
                    if stamp > 0.0 and before - stamp > hand_max_age:
                        hand = None
                        cache_hand(None)
                    elif comp is not None:
                        hand = track_cached_hand(frame, hand)
            if cancel.is_set() or generation != self._live_swap_gen:
                return None
            update_coverage(hand)
            hand_covering_face = self._live_hand_blocks_model
            if comp is not None:
                composed = self._compose_live_frame(
                    comp, generation, frame, det, mesh, mesh_current, seq, mesh_view, mesh_depth,
                    hand_covering_face,
                )
            else:
                # Thiếu det tạm thời (lag/fail-closed) nhưng vẫn còn texture sạch
                # và khung pasted gần đây: giữ khung đã ghép tối đa 250ms thay vì
                # flash raw camera lên OBS, với đủ điều kiện guard fail-closed.
                frozen = self._frozen_live_frame(generation, seq)
                if frozen is not None:
                    composed = (
                        (frozen, waiting_message, False),
                        {"compositor_state": "held", "reason": "det_stale", "hold_frozen": True},
                    )
                else:
                    composed = ((frame, waiting_message, False), {"compositor_state": "none"})
            if composed is None or cancel.is_set():
                return None
            output, decision = composed
            if generation != self._live_swap_gen:
                return None
            if hand_task is not None and elapsed_ms is None:
                try:
                    hand, elapsed_ms = hand_task.result(timeout=0.0)
                except TimeoutError:
                    decision["hand_timeout"] = True
                    decision["hand_pending"] = True
                else:
                    remember(hand)
                    update_coverage(hand)
            elif hand_submit_attempted and hand_task is None:
                decision["hand_busy"] = True
            if elapsed_ms is not None:
                decision["hand_ms"] = round(elapsed_ms, 2)
            elif hand is not None:
                stamp = self._live_last_hand_at
                if stamp > 0.0 and time.perf_counter() - stamp > hand_max_age:
                    hand = None
                    cache_hand(None)
                    update_coverage(None)
                else:
                    decision["hand_cached"] = True
                    decision["hand_tracked"] = hand is not self._live_last_hand
            if hand is not None:
                decision["hands"] = hand.count
                if output[2]:
                    decision["hand_pixels"] = preserve_hand(frame, output[0], hand)
            swap_ms = (time.perf_counter() - before) * 1000.0
            return _LiveRenderResult(frame, output, decision, started_at, swap_ms, frame_seq=seq)

        worker = _StudioWorker("live-render", render, signals=self._live_render_signals)
        self._live_render_job = worker, generation, frame, started_at
        self._live_render_pool.start(worker)

    def _maybe_kick_next_live_tick(self) -> None:
        if not self._live_timer.isActive():
            return
        with self._cam_frame_lock:
            newer_frame = self._cam_frame_seq > self._live_processed_seq
        with self._det_lock:
            mesh_latest = self._live_mesh_latest
            det_latest = self._det_latest
        exact_mesh_waiting = (
            mesh_latest is not None and mesh_latest[2] is not None
            and det_latest is not None and det_latest[2] is not None
            and mesh_latest[0] == det_latest[0]
            and mesh_latest[0] > self._live_rendered_det_seq
        )
        if newer_frame or exact_mesh_waiting:
            self._on_live_tick()

    @staticmethod
    def _build_live_preview(
        raw_frame: np.ndarray,
        display_bgr: np.ndarray,
        *,
        bounds: tuple[int, int] | None,
        tag: str,
        face: tuple[tuple[int, int, int, int], np.ndarray] | None,
        fps: float,
        refresh_telemetry: bool,
        last_telemetry: tuple[float, float, float, str],
        pixel_ratio: float = 1.0,
    ) -> _LivePreview:
        """Dựng HUD + QImage preview ngoài GUI thread, không giữ tham chiếu self."""
        if bounds is None:
            return _LivePreview(None)
        cls = LiveDemoStudioDialog
        plain_view = None if tag else (bounds, pixel_ratio)
        tele_start = time.perf_counter()
        telemetry = cls._measure_live_telemetry(raw_frame) if refresh_telemetry else None
        telemetry_ms = (time.perf_counter() - tele_start) * 1000.0
        image_start = time.perf_counter()
        if pixel_ratio > 1.0:
            # Widget bounds are logical pixels. Sample once on the panel's
            # physical grid and let Qt display that buffer at the same DPR.
            h, w = display_bgr.shape[:2]
            pw, ph = (max(1, int(n * pixel_ratio)) for n in bounds)
            if w <= pw and h <= ph:
                # Do not enlarge a 720p camera just to fill a few spare pixels.
                # On much larger screens retain the original logical footprint.
                display, hud_scale = display_bgr, 1.0
                fit = max(w / bounds[0], h / bounds[1])
                if pixel_ratio > 1.10 * fit:
                    pixel_ratio = max(1.0, fit)
            else:
                display, hud_scale = cls._fit_live_preview_bgr(display_bgr, pw, ph)
        else:
            display, hud_scale = cls._fit_live_preview_bgr(display_bgr, *bounds)
        if tag:
            display = cls._draw_live_preview_hud(
                display, face, tag, fps, telemetry or last_telemetry,
                scale=hud_scale, copy=(display is display_bgr),
            )
        image = cls._bgr_to_rgb32_qimage(display)
        if pixel_ratio > 1.0:
            image.setDevicePixelRatio(pixel_ratio)
        return _LivePreview(
            image, telemetry, telemetry_ms, (time.perf_counter() - image_start) * 1000.0,
            plain_view=plain_view,
        )

    def _discard_live_preview(self) -> None:
        """Vô hiệu preview đang chạy/đang chờ (giữ ref worker tới khi nó xong)."""
        job = self._live_preview_job
        if job is not None:
            job[0].cancelled.set()
        self._live_preview_pending = None

    def _start_live_preview_job(
        self, result: _LiveRenderResult, meta: dict[str, Any],
    ) -> None:
        generation = self._live_swap_gen
        # Only skip drawing a held paste already on this label. A pending
        # preview may have waited behind another image, or outlived the hold.
        shown = self._live_plain_preview
        if (
            shown is not None and not result.output[2] and result.decision.get("hold_frozen")
            and not meta["tag"] and not meta["refresh_telemetry"]
            and shown[0]() is result.output[0]
            and shown[1] == (meta["bounds"], meta["pixel_ratio"])
            and shown[2] == self.lbl_live.pixmap().cacheKey()
            and result.output[0] is self._frozen_live_frame(
                generation, self._live_processed_seq, allow_guard_holds=True,
            )
        ):
            # OBS has already received this frame. Consume its marker and
            # refresh the warning banner without converting pixels again.
            self._present_live_frame(result.raw, result.output, result.started_at, _LivePreview(None))
            return
        self._live_preview_seq += 1
        token = self._live_preview_seq

        def task(
            _progress: Callable[[int, str], None], cancel: threading.Event,
        ) -> tuple[int, _LiveRenderResult, _LivePreview] | None:
            if cancel.is_set():
                return None
            preview = LiveDemoStudioDialog._build_live_preview(
                result.raw, result.output[0], **meta,
            )
            if cancel.is_set():
                return None
            return generation, result, preview

        # Persistent signals (same pattern as render pool): avoid creating a
        # QObject + queued connection for every preview job.
        worker = _StudioWorker(
            f"live-preview:{token}", task, signals=self._live_preview_signals,
        )
        self._live_preview_job = worker, generation, token
        self._live_preview_pool.start(worker)

    @Slot(str, object, str)
    def _on_live_preview_done(self, op: str, value: object, error: str) -> None:
        token = -1
        try:
            if isinstance(op, str) and op.startswith("live-preview:"):
                token = int(op.rsplit(":", 1)[1])
        except (TypeError, ValueError):
            token = -1
        job = self._live_preview_job
        if job is None or job[2] != token:
            return  # completion của generation cũ đã bị thay thế
        self._live_preview_job = None
        cancelled = job[0].cancelled.is_set()
        if self._closed:
            return
        if not cancelled:
            if error:
                self._show_error(error)
            elif isinstance(value, tuple) and len(value) == 3:
                generation, result, preview = value
                if generation == self._live_swap_gen:
                    build_ms = preview.telemetry_ms + preview.image_ms
                    self._perf_mark("preview_build", build_ms)
                    prev_preview = float(
                        getattr(self, "_live_preview_ewma_ms", 0.0) or 0.0
                    )
                    self._live_preview_ewma_ms = (
                        build_ms if prev_preview <= 0.0
                        else 0.7 * prev_preview + 0.3 * build_ms
                    )
                    now = time.perf_counter()
                    expired = result.output[2] and self._profile_guard.expired_in_queue(result.decision, now)
                    if not expired and (
                        not result.decision.get("hold_frozen")
                        or result.output[0] is self._frozen_live_frame(
                            generation, self._live_processed_seq, allow_guard_holds=True,
                        )
                    ):
                        if result.output[2]:
                            _refresh_texture_age(result.decision, now)
                        if preview.telemetry is not None:
                            preview = replace(preview, decision=result.decision)
                        self._present_live_frame(
                            result.raw, result.output, result.started_at, preview,
                        )
                    elif not self._live_swap_ready:
                        self.lbl_live.setText("Đang căn khuôn mặt…")
        pending = self._live_preview_pending
        self._live_preview_pending = None
        if pending is not None and self._live_preview_job is None:
            pgen, presult, pmeta = pending
            if pgen == self._live_swap_gen and not self._live_preview_throttled():
                self._start_live_preview_job(presult, pmeta)

    @Slot(str, object, str)
    def _on_live_render_done(self, _op: str, result: object, error: str) -> None:
        job = self._live_render_job
        self._live_render_job = None
        if job is None or job[1] != self._live_swap_gen or self._closed:
            return
        if error:
            self._discard_live_preview()
            self._live_swap_ready = False
            self._show_error(error)
            self._live_fit_debug = {"compositor_state": "none"}
            if self._vcam is not None:
                self._vcam.clear_pending()
            _, _, frame, started_at = job
            self._present_live_frame(frame, (frame, error, False), started_at)
            self._maybe_kick_next_live_tick()
            return
        if not isinstance(result, _LiveRenderResult):
            return
        self._live_fit_debug = result.decision
        apply_ms = float(result.swap_ms or 0.0)
        prev_apply = float(getattr(self, "_live_apply_ewma_ms", 0.0) or 0.0)
        self._live_apply_ewma_ms = (
            min(200.0, apply_ms) if prev_apply <= 0.0
            else 0.7 * prev_apply + 0.3 * min(200.0, apply_ms)
        )
        self._perf_mark("apply_swap", result.swap_ms)
        with self._live_neural_lock:
            failure_now = bool(self._live_model_failure)
        if failure_now:
            # Preview cũ đang chạy/đang chờ không được ghi đè trạng thái lỗi provider.
            self._discard_live_preview()
            self._live_swap_ready = False
            self._present_live_frame(result.raw, result.output, result.started_at, None)
            self._maybe_kick_next_live_tick()
            return
        if result.output[2]:
            now = time.perf_counter()
            _refresh_texture_age(result.decision, now)
            origin = result.decision.get("texture_origin")
            if self._profile_guard.expired_in_queue(result.decision, now):
                # Composition and the Qt queue can outlast the crop. Follow the
                # existing waiting-frame path without marking this capture shown.
                result.decision.update(compositor_state="held", reason="expired_render")
                result = replace(result, output=(result.raw, _TRACKING_ALIGN, False))
            else:
                self._last_pasted_frame = result.output[0]
                self._last_pasted_at = now
                self._last_pasted_texture_origin = origin
                self._last_pasted_gen = self._live_swap_gen
                self._last_pasted_seq = max(self._last_pasted_seq, result.frame_seq)
                self._live_rates.pasted(result.frame_seq)
        # Snapshot preview inputs for THIS frame before the next tick mutates state.
        bounds = self._live_preview_bounds()
        tag = self._live_preview_tag() if bounds and self.chk_hud.isChecked() else ""
        face, fps = self._live_face, self._live_fps
        refresh = self._live_tick_count % 5 == 1
        last_telemetry = self._live_telemetry_vals
        # Publish state, kick the next compose immediately, then hand HUD/QImage
        # prep to the separate preview pool so both run concurrently off GUI.
        self._live_swap_ready = bool(result.output[2])
        self._swap_error_msg = self._tracking_notice.update(
            result.output[1], self._live_swap_ready, time.perf_counter(),
        )
        # Đẩy bản đã ghép lên OBS Virtual Camera NGAY khi render xong, không gác
        # sau preview build (HUD + QImage ~11 ms) hay hàng đợi preview pool.
        frozen_frame = None
        if not result.output[2]:
            # Guard ngắn (lens/profile/waiting 3D) vẫn phát lại khung swapped
            # gần nhất ≤250 ms thay vì chớp bảng chờ; quá hạn mới về bảng chờ.
            frozen_frame = self._frozen_live_frame(
                self._live_swap_gen, self._live_processed_seq, allow_guard_holds=True,
            )
            if frozen_frame is not None:
                # A guard may have returned the raw frame. Hand the same
                # permitted paste to the preview without advancing its age.
                result = replace(result, output=(frozen_frame, result.output[1], False))
                face = None
                result.decision["hold_frozen"] = True
            elif result.decision.pop("hold_frozen", False):
                # The render worker's cached image expired while queued.
                self.lbl_live.setText("Đang căn khuôn mặt…")
                self._send_virtual_camera(result.raw)
                self._maybe_kick_next_live_tick()
                return
        _vcam_t0 = time.perf_counter()
        if frozen_frame is not None:
            self._send_virtual_camera(frozen_frame, allow_frozen=True)
        else:
            self._send_virtual_camera(result.output[0])
        self._perf_mark("vcam_send", (time.perf_counter() - _vcam_t0) * 1000.0)
        # list thay vì dict[id]: nhiều khung frozen dùng lại cùng object ảnh
        # không được gộp mất dấu early-send (kẻo preview resend bảng chờ).
        self._live_vcam_early_sent.append(result.output[0])
        while len(self._live_vcam_early_sent) > 8:
            self._live_vcam_early_sent.pop(0)
        self._maybe_kick_next_live_tick()
        # Under heavy Chrome/Meet load the UI preview (HUD + QImage/QPixmap) can
        # burn a core while OBS already received every full-rate frame above.
        # Limit preview cadence only for the visible live window; tests and
        # capture pipelines are unaffected.
        if self._live_preview_throttled():
            return
        meta = {
            "bounds": bounds,
            "pixel_ratio": self.lbl_live.devicePixelRatioF() if bounds and self.isVisible() else 1.0,
            "tag": tag,
            "face": face,
            "fps": fps,
            "refresh_telemetry": refresh,
            "last_telemetry": last_telemetry,
        }
        if self._live_preview_job is not None:
            # Preview chậm hơn compose (hiếm): chỉ giữ khung mới nhất đang chờ.
            self._live_preview_pending = (self._live_swap_gen, result, meta)
        else:
            self._start_live_preview_job(result, meta)

    def _frozen_live_frame(
        self, generation: int, seq: int, *, allow_guard_holds: bool = False,
    ) -> np.ndarray | None:
        """Khung đã ghép gần nhất được phép giữ khi det tạm thời None (≤250ms).

        ``allow_guard_holds`` cho phép dùng cùng ngân sách 250 ms khi guard
        kính/hồ sơ tạm giữ: chỉ phát lại khung swapped vừa hiển thị, không bao
        giờ phát raw; quá hạn vẫn fail-closed về bảng chờ.
        """
        if generation != self._live_swap_gen:
            return None
        frame = self._last_pasted_frame
        if frame is None or self._last_pasted_gen != generation:
            return None
        now = time.perf_counter()
        if not 0 <= now - self._last_pasted_at <= _LIVE_FROZEN_HOLD_MAX_S:
            return None
        if not allow_guard_holds:
            if self._profile_hold is not None and self._profile_hold[0] == generation:
                return None
            if self._lens_hold is not None and self._lens_hold[0] == generation:
                return None
        # A held render may already have installed a newer crop. It cannot
        # renew the age of the previous image still on screen.
        pasted_origin = self._last_pasted_texture_origin
        if pasted_origin is not None and now - pasted_origin >= self._profile_guard.hard_max_age_s:
            return None
        tex_gen, src_seq, origin = self._live_comp_texture
        if tex_gen != generation:
            return None
        if origin is not None:
            age = now - origin
            if age >= self._profile_guard.hard_max_age_s:
                return None
            if not allow_guard_holds:
                guard_view = (
                    self._live_comp_view
                    if self._live_comp_has_mesh and self._live_comp_has_depth
                    else None
                )
                frame_gap = seq - src_seq if seq >= 0 and isinstance(src_seq, int) and src_seq >= 0 else None
                if self._profile_guard.expired(
                    guard_view, age, depth_crop=self._live_comp_has_depth, frame_gap=frame_gap,
                ):
                    return None
        if not allow_guard_holds:
            lenses = self._last_lens_mesh
            if (
                lenses is not None and lenses[0] == generation and seq >= 0
                and seq - lenses[1] > self._profile_guard.max_untracked_frames
            ):
                return None
        return frame

    def _live_preview_loaded(self) -> bool:
        """Máy đang chậm (compose/preview kéo dài): giảm tải preview UI."""
        return (
            float(getattr(self, "_live_apply_ewma_ms", 0.0) or 0.0) >= 45.0
            or float(getattr(self, "_live_preview_ewma_ms", 0.0) or 0.0) >= 16.0
        )

    def _live_preview_bounds(self) -> tuple[int, int] | None:
        if self.isMinimized():
            return None
        bounds = self._preview_fit_bounds(self.lbl_live, 640, 480)
        # QLabel displays the pixmap at its logical size. Changing this
        # budget on a visible window made the image jump from 1056 to 596
        # pixels wide as load crossed the threshold while publishing to OBS.
        # The latest-only preview queue already bounds work for visible frames.
        if not self.isVisible() and self._live_preview_loaded():
            scale = min(
                1.0, 640.0 / max(1, bounds[0]), 360.0 / max(1, bounds[1]),
            )
            if scale < 1.0:
                bounds = (
                    max(160, int(bounds[0] * scale)),
                    max(90, int(bounds[1] * scale)),
                )
        return bounds

    def _live_preview_throttled(self) -> bool:
        try:
            # Mặc định 0: preview luôn theo mọi khung đã xử lý để không giật
            # khi cửa sổ Live không giữ focus (ví dụ đang mở Meet/Chrome cạnh đó).
            interval_ms = float(os.getenv("IMAGEGUARD_LIVE_PREVIEW_INTERVAL_MS", "0"))
        except ValueError:
            interval_ms = 0.0
        if interval_ms <= 0.0 or not self.isVisible() or not self._live_running.is_set():
            return False
        # Người dùng đang xem trực tiếp cửa sổ Live Demo: giữ preview mượt.
        # Chỉ throttle khi cửa sổ không active (đang ở Google Meet/Chrome).
        if self.isActiveWindow():
            return False
        if self._live_preview_loaded():
            # Không để preview nối đuôi liên tục khi CPU đã bão hòa.
            interval_ms = max(interval_ms, min(220.0, interval_ms * 2.0))
        now = time.perf_counter()
        last = float(getattr(self, "_live_last_preview_at", 0.0) or 0.0)
        if last > 0.0 and now - last < interval_ms / 1000.0:
            return True
        self._live_last_preview_at = now
        return False

    def _det_worker(self, gen: int) -> None:
        """Run the selected detector off the Qt thread and publish frame-tagged results."""
        # A driver can still be opening, fail immediately or return only
        # black frames. Avoid native imports and GPU setup during that window.
        # Both first valid capture and stop notify this same condition.
        with self._cam_frame_cond:
            while self._live_running.is_set() and gen == self._live_open_gen:
                if self._cam_latest_frame is not None:
                    break
                self._cam_frame_cond.wait(timeout=0.05)
            else:
                return

        from concurrent.futures import ThreadPoolExecutor

        from imageguard.evaluation.insight_tracker import StudioPoseTracker
        from imageguard.evaluation.live_3d_frame import foreground_region_overlap
        from imageguard.evaluation.live_yunet import StudioYuNet
        from imageguard.evaluation.tracker_compositor import (
            correct_stale_pose_transform,
        )
        from imageguard.forensics.ml.face_detect import (
            detect_faces_details,
        )

        tracker = None
        mesh_failed = False
        mesh_errors = 0
        foreground: FaceBox | None = None
        lost_face_frames = 0
        foreground_mismatches = 0
        last_seq = -1
        yunet_stride = _live_yunet_stride()
        detect_side = _live_detect_side()
        last_anchor_frame: np.ndarray | None = None
        last_anchor_det: tuple[FaceBox, float, np.ndarray] | None = None
        frames_since_yunet = 0
        onnx_pose_tracker = StudioPoseTracker()
        yunet_graph = None
        mesh_pool: ThreadPoolExecutor | None = None
        parallel_mesh = os.getenv("IMAGEGUARD_LIVE_PARALLEL_MESH", "auto").strip().lower()

        # Loading the optional 3D sessions (notably TensorRT engine builds)
        # can hold the GIL for seconds. Plain camera + YuNet never uses them.
        if self._live_mesh_requested and metric_pose_enabled():
            onnx_pose_tracker.ensure()

        def current_camera() -> bool:
            return self._live_running.is_set() and gen == self._live_open_gen

        def matched_mesh(image: np.ndarray, box: FaceBox, stamp: float):
            nonlocal mesh_failed, mesh_errors
            try:
                if stamp > 0 and math.isfinite(stamp):
                    result = tracker.detect(image, foreground=box, timestamp_ms=round(stamp * 1000))
                else:
                    result = tracker.detect(image, foreground=box)
                mesh_errors = 0
                if result is None:
                    return None, "no_mesh"
                if not matches_foreground_box(box, result[0][0]):
                    return None, "box_mismatch"
                return result, "matched"
            except Exception:
                # Lỗi inference thoáng qua không được tắt FaceMesh cả phiên live;
                # chỉ fail-open sau nhiều lỗi liên tiếp.
                mesh_errors += 1
                if mesh_errors >= _LIVE_MESH_ERROR_LIMIT:
                    mesh_failed = True
                logging.getLogger(__name__).debug(
                    "MediaPipe tracker frame failed", exc_info=True
                )
                return None, "error"

        def measure_mesh(image: np.ndarray, box: FaceBox, stamp: float):
            start = time.perf_counter()
            result, status = matched_mesh(image, box, stamp)
            return result, status, (time.perf_counter() - start) * 1000.0

        def measure_pose(image: np.ndarray, box: FaceBox):
            start = time.perf_counter()
            try:
                obs = onnx_pose_tracker.detect_observation(image, foreground=box)
            except Exception:  # noqa: BLE001 - keep dense pose on ONNX failure
                obs = None
            return obs, (time.perf_counter() - start) * 1000.0

        try:
            if (
                current_camera() and self._live_mesh_requested and detect_side == 640
                and onnx_pose_tracker.ready and onnx_pose_tracker.graph_count == 3
            ):
                # Capture before taking a frame so a slow graph warm-up can't
                # turn the first detection into an already expired observation.
                yunet_graph = StudioYuNet.open()
            while self._live_running.is_set() and gen == self._live_open_gen:
                with self._cam_frame_lock:
                    while (
                        self._live_running.is_set()
                        and gen == self._live_open_gen
                        and (self._cam_latest_frame is None or self._cam_frame_seq == last_seq)
                    ):
                        self._cam_frame_cond.wait(timeout=0.05)
                    if not self._live_running.is_set() or gen != self._live_open_gen:
                        break
                    frame = self._cam_latest_frame
                    seq = self._cam_frame_seq
                    captured_at = self._cam_latest_at
                    if 0 <= last_seq <= self._cam_lost_through:
                        # Never flow-track across a closed shutter. A brief
                        # blackout still requires matching the previous face.
                        last_anchor_frame = last_anchor_det = None
                        frames_since_yunet = 0
                        if last_seq <= self._cam_reseed_through:
                            foreground = None
                            lost_face_frames = foreground_mismatches = 0
                if frame is None or seq == last_seq:
                    continue
                last_seq = seq
                mesh_result = None
                faces: list[Any] = []
                _det_t0 = time.perf_counter()
                yunet_ms = flow_ms = mesh_ms = 0.0
                yunet_cuda = False
                tracked_anchors = False
                det = None
                will_track_anchors = (
                    yunet_stride > 1
                    and last_anchor_det is not None
                    and last_anchor_frame is not None
                    and frames_since_yunet + 1 < yunet_stride
                )
                with self._det_lock:
                    if not current_camera():
                        break
                    self._det_active_seq = seq
                    self._det_active_started = _det_t0
                    self._det_active_yunet = not will_track_anchors
                # Adaptive YuNet stride: khung xen kẽ theo dõi chính anchor YuNet
                # của lần detect trước bằng optical-flow (vẫn semantics YuNet, không
                # dùng mesh_anchors); flow fail → chạy YuNet ngay trong khung đó.
                if will_track_anchors:
                    _flow_t0 = time.perf_counter()
                    try:
                        corrected = correct_stale_pose_transform(
                            last_anchor_frame, frame, last_anchor_det[0], last_anchor_det[2]
                        )
                    except Exception:  # noqa: BLE001 - fail-closed về YuNet đầy đủ
                        corrected = None
                    flow_ms = (time.perf_counter() - _flow_t0) * 1000.0
                    if corrected is not None:
                        pts_tracked, mat_tracked = corrected
                        det = (
                            _shifted_det_box(last_anchor_det[0], mat_tracked),
                            float(last_anchor_det[1]),
                            np.asarray(pts_tracked, dtype=np.float32),
                        )
                        tracked_anchors = True
                        frames_since_yunet += 1
                if det is None:
                    _yn_t0 = time.perf_counter()
                    try:
                        refreshed = None
                        if yunet_graph is not None and foreground is not None and self._live_mesh_requested:
                            refreshed = yunet_graph.refresh(frame, foreground)
                        yunet_cuda = refreshed is not None
                        faces = [refreshed] if refreshed is not None else detect_faces_details(frame, detect_side)
                    except Exception:  # noqa: BLE001 - giữ luồng dò sống qua lỗi 1 khung
                        faces = []
                    yunet_ms = (time.perf_counter() - _yn_t0) * 1000.0
                    frames_since_yunet = 0
                    if foreground is None:
                        det = next(
                            (face for face in faces if can_seed_foreground(face[0], frame.shape)),
                            None,
                        )
                        foreground_mismatches = 0
                    else:
                        det = min(
                            (face for face in faces if matches_foreground_box(foreground, face[0])),
                            key=lambda face, previous=foreground: sum(
                                abs(a - b) for a, b in zip(previous, face[0], strict=True)
                            ),
                            default=None,
                        )
                        if det is None and faces:
                            # Leaning toward the camera or moving in-seat can
                            # leave a valid face outside the old box forever.
                            foreground_mismatches += 1
                            if foreground_mismatches >= _LIVE_FOREGROUND_LOST_FRAMES:
                                replacement = max(
                                    (
                                        face
                                        for face in faces
                                        if can_seed_foreground(face[0], frame.shape)
                                        and foreground_region_overlap(foreground, face[0])
                                    ),
                                    key=lambda face: int(face[0][2]) * int(face[0][3]),
                                    default=None,
                                )
                                if replacement is not None:
                                    det = replacement
                                    foreground = replacement[0]
                                    foreground_mismatches = 0
                                    lost_face_frames = 0
                                    last_anchor_frame = None
                                    last_anchor_det = None
                        else:
                            foreground_mismatches = 0
                if not current_camera():
                    break
                pose_generation = self._live_swap_gen
                mesh_requested = self._live_mesh_requested
                use_metric_pose = mesh_requested and metric_pose_enabled()
                if use_metric_pose:
                    onnx_pose_tracker.ensure()
                if yunet_graph is not None and (
                    not use_metric_pose or not onnx_pose_tracker.ready or onnx_pose_tracker.graph_count != 3
                ):
                    yunet_graph.close()
                    yunet_graph = None
                onnx_obs = None
                onnx_pose_ms = 0.0
                mesh_job = None
                mesh_status = "failed" if mesh_failed else "off"
                if mesh_requested and not mesh_failed:
                    if tracker is None:
                        # Chỉ nhận instance prewarmed — tuyệt đối không lazy-construct
                        # trong worker thread (starvation/deadlock evidence ở trên).
                        # Trong lúc prewarm chưa xong thì rơi xuống YuNet fallback.
                        with self._mesh_prewarm_lock:
                            if not current_camera():
                                break
                            if self._mesh_prewarmed_video is not None:
                                tracker = self._mesh_prewarmed_video
                                self._mesh_prewarmed_video = None
                            elif self._mesh_prewarm_failed:
                                mesh_failed = True
                    if tracker is None:
                        mesh_status = "failed" if mesh_failed else "warming"
                    elif det is None:
                        mesh_status = "no_face"
                    else:
                        # Graphs stay on their owner thread. Only the dense
                        # read can overlap, and never across two captures.
                        # A slow refresh can consume most of a capture's budget.
                        # Only overlap a still-usable capture in deadline mode.
                        # Rims need a current mesh. Overlap only the CPU mesh
                        # with the same capture's CUDA graphs, never two frames.
                        overlap = parallel_mesh == "1" or (
                            parallel_mesh == "auto" and getattr(self, "_live_swap_eyes", False)
                            and os.getenv("IMAGEGUARD_SWAP_PROVIDER", "").strip().lower() == "cuda"
                        ) or (
                            parallel_mesh == "deadline" and captured_at > 0.0
                            and _LIVE_MESH_MAX_AGE_S / 2 < time.perf_counter() - captured_at
                            < _LIVE_MESH_MAX_AGE_S
                        )
                        if (
                            overlap and use_metric_pose and onnx_pose_tracker.ready
                            and onnx_pose_tracker.graph_count == 3
                        ):
                            try:
                                if mesh_pool is None:
                                    mesh_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LiveDense")
                                mesh_job = mesh_pool.submit(measure_mesh, frame, det[0], captured_at)
                            except (RuntimeError, OSError):
                                # submit may enqueue work before thread creation fails.
                                if mesh_pool is not None:
                                    mesh_pool.shutdown(wait=True, cancel_futures=True)
                                    mesh_pool = None
                                parallel_mesh = "0"
                        if mesh_job is None:
                            mesh_result, mesh_status, mesh_ms = measure_mesh(frame, det[0], captured_at)
                        else:
                            onnx_obs, onnx_pose_ms = measure_pose(frame, det[0])
                            mesh_result, mesh_status, mesh_ms = mesh_job.result()
                            # A provider can switch away and back while the
                            # dense read is still in progress.
                            if (
                                self._live_swap_gen != pose_generation
                                or os.getenv("IMAGEGUARD_SWAP_PROVIDER", "").strip().lower() != "cuda"
                            ):
                                onnx_obs = None
                if not current_camera():
                    break
                if det is not None:
                    foreground = det[0]
                    lost_face_frames = 0
                    if not tracked_anchors:
                        last_anchor_frame = frame
                        last_anchor_det = det
                else:
                    last_anchor_frame = None
                    last_anchor_det = None
                    if not faces:
                        # Rời khung/che camera một lúc rồi quay lại vị trí khác: cho
                        # phép seed lại sau chuỗi khung trống; nếu vẫn thấy mặt lạ
                        # (faces non-empty) thì giữ foreground cũ để không đổi mục tiêu.
                        lost_face_frames += 1
                        if lost_face_frames >= _LIVE_FOREGROUND_LOST_FRAMES:
                            foreground = None
                            lost_face_frames = 0
                pose = None
                pose_source = "yunet"
                if use_metric_pose and mesh_result is not None and det is not None and metric_pose_enabled():
                    dense_observation = getattr(tracker, "observation_3d", None)
                    used_onnx_pose = False
                    if onnx_pose_tracker.ready:
                        if mesh_job is None:
                            onnx_obs, onnx_pose_ms = measure_pose(frame, det[0])
                        if onnx_obs is not None:
                            try:
                                from imageguard.evaluation.face_3dmm import (
                                    combine_hybrid_observation,
                                    hybrid_anchor_points,
                                )

                                combined = combine_hybrid_observation(
                                    onnx_obs, dense_observation, mesh_result[1]
                                )
                                if combined is not None:
                                    dense_observation = combined
                                    anchors_2d = hybrid_anchor_points(onnx_obs)
                                    if anchors_2d is not None:
                                        det = (det[0], det[1], anchors_2d)
                                        used_onnx_pose = True
                            except Exception:  # keep dense pose
                                logging.getLogger(__name__).debug(
                                    "Hybrid pose combination failed", exc_info=True
                                )
                                used_onnx_pose = False
                    pose = matched_pose(dense_observation, mesh_result[1])
                    if pose is not None:
                        if not used_onnx_pose:
                            # Keep the foreground box and confidence used by the tracker.
                            # Both crop and paste use the same current mesh anchors.
                            det = (det[0], det[1], mesh_result[0][2])
                        pose_source = "onnx_hybrid" if used_onnx_pose else "mesh_3d"
                # Telemetry detection worker (plan invariant observability): chẩn đoán
                # trực tiếp starvation/latency thay vì suy đoán từ phía render.
                worker_stats = {
                    "swap_generation": pose_generation,
                    "ms": round((time.perf_counter() - _det_t0) * 1000.0, 1),
                    "yunet_ms": round(yunet_ms, 1),
                    "yunet_cuda": yunet_cuda,
                    "mesh_ms": round(mesh_ms, 1),
                    "mesh_parallel": mesh_job is not None,
                    "flow_ms": round(flow_ms, 1),
                    "tracked_anchors": tracked_anchors,
                    "mesh": mesh_result is not None,
                    "mesh_status": mesh_status,
                    "mesh_failed": mesh_failed,
                    "mesh_req": bool(mesh_requested),
                    "has_tracker": tracker is not None,
                    "anchors": "mesh_3d" if pose is not None else "yunet",
                    "pose_source": pose_source,
                    "onnx_pose": onnx_pose_tracker.ready,
                    "onnx_pose_ms": round(onnx_pose_ms, 2),
                    "onnx_graphs": onnx_pose_tracker.graph_count,
                }
                frame_total_ms = (time.perf_counter() - _det_t0) * 1000.0
                with self._det_lock:
                    if not current_camera():
                        break
                    self._det_active_seq = -1
                    self._det_active_started = 0.0
                    self._det_active_yunet = False
                    if yunet_ms > 0.0:
                        self._det_last_yunet_frame_ms = frame_total_ms
                    else:
                        self._det_last_track_frame_ms = frame_total_ms
                try:
                    self._publish_live_detection(
                        gen, seq, frame, det, mesh_result[1] if mesh_result is not None else None,
                        captured_at=captured_at, worker_stats=worker_stats,
                        mesh_view=tracker.view_direction if mesh_result is not None else None,
                        mesh_depth=tracker.depth if mesh_result is not None else None,
                        **({"metric_pose": pose} if pose is not None else {}),
                    )
                except Exception:  # one bad publish must not kill worker
                    logging.getLogger(__name__).exception(
                        "Live detection publish failed (seq=%s)", seq
                    )
        except Exception as exc:  # surface fatal detector errors
            with self._det_lock:
                if not current_camera():
                    return
                self._det_active_seq = -1
                self._det_active_started = 0.0
                self._det_active_yunet = False
            logging.getLogger(__name__).exception("Live detector worker stopped")
            with contextlib.suppress(Exception):
                self._live_cam_failed.emit(
                    gen,
                    f"Bộ dò khuôn mặt gặp lỗi: {type(exc).__name__}: {exc}",
                )
        finally:
            if yunet_graph is not None:
                yunet_graph.close()
            if mesh_pool is not None:
                mesh_pool.shutdown(wait=True, cancel_futures=True)
            if tracker is not None:
                tracker.close()
            if onnx_pose_tracker.ready:
                with contextlib.suppress(Exception):
                    onnx_pose_tracker.close()

    def _publish_live_detection(
        self, gen: int, seq: int, frame: np.ndarray, det: Any, mesh: np.ndarray | None,
        *, captured_at: float = 0.0, mesh_view: FaceViewDirection | None = None,
        mesh_depth: np.ndarray | None = None, worker_stats: dict[str, Any] | None = None,
        metric_pose: LiveMetricPose | None = None,
    ) -> None:
        with self._det_lock:
            if gen != self._live_open_gen or self._closed or seq <= self._cam_lost_through:
                return
            # A detector from a previous camera may finish late with the
            # same sequence number. Publish stats only with its observation.
            if worker_stats is not None:
                # A provider change can finish during the hybrid fit itself.
                # Check at the publication boundary for both scheduling modes.
                if worker_stats.get("swap_generation", self._live_swap_gen) != self._live_swap_gen:
                    return
                count = int(getattr(self, "_det_worker_stats", {}).get("count", 0)) + 1
                self._det_worker_stats = dict(worker_stats, generation=gen, seq=seq, count=count)
            self._det_latest = (seq, frame, det)
            self._live_mesh_latest = (seq, frame, mesh) if mesh is not None else None
            self._live_metric_pose = metric_pose if mesh is not None else None
            self._live_mesh_view = mesh_view if mesh is not None else None
            self._live_mesh_depth = mesh_depth if mesh is not None else None
            self._live_mesh_captured_at = captured_at
            if mesh is None or self._live_det_wakeup_pending:
                return
            self._live_det_wakeup_pending = True
        self._live_det_ready.emit(gen)

    @Slot(int)
    def _on_live_det_ready(self, gen: int) -> None:
        if self._closed or not self._live_running.is_set() or gen != self._live_open_gen:
            return
        with self._det_lock:
            detector_wakeup = self._live_det_wakeup_pending
            self._live_det_wakeup_pending = False
            observation = self._live_mesh_latest
            detection = self._det_latest
            captured_at = self._live_mesh_captured_at
            metric_ready = self._live_metric_pose is not None
        with self._cam_frame_lock:
            seq = self._cam_frame_seq
        if not self._live_mesh_requested or observation is None:
            return
        mesh_seq = observation[0]
        # The camera tick may already have run with the previous detection.
        # Feed the new observation even while a render is in flight. Model
        # completions share this signal and must not schedule themselves.
        if (
            detector_wakeup and self._live_timer.isActive()
            and (
                seq == self._live_render_input_seq
                or (seq > self._live_render_input_seq and metric_ready and metric_pose_enabled())
            )
            and mesh_seq > self._sync_target_seq
            and 0 <= seq - mesh_seq <= _LIVE_MAX_DET_LAG_FRAMES
            and detection is not None and detection[2] is not None
            and detection[0] == mesh_seq and detection[1] is observation[1]
            and captured_at > 0.0 and 0.0 <= time.perf_counter() - captured_at <= _LIVE_MESH_MAX_AGE_S
            and (not self.isMinimized() or self.chk_virtual_cam.isChecked())
        ):
            self._prepare_live_compositor(seq, mesh_seq)
        if mesh_seq == seq == self._live_processed_seq and self._live_rendered_det_seq < seq:
            self._on_live_tick(refine_seq=seq)
        elif (
            self._live_timer.isActive() and self._live_rendered_det_seq < mesh_seq
            and 0 <= seq - mesh_seq <= _LIVE_MAX_DET_LAG_FRAMES
        ):
            self._on_live_tick()

    def _perf_mark(self, key: str, ms: float) -> None:
        acc = self._live_perf.get(key)
        if acc is None:
            acc = self._live_perf[key] = [0.0, 0.0, 0]  # total_ms, max_ms, count
        acc[0] += ms
        acc[1] = max(acc[1], ms)
        acc[2] += 1

    def _refresh_live_cfg(self) -> dict[str, Any]:
        """Snapshot config live một lần mỗi tick UI. Worker threads đọc snapshot này
        thay vì chạm Qt widget trực tiếp (Qt objects không thread-safe ngoài UI thread)."""
        cfg = {
            "swap_on": self.chk_live_swap.isChecked(),
            "fast": self._live_realtime_fast(),
            "restore": self._live_restore_enabled(),
            "engine": self._requested_engine(),
            "swap_goal": self._selected_swap_goal(),
            "donor_str": self.cmb_donor.currentData(),
            "donor_label": self.cmb_donor.currentText(),
            "blend_data": self.cmb_blend.currentData(),
        }
        with self._render_cfg_lock:
            self._render_cfg = cfg
        return cfg

    def _live_cfg(self) -> dict[str, Any]:
        """Config cho render path: refresh trực tiếp khi đang ở UI thread, còn worker
        thread thì đọc snapshot gần nhất (tươi trong vòng 1 tick ≈ 16ms)."""
        if threading.current_thread() is threading.main_thread():
            return self._refresh_live_cfg()
        with self._render_cfg_lock:
            return dict(self._render_cfg)

    def _on_live_tick(self, *, refine_seq: int | None = None) -> None:
        # tick_ui = cost thật trên UI thread (khác tick_total = end-to-end latency
        # capture→present qua async render). UI cost là thứ quyết định app có đứng không.
        _ui_t0 = time.perf_counter()
        try:
            self._on_live_tick_impl(refine_seq=refine_seq)
        finally:
            self._perf_mark("tick_ui", (time.perf_counter() - _ui_t0) * 1000.0)

    def _on_live_tick_impl(self, *, refine_seq: int | None = None) -> None:
        if self._closed:
            self.stop_live_preview()
            return
        _tick_t0 = time.perf_counter()
        self._poll_virtual_camera()
        if self.isMinimized() and not self.chk_virtual_cam.isChecked():
            return
        with self._cam_frame_lock:
            frame = self._cam_latest_frame
            seq = self._cam_frame_seq
            captured_at = self._cam_latest_at
        if frame is None or (refine_seq is not None and seq != refine_seq):
            return
        if self._live_black_warning:
            self._live_black_warning = False
            self.lbl_telemetry.setText("Đã nhận lại tín hiệu camera.")
        self._last_raw_frame = frame
        latest_capture_seq = seq
        self._live_rates.sample(_tick_t0, latest_capture_seq)
        # The hand detector is paced in rendered frames. Never slow it down
        # based on a faster camera while rendering is stalled or holding.
        self._live_fps = (
            self._live_rates.paste_fps if self.chk_live_swap.isChecked() else self._live_rates.capture_fps
        )
        if self._live_render_job is not None:
            if seq != self._live_render_input_seq:
                self._prepare_live_compositor(seq)
            return

        now = time.perf_counter()
        swap_on = self.chk_live_swap.isChecked()
        with self._live_neural_lock:
            engine = self._live_effective_engine
            has_texture = self._live_neural_result is not None
            trip = self._live_neural_meta.get("model_round_trip_ewma_ms", math.inf)
            texture_seq = self._live_neural_meta.get("source_seq")
        self._live_mesh_requested = (
            swap_on and self._live_realtime_fast()
            and (engine or self._requested_engine()) == "neural"
        )
        det = None
        mesh = None
        mesh_current = False
        mesh_failed = bool(getattr(self, "_det_worker_stats", {}).get("mesh_failed"))
        with self._det_lock:
            observation = self._det_latest
            mesh_observation = self._live_mesh_latest if self._live_mesh_requested else None
            mesh_captured_at = self._live_mesh_captured_at
            has_metric_pose = self._live_metric_pose is not None
            view = self._live_mesh_view
            depth = self._live_mesh_depth
        det_seq = observation[0] if observation is not None else -1
        mesh_seq = (
            mesh_observation[0]
            if mesh_observation is not None and mesh_observation[2] is not None
            else -1
        )
        mesh_age_s = now - mesh_captured_at if mesh_captured_at > 0.0 else 0.0
        stats = getattr(self, "_det_worker_stats", {}) or {}
        try:
            det_ms = float(stats.get("ms", 0.0) or 0.0)
        except (TypeError, ValueError):
            det_ms = 0.0
        active_seq = int(getattr(self, "_det_active_seq", -1))
        active_started = float(getattr(self, "_det_active_started", 0.0) or 0.0)
        active_fresh = (
            active_started > 0.0 and 0.0 <= now - active_started < 0.30
        )
        active_relevant = (
            active_fresh and active_seq >= 0 and 0 <= seq - active_seq <= 1
        )
        remaining_s: float | None = None
        if active_relevant:
            yunet_active = bool(getattr(self, "_det_active_yunet", False))
            last_ms = float(
                getattr(
                    self,
                    "_det_last_yunet_frame_ms" if yunet_active else "_det_last_track_frame_ms",
                    0.0,
                )
                or 0.0
            )
            estimated_ms = last_ms if last_ms > 0.0 else det_ms * (1.25 if yunet_active else 1.0)
            elapsed_ms = max(0.0, (now - active_started) * 1000.0)
            remaining_s = max(0.0, (estimated_ms - elapsed_ms) / 1000.0)
        # Consume every unseen in-order exact mesh, including in v1. Waiting
        # for the next detection when one is already ready can starve display
        # for the entire fallback budget. Only defer an older v1 refinement.
        active_newer_pending = bool(
            active_relevant and remaining_s is not None and active_seq > mesh_seq
            and not has_metric_pose and mesh_seq < self._live_processed_seq
            and remaining_s <= _LIVE_EXACT_WAIT_MAX_REMAINING_S
            and (
                self._live_last_submit_at <= 0.0
                or now - self._live_last_submit_at <= _LIVE_EXACT_WAIT_BUDGET_S
            )
        )
        # Both modes can recover a held capture. A wait can advance the
        # attempted sequence without showing anything. Only a successful
        # paste and an already consumed detection must prevent a rewind.
        exact_obs_ready = bool(
            self._live_mesh_requested and not mesh_failed
            and not active_newer_pending
            and mesh_seq > self._live_rendered_det_seq
            and (mesh_seq > self._last_pasted_seq or mesh_seq == self._last_pasted_seq == seq)
            and observation is not None and observation[2] is not None
            and mesh_seq == det_seq
            and 0 <= seq - mesh_seq <= _LIVE_MAX_DET_LAG_FRAMES
            and captured_at > 0.0 and mesh_captured_at > 0.0
            and 0.0 <= mesh_age_s <= _LIVE_MESH_MAX_AGE_S
        )
        exact_mesh_selected = False
        if (
            exact_obs_ready and has_texture and self._live_timer.isActive()
            and refine_seq is None
        ):
            if (
                has_metric_pose and trip <= _LIVE_SYNC_MAX_MS and isinstance(texture_seq, int)
                and texture_seq < mesh_seq and mesh_age_s < _LIVE_SYNC_MAX_CAPTURE_S
                and not self._live_hand_blocks_model
            ):
                # One non-renewable budget, even if newer detections arrive.
                # Preserve the observation watermark until render submission.
                if self._sync_until == 0.0:
                    self._sync_until = min(
                        now + _LIVE_SYNC_MAX_MS / 1000, mesh_captured_at + _LIVE_SYNC_MAX_CAPTURE_S,
                    )
                if now < self._sync_until:
                    self._prepare_live_compositor(latest_capture_seq, mesh_seq)
                    if not self._sync_timer.isActive():
                        self._sync_timer.start(max(1, math.ceil((self._sync_until - now) * 1000)))
                    return
            seq, frame, _ = mesh_observation
            exact_mesh_selected = True
        if (
            not exact_mesh_selected and self._live_mesh_requested and has_texture
            and self._live_timer.isActive() and refine_seq is None
            and seq > self._live_processed_seq and captured_at > 0.0 and not mesh_failed
        ):
            # Chờ mesh tối đa theo thời gian còn lại thật của frame detector
            # đang chạy: đủ gần thì đợi mesh exact (wake ngay khi publish),
            # còn ước lượng >40 ms thì không khóa cứng; nếu detector đang xử lý
            # gần xong thì trì hoãn render stale trong ngân sách ngắn để ưu tiên
            # khung 3D exact thay vì warp 2D.
            wait_cap_s = _LIVE_MESH_WAIT_CAP_S
            if self._live_mesh_wait_until == 0.0:
                if active_relevant and remaining_s is not None:
                    wait_s = min(wait_cap_s, remaining_s + 0.008) if remaining_s <= 0.040 else 0.0
                elif det_seq < 0 or seq - det_seq <= 1:
                    wait_s = min(
                        max(0.012, wait_cap_s),
                        min(0.040, max(_LIVE_MESH_WAIT_S, det_ms / 1000.0 + 0.006)),
                    )
                else:
                    wait_s = 0.0
                self._live_mesh_wait_until = now + wait_s if wait_s > 0.0 else -1.0
            # A capture can advance the detector lag from one to two while
            # the short mesh wait is running. Finish only that original wait
            # for a new 3D observation. Never start or extend it at lag two.
            can_wait = active_relevant or det_seq < 0 or seq - det_seq <= 1 or (
                has_metric_pose and active_fresh and self._live_processed_seq < active_seq
                and seq - active_seq == 2 and now - active_started < _LIVE_MESH_MAX_AGE_S
            )
            if now < self._live_mesh_wait_until and can_wait:
                self._prepare_live_compositor(seq)
                return
            if (
                active_relevant and remaining_s is not None
                and remaining_s <= _LIVE_EXACT_WAIT_MAX_REMAINING_S
                and (
                    self._live_last_submit_at <= 0.0
                    or now - self._live_last_submit_at <= _LIVE_EXACT_WAIT_BUDGET_S
                )
            ):
                # Detector đang xử lý gần xong: giữ chất lượng 3D exact thay vì
                # submit khung stale chỉ để lấp 16 ms; ngân sách trễ chặn cứng.
                self._prepare_live_compositor(seq)
                return
        is_det_refine = seq == self._live_processed_seq
        if is_det_refine and not (
            self._live_mesh_requested
            and det_seq == seq
            and observation is not None
            and observation[2] is not None
            and mesh_observation is not None
            and mesh_observation[0] == seq
            and mesh_observation[2] is not None
            and self._live_rendered_det_seq < seq
        ):
            # Không có mặt/mesh mới cho cùng seq → tránh render lặp 2× mỗi khung.
            return
        if observation is not None:
            detected_seq, detected_frame, detected_face = observation
            frames_behind = seq - detected_seq
            if 0 <= frames_behind <= _LIVE_MAX_DET_LAG_FRAMES:
                det = detected_face
            if mesh_observation is not None and mesh_observation[0] == seq:
                mesh = mesh_observation[2]
                # Freshness theo sequence number — không dùng object identity.
                mesh_current = True
            # Có texture sẵn sàng thì vẫn phải hiệu chỉnh pose stale kể cả khi
            # khung trước bị held (_live_swap_ready=False) — nếu bỏ qua, texture
            # cũ bị dán bằng mốc thô lệch 1–3 khung rồi giật về khi frame sau ready.
            if swap_on and (self._live_swap_ready or has_texture) and det is not None and frames_behind > 0:
                from imageguard.evaluation.tracker_compositor import (
                    correct_stale_pose_transform,
                )

                bbox, conf, landmarks = det
                _corr_t0 = time.perf_counter()
                corrected_pose = correct_stale_pose_transform(
                    detected_frame, frame, bbox, landmarks
                )
                self._perf_mark("correction", (time.perf_counter() - _corr_t0) * 1000.0)
                if corrected_pose is not None:
                    corrected, mat_full = corrected_pose
                    # Bbox đồng bộ cùng transform similarity để HUD khớp mốc.
                    x, y, w, h = bbox
                    corners = np.array(
                        [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32
                    )
                    moved_corners = cv2.transform(corners[None], mat_full)[0]
                    # boundingRect của OpenCV tính width theo pixel inclusive (+1) —
                    # bbox ở đây là hình chữ nhật liên tục nên lấy hiệu min/max trực tiếp.
                    bx0, bx1 = moved_corners[:, 0].min(), moved_corners[:, 0].max()
                    by0, by1 = moved_corners[:, 1].min(), moved_corners[:, 1].max()
                    det = (
                        (round(float(bx0)), round(float(by0)),
                         round(float(bx1 - bx0)), round(float(by1 - by0))),
                        conf,
                        corrected,
                    )
                    if (
                        mesh is None
                        and mesh_observation is not None
                        and mesh_observation[0] == detected_seq
                    ):
                        # Mesh thuộc cùng observation với detection — hiệu chỉnh cùng
                        # transform similarity (rotation/scale-aware), không còn giới
                        # hạn tịnh tiến thuần hay chỉ frames_behind == 1. mesh_current
                        # vẫn False: mesh stale chỉ rigid compensation (plan invariant 3).
                        mesh = cv2.transform(mesh_observation[2][None], mat_full)[0].astype(
                            np.float32
                        )
                        mesh_current = False
                else:
                    # Fail-closed: correction không tin được (quay/scale quá nhanh,
                    # thiếu feature) thì KHÔNG dùng mốc cũ không bù. Compositor rơi
                    # về hold/velocity-extrapolate cho tới khi detector kịp khung mới.
                    det = None

                # The detector can publish this capture while optical flow runs.
                # Consume the entire publication together, even if flow failed.
                # Never promote the transformed mesh from a previous capture.
                if self._live_mesh_requested and self._profile_guard.use_late_mesh:
                    with self._det_lock:
                        latest = self._det_latest
                        exact = self._live_mesh_latest
                        if (
                            latest is not None and exact is not None
                            and latest[0] == exact[0] == seq and latest[2] is not None
                        ):
                            det_seq, _, det = latest
                            mesh = exact[2]
                            mesh_current = True
                            view = self._live_mesh_view
                            depth = self._live_mesh_depth

        # Never move the rendered watermarks backwards: an exact detector frame
        # can be older than a stale latest camera frame that was just rendered.
        self._live_processed_seq = max(self._live_processed_seq, seq)
        self._sync_timer.stop()
        self._sync_until = 0.0
        self._live_mesh_wait_until = 0.0
        if det_seq == seq:
            self._live_rendered_det_seq = max(self._live_rendered_det_seq, seq)
        if not is_det_refine:
            self._live_tick_count += 1

        self._live_face = (det[0], det[2]) if det is not None else None

        _swap_t0 = time.perf_counter()
        if self._live_timer.isActive():
            comp, error = self._prepare_live_compositor(latest_capture_seq)
            with self._live_neural_lock:
                has_texture = self._live_neural_result is not None
                swap_error = self._live_neural_error
            self._live_last_submit_at = time.perf_counter()
            self._submit_live_render(
                comp if has_texture and det is not None else None,
                frame, det, mesh, mesh_current, seq, _tick_t0,
                waiting_message=error or swap_error,
                mesh_view=view if mesh_current else None,
                mesh_depth=depth if mesh_current else None,
            )
            return
        rendered = (
            self._apply_live_swap(
                frame, det=det, mesh=mesh, mesh_current=mesh_current, frame_seq=seq
            )
            if mesh is not None
            else self._apply_live_swap(frame, det=det, frame_seq=seq)
        )
        self._perf_mark("apply_swap", (time.perf_counter() - _swap_t0) * 1000.0)
        self._present_live_frame(frame, rendered, _tick_t0)

    def _present_live_frame(
        self, frame: np.ndarray, rendered: tuple[np.ndarray, str, bool], started_at: float,
        preview: _LivePreview | None = None,
    ) -> None:
        _ui_t0 = time.perf_counter()
        try:
            self._present_live_frame_impl(frame, rendered, started_at, preview)
        finally:
            self._perf_mark("present_ui", (time.perf_counter() - _ui_t0) * 1000.0)

    @staticmethod
    def _measure_live_telemetry(frame: np.ndarray) -> tuple[float, float, float, str]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        luma = cv2.mean(gray)[0]
        clipped = cv2.compare(gray, 240, cv2.CMP_GE)
        clip_hi = cv2.countNonZero(clipped) * 100.0 / gray.size
        # The default Laplacian kernel on 8-bit input fits in signed 16-bit.
        _mean, std = cv2.meanStdDev(cv2.Laplacian(gray, cv2.CV_16S))
        sharp = float(std[0, 0] ** 2)
        if luma < 32.0:
            warn = "Khung hình quá tối — tăng sáng để giữ chi tiết cảm biến."
        elif clip_hi >= 12.0:
            warn = f"Vùng sáng cao bão hòa ({clip_hi:.1f}%) — giảm đèn chiếu trực tiếp."
        elif sharp < 25.0:
            warn = "Khung hình hơi mờ — giữ yên camera hoặc lấy nét lại."
        else:
            warn = ""
        return luma, clip_hi, sharp, warn

    def _live_preview_tag(self) -> str:
        if not self.chk_live_swap.isChecked():
            return "RAW CAMERA"
        info = getattr(self, "_live_rt_engine_info", None) or {}
        engine = info.get("effective")
        if not engine:
            return "FACE-SWAP LIVE"
        note = ""
        if info.get("coercion") == "fast_mode":
            note = " fast"
        elif str(info.get("coercion", "")).startswith("fallback:"):
            note = " fallback"
        # W6 (12/2026): hiển thị EP THẬT của session swap trên HUD. Mode "auto"
        # hạ xuống CPU chỉ ghi log (xem _make_session) — không có nhãn này thì
        # người dùng không bao giờ biết mặt trễ do chạy CPU. Đo webcam 18/12:
        # CPU gen ~461–655 ms vs CUDA ~35–61 ms → texture cũ 7 khung vs 1–2.
        from imageguard.evaluation.neural_swap import provider_label

        with self._live_neural_lock:
            meta = self._live_neural_meta
        label = provider_label(
            meta.get("providers") if isinstance(meta, dict) else None, str(engine)
        )
        if label == "CPU":
            note += " · CPU (CHẬM — mặt trễ khi quay! kiểm tra CUDA)"
        elif label:
            note += f" · {label}"
        return f"FACE-SWAP LIVE · {engine}{note}"

    @staticmethod
    def _draw_live_preview_hud(
        display: np.ndarray,
        face: tuple[tuple[int, int, int, int], np.ndarray] | None,
        tag: str,
        fps: float,
        telemetry: tuple[float, float, float, str],
        *,
        scale: float = 1.0,
        copy: bool = True,
    ) -> np.ndarray:
        luma, _, sharp, warn = telemetry
        bbox, landmarks = face if face is not None else (None, None)
        if scale != 1.0 and math.isfinite(scale) and scale > 0.0:
            if bbox is not None:
                bbox = tuple(round(float(v) * scale) for v in bbox)
            if landmarks is not None:
                landmarks = np.asarray(landmarks, dtype=np.float32) * float(scale)
        fps_txt = f"{fps:.0f}" if math.isfinite(fps) else "0"
        return draw_live_hud(
            display,
            face_bbox=bbox,
            landmarks=landmarks,
            status_line=(
                f"{tag} · {fps_txt} FPS · Sáng {luma:.0f}/255 · Nét {sharp:.0f}"
            ),
            warning_line=warn,
            copy=copy,
        )

    def _present_live_frame_impl(
        self, frame: np.ndarray, rendered: tuple[np.ndarray, str, bool], started_at: float,
        preview: _LivePreview | None,
    ) -> None:
        with self._live_neural_lock:
            model_failure = self._live_model_failure
        # Every async preview is queued *after* the render's camera submission.
        # A slow preview can outlive every marker in the bounded history. It
        # may still update the label but must never publish or overwrite state.
        early_sent = preview is not None and not model_failure
        if not model_failure:
            for early_idx, early_frame in enumerate(self._live_vcam_early_sent):
                if early_frame is rendered[0]:
                    del self._live_vcam_early_sent[early_idx]
                    early_sent = True
                    break
        if model_failure:
            if self._vcam is not None:
                self._vcam.clear_pending()
            self._live_vcam_early_sent.clear()
            if rendered[2]:
                # An in-flight render can complete just after its model process exits.
                preview = _LivePreview(None)
            rendered = frame, model_failure, False
        if early_sent:
            # Khung đã được đẩy lên OBS ngay lúc render xong; preview chỉ vẽ UI,
            # không gửi trùng và không ghi đè state mới hơn bằng kết quả cũ.
            display_bgr = rendered[0]
        else:
            display_bgr, message, self._live_swap_ready = rendered
            self._swap_error_msg = self._tracking_notice.update(
                message, self._live_swap_ready, time.perf_counter(),
            )
            # Gửi bản đã gắn mặt (chưa vẽ HUD) lên virtual camera cho Meet.
            _vcam_t0 = time.perf_counter()
            self._send_virtual_camera(display_bgr)
            self._perf_mark("vcam_send", (time.perf_counter() - _vcam_t0) * 1000.0)
        if self.isMinimized():
            return

        refresh_telemetry = self._live_tick_count % 5 == 1
        if preview is not None:
            refresh_telemetry = preview.telemetry is not None
            if preview.telemetry is not None:
                self._live_telemetry_vals = preview.telemetry
                self._perf_mark("telemetry", preview.telemetry_ms)
        elif refresh_telemetry:
            _tele_t0 = time.perf_counter()
            self._live_telemetry_vals = self._measure_live_telemetry(frame)
            self._perf_mark("telemetry", (time.perf_counter() - _tele_t0) * 1000.0)
        luma, clip_hi, sharp, warn = self._live_telemetry_vals
        ep_label = ""
        gen_ms: float | None = None
        if self.chk_live_swap.isChecked():
            from imageguard.evaluation.neural_swap import provider_label

            with self._live_neural_lock:
                meta = self._live_neural_meta
                engine_now = (getattr(self, "_live_rt_engine_info", None) or {}).get("effective")
            if engine_now and isinstance(meta, dict):
                ep_label = provider_label(meta.get("providers"), str(engine_now))
                raw_gen = meta.get("generator_ms")
                if isinstance(raw_gen, (int, float)):
                    gen_ms = float(raw_gen)

        ep_pill = getattr(self, "lbl_rt_ep", None)
        if ep_pill is not None:
            if not self.chk_live_swap.isChecked():
                ep_pill.setText("EP: tắt ghép mặt")
                _set_ep_style(ep_pill, _EP_STYLE_OFF)
            elif model_failure:
                ep_pill.setText("EP: LỖI PROVIDER")
                _set_ep_style(ep_pill, _EP_STYLE_ERROR)
            elif self._live_model_process.warm_status().get("stage") == "trt_compile":
                self._refresh_ep_pill_from_cache()
            elif ep_label == "CPU":
                ms_txt = f" · {gen_ms:.0f} ms" if gen_ms is not None else ""
                ep_pill.setText(f"EP: CPU (CHẬM{ms_txt})")
                _set_ep_style(ep_pill, _EP_STYLE_ERROR)
            elif ep_label:
                ms_txt = f" · {gen_ms:.0f} ms" if gen_ms is not None else ""
                ep_pill.setText(f"EP: {ep_label}{ms_txt}")
                _set_ep_style(ep_pill, _EP_STYLE_ACTIVE)
            elif (
                self._live_model_process.warm_status().get("state") == "ready"
                and self._live_face is None
            ):
                self._refresh_ep_pill_from_cache()
            elif self._live_preparing_model or (
                self._live_model_process.warm_status().get("state") == "warming"
            ):
                pending = "TensorRT" if self.cmb_swap_provider.currentData() == "tensorrt" else "mô hình"
                ep_pill.setText(f"EP: đang nạp {pending}…")
                _set_ep_style(ep_pill, _EP_STYLE_WARMING)
            else:
                self._show_pending_provider()

        # W6: cảnh báo ĐỎ khi swap neural rơi xuống CPU hoặc fail-closed provider lỗi.
        # Không để cảnh báo ánh sáng/mờ nhẹ che khuất cảnh báo CPU fallback.
        is_critical_banner = False
        warm_ready_no_face = (
            self.chk_live_swap.isChecked()
            and self._live_face is None
            and not ep_label
            and self._live_model_process.warm_status().get("state") == "ready"
        )
        tracking_hint = self._tracking_notice.visible
        if model_failure or (self._swap_error_msg and not tracking_hint):
            banner_warn = model_failure or self._swap_error_msg
            is_critical_banner = bool(model_failure)
        elif self._live_model_process.warm_status().get("stage") == "trt_compile":
            banner_warn = (
                "Đang khởi động TensorRT. Lần đầu có thể mất vài phút. "
                "Để ghép sớm hơn, chọn Tự động GPU trong mục Tăng tốc GPU."
            )
        elif warm_ready_no_face:
            banner_warn = "Mô hình GPU đã sẵn sàng — hãy ngồi gần và nhìn thẳng vào camera."
        elif self._live_preparing_model:
            banner_warn = "Đang chuẩn bị mô hình gắn mặt…"
        elif ep_label == "CPU":
            banner_warn = (
                "Swap đang chạy CPU — mặt sẽ trễ/lệch khi quay đầu. "
                "Hãy chọn 'CUDA bắt buộc' hoặc kiểm tra driver/DLL CUDA."
            )
            if warn:
                banner_warn = f"{banner_warn} ({warn})"
            is_critical_banner = True
        else:
            banner_warn = warn or tracking_hint

        style = _LIVE_WARN_STYLE_AMBER
        if is_critical_banner:
            style = _LIVE_WARN_STYLE_RED
        elif banner_warn and banner_warn == tracking_hint and tracking_hint not in _TRACKING_ACTIONS:
            style = _LIVE_TRACKING_STYLE
        if self.lbl_warning.styleSheet() != style:
            self.lbl_warning.setStyleSheet(style)
        if banner_warn:
            if self.lbl_warning.text() != banner_warn:
                self.lbl_warning.setText(banner_warn)
            if self.lbl_warning.isHidden():
                self.lbl_warning.show()
        elif not self.lbl_warning.isHidden() or self.lbl_warning.text():
            self.lbl_warning.clear()
            self.lbl_warning.hide()

        _disp_t0 = time.perf_counter()
        if preview is not None:
            if preview.image is None:
                return
            self.lbl_live.setPixmap(QPixmap.fromImage(preview.image))
            self._live_plain_preview = None
            if preview.plain_view is not None and display_bgr is self._last_pasted_frame:
                self._live_plain_preview = (
                    weakref.ref(display_bgr), preview.plain_view, self.lbl_live.pixmap().cacheKey(),
                )
        else:
            self._live_plain_preview = None
            if self.chk_hud.isChecked():
                display_bgr = self._draw_live_preview_hud(
                    display_bgr, self._live_face, self._live_preview_tag(), self._live_fps,
                    self._live_telemetry_vals,
                )
            self._set_pixmap_fit(self.lbl_live, display_bgr, 640, 480)
        display_ms = (time.perf_counter() - _disp_t0) * 1000.0
        self._perf_mark("display", display_ms)
        self._perf_mark("tick_total", (time.perf_counter() - started_at) * 1000.0)
        if not refresh_telemetry:
            return
        face_state = "Có" if self._live_face else "Đang tìm"
        ep_tele = ""
        if ep_label:
            ms_part = f" {gen_ms:.0f}ms" if gen_ms is not None else ""
            ep_tele = f" · Swap EP: {ep_label}{ms_part}"
        tele_3d = ""
        if self.chk_live_swap.isChecked() and metric_pose_enabled():
            # The next render may already own _comp_lock. A queued preview
            # carries its own fit. Only synchronous rendering uses the UI copy.
            fit = preview.decision if preview is not None else getattr(self, "_live_fit_debug", None)
            decision = (fit or {}) if rendered[2] else {}
            parts_3d = ["3DMM Fit" if decision.get("fit_3d") else "3D: v2"]
            if decision.get("sh_relight"):
                parts_3d.append("SH 3D")
            raw_gap = decision.get("gap_ms")
            if isinstance(raw_gap, (int, float)):
                parts_3d.append(f"gap={raw_gap:.0f}ms")
            elif isinstance(decision.get("seq_gap"), int):
                parts_3d.append(f"gap={decision['seq_gap']} khung")
            raw_yaw = decision.get("yaw_deg")
            if isinstance(raw_yaw, (int, float)):
                parts_3d.append(f"Yaw={raw_yaw:.0f}°")
            tele_3d = " · " + " · ".join(parts_3d)
        rates = f"Thu {self._live_rates.capture_fps:.1f} FPS"
        if self.chk_live_swap.isChecked():
            rates += f" · Ghép mới {self._live_rates.paste_fps:.1f} FPS"
        self.lbl_telemetry.setText(
            f"Thiết bị [{self._current_camera_index()}] · "
            f"{frame.shape[1]}×{frame.shape[0]} · {rates} · "
            f"Luma: {luma:.1f}/255 · Bão hòa: {clip_hi:.1f}% · "
            f"Độ nét Laplacian: {sharp:.0f}\nKhuôn mặt YuNet: {face_state}{ep_tele}{tele_3d}"
        )

    # --- Background tasks ---
    def _set_busy(self, busy: bool) -> None:
        self._enable_pair_controls(not busy)
        for w in (
            self.cmb_camera,
            self.btn_refresh_cams,
            self.btn_live,
            self.btn_compare,
            self.btn_screen_recap,
            self.btn_live_copymove,
            self.btn_burst_control,
            self.btn_browse_donor,
            self.cmb_swap_provider,
            self.cmb_live_pipeline,
            self.chk_swap_eyes,
            self.cmb_burst_engine,
            self.spin_burst_frames,
        ):
            w.setEnabled(not busy)
        if self._cam_reader_thread is not None and not self._live_running.is_set():
            self.btn_live.setEnabled(False)
        if busy:
            self.btn_open_orig.setEnabled(False)
            self.btn_open_fake.setEnabled(False)
            self.btn_open_enhance.setEnabled(False)
            self.btn_save_plate.setEnabled(False)
        else:
            self.btn_open_enhance.setEnabled(self._dual_result_path is not None)
            has_comp = self._compare_result is not None
            has_cross = self._cross_result is not None
            has_burst = self._burst_paths is not None
            self.btn_open_orig.setEnabled(
                has_comp
                or self._dual_result_path is not None
                or (
                    has_cross
                    and bool(self._cross_result.get("real_dual_path"))
                    and Path(self._cross_result["real_dual_path"]).is_file()
                )
                or (has_burst and self._burst_paths["orig"].is_file())
            )
            self.btn_open_fake.setEnabled(
                (has_comp and self._compare_mode in ("faceswap", "copymove"))
                or (
                    has_cross
                    and bool(self._cross_result.get("tampered_dual_path"))
                    and Path(self._cross_result["tampered_dual_path"]).is_file()
                )
                or (has_burst and self._burst_paths["fake"].is_file())
            )
            self.btn_save_plate.setEnabled(
                (has_comp and self._compare_mode in ("faceswap", "copymove"))
                or (
                    has_cross
                    and (
                        Path(
                            self._cross_result.get(
                                "out_dir", data_root() / "camera_demo/cross_camera"
                            )
                        )
                        / "multicam_fake_plate.png"
                    ).is_file()
                )
                or (
                    has_burst
                    and "plate" in self._burst_paths
                    and self._burst_paths["plate"].is_file()
                )
            )

    def _show_error(self, msg: str) -> None:
        self.lbl_err.setText(redact_paths_in_message(msg))
        self.lbl_err.show()

    def _start_worker(
        self,
        op: str,
        task: Callable[[Callable[[int, str], None], threading.Event], object],
    ) -> None:
        if self._worker is not None or self._closed:
            return
        self.lbl_err.hide()
        reader = self._cam_reader_thread

        def run_task(
            emit_progress: Callable[[int, str], None], cancelled: threading.Event,
        ) -> object:
            if reader is not None and reader.is_alive():
                reader.join(timeout=_CAMERA_RELEASE_WAIT_S)
                if reader.is_alive():
                    raise RuntimeError("Đang tắt camera. Đợi thiết bị dừng rồi thử lại.")
                if cancelled.is_set():
                    return None
            return task(emit_progress, cancelled)

        worker = _StudioWorker(op, run_task)
        self._worker = worker
        worker.signals.progress.connect(self._on_worker_progress)
        worker.signals.completed.connect(self._on_worker_done)
        self._set_busy(True)
        self._pool.start(worker)

    @Slot(int, str)
    def _on_worker_progress(self, pct: int, msg: str) -> None:
        if self._closed:
            return
        self.progress.setValue(pct)
        self.lbl_compare_status.setText(msg)

    def _track_temp_path(self, path: Path) -> None:
        with self._temp_lock:
            self._temp_paths.add(path)

    def _cleanup_unselected_temp_paths(self) -> None:
        keep = self.selected_path.resolve() if self.selected_path is not None else None
        with self._temp_lock:
            paths = list(self._temp_paths)
            self._temp_paths.clear()
        for p in paths:
            try:
                if keep is not None and p.resolve() == keep:
                    continue
                if p.is_file():
                    p.unlink()
            except OSError:
                continue

    def refresh_cameras(self) -> None:
        self.stop_live_preview()
        self.lbl_telemetry.setText("Đang dò các cổng camera (index 0..3)…")
        self._start_worker(
            "probe", lambda _p, _c: probe_camera_details(max_index=4, warmup_frames=4)
        )

    def run_burst_multi_camera_control(self) -> None:
        """Burst N khung trên MỌI camera đang mở: gắn Deepfake từng khung rồi dò lại."""
        if self._worker is not None or self._closed:
            return
        prepared = self._get_prepared_donor()
        if prepared is None:
            self._show_error("Chưa chọn ảnh khuôn mặt nguồn hợp lệ để ghép Deepfake.")
            return
        self.stop_live_preview()
        frame_count = int(self.spin_burst_frames.value())
        raw_engine = str(self.cmb_burst_engine.currentData() or "poisson")
        engine = (
            "neural"
            if raw_engine in ("neural", "neural_hyperswap", "neural_facedancer")
            else "poisson"
        )
        swap_goal = self._selected_swap_goal()
        if engine == "neural":
            from imageguard.evaluation.neural_swap import neural_swap_error

            issue = neural_swap_error()
            if issue is not None:
                self._show_error(
                    f"Engine neural chưa sẵn sàng ({issue}) — chạy "
                    "scripts/download_neural_swap.py rồi thử lại."
                )
                return
        self.progress.setValue(3)
        self.lbl_compare_status.setText("Đang dò camera khả dụng…")
        source_bgr = prepared.bgr
        source_label = prepared.label or "donor"

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            from imageguard.evaluation.camera_deepfake_demo import (
                run_multi_camera_deepfake_control,
            )
            from imageguard.ingest.camera import probe_camera_indices

            devices = probe_camera_indices(max_index=4)
            if not devices:
                devices = [self._current_camera_index()]
            emit_prog(
                4,
                strings.LIVE_DEMO_BURST_RUNNING.format(
                    devices=", ".join(f"dev {i}" for i in devices),
                ),
            )
            return run_multi_camera_deepfake_control(
                devices,
                source_bgr,
                data_root() / "camera_demo",
                frame_count=frame_count,
                frame_interval_s=0.5,
                warmup_frames=3,
                methods=[
                    "deepfake_physics",
                    "deepfake",
                    "deepfake_ml",
                    "deepfake_effort",
                    "deepfake_screen",
                ],
                engine=engine,
                swap_goal=swap_goal,
                boost=2 if engine == "neural" else 1,
                enhance=False,
                source_face_label=source_label,
                progress_cb=lambda frac, stage: (
                    None
                    if cancel_ev.is_set()
                    else emit_prog(max(5, int(frac * 99)), stage)
                ),
                cancel=cancel_ev,
            )

        self._start_worker("burst", _task)

    def _synthesize_compare_pair(
        self,
        orig_bgr: np.ndarray,
        orig_path: Path,
        source_path: Path,
        engine: str,
        swap_goal: str,
        blend_mode: str,
        smooth_skin: bool,
        emit_prog: Callable[[int, str], None],
    ) -> tuple[Path, np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Tổng hợp ảnh gắn mặt cho đối chứng khép kín (Neural hoặc Classical)."""
        raw_src = np.fromfile(str(source_path), dtype=np.uint8)
        donor_bgr = cv2.imdecode(raw_src, cv2.IMREAD_COLOR)
        if engine == "neural":
            from imageguard.evaluation.neural_swap import gfpgan_available

            goal_lbl = {
                "identity": "InSwapper-128 (Identity)",
                "reconstruction": "HyperSwap-256",
                "expression": "FaceDancer-256 (Biểu cảm)",
                "3d_shape": "HifiFace-256 (3D Shape)",
                "live_expression": "GHOST-256 (Live Expression)",
                "max_identity": "ReSwapper-256 (Max Identity)",
            }.get(swap_goal, "Neural")
            emit_prog(
                35,
                f"Bước 2/4 — Tổng hợp gắn mặt Deepfake Neural {goal_lbl}…",
            )
            from imageguard.evaluation.swap_goals import DEFAULT_NEURAL_SWAP_KWARGS

            swapper, prepared, def_boost = self._get_neural_swapper_and_source(
                source_path, goal=swap_goal
            )
            fake_bgr, meta = swapper.swap(
                orig_bgr,
                prepared,
                boost=def_boost,
                enhance=gfpgan_available(),
                **DEFAULT_NEURAL_SWAP_KWARGS,
            )
            from imageguard.evaluation.synth_disclosure import apply_deepfake_disclosure

            fake_bgr = apply_deepfake_disclosure(fake_bgr)
            ok_f, enc_f = cv2.imencode(".png", fake_bgr)
            if not ok_f:
                raise RuntimeError("Không mã hóa được ảnh Face-Swap Neural PNG.")
            fake_path = self._out_dir / f"demo_faceswap_{secrets.token_hex(4)}.png"
            fake_path.write_bytes(enc_f.tobytes())
            self._track_temp_path(fake_path)
            return fake_path, fake_bgr, donor_bgr, meta

        emit_prog(35, "Bước 2/4 — Tổng hợp gắn khuôn mặt Deepfake (Face-Swap + Kính)…")
        fake_path, meta = synthesize_face_swap_file(
            orig_path,
            source_path,
            self._out_dir,
            blend_mode=blend_mode,
            smooth_skin=smooth_skin,
            preserve_glasses=True,
            glasses_mode="full",
        )
        self._track_temp_path(fake_path)
        fake_raw = np.fromfile(str(fake_path), dtype=np.uint8)
        fake_bgr = cv2.imdecode(fake_raw, cv2.IMREAD_COLOR)
        if fake_bgr is None:
            raise RuntimeError("Không đọc lại được ảnh Face-Swap vừa tạo.")
        return fake_path, fake_bgr, donor_bgr, meta

    def run_closed_loop_comparison(self, frame_bgr: np.ndarray | None = None) -> None:
        if self._worker is not None or self._closed:
            return
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not Path(donor_str).is_file():
            self._show_error("Chưa chọn ảnh khuôn mặt nguồn hợp lệ để ghép Deepfake.")
            return
        source_path = Path(donor_str)
        blend_mode, smooth_skin = self.cmb_blend.currentData()
        engine = self._selected_engine()
        swap_goal = self._selected_swap_goal()
        cam_idx = self._current_camera_index()
        show_mask = self.chk_show_mask.isChecked()

        # Lấy frame hiện tại nếu camera đang mở, rồi nhả camera trước khi chạy ONNX.
        seed_frame = (
            frame_bgr.copy()
            if frame_bgr is not None
            else (
                self._last_raw_frame.copy()
                if self._live_timer.isActive() and self._last_raw_frame is not None
                else None
            )
        )
        self.stop_live_preview()
        self.progress.setValue(5)
        self.lbl_compare_status.setText("Đang chuẩn bị đối chứng khép kín…")

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any] | None:
            from imageguard.evaluation.swap_goals import compute_facefit_metrics

            emit_prog(15, "Bước 1/4 — Thu khung hình gốc từ Camera…")
            if seed_frame is not None:
                orig_bgr = seed_frame
            elif self._capture_fn is not None:
                orig_bgr = self._capture_fn(cam_idx)
            else:
                orig_bgr = _read_frame_from_device(cam_idx, warmup_frames=4)

            self._out_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".png", orig_bgr)
            if not ok:
                raise RuntimeError("Không mã hóa được ảnh gốc PNG.")
            orig_path = self._out_dir / f"demo_live_orig_{secrets.token_hex(4)}.png"
            orig_path.write_bytes(enc.tobytes())
            self._track_temp_path(orig_path)

            fake_path, fake_bgr, donor_bgr, meta = self._synthesize_compare_pair(
                orig_bgr,
                orig_path,
                source_path,
                engine,
                swap_goal,
                blend_mode,
                smooth_skin,
                emit_prog,
            )
            fit_metrics = compute_facefit_metrics(
                fake_bgr, donor_bgr, orig_bgr, swap_meta=meta
            )

            emit_prog(55, "Bước 3/4 — Kiểm chứng bộ dò Deepfake & Vật lý trên ảnh gốc…")
            orig_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=orig_path,
                    methods=list(_DEMO_COMPARE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(orig_report, ErrorResult):
                raise RuntimeError(f"{orig_report.code.value}: {orig_report.message}")  # noqa: TRY004

            emit_prog(
                80,
                "Bước 4/4 — Kiểm chứng bộ dò Deepfake & Vật lý trên ảnh sau gắn mặt…",
            )
            fake_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=fake_path,
                    methods=list(_DEMO_COMPARE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(fake_report, ErrorResult):
                raise RuntimeError(f"{fake_report.code.value}: {fake_report.message}")  # noqa: TRY004

            if cancel_ev.is_set():
                return None
            result = {
                "orig_path": orig_path,
                "orig_bgr": orig_bgr,
                "orig_report": orig_report,
                "fake_path": fake_path,
                "fake_bgr": fake_bgr,
                "fake_report": fake_report,
                "donor_bgr": donor_bgr,
                "fit_metrics": fit_metrics,
                "swap_meta": meta,
            }
            emit_prog(95, "Đang lưu báo cáo đối chứng…")
            try:
                result["results_dir"] = self._persist_closed_loop_pack(
                    result, show_mask=show_mask, cancelled=cancel_ev,
                )
            except (OSError, RuntimeError, cv2.error):
                result["pack_failed"] = True
            emit_prog(100, "Đã kiểm tra ảnh gốc và ảnh ghép thử nghiệm.")
            return result

        self._start_worker("compare", _task)

    def run_cross_camera_tamper_demo(self) -> None:
        """Chụp đồng bộ 2 camera → tráo mặt Camera phụ → đối chứng ArcFace & CFA."""
        if self._worker is not None or self._closed:
            return
        donor_str = self.cmb_donor.currentData()
        if not isinstance(donor_str, str) or not Path(donor_str).is_file():
            self._show_error("Chưa chọn ảnh khuôn mặt nguồn hợp lệ để ghép Deepfake.")
            return
        source_path = Path(donor_str)
        engine = self._selected_engine()
        swap_goal = self._selected_swap_goal()
        pair = self._selected_pair()
        if pair is None:
            return
        primary, secondary = pair
        restore = self._live_restore_enabled()
        self.stop_live_preview()
        self.progress.setValue(5)
        self.lbl_compare_status.setText(
            f"Đang đối chứng camera [{primary}] với ảnh ghép từ camera [{secondary}]…"
        )

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            from imageguard.evaluation.camera_deepfake_demo import (
                run_cross_camera_deepfake_control,
            )

            raw_src = np.fromfile(str(source_path), dtype=np.uint8)
            donor_bgr = cv2.imdecode(raw_src, cv2.IMREAD_COLOR)
            if donor_bgr is None:
                raise ValueError("Không giải mã được ảnh mặt nguồn.")
            out_dir = data_root() / "camera_demo" / "cross_camera"
            payload = run_cross_camera_deepfake_control(
                primary,
                secondary,
                donor_bgr,
                out_dir,
                engine=engine,
                swap_goal=swap_goal,
                enhance=restore,
                cfg=self._demo_svc.cfg,
                progress_cb=lambda frac, stage: (
                    None
                    if cancel_ev.is_set()
                    else emit_prog(max(8, int(frac * 99)), stage)
                ),
                cancel=cancel_ev,
            )
            payload["out_dir"] = str(out_dir)
            return payload

        self._start_worker("cross", _task)

    def _comparison_sources(self, single: bool):
        names = friendly_camera_names()
        if single:
            selected = [self._current_camera_index()]
            if isinstance(self.cmb_secondary.currentData(), int):
                selected.append(self.cmb_secondary.currentData())
        else:
            selected = list(self._selected_pair() or ())
        if not selected:
            return None
        labels = {i: format_camera_label(i, names) for i in selected}
        usb = next((i for i in selected if "usb" in labels[i].lower()), selected[0])
        if single:
            expected = (
                self.cmb_camera.currentData(_CAMERA_LABEL_ROLE) or self.cmb_camera.currentText()
                if usb == self._current_camera_index() else self.cmb_secondary.currentText()
            )
            if _is_virtual_camera_name(labels[usb]) or labels[usb] != expected:
                self._show_error("Chọn camera vật lý và dò lại thiết bị trước khi trình diễn.")
                return None
            return (usb, usb), (labels[usb], labels[usb])
        other = next(i for i in selected if i != usb)
        return (usb, other), (labels[usb], labels[other])

    def _open_pair_monitor(self, *, demo: str = "") -> None:
        if self._closed or self._worker is not None or self._pair_monitor is not None:
            return
        from imageguard.evaluation.live_comparison import FaceComparison
        from imageguard.evaluation.multicam_live import LivePair
        from imageguard.ui.widgets.multicam_live_dialog import MultiCamLiveDialog

        comparison = None
        if demo:
            sources = self._comparison_sources(demo == "single")
            if not sources:
                return
            pair, labels = sources
            donor = self.cmb_donor.currentData()
            if not isinstance(donor, str) or not Path(donor).is_file():
                self._show_error("Hãy chọn ảnh khuôn mặt nguồn trước khi trình diễn.")
                return
            comparison = FaceComparison(
                Path(donor), single=demo == "single", goal=self._selected_swap_goal(),
                provider=str(self.cmb_swap_provider.currentData() or "auto"),
                preserve_glasses=self.chk_swap_eyes.isChecked(),
                enhance=self.chk_live_restore.isChecked(),
            )
        else:
            pair = self._selected_pair()
            if pair is None:
                return
            labels = (
                self.cmb_camera.currentData(_CAMERA_LABEL_ROLE) or self.cmb_camera.currentText(),
                self.cmb_secondary.currentText(),
            )
        self.stop_live_preview()
        if demo:
            # Giải phóng VRAM của worker 1-camera trước khi Multi-cam nạp CUDA trong tiến trình chính.
            self._idle_model_timer.stop()
            if getattr(self, "_live_model_shared", False):
                self._live_model_process = replace_shared_live_process(self._live_model_process)
            else:
                self._retire_live_model()
        session = LivePair(pair, self._demo_svc.cfg, comparison=comparison)
        monitor = MultiCamLiveDialog(self, session, labels)
        self._pair_monitor = monitor
        monitor.finished.connect(self._pair_monitor_finished)
        monitor.open()

    def _request_pair_monitor_switch(self, want_demo: str) -> None:
        if self._closed or self._pair_monitor is None:
            return
        if want_demo:
            donor = self.cmb_donor.currentData()
            if not isinstance(donor, str) or not Path(donor).is_file():
                self._show_error("Hãy chọn ảnh khuôn mặt nguồn trước khi gắn Deepfake.")
                btn = getattr(self._pair_monitor, "btn_toggle_deepfake", None)
                if btn is not None:
                    btn.setEnabled(True)
                return
        self._pending_pair_switch = want_demo
        self._pair_monitor.reject()

    def _pair_monitor_finished(self, _result: int) -> None:
        monitor, self._pair_monitor = self._pair_monitor, None
        if monitor is not None:
            monitor.deleteLater()
        next_demo, self._pending_pair_switch = self._pending_pair_switch, None
        if next_demo is not None and not self._closed:
            QTimer.singleShot(50, lambda d=next_demo: self._open_pair_monitor(demo=d))

    def run_dual_camera_capture(self) -> None:
        if self._worker is not None or self._closed:
            return
        self.stop_live_preview()
        pair = self._selected_pair()
        if pair is None:
            return
        primary, secondary = pair
        self.progress.setValue(10)
        self.lbl_compare_status.setText(
            f"Đang chụp camera chính [{primary}] và camera phụ [{secondary}]…"
        )

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            from imageguard.forensics.ml.multi_camera_forensics import (
                analyze_dual_camera_pair,
            )

            emit_prog(35, f"Đang thu hình từ camera [{primary}] và [{secondary}]…")
            dual_path = capture_dual_device_frames(primary, secondary, out_dir=self._out_dir)
            self._track_temp_path(dual_path)
            raw = dual_path.read_bytes()
            bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError("Không giải mã được ảnh Dual-Camera.")
            split_x = bgr.shape[1] // 2
            with Image.open(BytesIO(raw)) as im:
                _layout, parsed_split = _capture_layout(
                    im.info, im.size, im.getexif().get(274, 1)
                )
                if isinstance(parsed_split, int) and 0 < parsed_split < bgr.shape[1]:
                    split_x = parsed_split
            diag = analyze_camera_frame_ipkit(bgr, is_dual=True, split_x=split_x)
            emit_prog(
                70,
                "Đang đối chiếu danh tính chéo ArcFace & Physics CFA/SRM 2 cảm biến…",
            )
            left_bgr = bgr[:, :split_x]
            right_bgr = bgr[:, split_x:]
            multicam = analyze_dual_camera_pair(
                left_bgr,
                right_bgr,
                self._demo_svc.cfg,
                cancel_ev,
                left_label=f"Chính [{primary}]",
                right_label=f"Phụ [{secondary}]",
            )
            emit_prog(100, "Đã chụp & đối chiếu xong 2 Camera.")
            return {
                "path": dual_path,
                "bgr": bgr,
                "left_bgr": left_bgr,
                "right_bgr": right_bgr,
                "diag": diag,
                "multicam": multicam,
            }

        self._start_worker("dual", _task)

    def run_screen_recapture_check(self, frame_bgr: np.ndarray | None = None) -> None:
        """Chụp 1 khung qua Camera USB và chạy CoC Xception + 2D FFT."""
        if self._worker is not None or self._closed:
            return
        cam_idx = self._current_camera_index()
        seed_frame = (
            frame_bgr.copy()
            if frame_bgr is not None
            else (
                self._last_raw_frame.copy()
                if self._live_timer.isActive() and self._last_raw_frame is not None
                else None
            )
        )
        self.stop_live_preview()
        self.progress.setValue(10)
        self.lbl_compare_status.setText(
            "Đang chụp qua Camera USB để kiểm chứng quay lại màn hình…"
        )

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            emit_prog(25, "Bước 1/2 — Thu khung hình từ Camera USB…")
            if seed_frame is not None:
                orig_bgr = seed_frame
            elif self._capture_fn is not None:
                orig_bgr = self._capture_fn(cam_idx)
            else:
                orig_bgr = _read_frame_from_device(cam_idx, warmup_frames=4)

            self._out_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".png", orig_bgr)
            if not ok:
                raise RuntimeError("Không mã hóa được khung hình quay màn hình PNG.")
            cap_path = self._out_dir / f"demo_usb_screen_{secrets.token_hex(4)}.png"
            cap_path.write_bytes(enc.tobytes())
            self._track_temp_path(cap_path)

            emit_prog(60, "Bước 2/2 — Phân tích CoC Xception, 2D FFT & 6 trụ cột…")
            rep = self._demo_svc.analyze(
                AnalysisRequest(
                    path=cap_path, methods=list(_DEMO_SCREEN_METHODS), cancel=cancel_ev
                )
            )
            if isinstance(rep, ErrorResult):
                raise RuntimeError(f"{rep.code.value}: {rep.message}")  # noqa: TRY004
            emit_prog(100, "Hoàn tất kiểm chứng quay lại màn hình qua Camera USB.")
            return {
                "mode": "screen",
                "orig_path": cap_path,
                "orig_bgr": orig_bgr,
                "report": rep,
            }

        self._start_worker("screen", _task)

    def run_live_copymove_comparison(self, frame_bgr: np.ndarray | None = None) -> None:
        """Chụp 1 khung thật, tạo Copy-Move và kiểm chứng SIFT/Block-DCT trước & sau."""
        if self._worker is not None or self._closed:
            return
        cam_idx = self._current_camera_index()
        seed_frame = (
            frame_bgr.copy()
            if frame_bgr is not None
            else (
                self._last_raw_frame.copy()
                if self._live_timer.isActive() and self._last_raw_frame is not None
                else None
            )
        )
        self.stop_live_preview()
        self.progress.setValue(5)
        self.lbl_compare_status.setText("Đang chuẩn bị đối chứng Copy-Move trực tiếp…")

        def _task(
            emit_prog: Callable[[int, str], None], cancel_ev: threading.Event
        ) -> dict[str, Any]:
            emit_prog(15, "Bước 1/4 — Thu khung hình gốc từ Camera…")
            if seed_frame is not None:
                orig_bgr = seed_frame
            elif self._capture_fn is not None:
                orig_bgr = self._capture_fn(cam_idx)
            else:
                orig_bgr = _read_frame_from_device(cam_idx, warmup_frames=4)

            self._out_dir.mkdir(parents=True, exist_ok=True)
            ok, enc = cv2.imencode(".png", orig_bgr)
            if not ok:
                raise RuntimeError("Không mã hóa được ảnh gốc PNG.")
            orig_path = self._out_dir / f"demo_cm_orig_{secrets.token_hex(4)}.png"
            orig_path.write_bytes(enc.tobytes())
            self._track_temp_path(orig_path)

            emit_prog(35, "Bước 2/4 — Tự động nhân bản vùng Copy-Move trên ảnh…")
            fake_path, meta = synthesize_live_copymove_file(orig_path, self._out_dir)
            self._track_temp_path(fake_path)
            fake_raw = np.fromfile(str(fake_path), dtype=np.uint8)
            fake_bgr = cv2.imdecode(fake_raw, cv2.IMREAD_COLOR)
            if fake_bgr is None:
                raise RuntimeError("Không đọc lại được ảnh Copy-Move vừa tạo.")

            emit_prog(
                55, "Bước 3/4 — Chạy SIFT Keypoint / Block-DCT / ELA trên ảnh gốc…"
            )
            orig_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=orig_path,
                    methods=list(_DEMO_COPYMOVE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(orig_report, ErrorResult):
                raise RuntimeError(f"{orig_report.code.value}: {orig_report.message}")  # noqa: TRY004

            emit_prog(
                80,
                "Bước 4/4 — Chạy SIFT Keypoint / Block-DCT / ELA trên ảnh Copy-Move…",
            )
            fake_report = self._demo_svc.analyze(
                AnalysisRequest(
                    path=fake_path,
                    methods=list(_DEMO_COPYMOVE_METHODS),
                    cancel=cancel_ev,
                )
            )
            if isinstance(fake_report, ErrorResult):
                raise RuntimeError(f"{fake_report.code.value}: {fake_report.message}")  # noqa: TRY004

            emit_prog(100, "Hoàn tất đối chứng Copy-Move trực tiếp trên ảnh Camera.")
            return {
                "mode": "copymove",
                "orig_path": orig_path,
                "orig_bgr": orig_bgr,
                "orig_report": orig_report,
                "fake_path": fake_path,
                "fake_bgr": fake_bgr,
                "fake_report": fake_report,
                "cm_meta": meta,
            }

        self._start_worker("copymove", _task)

    @staticmethod
    def _style_verdict_label(
        label: QLabel, verdict_key: str, text: str | None = None
    ) -> None:
        vtxt = (
            text
            if text is not None
            else strings.VERDICT_LABEL.get(verdict_key, verdict_key)
        )
        color = strings.VERDICT_COLOR.get(verdict_key, "#374151")
        label.setText(vtxt)
        label.setStyleSheet(
            f"border:1px solid {color}; color:{color}; background:#f8fafc; "
            "font-weight:bold; padding:4px;"
        )

    def _apply_dual_worker_result(self, value: dict[str, Any]) -> None:
        self._compare_result = None
        self._cross_result = None
        self._burst_paths = None
        self._dual_result_path = Path(value["path"])
        self._set_pixmap_fit(self.lbl_live, value["bgr"], 500, 375)
        self.lbl_telemetry.setText(str(value["diag"]))
        self.lbl_warning.hide()
        mc = value.get("multicam")
        if isinstance(mc, dict):
            cos_val = mc.get("cos_id")
            cos_txt = "—" if cos_val is None else f"{cos_val:.3f}".replace(".", ",")
            verdict_obj = mc.get("verdict")
            v_val = (
                verdict_obj.value if hasattr(verdict_obj, "value") else str(verdict_obj)
            )
            v_txt = strings.VERDICT_LABEL.get(v_val, v_val)
            left_i, right_i = mc["left"], mc["right"]
            self.lbl_orig_head.setText(f"<b>{left_i['label']}</b>")
            self.lbl_fake_head.setText(f"<b>{right_i['label']}</b>")
            if "left_bgr" in value:
                self._set_pixmap_fit(self.lbl_orig_thumb, value["left_bgr"], 240, 170)
            if "right_bgr" in value:
                self._set_pixmap_fit(self.lbl_fake_thumb, value["right_bgr"], 240, 170)
            self._style_verdict_label(
                self.lbl_orig_verdict, str(left_i["physics_verdict"])
            )
            self._style_verdict_label(
                self.lbl_fake_verdict, str(right_i["physics_verdict"])
            )
            lp = (
                "—"
                if left_i["physics_score"] is None
                else f"{left_i['physics_score']:.3f}".replace(".", ",")
            )
            lm = (
                "—"
                if left_i["ml_score"] is None
                else f"{left_i['ml_score']:.3f}".replace(".", ",")
            )
            rp = (
                "—"
                if right_i["physics_score"] is None
                else f"{right_i['physics_score']:.3f}".replace(".", ",")
            )
            rm = (
                "—"
                if right_i["ml_score"] is None
                else f"{right_i['ml_score']:.3f}".replace(".", ",")
            )
            self.lbl_orig_scores.setText(f"Physics CFA/SRM: {lp}<br>GenConViT ML: {lm}")
            self.lbl_fake_scores.setText(f"Physics CFA/SRM: {rp}<br>GenConViT ML: {rm}")
            suspect_vi = format_suspect_camera_vi(
                mc.get("suspect_camera"),
                left_label=str(left_i.get("label") or ""),
                right_label=str(right_i.get("label") or ""),
            )
            pose = mc.get("pose_sync")
            expression = "Chưa đủ dữ liệu so sánh mắt và miệng"
            if pose and pose.get("ear_diff") is not None and pose.get("mar_diff") is not None:
                expression = (
                    f"Chênh lệch độ mở mắt (ΔEAR) {pose['ear_diff']:.3f} · "
                    f"miệng (ΔMAR) {pose['mar_diff']:.3f}"
                ).replace(".", ",")
            self.lbl_delta.setText(
                f"<b>Deepfake 2 camera</b> · {v_txt} · ArcFace {cos_txt} · "
                f"Nguồn nghi vấn <b>{suspect_vi}</b><br>{expression}"
            )
            self.lbl_delta.show()
        status = mc.get("identity_status") if isinstance(mc, dict) else None
        advice = {
            "missing_face": "Đưa mặt vào cả hai khung rồi chụp lại.",
            "region_conflict": "Vùng mặt chưa khớp. Căn mặt vào giữa hai khung rồi chụp lại.",
            "multiple_faces": "Chỉ để cùng một người xuất hiện trong cả hai khung.",
            "duplicate_frame": "Hai khung trùng nhau. Kiểm tra lại nguồn camera chính và phụ.",
            "sensor_conflict": "Điểm AI và dấu vết vật lý chưa đồng thuận. Thử thêm một cặp ảnh.",
            "no_arcface": "Chưa so được danh tính. Kiểm tra mô hình ArcFace.",
            "gray_zone": "Chưa đủ căn cứ. Giữ yên mặt và chụp lại.",
            "identity_mismatch": "Kiểm tra góc mặt, ánh sáng và chụp lại trước khi kết luận.",
        }.get(status, "Đối chiếu từng ảnh trong mục Phân tích.")
        self.lbl_compare_status.setText(_pair_timing(self._dual_result_path) + advice)
        self.btn_open_orig.setText("Mở ảnh Dual-Camera vào Phân tích")
        self.btn_open_enhance.setVisible(True)
        self._set_busy(False)

    @Slot(str, object, str)
    def _on_worker_done(self, op: str, value: object, error: str) -> None:
        worker = self._worker
        self._worker = None
        if self._closed:
            return
        self._set_busy(False)
        if worker is None or worker.cancelled.is_set():
            return
        if error:
            self._show_error(error)
            self.lbl_compare_status.setText("Tác vụ dừng do lỗi.")
            return

        if op == "probe" and isinstance(value, list):
            self._apply_probe_details(value)
        elif op in ("compare", "copymove") and isinstance(value, dict):
            self._compare_result = value
            self._compare_mode = "copymove" if op == "copymove" else "faceswap"
            self._dual_result_path = None
            self._cross_result = None
            self._burst_paths = None
            self.btn_open_enhance.setVisible(False)
            self.btn_open_orig.setText(strings.LIVE_DEMO_OPEN_ORIG)
            self.btn_open_fake.setText(
                "Mở ảnh Copy-Move vào Phân tích"
                if self._compare_mode == "copymove"
                else strings.LIVE_DEMO_OPEN_FAKE
            )
            self._set_pixmap_fit(self.lbl_live, value["orig_bgr"], 500, 375)
            self._refresh_compare_views()
            if self._compare_mode == "faceswap":
                self._remember_results_dir(value.get("results_dir"))
                if value.get("pack_failed"):
                    self._show_error(strings.LIVE_DEMO_PACK_FAILED)
            else:
                self._remember_results_dir(self._out_dir)
            self._set_busy(False)
        elif op == "screen" and isinstance(value, dict):
            self._compare_result = value
            self._compare_mode = "screen"
            self._dual_result_path = None
            self._cross_result = None
            self._burst_paths = None
            self.btn_open_enhance.setVisible(False)
            self.btn_open_orig.setText("Mở ảnh Quay màn hình vào Phân tích")
            self._set_pixmap_fit(self.lbl_live, value["orig_bgr"], 500, 375)
            self._refresh_compare_views()
            self._set_busy(False)
        elif op == "dual" and isinstance(value, dict):
            self._apply_dual_worker_result(value)
        elif op == "burst" and isinstance(value, dict):
            self._render_burst_control(value)
        elif op == "cross" and isinstance(value, dict):
            self._render_cross_camera_control(value)

    @staticmethod
    def _pair_suspect_vi(pair: dict[str, Any]) -> str:
        l_info = pair.get("left")
        r_info = pair.get("right")
        l_lbl = (
            str(l_info["label"])
            if isinstance(l_info, dict) and l_info.get("label")
            else None
        )
        r_lbl = (
            str(r_info["label"])
            if isinstance(r_info, dict) and r_info.get("label")
            else None
        )
        return format_suspect_camera_vi(
            pair.get("suspect_camera"),
            left_label=l_lbl,
            right_label=r_lbl,
        )

    def _render_cross_camera_control(self, payload: dict[str, Any]) -> None:
        """Hiển thị kết quả đối chứng tráo mặt 2 camera (cặp thật vs cặp tráo mặt)."""
        self._compare_result = None
        self._dual_result_path = None
        self._burst_paths = None
        self._cross_result = payload
        self.btn_open_enhance.setVisible(False)
        rp, fp = payload["real_pair"], payload["fake_pair"]
        out_dir = Path(payload.get("out_dir", data_root() / "camera_demo/cross_camera"))
        real_plate_p = out_dir / "multicam_real_plate.png"
        fake_plate_p = out_dir / "multicam_fake_plate.png"

        def _f(v: float | None) -> str:
            return "—" if v is None else f"{v:.3f}".replace(".", ",")

        self.lbl_orig_head.setText("<b>1. Cặp 2 Camera THẬT</b>")
        self.lbl_fake_head.setText("<b>2. Cặp 2 Camera (Tráo mặt Camera phụ)</b>")
        for p, lbl in (
            (real_plate_p, self.lbl_orig_thumb),
            (fake_plate_p, self.lbl_fake_thumb),
        ):
            if p.is_file():
                bgr = cv2.imdecode(
                    np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if bgr is not None:
                    self._set_pixmap_fit(lbl, bgr, 240, 170)
                    if p == fake_plate_p:
                        self._set_pixmap_fit(self.lbl_live, bgr, 500, 375)
        self._style_verdict_label(self.lbl_orig_verdict, str(rp["verdict"]))
        self._style_verdict_label(self.lbl_fake_verdict, str(fp["verdict"]))
        rp_status = IDENTITY_STATUS_VI.get(
            str(rp.get("identity_status", "")),
            str(rp.get("identity_status", "—")),
        )
        fp_status = IDENTITY_STATUS_VI.get(
            str(fp.get("identity_status", "")),
            str(fp.get("identity_status", "—")),
        )
        rp_suspect = self._pair_suspect_vi(rp)
        fp_suspect = self._pair_suspect_vi(fp)
        self.lbl_orig_scores.setText(
            f"ArcFace cos_id: {_f(rp.get('cos_id'))}\n"
            f"Trạng thái: {rp_status}\n"
            f"Luồng nghi vấn: {rp_suspect}"
        )
        self.lbl_fake_scores.setText(
            f"ArcFace cos_id: {_f(fp.get('cos_id'))}\n"
            f"Trạng thái: {fp_status}\n"
            f"Luồng nghi vấn: {fp_suspect}"
        )
        fit = payload.get("face_fit") or {}
        fit_part = (
            f" · Face-Fit cos_src = <b>{_f(fit.get('cos_src'))}</b>"
            if isinstance(fit, dict) and fit.get("cos_src") is not None
            else ""
        )
        self.lbl_delta.setText(
            f"<b>Đối chứng 2 Camera (ArcFace + CFA/SRM):</b> "
            f"cos_id thật = <b>{_f(rp.get('cos_id'))}</b> → "
            f"khi tráo mặt = <b>{_f(fp.get('cos_id'))}</b> · "
            f"Quy kết luồng nghi vấn: <b>{fp_suspect}</b>"
            f"{fit_part} · Plates: {out_dir.name}/"
        )
        self.lbl_delta.show()
        self.lbl_compare_status.setText(
            _pair_timing(payload.get("real_dual_path"))
            + f"Chỉ ảnh camera phụ được ghép mặt. Kết quả lưu tại {out_dir.name}/."
        )
        self._remember_results_dir(out_dir)
        self.btn_open_orig.setText("Mở cặp 2 Camera thật vào Phân tích")
        self.btn_open_fake.setText("Mở cặp 2 Camera tráo mặt vào Phân tích")
        self._set_busy(False)

    def _render_burst_control(self, combined: dict[str, Any]) -> None:
        """Hiển thị kết quả burst đa camera: bảng từng thiết bị + cards."""
        self._compare_result = None
        self._dual_result_path = None
        self._cross_result = None
        self._burst_paths = None
        self.btn_open_enhance.setVisible(False)
        legs_text: list[str] = []
        for dev in combined.get("devices", []):
            clean, fake = dev["legs"][0], dev["legs"][1]

            def _pct(leg: dict) -> str:
                return f"{100 * leg['suspicious_ratio']:.1f}%".replace(".", ",")

            legs_text.append(
                strings.LIVE_DEMO_BURST_LEG_FMT.format(
                    idx=dev["device_index"],
                    a=clean["suspicious_frames"],
                    na=clean["frames"],
                    pa=_pct(clean),
                    b=fake["suspicious_frames"],
                    nb=fake["frames"],
                    pb=_pct(fake),
                )
            )
        for fail in combined.get("failures", []):
            legs_text.append(f"dev {fail['device_index']}: lỗi — {fail['message']}")
        evidence = Path(combined.get("evidence_dir") or (data_root() / "camera_demo"))
        self._remember_results_dir(evidence)
        n_total = len(combined.get("devices", [])) + len(combined.get("failures", []))
        self.lbl_delta.setText(
            strings.LIVE_DEMO_BURST_DONE_FMT.format(
                ok=len(combined.get("devices", [])),
                n=n_total,
                evidence=str(evidence),
            )
            + "<br>"
            + strings.LIVE_DEMO_BURST_STATUS_FMT.format(
                legs=" · ".join(legs_text),
            )
        )
        self.lbl_delta.show()
        self.lbl_compare_status.setText(
            strings.LIVE_DEMO_BURST_STATUS_FMT.format(
                legs=" · ".join(legs_text),
            )
        )

        # Cards: khung gốc/ghép đầu tiên của camera đầu thành công.
        devices = combined.get("devices", [])
        if devices:
            dev_dir = evidence / f"dev{devices[0]['device_index']}"
            orig_png = dev_dir / "camera_orig_f00.png"
            fake_png = dev_dir / "camera_deepfake_f00.png"
            plate_png = dev_dir / "camera_control_plate.png"
            self._burst_paths = {"orig": orig_png, "fake": fake_png, "plate": plate_png}
            self.lbl_orig_head.setText(
                f"<b>1. Khung gốc — dev {devices[0]['device_index']}</b>"
            )
            self.lbl_fake_head.setText("<b>2. Khung sau gắn Deepfake (burst)</b>")
            if orig_png.is_file() and fake_png.is_file():
                raw_o = np.fromfile(str(orig_png), dtype=np.uint8)
                raw_f = np.fromfile(str(fake_png), dtype=np.uint8)
                bgr_o = cv2.imdecode(raw_o, cv2.IMREAD_COLOR)
                bgr_f = cv2.imdecode(raw_f, cv2.IMREAD_COLOR)
                if bgr_o is not None and bgr_f is not None:
                    self._set_pixmap_fit(self.lbl_orig_thumb, bgr_o, 240, 170)
                    self._set_pixmap_fit(self.lbl_fake_thumb, bgr_f, 240, 170)
                    self._curtain_frames = {"orig": bgr_o, "fake": bgr_f}
                    self._update_curtain()
                clean, fake = devices[0]["legs"]
                self._style_verdict_label(
                    self.lbl_orig_verdict,
                    "suspicious_indication"
                    if clean["suspicious_frames"] > 0
                    else "no_indication",
                    f"{clean['suspicious_frames']}/{clean['frames']} khung nghi vấn",
                )
                self._style_verdict_label(
                    self.lbl_fake_verdict,
                    "suspicious_indication"
                    if fake["suspicious_frames"] > 0
                    else "no_indication",
                    f"{fake['suspicious_frames']}/{fake['frames']} khung nghi vấn",
                )

                def _fmt_m(leg: dict[str, Any], key: str) -> str:
                    val = leg["mean_scores"].get(key)
                    return "—" if val is None else f"{val:.3f}".replace(".", ",")

                orig_lines = [
                    f"Physics CFA/SRM TB: {_fmt_m(clean, 'deepfake_physics')}",
                    f"GenConViT-ED TB: {_fmt_m(clean, 'deepfake_ml')}",
                    f"CoC Xception TB: {_fmt_m(clean, 'deepfake_screen')}",
                    f"6 trụ cột DIP TB: {_fmt_m(clean, 'deepfake')}",
                ]
                fake_lines = [
                    f"Physics CFA/SRM TB: {_fmt_m(fake, 'deepfake_physics')}",
                    f"GenConViT-ED TB: {_fmt_m(fake, 'deepfake_ml')}",
                    f"CoC Xception TB: {_fmt_m(fake, 'deepfake_screen')}",
                    f"6 trụ cột DIP TB: {_fmt_m(fake, 'deepfake')}",
                ]
                if (
                    "deepfake_effort" in clean.get("mean_scores", {})
                    or "deepfake_effort" in fake.get("mean_scores", {})
                ):
                    orig_lines.append(
                        f"Effort CLIP L/14 TB: {_fmt_m(clean, 'deepfake_effort')}"
                    )
                    fake_lines.append(
                        f"Effort CLIP L/14 TB: {_fmt_m(fake, 'deepfake_effort')}"
                    )
                fit = devices[0].get("face_fit")
                if isinstance(fit, dict) and fit.get("cos_src") is not None:
                    cs = f"{fit['cos_src']:.3f}".replace(".", ",")
                    fake_lines.append(f"ArcFace cos_src: {cs}")
                self.lbl_orig_scores.setText("\n".join(orig_lines))
                self.lbl_fake_scores.setText("\n".join(fake_lines))
        self.btn_open_orig.setText(strings.LIVE_DEMO_OPEN_ORIG)
        self.btn_open_fake.setText(strings.LIVE_DEMO_OPEN_FAKE)
        self._set_busy(False)
        if not devices:
            self._show_error(
                "; ".join(f["message"] for f in combined.get("failures", []))
                or strings.LIVE_DEMO_BURST_NO_CAMERA,
            )

    def _apply_probe_details(self, infos: list) -> None:
        names = friendly_camera_names()
        prev_idx = self._current_camera_index()
        self.cmb_camera.blockSignals(True)
        self.cmb_camera.clear()
        summary_parts: list[str] = []
        active_indices: list[int] = []
        for info in infos:
            if not getattr(info, "opened", False):
                continue
            active_indices.append(info.index)
            label = format_camera_label(info.index, names)
            if info.has_signal:
                item_txt = (
                    f"{label} ({info.width}×{info.height}, Luma {info.mean_luma:.0f})"
                )
            else:
                item_txt = f"{label} (Chưa có tín hiệu sáng)"
            self.cmb_camera.addItem(item_txt, info.index)
            self.cmb_camera.setItemData(self.cmb_camera.count() - 1, label, _CAMERA_LABEL_ROLE)
            summary_parts.append(item_txt)
        # An installed OBS driver can remain idle until its producer starts.
        # Keep it selectable without declaring a successful signal probe.
        if active_indices:
            for idx, name in enumerate(names):
                if _is_virtual_camera_name(name) and idx not in active_indices:
                    label = format_camera_label(idx, names)
                    self.cmb_camera.addItem(f"{label} (chưa mở)", idx)
                    self.cmb_camera.setItemData(self.cmb_camera.count() - 1, label, _CAMERA_LABEL_ROLE)
        if self.cmb_camera.count() == 0:
            self._populate_initial_cameras()
        else:
            pos = self.cmb_camera.findData(prev_idx)
            if pos >= 0:
                self.cmb_camera.setCurrentIndex(pos)
            elif len(active_indices) >= 1:
                self.cmb_camera.setCurrentIndex(0)
        self.cmb_camera.blockSignals(False)
        self._refresh_secondary(no_devices=not active_indices)
        self.lbl_telemetry.setText(
            "Thiết bị phát hiện: "
            + (" | ".join(summary_parts) if summary_parts else "Không tìm thấy camera.")
        )

    def _refresh_screen_compare_view(self, comp: dict[str, Any]) -> None:
        orig_bgr: np.ndarray = comp["orig_bgr"]
        rep: ForensicReport = comp["report"]
        self.lbl_orig_head.setText("<b>1. Ảnh chụp qua Camera USB</b>")
        self.lbl_fake_head.setText("<b>2. Phân tích Quay màn hình (CoC &amp; FFT)</b>")
        self._set_pixmap_fit(self.lbl_orig_thumb, orig_bgr, 240, 170)

        right_vis = orig_bgr
        by_m = _method_map(rep)
        mask = _extract_primary_mask(rep, mode="faceswap")
        freq_res = by_m.get("frequency_analysis")
        if (
            self.chk_show_mask.isChecked()
            and mask is not None
            and mask.shape[:2] == orig_bgr.shape[:2]
        ):
            right_vis = overlay_mask(orig_bgr, mask, color=(0, 0, 255), alpha=0.40)
        elif freq_res is not None and freq_res.heatmap is not None:
            hm = render_heatmap(freq_res.heatmap)
            if hm.size > 0:
                right_vis = hm
        self._set_pixmap_fit(self.lbl_fake_thumb, right_vis, 240, 170)

        vv = rep.overall_verdict.value
        vtxt = strings.VERDICT_LABEL.get(vv, vv)
        color = strings.VERDICT_COLOR.get(vv, "#374151")
        for v_lbl in (self.lbl_orig_verdict, self.lbl_fake_verdict):
            v_lbl.setText(vtxt)
            v_lbl.setStyleSheet(
                f"border:1px solid {color}; color:{color}; background:#f8fafc; "
                "font-weight:bold; padding:4px;"
            )
        lines = _score_lines(rep, mode="screen")[1:]
        self.lbl_orig_scores.setText("\n".join(lines[:3]))
        self.lbl_fake_scores.setText("\n".join(lines[3:]))
        coc_sc = _fmt_score(by_m.get("deepfake_screen_coc"))
        ml_sc = _fmt_score(by_m.get("deepfake_ml"))
        fft_sc = _fmt_score(by_m.get("frequency_analysis"))
        self.lbl_delta.setText(
            f"Kiểm chứng Quay màn hình USB: CoC Xception = {coc_sc} · "
            f"GenConViT-ED = {ml_sc} · 2D FFT = {fft_sc} · Kết luận: {vtxt}"
        )
        self.lbl_delta.show()

    @staticmethod
    def _extract_physics_heatmap(
        by_fake: dict[str, AlgorithmResult],
    ) -> np.ndarray | None:
        for hm_key in ("deepfake_physics", "deepfake_effort", "deepfake_ensemble"):
            cand_r = by_fake.get(hm_key)
            if cand_r is not None and cand_r.heatmap is not None:
                return cand_r.heatmap
        return None

    @staticmethod
    def _safe_overlay_mask(bgr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        if mask is None or mask.shape[:2] != bgr.shape[:2]:
            return bgr
        try:
            return overlay_mask(bgr, mask, color=(0, 0, 255), alpha=0.40)
        except ValueError:
            return bgr

    def _render_pair_fake_preview(
        self,
        orig_bgr: np.ndarray,
        fake_bgr: np.ndarray,
        fake_report: ForensicReport,
        by_fake: dict[str, AlgorithmResult],
        mode: str,
    ) -> np.ndarray:
        if not self.chk_show_mask.isChecked():
            return fake_bgr
        kp_res = by_fake.get("copy_move_keypoint") if mode == "copymove" else None
        if kp_res is not None and kp_res.evidence.get("pairs_image") is not None:
            return kp_res.evidence["pairs_image"]
        vis_mode = (
            str(self.cmb_overlay_mode.currentData() or "mask")
            if hasattr(self, "cmb_overlay_mode")
            else "mask"
        )
        mask = _extract_primary_mask(fake_report, mode=mode)
        if vis_mode == "heatmap":
            hm = self._extract_physics_heatmap(by_fake)
            if hm is not None and hm.shape[:2] == fake_bgr.shape[:2]:
                hm_u8 = np.clip(
                    np.nan_to_num(hm, nan=0.0, posinf=1.0, neginf=0.0) * 255.0,
                    0,
                    255,
                ).astype(np.uint8)
                return cv2.addWeighted(
                    fake_bgr,
                    0.45,
                    cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO),
                    0.55,
                    0.0,
                )
            return self._safe_overlay_mask(fake_bgr, mask)
        if vis_mode == "diff" and orig_bgr.shape[:2] == fake_bgr.shape[:2]:
            diff = np.abs(orig_bgr.astype(np.int16) - fake_bgr.astype(np.int16)).mean(
                axis=2
            )
            return cv2.applyColorMap(
                np.clip(diff * 7.5, 0, 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO,
            )
        return self._safe_overlay_mask(fake_bgr, mask)

    def _refresh_pair_compare_view(self, comp: dict[str, Any], mode: str) -> None:
        orig_bgr: np.ndarray = comp["orig_bgr"]
        fake_bgr: np.ndarray = comp["fake_bgr"]
        orig_report: ForensicReport = comp["orig_report"]
        fake_report: ForensicReport = comp["fake_report"]
        self.lbl_orig_head.setText("<b>Ảnh gốc</b>")
        self.lbl_fake_head.setText(
            "<b>2. Ảnh sau nhân bản Copy-Move</b>"
            if mode == "copymove"
            else "<b>Ảnh ghép thử nghiệm</b>"
        )

        self._set_pixmap_fit(self.lbl_orig_thumb, orig_bgr, 240, 170)
        by_fake = _method_map(fake_report)
        shown_fake = self._render_pair_fake_preview(
            orig_bgr, fake_bgr, fake_report, by_fake, mode
        )
        self._set_pixmap_fit(self.lbl_fake_thumb, shown_fake, 240, 170)

        for v_lbl, s_lbl, rep in (
            (self.lbl_orig_verdict, self.lbl_orig_scores, orig_report),
            (self.lbl_fake_verdict, self.lbl_fake_scores, fake_report),
        ):
            self._style_verdict_label(v_lbl, rep.overall_verdict.value)
            s_lbl.setText("\n".join(_score_lines(rep, mode=mode)[1:]))

        v0, v1 = _result_label(orig_report), _result_label(fake_report)
        if mode == "copymove":
            kp0 = _fmt_score(_method_map(orig_report).get("copy_move_keypoint"))
            kp1 = _fmt_score(by_fake.get("copy_move_keypoint"))
            bl1 = _fmt_score(by_fake.get("copy_move_block"))
            cm_meta = comp.get("cm_meta", {})
            self.lbl_delta.setText(
                f"Biến thiên Copy-Move: SIFT = {kp0} → {kp1} cặp · "
                f"Block-DCT = {bl1} · Ô ghép {cm_meta.get('patch_side', '?')} px "
                f"(d={cm_meta.get('displacement', '?')} px) · "
                f"Trạng thái: {v0} → {v1}"
            )
        else:
            self.lbl_delta.setText(strings.LIVE_DEMO_REPORT_SUMMARY.format(original=v0, comparison=v1))
        self.lbl_delta.show()

    @staticmethod
    def _persist_closed_loop_pack(
        comp: dict[str, Any], *, show_mask: bool, cancelled: threading.Event,
    ) -> Path | None:
        """Dựng và ghi đủ ba tệp trong worker trước khi công bố kết quả."""
        plate = LiveDemoStudioDialog._build_compare_plate_image(comp, "faceswap", show_mask=show_mask)
        ok, buf = cv2.imencode(".png", plate)
        if not ok:
            raise RuntimeError("Không mã hóa được plate đối chứng F5.")
        plate_name = "closed_loop_plate.png"
        orig_report = comp["orig_report"]
        fake_report = comp["fake_report"]
        payload = {
            "kind": "closed_loop_faceswap",
            "plate": plate_name,
            "markdown": "closed_loop.md",
            "json": "closed_loop.json",
            "fit_metrics": _json_ready(comp.get("fit_metrics") or {}),
            "swap_meta": _json_ready(comp.get("swap_meta") or {}),
            "orig": _brief_report(orig_report),
            "fake": _brief_report(fake_report),
        }
        lines = [
            "# Kết quả kiểm tra gắn mặt",
            "",
            "Ứng dụng kiểm tra cùng một khung hình trước và sau khi gắn mặt thử nghiệm.",
            "",
            "| Ảnh được kiểm tra | Kết quả |",
            "| --- | --- |",
            f"| Ảnh gốc | {_result_label(orig_report)} |",
            f"| Ảnh ghép thử nghiệm | {_result_label(fake_report)} |",
            "",
            "[Xem ảnh đối chiếu](closed_loop_plate.png) · [Xem số liệu chi tiết](closed_loop.json)",
            "",
        ]
        if cancelled.is_set():
            return None
        root = data_root() / "camera_demo" / "closed_loop"
        root.mkdir(parents=True, exist_ok=True)
        folder = root / f"doi-chung-{secrets.token_hex(6)}"
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            staging = Path(scratch)
            (staging / plate_name).write_bytes(buf.tobytes())
            (staging / "closed_loop.md").write_text("\n".join(lines), encoding="utf-8")
            (staging / "closed_loop.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8",
            )
            if cancelled.is_set():
                return None
            staging.rename(folder)
        return folder

    def _remember_results_dir(self, folder: Path | str | None) -> None:
        """Ghi nhớ thư mục Plate/Markdown/JSON và bật nút mở."""
        self._results_dir = None
        if folder is None:
            self.btn_open_results.setEnabled(False)
            return
        path = Path(folder)
        if not path.is_dir():
            self.btn_open_results.setEnabled(False)
            return
        self._results_dir = path
        self.btn_open_results.setEnabled(True)

    def _open_results_folder(self) -> None:
        folder = self._results_dir
        if folder is None or not open_results_directory(folder):
            self.lbl_compare_status.setText("Chưa có thư mục kết quả để mở.")
            return
        self.lbl_compare_status.setText(f"Đã mở thư mục kết quả: {folder.name}")

    def _heatmap_view(
        self,
        orig_bgr: np.ndarray,
        fake_bgr: np.ndarray,
        fake_report: ForensicReport | None,
    ) -> np.ndarray | None:
        if fake_report is not None:
            heat = self._extract_physics_heatmap(_method_map(fake_report))
            if heat is not None and heat.shape[:2] == fake_bgr.shape[:2]:
                hm_u8 = np.clip(
                    np.nan_to_num(heat, nan=0.0, posinf=1.0, neginf=0.0) * 255.0,
                    0,
                    255,
                ).astype(np.uint8)
                return cv2.addWeighted(
                    fake_bgr,
                    0.45,
                    cv2.applyColorMap(hm_u8, cv2.COLORMAP_INFERNO),
                    0.55,
                    0.0,
                )
        if orig_bgr.shape[:2] != fake_bgr.shape[:2]:
            return None
        diff = np.abs(orig_bgr.astype(np.int16) - fake_bgr.astype(np.int16)).mean(
            axis=2
        )
        return cv2.applyColorMap(
            np.clip(diff * 7.5, 0, 255).astype(np.uint8),
            cv2.COLORMAP_INFERNO,
        )

    def _update_curtain(self) -> None:
        """Vẽ rèm trên cùng một khung: gốc, ảnh gắn mặt, hoặc heatmap CFA/SRM."""
        orig: np.ndarray | None = None
        fake: np.ndarray | None = None
        report: ForensicReport | None = None
        comp = self._compare_result
        if (
            comp is not None
            and isinstance(comp.get("orig_bgr"), np.ndarray)
            and isinstance(comp.get("fake_bgr"), np.ndarray)
        ):
            orig = comp["orig_bgr"]
            fake = comp["fake_bgr"]
            report = comp.get("fake_report")
        elif self._curtain_frames is not None:
            cand_o = self._curtain_frames.get("orig")
            cand_f = self._curtain_frames.get("fake")
            if isinstance(cand_o, np.ndarray) and isinstance(cand_f, np.ndarray):
                orig, fake = cand_o, cand_f
        if orig is None or fake is None:
            self._curtain_heat_cache = None
            return
        mode = str(self.cmb_curtain.currentData() or "orig_fake")
        cached = self._curtain_heat_cache
        if cached is not None and (
            cached[0] is not orig or cached[1] is not fake or cached[2] is not report
        ):
            cached = self._curtain_heat_cache = None
        heat = None
        if mode in ("orig_heat", "fake_heat"):
            if cached is None:
                cached = (orig, fake, report, self._heatmap_view(orig, fake, report))
                self._curtain_heat_cache = cached
            heat = cached[3]
        if mode == "orig_heat" and heat is not None:
            left, right = orig, heat
        elif mode == "fake_heat" and heat is not None:
            left, right = fake, heat
        else:
            left, right = orig, fake
        position = float(self.slider_curtain.value()) / 1000.0
        view = curtain_composite(left, right, position)
        self._set_pixmap_fit(self.lbl_curtain, view, 640, 360)

    def _refresh_compare_views(self) -> None:
        comp = self._compare_result
        if not comp:
            return
        mode = self._compare_mode
        if mode == "screen":
            self._refresh_screen_compare_view(comp)
            return
        self._refresh_pair_compare_view(comp, mode)
        self._update_curtain()

    @staticmethod
    def _preview_fit_bounds(label: QLabel, max_w: int, max_h: int) -> tuple[int, int]:
        if label.isVisible() and label.width() > 8 and label.height() > 8:
            return min(label.width() - 4, max_w * 2), min(label.height() - 4, max_h * 2)
        return max_w, max_h

    @staticmethod
    def _downscale_preview(
        bgr: np.ndarray, target_w: int, target_h: int, *, smooth: bool = True,
    ) -> np.ndarray:
        sh, sw = bgr.shape[:2]
        if sh > 0 and sw > 0 and (sw > target_w or sh > target_h):
            fit = min(target_w / sw, target_h / sh)
            return cv2.resize(
                bgr,
                (max(1, round(sw * fit)), max(1, round(sh * fit))),
                interpolation=cv2.INTER_AREA if smooth else cv2.INTER_NEAREST,
            )
        return bgr

    @staticmethod
    def _fit_live_preview_bgr(
        bgr: np.ndarray, width: int, height: int,
    ) -> tuple[np.ndarray, float]:
        """Scale frame vào bounds hiển thị bằng cv2; trả ``(bgr, scale)``.

        W6 (18/12/2026): Qt SmoothTransformation 1280×720→959×539 tốn ~22 ms
        trong render worker so với ~1 ms cv2 ``INTER_LINEAR`` (~2,8 ms
        ``INTER_AREA``). Preview chỉ là hiển thị (không phải nguồn độ nét — đã có
        sharpening/cubic ở đường ghép), nên dùng bilinear nhanh để trả render
        worker về ngân sách 33 ms. Scale trước rồi vẽ HUD trên ảnh nhỏ còn bỏ
        được ~4–10 ms HUD full-res; ``scale`` dời bbox/landmark HUD đúng preview.
        """
        if (
            not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.size == 0
            or int(width) <= 0 or int(height) <= 0
        ):
            return bgr, 1.0
        sh, sw = int(bgr.shape[0]), int(bgr.shape[1])
        if sh <= 0 or sw <= 0:
            return bgr, 1.0
        tw_b, th_b = int(width), int(height)
        scale = min(tw_b / sw, th_b / sh)
        if scale <= 1.0 and sw <= tw_b and sh <= th_b:
            return bgr, 1.0
        if not math.isfinite(scale) or scale <= 0.0:
            return bgr, 1.0
        tw = max(1, round(sw * scale))
        th = max(1, round(sh * scale))
        if (tw, th) == (sw, sh):
            return bgr, 1.0
        # Downscale nhanh: preview không phải nguồn độ nét cuối (xem docstring).
        # Thu nhỏ mạnh (<0.6) vẫn dùng AREA để tránh aliasing.
        interp = cv2.INTER_AREA if scale < 0.6 else cv2.INTER_LINEAR
        return cv2.resize(bgr, (tw, th), interpolation=interp), tw / float(sw)

    @staticmethod
    def _bgr_to_rgb32_qimage(bgr: np.ndarray) -> QImage:
        if (
            isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8
            and bgr.ndim == 3 and bgr.shape[2] == 3 and bgr.size
            and bgr.flags.c_contiguous
        ):
            h, w = bgr.shape[:2]
            return QImage(
                bgr.data, w, h, 3 * w, QImage.Format.Format_BGR888,
            ).convertToFormat(QImage.Format.Format_RGB32)
        return ndarray_to_qimage(bgr).convertToFormat(QImage.Format.Format_RGB32)

    @staticmethod
    def _build_live_preview_image(
        bgr: np.ndarray, width: int, height: int,
    ) -> QImage:
        if (
            os.environ.get("IMAGEGUARD_LIVE_QT_PREVIEW", "1") == "1"
            and bgr.dtype == np.uint8 and bgr.ndim == 3 and bgr.shape[2] == 3
            and bgr.size and bgr.flags.c_contiguous
        ):
            source_h, source_w = bgr.shape[:2]
            if source_w > width or source_h > height:
                # Downscale bằng cv2 INTER_AREA trước khi tạo QImage (nhanh và
                # giữ nét hơn Qt SmoothTransformation ở kích thước preview).
                display, _ = LiveDemoStudioDialog._fit_live_preview_bgr(
                    bgr, width, height,
                )
                return LiveDemoStudioDialog._bgr_to_rgb32_qimage(display)
            # Convert before scaling so that the image owns its pixels when
            # the render worker sends it to the GUI thread.
            image = QImage(
                bgr.data, source_w, source_h, 3 * source_w, QImage.Format.Format_BGR888,
            ).convertToFormat(QImage.Format.Format_RGB32)
            return image.scaled(
                width, height, Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

        display = LiveDemoStudioDialog._downscale_preview(bgr, width, height)
        return ndarray_to_qimage(display).scaled(
            width, height, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ).convertToFormat(QImage.Format.Format_RGB32)

    def _set_pixmap_fit(
        self,
        label: QLabel,
        bgr: np.ndarray,
        max_w: int,
        max_h: int,
        *,
        smooth: bool = True,
    ) -> None:
        if isinstance(label, FittedImage):
            label.set_source(ndarray_to_qpixmap(bgr))
            return
        target_w, target_h = self._preview_fit_bounds(label, max_w, max_h)
        src = self._downscale_preview(bgr, target_w, target_h, smooth=smooth)
        pix = ndarray_to_qpixmap(src)
        if pix.isNull():
            return
        mode = (
            Qt.TransformationMode.SmoothTransformation
            if smooth
            else Qt.TransformationMode.FastTransformation
        )
        label.setPixmap(
            pix.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                mode,
            )
        )

    def _copy_existing_plate(self, src_plate: Path, default_name: str) -> None:
        if not src_plate.is_file():
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, strings.LIVE_DEMO_SAVE_PLATE, default_name, "PNG (*.png)"
        )
        if not save_path:
            return
        try:
            Path(save_path).write_bytes(src_plate.read_bytes())
        except OSError as exc:
            self._show_error(
                f"Không lưu được ảnh ghép đối chứng: {sanitize_exception_text(exc)}"
            )
            return
        self.lbl_compare_status.setText(
            f"Đã lưu ảnh ghép đối chứng: {Path(save_path).name}"
        )

    @staticmethod
    def _build_compare_plate_image(
        comp: dict[str, Any], mode: str, *, show_mask: bool,
    ) -> np.ndarray:
        orig_report: ForensicReport = comp["orig_report"]
        fake_report: ForensicReport = comp["fake_report"]
        mask = (
            _extract_primary_mask(fake_report, mode=mode)
            if show_mask
            else None
        )
        title = (
            "ImageGuard Forensics — Đối chứng Khép kín (Ảnh gốc vs Copy-Move Camera)"
            if mode == "copymove"
            else "ImageGuard Forensics — Kết quả kiểm tra gắn mặt"
        )
        heatmap = LiveDemoStudioDialog._extract_physics_heatmap(_method_map(fake_report))
        return render_before_after_comparison_plate(
            comp["orig_bgr"],
            comp["fake_bgr"],
            _score_lines(orig_report, mode=mode),
            _score_lines(fake_report, mode=mode),
            swapped_mask=mask,
            donor_bgr=comp.get("donor_bgr"),
            heatmap=heatmap if mode == "faceswap" else None,
            title=title,
        )

    def _save_comparison_plate(self) -> None:
        if self._cross_result is not None:
            base = Path(
                self._cross_result.get(
                    "out_dir", data_root() / "camera_demo/cross_camera"
                )
            )
            self._copy_existing_plate(
                base / "multicam_fake_plate.png",
                f"demo_cross_camera_{secrets.token_hex(3)}.png",
            )
            return
        if self._burst_paths is not None:
            self._copy_existing_plate(
                self._burst_paths["plate"],
                f"demo_burst_plate_{secrets.token_hex(3)}.png",
            )
            return
        comp = self._compare_result
        if not comp or self._compare_mode not in ("faceswap", "copymove"):
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            strings.LIVE_DEMO_SAVE_PLATE,
            f"demo_comparison_{secrets.token_hex(3)}.png",
            "PNG (*.png)",
        )
        if not save_path:
            return
        plate = self._build_compare_plate_image(
            comp, self._compare_mode, show_mask=self.chk_show_mask.isChecked(),
        )
        ok, buf = cv2.imencode(".png", plate)
        if not ok:
            self._show_error("Không mã hóa được tệp ảnh đối chứng PNG.")
            return
        try:
            Path(save_path).write_bytes(buf.tobytes())
        except OSError as exc:
            self._show_error(
                f"Không lưu được ảnh ghép đối chứng: {sanitize_exception_text(exc)}"
            )
            return
        self.lbl_compare_status.setText(
            f"Đã lưu ảnh ghép đối chứng: {Path(save_path).name}"
        )

    def accept(self) -> None:
        # A modeless Studio can send a result while the main tab is busy.
        # Keep the session and its temporary images available for retry.
        if self.selected_path is not None and not self.can_send_image(self.send_to_enhance):
            self.selected_path = None
            self._show_error("Tab đích đang xử lý ảnh. Hãy thử lại khi tác vụ hoàn tất.")
            return
        super().accept()

    def _accept_orig(self) -> None:
        if self._dual_result_path is not None:
            self.selected_path = self._dual_result_path
            self.recommended_methods = list(CAMERA_AI_METHODS)
        elif (
            self._cross_result is not None
            and self._cross_result.get("real_dual_path")
            and Path(self._cross_result["real_dual_path"]).is_file()
        ):
            self.selected_path = Path(self._cross_result["real_dual_path"])
            self.recommended_methods = list(CAMERA_AI_METHODS)
        elif self._burst_paths is not None and self._burst_paths["orig"].is_file():
            self.selected_path = self._burst_paths["orig"]
            self.recommended_methods = list(CAMERA_AI_METHODS)
        elif self._compare_result is not None:
            self.selected_path = Path(self._compare_result["orig_path"])
            self.recommended_methods = (
                list(DEMO_COPYMOVE_METHODS)
                if self._compare_mode == "copymove"
                else list(CAMERA_AI_METHODS)
            )
        else:
            return
        self.send_to_enhance = False
        self.accept()

    def _accept_fake(self) -> None:
        if (
            self._cross_result is not None
            and self._cross_result.get("tampered_dual_path")
            and Path(self._cross_result["tampered_dual_path"]).is_file()
        ):
            self.selected_path = Path(self._cross_result["tampered_dual_path"])
            self.recommended_methods = list(CAMERA_AI_METHODS)
        elif self._burst_paths is not None and self._burst_paths["fake"].is_file():
            self.selected_path = self._burst_paths["fake"]
            self.recommended_methods = list(CAMERA_AI_METHODS)
        elif self._compare_result is not None and "fake_path" in self._compare_result:
            self.selected_path = Path(self._compare_result["fake_path"])
            self.recommended_methods = (
                list(DEMO_COPYMOVE_METHODS)
                if self._compare_mode == "copymove"
                else list(CAMERA_AI_METHODS)
            )
        else:
            return
        self.send_to_enhance = False
        self.accept()

    def _accept_dual_enhance(self) -> None:
        if self._dual_result_path is None:
            return
        self.selected_path = self._dual_result_path
        self.recommended_methods = []
        self.send_to_enhance = True
        self.accept()

    def _shutdown_workers(self) -> None:
        """Dừng sạch timer, capture, thread nền và swapper trước khi đóng hộp thoại."""
        if getattr(self, "_shutting_down", False):
            return
        self._shutting_down = True
        self._closed = True
        if self._pair_monitor is not None:
            self._pair_monitor.reject()
        self._trt_progress_timer.stop()
        model_failed = bool(self._live_model_failure)
        self._live_running.clear()
        if self._vcam_check_cancel is not None:
            self._vcam_check_cancel.set()
        if self._worker is not None:
            self._worker.cancelled.set()
        # Dừng live trước khi trả tiến trình model về pool ấm để không đóng nhầm
        # process dùng chung (stop_live_preview không retire khi _closed=True).
        self.stop_live_preview()
        with self._mesh_prewarm_lock:
            prewarmed = self._mesh_prewarmed_video
            self._mesh_prewarmed_video = None
        if prewarmed is not None:
            with contextlib.suppress(Exception):
                prewarmed.close()
        if getattr(self, "_live_model_shared", False):
            keep_warm = not model_failed
            neural_thread = self._live_neural_thread
            if keep_warm and neural_thread is not None and neural_thread.is_alive():
                # Chờ ngắn request đang bay để không trả process dùng chung về pool
                # khi thread cũ còn có thể gửi swap sau khi dialog mới prepare donor.
                neural_thread.join(timeout=0.2)
                if neural_thread.is_alive():
                    keep_warm = False
            release_shared_live_process(
                self._live_model_process,
                keep_warm=keep_warm,
            )
            self._live_model_shared = False
        else:
            self._live_model_process.close()
        self._vcam_retire_timer.stop()
        if self._retiring_vcam is not None:
            self._retiring_vcam.close()
        # The reader owns release and ignores late frames after invalidation.
        # A driver can still be waiting for its first frame when Qt closes.
        self._pool.waitForDone(3000)
        if not self._vcam_pool.waitForDone(3000):
            logging.getLogger(__name__).warning("Vcam check worker still running on shutdown")
        # A retiring compositor only owns its frame and its generation's state.
        if not self._live_render_pool.waitForDone(500):
            logging.getLogger(__name__).warning("Live render worker still running on shutdown")
        if not self._live_preview_pool.waitForDone(500):
            logging.getLogger(__name__).warning("Live preview worker still running on shutdown")
        with self._live_neural_lock:
            self._live_neural_thread = None
        with self._neural_cache_lock:
            self._neural_swappers.clear()
            self._neural_donor_cache.clear()

    def done(self, result: int) -> None:
        self._shutdown_workers()
        self._cleanup_unselected_temp_paths()
        super().done(result)

    def reject(self) -> None:
        self._pending_pair_switch = None
        self._shutdown_workers()
        super().reject()

    def closeEvent(self, event) -> None:
        self._pending_pair_switch = None
        self._shutdown_workers()
        self._cleanup_unselected_temp_paths()
        super().closeEvent(event)
